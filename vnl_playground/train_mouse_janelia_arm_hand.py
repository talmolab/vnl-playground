"""
Imitation training script for the Janelia v22 mouse arm+hand+joystick model.
https://wandb.ai/vnl/vnl-mjx-rl/overview
Uses mouse_forelimb_right_janelia_arm_hand_v22_contacts_patched.xml (35
muscles, 27 joints, full arm+hand+joystick) with PPO via Brax, tracking
STAC v22-native reference clips fit directly against this model by
stac-mjx (/root/vast/eric/stac-mjx/refined_STACed_data_v22) --
scripts/convert_stac_v21_to_v22.py and its v21-transplant output are
superseded, see that script's own docstring.
Shoulder translation (sh_tx/ty/tz) is IK-driven every step; the joystick's
x_slide/y_slide are left to hand-joystick contact physics; everything else
is muscle-actuated. Logs rollout videos + metrics to wandb.

Unlike the other train_mouse_janelia*.py scripts, the walker XML and
reference-data paths are real CLI flags here (--xml-path/--data-path), not
hardcoded python constants, so this script can be repointed at a future
model/dataset without editing source.
"""

import argparse
import os

xla_flags = os.environ.get("XLA_FLAGS", "")
xla_flags += " --xla_gpu_triton_gemm_any=True"
os.environ["XLA_FLAGS"] = xla_flags
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["MUJOCO_GL"] = "egl"
os.environ["PYOPENGL_PLATFORM"] = "egl"

import functools
import json
from datetime import datetime
from pprint import pprint

import imageio
import jax
import jax.numpy as jp
import mujoco
import numpy as np
import wandb

from vnl_playground import jax_compat
jax_compat.install()

from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as ppo
from brax.training.acme import running_statistics
from etils import epath
from flax.training import orbax_utils
from ml_collections import config_dict
from orbax import checkpoint as ocp

from mujoco_playground import wrapper
from vnl_playground.tasks.mouse.imitation_arm_hand import (
    _NATIVE_N_FRAMES_V25,
    MouseImitationArmHand,
    MouseImitationArmHandArmOnly,
    MouseImitationArmHandJoystickOnly,
    MouseImitationArmHandMileusnic,
    MouseImitationArmHandScottV1,
    MouseImitationArmHandSpindle,
    default_config,
    default_config_no_joystick,
    default_config_raw_joystick,
    default_config_v23,
    default_config_scott_v1,
    default_config_scott_v2,
    default_config_scott_v2_mileusnic,
    default_config_scott_v2_spindle,
    default_config_v25,
)
from vnl_playground.tasks.wrappers import FlattenObsWrapper

# Enable persistent compilation cache.
jax.config.update("jax_compilation_cache_dir", "/tmp/jax_cache")
jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)


# ── CLI arguments ────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(
        description="Janelia v22 mouse arm+hand+joystick imitation training"
    )

    # Model / data overrides (this script's real CLI surface, unlike the
    # other train_mouse_janelia*.py scripts which hardcode these as python
    # constants).
    p.add_argument(
        "--xml-path", type=str, default=None,
        help="Walker MJCF path (default: JANELIA_MOUSE_ARM_HAND_V22_XML_PATH)"
    )
    p.add_argument(
        "--data-path", type=str, default=None,
        help="Reference clip directory (default: MOUSE_REFERENCE_DATA_JANELIA_V22_PATH)"
    )
    p.add_argument(
        "--no-joystick", action="store_true",
        help="Use the v22x config (default_config_no_joystick): arm+hand "
             "reach-tracking only, joystick removed entirely. --xml-path/"
             "--data-path still override on top of this if also passed."
    )
    p.add_argument(
        "--v23", action="store_true",
        help="Use the v23 config (default_config_v23): v22 arm+hand+joystick "
             "with simplified primitive collision geoms (ellipsoid/capsule) "
             "on hand/wrist bones instead of raw meshes, to fix broadphase "
             "contact-buffer overflow. Mutually exclusive with --no-joystick "
             "and --raw-joystick."
    )
    p.add_argument(
        "--raw-joystick", action="store_true",
        help="Use the raw-joystick config (default_config_raw_joystick): "
             "same mesh collision geoms as the default v22 config (already "
             "verified to train cleanly to 500M steps), but with the "
             "joystick reverted to its raw stac-mjx-synced (tilted) "
             "position instead of the manually de-tilted patch, plus a "
             "fixed diagnostic camera for legible renders. Mutually "
             "exclusive with --no-joystick and --v23."
    )
    p.add_argument(
        "--v25", action="store_true",
        help="Use the v25 config (default_config_v25): v24 arm+hand+neck+"
             "head rig (already-simplified ellipsoid/capsule collision) "
             "plus a new capsule-shaft joystick. Joystick present "
             "physically but untargeted for now. Mutually exclusive with "
             "the other model flags."
    )

    p.add_argument(
        "--contact-preset", default=None, choices=["shipped", "hard", "harder"],
        help="Override cfg.contact_preset. 'hard' = gap 0 + solimp dmax 0.999, "
             "leaving solref alone; 'harder' adds a direct solref at "
             "stiffness_mult x k. solref's timeconst is floored at 2*dt, which "
             "is what makes raw stiffness force a small timestep -- impedance "
             "does not hit that clamp."
    )
    p.add_argument(
        "--sim-dt", type=float, default=None,
        help="Override cfg.sim_dt (seconds). substeps per action = ctrl_dt/sim_dt."
    )
    p.add_argument(
        "--ctrl-dt", type=float, default=None,
        help="Override cfg.ctrl_dt (seconds). Moves with --mocap-hz; see the "
             "episode-length consistency check below."
    )
    p.add_argument(
        "--mocap-hz", type=float, default=None,
        help="Override cfg.mocap_hz, the rate the reference clip is played at. "
             "The shipped 25 was read off the reprojection clips' CONTAINER "
             "frame rate; those clips are written at 25 fps for 10x slow-motion "
             "playback and the real acquisition was 250 Hz (126 frames = 504 ms, "
             "confirmed against the matched EMG's own time_ms/frame_in_clip "
             "columns on all 15 trials). At 25 the whole reach is simulated over "
             "5.04 s instead of 0.504 s."
    )
    p.add_argument(
        "--num-envs", type=int, default=None,
        help="Override ppo_params.num_envs. The Warp backend needs far more "
             "memory per env than the JAX one (~57 GiB at 4096 envs on a 32 GiB "
             "card, vs JAX fitting comfortably), so a Warp run trades env count "
             "for its higher per-env throughput."
    )
    p.add_argument(
        "--naconmax-per-world", type=int, default=None,
        help="Set cfg.naconmax = this x num_envs. Warp treats naconmax as a "
             "TOTAL across the whole vmapped batch (unlike njmax, which is "
             "per world), so it must scale with num_envs -- sizing it as if "
             "it were per-world asks for a 180 GiB allocation and OOMs."
    )
    p.add_argument("--njmax", type=int, default=None, help="Override cfg.njmax (per world).")
    p.add_argument(
        "--walker-mouse-arm", action="store_true",
        help="The walker passed with --xml-path is the 4-joint, 9-muscle arm of Leonardis et al. "
             "2025 (arXiv 2511.21848; akira_muscle.xml, = track-mjx mouse_arm.xml), trained on "
             "that paper's own reference clips (MIMIC-MJX data/mouse_arm). Sets the fields that "
             "name s26a's rig: root_bodies ('clavicle',) -- this model's top-level body and the "
             "default in tasks/mouse/base.py -- tracked_bodies to the four arm bodies the clips "
             "store that this model also has (humerus, ulna, radius, wrist_body; s26a's names do "
             "not exist here), joystick_qpos_idx [], contact_preset off unless --contact-preset "
             "is given (the presets harden a hand-joystick pair this model does not have; it "
             "ships with the hand mesh as its only contact geom), and keep_clips_idx to every clip "
             "found, since the v25 helper keeps only 126-frame clips and these hold 100."
    )
    p.add_argument(
        "--walker-no-joystick", action="store_true",
        help="The walker passed with --xml-path has no joystick (mouse-full-body's s26a: "
             "s26 without the joystick bodies and slides). Sets the three joystick-specific "
             "config fields as the s26a spinal-network trainings did: root_bodies "
             "('Armature',), contact_preset 'shipped' unless --contact-preset is given "
             "('harder' hardens hand-joystick contact and raises without the slide joints), "
             "joystick_qpos_idx []. Pair with --drop-reward joystick_pos and "
             "--drop-reward joystick_contact."
    )
    p.add_argument(
        "--clip-length", type=int, default=None,
        help="Use only the first N frames of every reference clip (cfg.clip_length; "
             "default: the clips' native length). The episode-length check below then "
             "spans N frames, so pass --episode-length N / (ctrl_dt * mocap_hz) with it. "
             "For clips longer than the movement of interest, e.g. the water-reaching "
             "clips (126 frames at 200 Hz, of which the paper trained on the first 60)."
    )
    p.add_argument(
        "--integrator", default=None,
        choices=["euler", "implicit", "implicitfast", "rk4"],
        help="Override cfg.integrator. The env hardcodes 'euler'; a stiff "
             "contact set is exactly the case MuJoCo documents 'implicitfast' "
             "for, and it may hold a larger sim_dt at the same stiffness. "
             "Note RK4 is known to error on this model's geom types under the "
             "Warp backend -- see imitation_arm_hand.default_config()."
    )
    p.add_argument(
        "--mujoco-impl", default=None, choices=["jax", "warp"],
        help="Override cfg.mujoco_impl. Warp runs collision as CUDA kernels "
             "rather than traced JAX, which matters here because scott_v1's "
             "mixed variant puts 18 of 57 pairs through MJX's pure-JAX "
             "iterative SDF collider."
    )
    p.add_argument(
        "--joints-reward-exclude", nargs="+", default=None, metavar="JOINT",
        help="Joints (walker joint names) the joints / joints_vel rewards leave out; "
             "they stay in the reference and the observation. For joints the "
             "keypoints do not measure, e.g. s23's shoulder girdle: "
             "sternoclavicular_protraction acromioclavicular_rotation.",
    )
    p.add_argument(
        "--drop-reward", action="append", default=[], metavar="TERM",
        help="Remove a reward term entirely (not the same as weight=0, which "
             "still evaluates it). Needed for joystick_contact under "
             "--mujoco-impl warp: that term reads data.contact, and Warp "
             "exposes contacts as a flat batch-wide array keyed by worldid "
             "rather than the per-world static pair list the JAX backend "
             "gives, so the term's precomputed row indices do not apply."
    )
    p.add_argument(
        "--reward-override", action="append", default=[], metavar="TERM.KEY=VALUE",
        help="Override one reward-term field, repeatable, e.g. "
             "--reward-override joints.exp_scale=1.5 "
             "--reward-override control_cost.weight=0.01. Every tracking term "
             "is w*exp(-(d/s)^2/2), so exp_scale alone decides whether the "
             "term has usable gradient at the error the policy actually sits "
             "at -- which is measurable from a run and is not knowable in "
             "advance. Exists so re-tuning an arm does not need a code edit."
    )

    p.add_argument(
        "--scott-v1", action="store_true",
        help="Use the scott_v1 config (default_config_scott_v1): the v25 rig "
             "with 19 contact-enabled hand bones fitted as per-bone "
             "minimum-volume ellipsoid/capsule proxies (57 contact pairs), "
             "the 'harder' contact preset (sim_dt 0.25 ms), and retuned "
             "reward exp_scales with joints_vel dropped. Mutually exclusive "
             "with the other model flags."
    )

    p.add_argument(
        "--scott-v2", action="store_true",
        help="Use the scott_v2 config (default_config_scott_v2): scott_v1 with "
             "three added contact geoms -- one ellipsoid over the seven welded "
             "carpals, and capsules on the distal 40% of radius and ulna "
             "(66 contact pairs, not 57). Everything else, including mass and "
             "inertia, is bit-identical to scott_v1, so v1-vs-v2 is a clean "
             "single-factor comparison. Mutually exclusive with the other "
             "model flags."
    )

    p.add_argument(
        "--spindle-obs", action="store_true",
        help="Add Enander muscle-spindle afferents (Ia, II) to the "
             "observation, using default_config_scott_v2_spindle and "
             "MouseImitationArmHandSpindle. Implies the scott_v2 rig. Drive "
             "is alpha-coupled, so the action space stays at 52, but the "
             "observation size changes (236 add / 182 replace), so existing "
             "checkpoints CANNOT be warm-started from."
    )

    p.add_argument(
        "--spindle-mode", type=str, default="add",
        choices=["add", "replace", "replace_arm"],
        help="'add' keeps qpos+qvel and appends Ia+II (proprioception 54 -> "
             "158). 'replace' substitutes afferents for all of qpos+qvel "
             "(-> 104), which also removes the joystick's own qpos[0:2] and "
             "so confounds the ablation. 'replace_arm' keeps the 2 joystick "
             "dims and replaces only the 25 arm dims (-> 108); this is the "
             "clean ablation."
    )

    p.add_argument(
        "--mileusnic-obs", action="store_true",
        help="Add Mileusnic (2006) muscle-spindle afferents (Ia, II) to the "
             "observation, using default_config_scott_v2_mileusnic and "
             "MouseImitationArmHandMileusnic. Implies the scott_v2 rig; not "
             "the default. --spindle-mode add | replace (replace_arm is the "
             "Enander option). With --spindle-gamma policy the action becomes "
             "[52 muscles, 52 gamma-static, 52 gamma-dynamic] = 156, so "
             "checkpoints of other configs cannot be warm-started from."
    )
    p.add_argument(
        "--spindle-gamma", type=str, default="policy", choices=["policy", "fixed"],
        help="With --mileusnic-obs: 'policy' = the policy outputs both "
             "fusimotor drives per muscle; 'fixed' = both held at the config's "
             "constants (0), action stays 52."
    )

    p.add_argument(
        "--joystick-only-obs", action="store_true",
        help="Replace the 78-dim imitation target (27 joint deltas + 17 tracked "
             "bodies x 3) with the joystick's own 2-dim next-frame delta, so the "
             "arm reference is never observed. Proprioception (qpos+qvel, 54 "
             "dims) is unchanged. Pair with --drop-reward joints/wrist_pos/"
             "bodies_pos/joints_vel to remove the arm's imitation supervision "
             "from the reward as well: that combination is the A1 arm of "
             "analysis/2026-08-05-joystick-imitation-constraint-vs-task-driven/. "
             "Requires --scott-v1 or --scott-v2."
    )

    p.add_argument(
        "--arm-only-obs", action="store_true",
        help="The complement of --joystick-only-obs: imitate the ARM and leave "
             "the joystick unsupervised. task_obs becomes 76 dims (25 arm joint "
             "deltas + 17 tracked bodies x 3) -- the joystick's own 2 qpos dims "
             "are excluded -- and the `joints`/`joints_vel` rewards are "
             "restricted to the same 25 dims. That restriction is the point: "
             "`joints` is an L2 norm over all 27 qpos dims, and qpos[0:2] IS the "
             "joystick, so dropping --drop-reward joystick_pos alone would still "
             "supervise joystick position through `joints`. The joystick remains "
             "physically present and is still observed via proprioception. Pair "
             "with --drop-reward joystick_pos. This is the A2 arm of "
             "analysis/2026-08-05-joystick-imitation-constraint-vs-task-driven/. "
             "Requires --scott-v1 or --scott-v2."
    )

    p.add_argument(
        "--finetune-path", type=str, default=None,
        help="Path to a checkpoint dir (e.g. checkpoints/<exp>/<step>) to "
             "restore policy/value/normalizer params from via brax's "
             "restore_checkpoint_path. Does NOT restore env-step counter or "
             "optimizer momentum -- the new run's step count and eval "
             "cadence start fresh."
    )

    # Sweep metadata
    p.add_argument("--tag", type=str, default=None, help="Sweep run tag (e.g. 'baseline', 'low-damp')")
    p.add_argument("--run-name", type=str, default=None, help="Full run name (e.g. 'S1-00-baseline')")
    p.add_argument("--wandb-group", type=str, default=None, help="Wandb group (e.g. 'sweep1-physics')")
    p.add_argument("--wandb-tags", type=str, nargs="*", default=None, help="Wandb tags list")
    p.add_argument("--no-wandb", action="store_true", help="Disable wandb logging")
    p.add_argument(
        "--render-azimuth", type=float, default=0.0,
        help="Eval-video free camera azimuth (deg). Default 0 = the mouse's right side, "
             "looking across its left-right axis (world x) at the arm, hand and joystick. "
             "The old default 90 looks from the snout side.",
    )
    p.add_argument(
        "--render-elevation", type=float, default=-15.0,
        help="Eval-video free camera elevation (deg). Default -15 = a side view, slightly "
             "from above. The old default -45, with azimuth 90, looks down onto the back of a "
             "re-posed (crouched) trunk such as s23's.",
    )
    p.add_argument(
        "--video-slowdown", type=float, default=1.0,
        help="Eval-video playback, in multiples of real time. Default 1: one frame per control "
             "step at 1 / ctrl_dt frames per second (400 at the reach task's 2.5 ms, so a 0.3 s "
             "reach is a 0.3 s video). 10 writes the same frames at a tenth of that rate.",
    )
    p.add_argument(
        "--render-fit-clip", action="store_true",
        help="Eval-video free camera: look at the centre of the box that holds the arm (scapula "
             "to the fingers) over every reference frame of the eval clip, from 1.5 box "
             "diagonals away. Default: the mean position of the arm, hand and joystick bodies "
             "at the start posture, which the hand's many bodies pull towards the paw, so a "
             "movement of the whole arm leaves the frame.",
    )

    # Physics overrides
    p.add_argument("--joint-damping", type=float, default=None, help="Override dof_damping[:] (default: XML value)")
    p.add_argument("--joint-armature", type=float, default=None, help="Override dof_armature[:] (default: XML value)")
    p.add_argument("--joint-stiffness", type=float, default=None, help="Override jnt_stiffness[:] (default: XML value)")
    p.add_argument("--force-scale", type=float, default=None, help="Multiply actuator_gainprm[:, 0] (default: 1.0)")
    p.add_argument("--iterations", type=int, default=None, help="Override cfg.iterations (solver iterations; default: whatever the env config sets)")
    p.add_argument("--ls-iterations", type=int, default=None, help="Override cfg.ls_iterations (line-search iterations; default: whatever the env config sets)")

    # Training / env overrides
    p.add_argument("--reference-length", type=int, default=None, help="Frames of future reference in observation")
    p.add_argument("--episode-length", type=int, default=None, help="PPO episode length (env steps)")
    p.add_argument("--entropy-cost", type=float, default=None, help="PPO entropy cost coefficient")
    p.add_argument("--learning-rate", type=float, default=None, help="PPO learning rate")
    p.add_argument("--discounting", type=float, default=None, help="PPO discount factor")
    p.add_argument("--batch-size", type=int, default=None, help="PPO batch size")
    p.add_argument("--num-minibatches", type=int, default=None, help="PPO num minibatches")
    p.add_argument(
        "--unroll-length", type=int, default=None,
        help="PPO unroll length. Trades per-step dispatch overhead against "
             "rollout-buffer memory: a longer unroll amortises the scan's "
             "fixed cost over more steps but holds more transitions live."
    )
    p.add_argument("--num-timesteps", type=int, default=None, help="Total training timesteps")
    p.add_argument("--eval-every", type=int, default=None, help="Env steps between eval/wandb log points (default: 100_000_000 -- too sparse to see progress on a multi-hour run, override for visibility)")

    # Reward overrides
    p.add_argument("--control-cost", type=float, default=None, help="Control cost weight")
    p.add_argument("--control-diff-cost", type=float, default=None, help="Control diff cost weight")

    return p.parse_args()


args = parse_args()


# ── Environment config ──────────────────────────────────────────────────────
assert sum([args.no_joystick, args.v23, args.raw_joystick, args.v25,
            args.scott_v1, args.scott_v2]) <= 1, (
    "--no-joystick, --v23, --raw-joystick, --v25, --scott-v1 and --scott-v2 "
    "are mutually exclusive"
)
# MouseImitationArmHandJoystickOnly subclasses MouseImitationArmHandScottV1, so
# it carries that class's exact-geom-distance contact reward and its assumption
# that the grip geoms are selectable by contype. Selecting it under a v25 or
# earlier config would silently pair a scott-era env class with a config whose
# geometry it was not written for.
if (args.joystick_only_obs or args.arm_only_obs) and not (args.scott_v1 or args.scott_v2):
    raise SystemExit(
        "--joystick-only-obs / --arm-only-obs require --scott-v1 or --scott-v2 "
        "(the classes they select subclass MouseImitationArmHandScottV1)"
    )
if args.joystick_only_obs and args.arm_only_obs:
    raise SystemExit(
        "--joystick-only-obs and --arm-only-obs are complements, not "
        "composable: the first supervises only the joystick, the second only "
        "the arm. Passing both would silently give you the arm-only env."
    )
if args.mileusnic_obs:
    if (args.no_joystick or args.v23 or args.raw_joystick or args.v25 or args.scott_v1
            or args.spindle_obs or args.joystick_only_obs or args.arm_only_obs):
        raise SystemExit(
            "--mileusnic-obs implies the scott_v2 rig and cannot be combined "
            "with another rig flag, --spindle-obs or the *-only-obs classes."
        )
    env_cfg = default_config_scott_v2_mileusnic(
        mode=args.spindle_mode, gamma=args.spindle_gamma)
    print(f"Mileusnic spindle observations: mode={args.spindle_mode}, "
          f"gamma={args.spindle_gamma}")
elif args.spindle_obs:
    if args.no_joystick or args.v23 or args.raw_joystick or args.v25 or args.scott_v1:
        raise SystemExit(
            "--spindle-obs implies the scott_v2 rig and cannot be combined "
            "with another rig flag."
        )
    env_cfg = default_config_scott_v2_spindle(mode=args.spindle_mode)
    print(f"spindle observations: mode={args.spindle_mode}")
elif args.no_joystick:
    env_cfg = default_config_no_joystick()
elif args.v23:
    env_cfg = default_config_v23()
elif args.raw_joystick:
    env_cfg = default_config_raw_joystick()
elif args.v25:
    env_cfg = default_config_v25()
elif args.scott_v1:
    env_cfg = default_config_scott_v1()
elif args.scott_v2:
    env_cfg = default_config_scott_v2()
else:
    env_cfg = default_config()
for _term in args.drop_reward:
    if _term not in env_cfg.reward_terms:
        raise SystemExit(
            f"--drop-reward: no reward term {_term!r}; have "
            f"{sorted(env_cfg.reward_terms)}"
        )
    del env_cfg.reward_terms[_term]
    print(f"dropped reward term: {_term}")

if args.joints_reward_exclude is not None:
    env_cfg.joints_reward_exclude = list(args.joints_reward_exclude)
    print(f"joints reward excludes: {env_cfg.joints_reward_exclude}")

if args.contact_preset is not None:
    env_cfg.contact_preset = args.contact_preset
    print(f"contact_preset: {args.contact_preset}")
if args.mocap_hz is not None:
    # ml_collections locks each field's type, and cfg.mocap_hz ships as int, so
    # a float 250.0 raises rather than casting. Preserve the field's own type.
    env_cfg.mocap_hz = (
        int(args.mocap_hz)
        if isinstance(env_cfg.mocap_hz, int) and float(args.mocap_hz).is_integer()
        else args.mocap_hz
    )
    print(f"mocap_hz: {env_cfg.mocap_hz}")
if args.ctrl_dt is not None:
    env_cfg.ctrl_dt = args.ctrl_dt
    print(f"ctrl_dt: {args.ctrl_dt}")
if args.sim_dt is not None:
    env_cfg.sim_dt = args.sim_dt
if args.sim_dt is not None or args.ctrl_dt is not None:
    print(f"sim_dt: {env_cfg.sim_dt} "
          f"({int(round(env_cfg.ctrl_dt/env_cfg.sim_dt))} substeps/action)")

if args.mujoco_impl is not None:
    env_cfg.mujoco_impl = args.mujoco_impl
    print(f"mujoco_impl: {args.mujoco_impl}")

for _ov in args.reward_override:
    _key, _, _val = _ov.partition("=")
    _term, _, _field = _key.partition(".")
    if not (_term and _field and _val):
        raise SystemExit(
            f"--reward-override expects TERM.KEY=VALUE, got {_ov!r}"
        )
    if _term not in env_cfg.reward_terms:
        raise SystemExit(
            f"--reward-override: no reward term {_term!r}; have "
            f"{sorted(env_cfg.reward_terms)}"
        )
    env_cfg.reward_terms[_term][_field] = float(_val)
    print(f"reward override: {_term}.{_field} = {float(_val)}")

if args.walker_no_joystick:
    env_cfg.root_bodies = ("Armature",)
    env_cfg.joystick_qpos_idx = []
    if args.contact_preset is None:
        env_cfg.contact_preset = "shipped"
    print(f"walker without joystick: root_bodies {tuple(env_cfg.root_bodies)}, "
          f"contact_preset {env_cfg.contact_preset}, joystick_qpos_idx []")
if args.clip_length is not None:
    env_cfg.clip_length = args.clip_length
    print(f"clip_length: first {args.clip_length} frames of every clip")
if args.xml_path is not None:
    env_cfg.walker_xml_path = epath.Path(args.xml_path)
if args.data_path is not None:
    env_cfg.reference_data_path = args.data_path
if args.walker_mouse_arm:
    import glob as _glob
    env_cfg.root_bodies = ("clavicle",)
    env_cfg.joystick_qpos_idx = []
    env_cfg.tracked_bodies = ["humerus", "ulna", "radius", "wrist_body"]
    env_cfg.contact_preset = args.contact_preset
    with env_cfg.unlocked():                  # the 4th joint: "elbow_joint" in the clips, "elbow" in this model
        env_cfg.reference_joint_aliases = {"elbow_joint": "elbow"}
    _clips = sorted(_glob.glob(os.path.join(str(env_cfg.reference_data_path), "**", "*_ik.h5"), recursive=True))
    assert _clips, f"no clips under {env_cfg.reference_data_path}"
    env_cfg.keep_clips_idx = list(range(len(_clips)))
    print(f"mouse_arm walker: root_bodies {tuple(env_cfg.root_bodies)}, tracked_bodies "
          f"{list(env_cfg.tracked_bodies)}, contact_preset {env_cfg.contact_preset}, "
          f"joystick_qpos_idx [], keep_clips_idx = all {len(_clips)} clips")

# Apply physics overrides from CLI
if args.joint_damping is not None:
    env_cfg.joint_damping = args.joint_damping
if args.joint_armature is not None:
    env_cfg.joint_armature = args.joint_armature
if args.joint_stiffness is not None:
    env_cfg.joint_stiffness = args.joint_stiffness
if args.force_scale is not None:
    env_cfg.force_scale = args.force_scale
if args.iterations is not None:
    env_cfg.iterations = args.iterations
if args.ls_iterations is not None:
    env_cfg.ls_iterations = args.ls_iterations

# Apply env/reward overrides from CLI
if args.reference_length is not None:
    env_cfg.reference_length = args.reference_length
if args.control_cost is not None:
    env_cfg.reward_terms["control_cost"]["weight"] = args.control_cost
if args.control_diff_cost is not None:
    env_cfg.reward_terms["control_diff_cost"]["weight"] = args.control_diff_cost


# ── PPO hyper-parameters ────────────────────────────────────────────────────
ppo_params = config_dict.create(
    num_envs=4096,
    num_timesteps=int(500_000_000),
    batch_size=1024,
    num_minibatches=16,
    num_updates_per_batch=3,
    learning_rate=1e-4,
    clipping_epsilon=0.1,
    discounting=0.95,
    action_repeat=1,
    entropy_cost=1e-4,
    reward_scaling=1.0,
    normalize_observations=True,
    unroll_length=20,
    # 126 reference frames at mocap_hz=25 / ctrl_dt=0.02 (2026-07-17: 2
    # control steps per mocap frame, switched from v1/v3's 0.0025/16-steps-
    # per-frame pair to fix the staircase-target oscillation seen in
    # checkpoints/janelia-v22-arm-hand-20260717-060110-track-a-smoke; see
    # imitation_arm_hand.py's default_config() for the full reasoning and
    # the sim_dt=0.001 pairing) -> 126/(0.02*25) = 252 control steps to
    # span the full STAC clip (126 frames verified via the original
    # registered-mocap trial's own reprojection video metadata: fps=25.0,
    # 126 frames, duration=5.04s -- and independently re-verified
    # 2026-07-17 directly against every trial's own h5 file, not just this
    # one). Must move together with ctrl_dt*mocap_hz or episodes stop
    # partway through each clip instead of spanning it fully.
    # imitation_arm_hand's default_config() also sets clip_length=None so
    # MouseReferenceClips doesn't truncate to the generic 50-frame default.
    episode_length=252,
    max_grad_norm=1.0,
    network_factory=config_dict.create(
        policy_hidden_layer_sizes=(512, 512, 512),
        value_hidden_layer_sizes=(512, 512, 512),
    ),
    eval_every=100_000_000,
)

# Apply PPO overrides from CLI
if args.entropy_cost is not None:
    ppo_params.entropy_cost = args.entropy_cost
if args.learning_rate is not None:
    ppo_params.learning_rate = args.learning_rate
if args.discounting is not None:
    ppo_params.discounting = args.discounting
if args.batch_size is not None:
    ppo_params.batch_size = args.batch_size
if args.num_minibatches is not None:
    ppo_params.num_minibatches = args.num_minibatches
if args.unroll_length is not None:
    ppo_params.unroll_length = args.unroll_length
if args.episode_length is not None:
    ppo_params.episode_length = args.episode_length

# --- reference-clock / episode-length consistency -------------------------
# _get_cur_frame() advances the reference by ctrl_dt * mocap_hz frames per
# control step, so an episode spans the clip exactly when
#     episode_length == n_frames / (ctrl_dt * mocap_hz).
# The shipped 25 Hz / 0.02 s pair and the corrected 250 Hz / 0.002 s pair both
# give 0.5 frames per step, hence the same 252 -- that invariance is the point
# of moving the two together. Getting it wrong is silent: episodes either stop
# partway through the clip or run off its end, and nothing raises. Checked here
# rather than trusted, since --ctrl-dt and --mocap-hz make it easy to move one
# without the other.
_frames_per_step = env_cfg.ctrl_dt * env_cfg.mocap_hz
_n_clip_frames = args.clip_length if args.clip_length is not None else _NATIVE_N_FRAMES_V25
_required_ep_len = _n_clip_frames / _frames_per_step
if abs(_required_ep_len - ppo_params.episode_length) > 0.5:
    raise SystemExit(
        f"episode_length {ppo_params.episode_length} does not span the clip at "
        f"ctrl_dt={env_cfg.ctrl_dt} x mocap_hz={env_cfg.mocap_hz} "
        f"({_frames_per_step:g} frames/step). "
        f"{_n_clip_frames} frames needs episode_length "
        f"{_required_ep_len:g}. Pass --episode-length {int(round(_required_ep_len))}, "
        "or move ctrl_dt and mocap_hz together so their product is unchanged."
    )
print(f"reference clock: mocap_hz={env_cfg.mocap_hz} x ctrl_dt={env_cfg.ctrl_dt} "
      f"= {_frames_per_step:g} frames/step -> episode_length "
      f"{ppo_params.episode_length} spans {_n_clip_frames} frames "
      f"= {_n_clip_frames / env_cfg.mocap_hz * 1000:.0f} ms of real time")
if args.num_envs is not None:
    ppo_params.num_envs = args.num_envs
if args.num_timesteps is not None:
    ppo_params.num_timesteps = args.num_timesteps

# Must come AFTER ppo_params: naconmax is a batch TOTAL for the Warp
# backend, so it scales with num_envs.
if args.naconmax_per_world is not None:
    env_cfg.naconmax = args.naconmax_per_world * ppo_params.num_envs
    print(f"naconmax = {args.naconmax_per_world} x {ppo_params.num_envs} envs "
          f"= {env_cfg.naconmax}")
if args.njmax is not None:
    env_cfg.njmax = args.njmax
if args.integrator is not None:
    # MouseBaseEnv.compile() re-applies cfg.integrator after attach, so
    # setting it here is what actually reaches opt.integrator -- the walker
    # XML's own <option> value is discarded by that same "parent wins"
    # override. See imitation_arm_hand.default_config().
    env_cfg.integrator = args.integrator
    print(f"integrator: {args.integrator}")

if args.eval_every is not None:
    ppo_params.eval_every = args.eval_every

pprint(ppo_params)


# ── Experiment naming / checkpoint restore ──────────────────────────────────
if args.no_joystick:
    env_name = "janelia-v22x-arm-only"
elif args.v23:
    env_name = "janelia-v23-simplified-collision"
elif args.raw_joystick:
    env_name = "janelia-v22-raw-joystick-camera"
elif args.v25:
    env_name = "janelia-v25-arm-hand-joystick"
elif args.scott_v1:
    env_name = "janelia-scott-v1-arm-hand-joystick"
elif args.scott_v2:
    env_name = "janelia-scott-v2-arm-hand-joystick"
else:
    env_name = "janelia-v22-arm-hand"
# --spindle-obs runs the scott_v2 rig but does not set --scott-v2, so without
# this the run would be named "janelia-v22-arm-hand" and its checkpoints would
# be indistinguishable from a v22 run. Name it for the rig and the mode.
if args.spindle_obs:
    env_name = f"janelia-scott-v2-spindle-{args.spindle_mode}-arm-hand-joystick"
# --xml-path swaps the walker, but the names above only know the rig flag, so a run
# of another walker (e.g. mouse-full-body's s23) would be filed as "janelia-scott-v2-...".
# Name it for the walker XML instead (without the common "mouse_forelimb_right_" prefix):
# mouse_forelimb_right_niyo_s23.xml -> "niyo_s23".
if args.xml_path is not None:
    _walker = os.path.splitext(os.path.basename(args.xml_path))[0]
    _walker = _walker.removeprefix("mouse_forelimb_right_")
    env_name = f"{_walker}-spindle-{args.spindle_mode}" if args.spindle_obs else _walker
    if args.mileusnic_obs:
        env_name = f"{_walker}-mileusnic-{args.spindle_mode}-gamma-{args.spindle_gamma}"
SUFFIX = None
FINETUNE_PATH = args.finetune_path

now = datetime.now()
timestamp = now.strftime("%Y%m%d-%H%M%S")

if args.run_name is not None:
    exp_name = args.run_name
else:
    exp_name = f"{env_name}-{timestamp}"
    if args.tag is not None:
        exp_name += f"-{args.tag}"
    elif SUFFIX is not None:
        exp_name += f"-{SUFFIX}"

# Build a param summary string for the wandb name
_param_parts = []
_param_map = [
    ("damp", args.joint_damping), ("arm", args.joint_armature),
    ("stiff", args.joint_stiffness), ("fscale", args.force_scale),
    ("ref", args.reference_length), ("ep", args.episode_length),
    ("ent", args.entropy_cost), ("lr", args.learning_rate),
    ("disc", args.discounting), ("bs", args.batch_size),
    ("mb", args.num_minibatches), ("ctrl", args.control_cost),
    ("cdiff", args.control_diff_cost),
]
for short, val in _param_map:
    if val is not None:
        _param_parts.append(f"{short}={val:g}" if isinstance(val, float) else f"{short}={val}")
param_suffix = "_".join(_param_parts)
wandb_name = f"{exp_name}_{param_suffix}" if param_suffix else exp_name

print(f"Experiment name: {exp_name}")
print(f"Wandb name: {wandb_name}")
print(f"Walker xml: {env_cfg.walker_xml_path}")
print(f"Reference data: {env_cfg.reference_data_path}")

if FINETUNE_PATH is not None:
    FINETUNE_PATH = epath.Path(FINETUNE_PATH)
    latest_ckpts = [c for c in FINETUNE_PATH.glob("*") if c.is_dir()]
    latest_ckpts.sort(key=lambda x: int(x.name))
    restore_checkpoint_path = latest_ckpts[-1]
    print(f"Restoring from: {restore_checkpoint_path}")
else:
    restore_checkpoint_path = None


# ── Checkpoint directory ────────────────────────────────────────────────────
ckpt_path = epath.Path("checkpoints").resolve() / exp_name
ckpt_path.mkdir(parents=True, exist_ok=True)
print(f"Checkpoint dir: {ckpt_path}")

with open(ckpt_path / "config.json", "w") as fp:
    json.dump(env_cfg.to_dict(), fp, indent=4, default=str)


# ── Wandb ───────────────────────────────────────────────────────────────────
USE_WANDB = not args.no_wandb

if USE_WANDB:
    wandb_kwargs = dict(
        project=os.environ.get("WANDB_PROJECT", "new-janelia"),
        config=env_cfg,
        name=wandb_name,
        # The run id (the wandb URL) is the experiment name, which starts with the walker
        # (e.g. niyo_s23-...); it used to carry a fixed "janelia-v22-arm-hand-" prefix
        # whatever was trained (runs up to 2026-10-12 keep it).
        id=exp_name,
    )
    if args.wandb_group is not None:
        wandb_kwargs["group"] = args.wandb_group
    if args.wandb_tags is not None:
        wandb_kwargs["tags"] = args.wandb_tags

    wandb.init(**wandb_kwargs)
    wandb.config.update({"env_name": env_name})
    # Log all sweep params for easy filtering
    sweep_config = {
        "sweep/tag": args.tag,
        "sweep/joint_damping": args.joint_damping,
        "sweep/joint_armature": args.joint_armature,
        "sweep/joint_stiffness": args.joint_stiffness,
        "sweep/force_scale": args.force_scale,
        "sweep/reference_length": args.reference_length,
        "sweep/episode_length": args.episode_length,
        "sweep/entropy_cost": args.entropy_cost,
        "sweep/learning_rate": args.learning_rate,
        "sweep/discounting": args.discounting,
        "sweep/batch_size": args.batch_size,
        "sweep/control_cost": args.control_cost,
        "sweep/control_diff_cost": args.control_diff_cost,
    }
    wandb.config.update({k: v for k, v in sweep_config.items() if v is not None})


def wandb_progress(num_steps, metrics):
    pprint(f"Step {num_steps}")
    pprint(metrics)
    # 2026-07-21, per Eric: wandb.log()'s own step counter previously only
    # advanced once per eval call, not per real env timestep, so the
    # dashboard x-axis showed "eval number" -- no way to tell how far into
    # num_timesteps a run actually was without cross-referencing the console
    # log (this cost a live run getting stopped one eval short of where it
    # would have been let run, since 94.4M looked less far along than it
    # was against a 500M target). Log real progress explicitly instead.
    metrics["timesteps"] = num_steps
    metrics["total_timesteps"] = ppo_params.num_timesteps
    wandb.log(metrics)


def progress(num_steps, metrics):
    pprint(f"Step {num_steps}")
    pprint(metrics)


progress_fn = wandb_progress if USE_WANDB else progress


# ── Network / inference setup ───────────────────────────────────────────────
training_params = dict(ppo_params)
del training_params["network_factory"]
del training_params["eval_every"]

network_factory = functools.partial(
    ppo_networks.make_ppo_networks, **ppo_params.network_factory
)
normalize = lambda x, y: x
if training_params["normalize_observations"]:
    normalize = running_statistics.normalize

train_fn = functools.partial(
    ppo.train,
    **training_params,
    num_evals=int(ppo_params.num_timesteps / ppo_params.eval_every),
    network_factory=network_factory,
    restore_checkpoint_path=restore_checkpoint_path,
    progress_fn=progress_fn,
    wrap_env_fn=functools.partial(wrapper.wrap_for_brax_training, full_reset=True),
)


def make_logging_inference_fn(ppo_networks):
    """Build a deterministic inference function for rollout rendering."""

    def make_logging_policy(deterministic=False):
        policy_network = ppo_networks.policy_network
        parametric_action_distribution = ppo_networks.parametric_action_distribution

        def logging_policy(params, observations, key_sample):
            param_subset = (params[0], params[1])
            logits = policy_network.apply(*param_subset, observations)
            if deterministic:
                return (
                    jp.array(parametric_action_distribution.mode(logits)),
                    {},
                )
            raw_actions = parametric_action_distribution.sample_no_postprocessing(
                logits, key_sample
            )
            log_prob = parametric_action_distribution.log_prob(logits, raw_actions)
            postprocessed_actions = parametric_action_distribution.postprocess(
                raw_actions
            )
            return jp.array(postprocessed_actions), {
                "log_prob": log_prob,
                "raw_action": raw_actions,
            }

        return logging_policy

    return make_logging_policy


# ── Build rendering model with proper camera ────────────────────────────────
def _attach_walker(render_spec, walker_xml_path, root_bodies, suffix):
    """Attach every root body of a (possibly multi-root) walker XML.

    Mirrors MouseBaseEnv.add_mouse's single-vs-multi-root branching: a
    single named root uses attach_body (cheap, exact); more than one root
    (e.g. v22's disconnected "shoulder_base" arm + "joystick_base"
    manipulandum) uses MjSpec's whole-model attach() instead, since
    attach_body() re-imports the *entire* source asset table on every call
    and two such calls from the same file collide on mesh names.
    """
    frame = render_spec.worldbody.add_frame(pos=[0, 0, 0], quat=[1, 0, 0, 0])
    if len(root_bodies) == 1:
        walker_spec = mujoco.MjSpec.from_file(walker_xml_path)
        return frame, frame.attach_body(walker_spec.body(root_bodies[0]), "", suffix)
    walker_spec = mujoco.MjSpec.from_file(walker_xml_path)
    render_spec.attach(walker_spec, prefix="", suffix=suffix, frame=frame)
    return frame, None  # multi-root: no single body handle to return


def build_render_model(env):
    """Build a MuJoCo model for rendering with a camera aimed at the arm+hand."""
    root_bodies = env._config.root_bodies
    render_spec = mujoco.MjSpec.from_file(str(env.arena_xml_path))
    _attach_walker(render_spec, str(env.walker_xml_path), root_bodies, "-mouse")

    # Add ghost walker for reference motion visualisation
    _, ghost_body = _attach_walker(
        render_spec, str(env.walker_xml_path), root_bodies, "-ghost"
    )

    def recolor_geoms(body, rgba):
        for g in body.geoms:
            g.rgba = rgba
            g.contype = 0
            g.conaffinity = 0
        for child in body.bodies:
            recolor_geoms(child, rgba)

    def highlight_collision_geoms(body):
        """Make the contact-enabled proxies legible in the eval video.

        scott_v1's grip proxies are minimum-volume fits *tangent* to each bone,
        so at default colours they sit flush against the opaque bone meshes and
        read as slightly-fattened bones -- which is why they looked absent in
        the wandb rollouts. Bone meshes go translucent and the proxies go
        opaque orange, so what actually collides is what you see.
        """
        for g in body.geoms:
            if g.contype != 0 or g.conaffinity != 0:
                g.rgba = [1.0, 0.45, 0.0, 1.0]      # collision proxy: orange
            elif g.type == mujoco.mjtGeom.mjGEOM_MESH:
                g.rgba = [0.75, 0.75, 0.78, 0.25]   # visual bone: translucent
        for child in body.bodies:
            highlight_collision_geoms(child)

    for body in render_spec.worldbody.bodies:
        if not body.name.endswith("-ghost"):
            highlight_collision_geoms(body)

    if ghost_body is not None:
        recolor_geoms(ghost_body, [0.3, 0.8, 1.0, 0.4])
    else:
        for body in render_spec.worldbody.bodies:
            if body.name.endswith("-ghost"):
                recolor_geoms(body, [0.3, 0.8, 1.0, 0.4])

    # Camera that looks at the arm+hand from a profile angle. Model extent
    # is larger than the arm-only models (full hand chain); revisit this
    # framing once real rollouts are available (Task 6).
    render_spec.worldbody.add_camera(
        name="janelia_cam",
        pos=[0.10, 0.01, 0.07],
        xyaxes=[0, 1, 0, -0.3, 0, 1],
        fovy=45,
    )

    rm = render_spec.compile()
    rm.opt.timestep = env._config.sim_dt
    return rm


# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    # scott_v1 needs its own class: its contact reward reads exact geom
    # distances instead of v25's sphere-only radius proxy, which would be
    # silently wrong on ellipsoid/capsule grip geoms (see
    # MouseImitationArmHandScottV1). scott_v2 reuses it unchanged -- that class
    # selects grip geoms by `geom_contype == GRIP_CONTYPE` and enumerates the
    # pair rows from MJX's own static list, so the three added geoms are picked
    # up without a code change.
    env_cls = (MouseImitationArmHandScottV1
               if (args.scott_v1 or args.scott_v2 or args.mileusnic_obs) else MouseImitationArmHand)
    # Spindle afferents: same rig and rewards as scott_v2, only the
    # proprioception vector differs. Checked after the scott_* branch so it
    # wins regardless of flag order.
    if args.spindle_obs:
        env_cls = MouseImitationArmHandSpindle
    if args.mileusnic_obs:
        env_cls = MouseImitationArmHandMileusnic
    # --joystick-only-obs swaps in the A1 subclass, which returns a 2-dim
    # imitation target (the joystick's own next-frame delta) instead of the
    # 78-dim arm reference. Paired at the launch line with --drop-reward for
    # joints/wrist_pos/bodies_pos/joints_vel, this removes the arm's imitation
    # supervision from both the reward and the observation. See
    # MouseImitationArmHandJoystickOnly and
    # analysis/2026-08-05-joystick-imitation-constraint-vs-task-driven/.
    if args.joystick_only_obs:
        env_cls = MouseImitationArmHandJoystickOnly
        print("joystick-only obs: imitation target is the joystick delta only "
              "(2 dims); the arm reference is not observed")
    # --arm-only-obs is the complement: the arm is supervised, the joystick is
    # not. Note this also restricts the `joints` reward to the 25 arm dims --
    # dropping joystick_pos alone would leave qpos[0:2] (the joystick) inside
    # that term's L2 norm. See MouseImitationArmHandArmOnly.
    if args.arm_only_obs:
        env_cls = MouseImitationArmHandArmOnly
        print("arm-only obs: imitation target is 25 arm joint deltas + 17 body "
              "deltas (76 dims); the joystick reference is not observed and "
              "`joints`/`joints_vel` exclude the joystick's own 2 qpos dims")
    env = FlattenObsWrapper(env_cls(config=env_cfg))
    eval_env = FlattenObsWrapper(env_cls(config=env_cfg))

    # ── Rendering setup ─────────────────────────────────────────────────────
    jit_reset = jax.jit(eval_env.reset)
    jit_step = jax.jit(eval_env.step)
    rng = jax.random.PRNGKey(0)
    start_state = jit_reset(rng)

    render_mj_model = build_render_model(eval_env)
    render_mj_data = mujoco.MjData(render_mj_model)
    renderer = mujoco.Renderer(render_mj_model, height=480, width=854)

    # Hide group-1 collision-proxy geoms (v24-derived models, incl. v25, have
    # giant torso/skull ellipsoids -- T13_col, Skull_col, etc, several cm
    # across -- that occlude the arm/hand/joystick entirely if shown; see
    # train_mouse_janelia_v24.py's build_render_model for the same fix).
    render_scene_option = mujoco.MjvOption()
    render_scene_option.geomgroup[1] = 0

    fixed_cam_id = mujoco.mj_name2id(
        render_mj_model, mujoco.mjtObj.mjOBJ_CAMERA, "arm_joystick_fixed_view"
    )
    if fixed_cam_id >= 0:
        # Walker XML carries a joystick-tilt-matched camera (v23/raw-joystick
        # variants) -- use it by name so eval videos actually roll to match
        # the shaft instead of the generic auto-framed free camera below.
        render_cam = "arm_joystick_fixed_view"
    else:
        # No named camera (v25): centroid/span over arm+hand+joystick bodies
        # only, not the whole skeleton -- an all-body centroid (old fallback,
        # pre-2026-07-19) is dominated by the giant fixed torso/skull chain
        # and points the camera at the spine instead of the arm/joystick,
        # same root cause v24 already hit and fixed (see
        # docs/2026-07-17-v24-v25-buildout-and-full-run.md).
        render_mj_data.qpos[:render_mj_model.nq // 2] = np.array(start_state.data.qpos)
        mujoco.mj_forward(render_mj_model, render_mj_data)
        arm_hand_joystick_names = [
            "humerus_right-mouse", "ulna_right-mouse", "radius_right-mouse",
            "N_L_C_right-mouse", "joystick_base-mouse", "joystick-mouse",
        ] + [
            mujoco.mj_id2name(render_mj_model, mujoco.mjtObj.mjOBJ_BODY, i)
            for i in range(render_mj_model.nbody)
            if (mujoco.mj_id2name(render_mj_model, mujoco.mjtObj.mjOBJ_BODY, i) or "")
            .startswith(("Metacarpal_hand", "Phalanx_hand"))
            and (mujoco.mj_id2name(render_mj_model, mujoco.mjtObj.mjOBJ_BODY, i) or "")
            .endswith("-mouse")
        ]
        arm_hand_joystick_ids = [
            mujoco.mj_name2id(render_mj_model, mujoco.mjtObj.mjOBJ_BODY, n)
            for n in arm_hand_joystick_names
        ]
        arm_hand_joystick_ids = [i for i in arm_hand_joystick_ids if i >= 0]
        if not arm_hand_joystick_ids:
            # Another walker, whose bodies carry none of those names (the 4-joint arm of
            # Leonardis et al. 2025, say): frame every body of the policy's walker that has
            # mass, which for the s26a rig would be the same arm plus the fixed trunk.
            arm_hand_joystick_ids = [
                i
                for i in range(render_mj_model.nbody)
                if (mujoco.mj_id2name(render_mj_model, mujoco.mjtObj.mjOBJ_BODY, i) or "")
                .endswith("-mouse")
                and render_mj_model.body_mass[i] > 0
            ]
            print(
                "render camera: none of the s26a body names are in this walker; framing its "
                f"{len(arm_hand_joystick_ids)} bodies that have mass"
            )
        assert arm_hand_joystick_ids, "render camera: no body to frame"
        arm_hand_xpos = render_mj_data.xpos[arm_hand_joystick_ids]
        centroid = arm_hand_xpos.mean(axis=0)
        span = np.linalg.norm(arm_hand_xpos.max(axis=0) - arm_hand_xpos.min(axis=0))

        render_cam = mujoco.MjvCamera()
        render_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        render_cam.lookat[:] = centroid
        render_cam.distance = span * 2.2
        if args.render_fit_clip:
            # the box that holds the arm over the eval clip's whole reference movement (the eval
            # rollout always starts from start_state, so it is always this clip)
            _nq = render_mj_model.nq // 2
            _clip0 = int(start_state.info["reference_clip"])
            _qref = np.array(eval_env.env.reference_clips.qpos[_clip0])
            _qref = _qref[: (env_cfg.clip_length or len(_qref))]
            _fit_ids = [
                i for i in range(render_mj_model.nbody)
                if (_n := mujoco.mj_id2name(render_mj_model, mujoco.mjtObj.mjOBJ_BODY, i) or "")
                .endswith("-mouse")
                and _n.startswith(("scapula", "humerus", "ulna", "radius", "N_L_C",
                                   "Metacarpal_hand", "Phalanx_hand", "wrist_body"))
            ]
            assert _fit_ids, "--render-fit-clip: no arm body to frame"
            _pts = []
            for _q in _qref:
                render_mj_data.qpos[:_nq] = _q
                mujoco.mj_forward(render_mj_model, render_mj_data)
                _pts.append(render_mj_data.xpos[_fit_ids].copy())
            _pts = np.concatenate(_pts)
            _lo, _hi = _pts.min(axis=0), _pts.max(axis=0)
            render_cam.lookat[:] = 0.5 * (_lo + _hi)
            render_cam.distance = 1.5 * np.linalg.norm(_hi - _lo)
            print(f"render camera: fitted to the arm over the {len(_qref)} reference frames of "
                  f"clip {_clip0}, distance {render_cam.distance:.4f} m")
        # Side view of the right arm by default (--render-azimuth 0, --render-elevation -15;
        # checked on the v26-anchor walker and on s23, 2026-10-12). The old view
        # (azimuth 90, elevation -45: from the snout side, from above, chosen to show real vs
        # ghost joystick side by side) is --render-azimuth 90 --render-elevation -45.
        render_cam.azimuth = args.render_azimuth
        render_cam.elevation = args.render_elevation

    ppo_network = network_factory(
        start_state.obs.shape[-1],
        eval_env.action_size,
        preprocess_observations_fn=normalize,
    )
    make_logging_policy = make_logging_inference_fn(ppo_network)
    jit_logging_inference_fn = jax.jit(make_logging_policy(deterministic=True))

    def policy_params_fn(current_step, make_policy, params, jit_logging_inference_fn):
        del make_policy  # Unused.

        # ── Generate rollout ────────────────────────────────────────────
        rollout = [start_state]
        state = start_state
        rng = jax.random.PRNGKey(0)
        for _ in range(ppo_params.episode_length):
            _, rng = jax.random.split(rng)
            action, _ = jit_logging_inference_fn(params, state.obs, rng)
            state = jit_step(state, action)
            rollout.append(state)

        # ── Get reference qpos for ghost ────────────────────────────────
        ref_clips = eval_env.env.reference_clips  # unwrap FlattenObsWrapper

        # ── Render video ────────────────────────────────────────────────
        # rollout has one state per control step (ctrl_dt seconds each) --
        # set the video's fps to exactly match the control rate and render
        # every state, so playback duration equals real simulated time with
        # no rounding drift (e.g. a subsample-to-30fps stride would round
        # 1/30/ctrl_dt to the nearest integer and drift off real time).
        video_fps = round(1.0 / env_cfg.ctrl_dt / args.video_slowdown)   # --video-slowdown: default 1
        video_path = f"{ckpt_path}/{current_step}.mp4"
        with imageio.get_writer(video_path, fps=video_fps) as video:
            for s in rollout:
                frame_idx = eval_env.env._get_cur_frame(s.data, s.info)
                clip_idx = s.info["reference_clip"]
                ref = ref_clips.at(clip=clip_idx, frame=frame_idx)

                # Main arm+hand qpos + ghost qpos (reference)
                render_mj_data.qpos[:] = np.concatenate(
                    [np.array(s.data.qpos), np.array(ref.qpos)]
                )
                render_mj_data.qvel[:] = np.concatenate(
                    [np.array(s.data.qvel), np.array(ref.qvel)]
                )
                mujoco.mj_forward(render_mj_model, render_mj_data)
                renderer.update_scene(render_mj_data, camera=render_cam, scene_option=render_scene_option)
                video.append_data(renderer.render())

        if USE_WANDB:
            wandb.log(
                {"eval/rollout": wandb.Video(video_path, format="mp4")},
                commit=False,
            )
        print(f"  -> saved rollout video: {video_path}")

        # ── Save checkpoint ─────────────────────────────────────────────
        orbax_checkpointer = ocp.PyTreeCheckpointer()
        save_args = orbax_utils.save_args_from_target(params)
        path = ckpt_path / f"{current_step}"
        orbax_checkpointer.save(path, params, force=True, save_args=save_args)

    # ── Train ───────────────────────────────────────────────────────────────
    print(
        f"Starting training: {ppo_params.num_timesteps:,} timesteps, "
        f"{ppo_params.num_envs} envs"
    )
    print(f"Action size: {eval_env.action_size}, Obs size: {start_state.obs.shape[-1]}")

    make_inference_fn, params, _ = train_fn(
        environment=env,
        eval_env=eval_env,
        policy_params_fn=functools.partial(
            policy_params_fn, jit_logging_inference_fn=jit_logging_inference_fn
        ),
    )
