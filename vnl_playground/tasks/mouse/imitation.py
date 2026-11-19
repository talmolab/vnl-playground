"""Mouse arm imitation environment for motion tracking."""

import collections
from collections.abc import Mapping, Sequence
from typing import Any

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from ml_collections import config_dict
from mujoco import mjx
from mujoco_playground._src import mjx_env

from vnl_playground.tasks import math_utils
from vnl_playground.tasks.mouse import consts
from vnl_playground.tasks.mouse.base import (
    MouseBaseEnv,
)
from vnl_playground.tasks.mouse.base import (
    default_config as base_default_config,
)
from jax import flatten_util

from vnl_playground.tasks.mouse.reference_clips import MouseReferenceClips
from vnl_playground.tasks.reference_clips import (
    ReferenceClips,
    prepare_reference_clips,
)
from vnl_playground.tasks.reward_registry import RewardRegistry


def default_config() -> config_dict.ConfigDict:
    """Default configuration for mouse arm imitation.

    Returns:
        config_dict.ConfigDict: Configuration with reference data settings,
            walker body names, reward terms, and termination criteria.
    """
    cfg = base_default_config()
    # Reference data settings
    cfg.reference_data_path = str(consts.MOUSE_REFERENCE_DATA_PATH)
    cfg.mocap_hz = 200  # Frame rate of reference data
    cfg.clip_length = 50  # Frames per clip
    cfg.clip_set = "all"  # Which clips to use
    cfg.reference_length = 1  # Frames of future reference to include in observation
    cfg.start_frame_range = [0, 1]  # Always start at frame 0
    cfg.qvel_init = "zeros"  # How to initialize velocities: "zeros", "reference"
    cfg.keep_clips_idx = None  # Indices of clips to keep (None = all)
    cfg.recompute_kinematics = False  # Recompute xpos/xquat from sim model
    # main's name for keep_clips_idx, read by prepare_reference_clips(). Kept so
    # a later migration of imitation_arm_hand.py onto tasks/reference_clips.py
    # does not have to reintroduce it. Unused on the MouseReferenceClips path.
    cfg.clip_indices = None

    # Walker-specific settings (can be overridden via config)
    cfg.tracked_bodies = ["scapula", "humerus", "ulna", "radius", "wrist_body"]
    cfg.end_effector = "wrist_body"

    # Reward terms
    cfg.reward_terms = {
        "joints": {"exp_scale": 0.2, "weight": 5.0},
        "joints_vel": {"exp_scale": 0.2, "weight": 0.5},
        "wrist_pos": {"exp_scale": 0.1, "weight": 0.1},  # End effector tracking
        "bodies_pos": {"exp_scale": 0.1, "weight": 0.1},
        "control_cost": {"weight": 0.01},
        "control_diff_cost": {"weight": 0.00},
    }

    # Termination criteria
    cfg.termination_criteria = {
        "pose_error": {"max_l2_error": 3.0},
        "nan_termination": {},
    }

    return cfg


_registry = RewardRegistry()


class MouseImitation(MouseBaseEnv):
    """Multi-clip imitation environment for mouse arm."""

    _registry = _registry

    def __init__(
        self,
        config: config_dict.ConfigDict = default_config(),
        config_overrides: dict[str, str | int | list[Any] | dict] | None = None,
        clips: ReferenceClips | None = None,
        num_worlds: int = 1,
    ) -> None:
        """Initialize the mouse arm imitation environment.

        Args:
            config: Configuration dictionary.
            config_overrides: Optional overrides for config fields.
            clips: Pre-loaded MouseReferenceClips. If None, loads from config path.
        """
        super().__init__(config, config_overrides, num_worlds)

        # Add mouse arm (no freejoint - fixed base)
        self.add_mouse(
            freejoint=False, pos=(0.0, 0.0, 0.0), root_bodies=self._config.root_bodies
        )
        self.compile()

        # Load reference clips.
        #
        # NOT main's prepare_reference_clips(): MouseImitationArmHand subclasses
        # this env, and main's load_reference_clips() globs HDF5 files directly
        # under reference_data_path, while the joystick task's STAC v25 layout is
        # one directory per trial with the clip at <trial>/<trial>_ik.h5.
        # MouseReferenceClips does that glob and applies keep_clips_idx. Swapping
        # loaders here raises "No HDF5 files found" on the v25 data, and on any
        # layout where it did NOT raise it would silently change the reference the
        # policy trains against. See MERGE_NOTES.md.
        if clips is not None:
            self.reference_clips = clips
        else:
            self.reference_clips = MouseReferenceClips(
                self._config.reference_data_path,
                self._config.clip_length,
                self._config.keep_clips_idx,
            )

        # Recompute xpos/xquat using simulation model for consistency
        # (skip if reference data was generated with the same model, e.g. re-STACed data)
        if self._config.recompute_kinematics:
            self.reference_clips.recompute_kinematics(self._mj_model)

        # Reference qpos is assigned POSITIONALLY (see _reset_data), so the two
        # joint orders have to agree. Checked once here rather than trusted.
        self._check_reference_joint_alignment()

        # Setup clip set
        max_n_clips = self.reference_clips.qpos.shape[0]
        if self._config.clip_set == "all":
            self._clip_set = max_n_clips
        elif isinstance(self._config.clip_set, (list, tuple, jp.ndarray, np.ndarray)):
            self._clip_set = jp.array(self._config.clip_set)
        else:
            raise ValueError(
                f"config.clip_set must be 'all' or a list of clip indices. "
                f"Got {self._config.clip_set}."
            )

        # Cache body IDs (from config for flexibility)
        self._body_ids = {}
        for name in self._config.tracked_bodies:
            try:
                # Names have "-mouse" suffix after add_mouse()
                self._body_ids[name] = self._mj_model.body(name + "-mouse").id
            except KeyError:
                print(f"Warning: body {name}-mouse not found in model")

        self._wrist_body_id = self._body_ids.get(self._config.end_effector, None)

    def _check_reference_joint_alignment(self) -> None:
        """Fail at construction if reference and model joint orders disagree.

        `_reset_data` does `data.replace(qpos=reference.qpos)` -- a whole-vector
        positional assignment that never consults joint names -- and the rewards
        index qpos directly (`joystick_qpos_idx`, `ik_driven_qpos_idx`). MuJoCo
        only objects if the LENGTH changes, so reordering or inserting a joint in
        the walker XML would silently train against the wrong targets for the
        whole run. One `mj_name2id` sweep at construction is cheap insurance.

        Skipped, deliberately, when the comparison is not meaningful:
          * the clips expose no `joint_names` (a bare ReferenceClips);
          * `nq != njnt` (a ball/free joint means qpos index != joint index);
          * the reference is narrower than the model, which is the
            `recompute_kinematics` padding path -- that one maps BY NAME
            (reference_clips.recompute_kinematics) and so needs no positional
            agreement.
        """
        ref_names = getattr(self.reference_clips, "joint_names", None)
        if ref_names is None:
            return
        ref_names = [str(n) for n in ref_names]
        # One joint may carry two names: the clips of Leonardis et al. 2025 were fitted on
        # akira_torque.xml, whose 4th joint is "elbow_joint", while akira_muscle.xml calls
        # it "elbow". A rename has to be declared in the config and is never guessed, since
        # the whole point of this check is that qpos is assigned positionally.
        aliases = dict(getattr(self._config, "reference_joint_aliases", None) or {})
        if aliases:
            ref_names = [aliases.get(n, n) for n in ref_names]

        model = self._mj_model
        if model.nq != model.njnt:
            return
        if len(ref_names) != model.nq:
            return

        suffix = getattr(self, "_suffix", "") or ""
        model_names = []
        for j in range(model.njnt):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
            if suffix and name.endswith(suffix):
                name = name[: -len(suffix)]
            model_names.append(name)

        if ref_names != model_names:
            diff = [
                f"  qpos[{i}]: reference {r!r} vs model {m!r}"
                for i, (r, m) in enumerate(zip(ref_names, model_names))
                if r != m
            ]
            raise ValueError(
                "Reference clip joint order does not match the walker model's.\n"
                "Reference qpos is assigned positionally, so training would "
                "silently use the wrong targets.\n"
                + "\n".join(diff[:10])
                + (f"\n  ... and {len(diff) - 10} more" if len(diff) > 10 else "")
                + f"\nreference: {ref_names}\nmodel:     {model_names}"
                + (f"\naliases applied: {aliases}" if aliases else "")
            )

    def reset(
        self,
        rng: jax.Array,
        clip_idx: int | None = None,
        start_frame: int | None = None,
    ) -> mjx_env.State:
        """Reset the environment to a reference pose.

        Args:
            rng: JAX random key.
            clip_idx: Specific clip index (if None, sampled randomly).
            start_frame: Specific start frame (if None, sampled randomly).

        Returns:
            Initial environment state.
        """
        start_rng, clip_rng = jax.random.split(rng)

        if clip_idx is None:
            clip_idx = jax.random.choice(clip_rng, self._clip_set)
        if start_frame is None:
            start_frame = jax.random.randint(
                start_rng, (), *self._config.start_frame_range
            )

        data = self._reset_data(clip_idx, start_frame)

        info: dict[str, Any] = {
            "start_frame": start_frame,
            "reference_clip": clip_idx,
        }

        # Check if we've reached the end of the clip
        last_valid_frame = self._clip_length() - self._config.reference_length - 1
        truncated = self._get_cur_frame(data, info) > last_valid_frame
        info["truncated"] = jp.astype(truncated, float)
        info["prev_action"] = self.null_action()
        info["action"] = self.null_action()

        metrics = {
            "current_frame": jp.astype(self._get_cur_frame(data, info), float),
        }

        obs = self._get_obs(data, info)
        reward = self._get_reward(data, info, metrics)
        done = self._is_done(data, info, metrics)

        return mjx_env.State(data, obs, reward, jp.astype(done, float), metrics, info)

    def step(
        self,
        state: mjx_env.State,
        action: jax.Array,
    ) -> mjx_env.State:
        """Step the environment forward.

        Args:
            state: Current environment state.
            action: Action to apply.

        Returns:
            New environment state.
        """
        n_steps = int(self._config.ctrl_dt / self._config.sim_dt)
        data = mjx_env.step(self.mjx_model, state.data, action, n_steps)

        info = state.info
        last_valid_frame = self._clip_length() - self._config.reference_length - 1
        truncated = self._get_cur_frame(data, info) > last_valid_frame
        info["truncated"] = jp.astype(truncated, float)
        info["prev_action"] = state.info["action"]
        info["action"] = action

        obs = self._get_obs(data, info)
        terminated = self._is_done(data, info, state.metrics)
        done = jp.logical_or(terminated, info["truncated"])
        reward = self._get_reward(data, info, state.metrics)

        # Handle NaNs
        reward = jp.nan_to_num(reward)

        state = state.replace(
            data=data,
            obs=obs,
            info=info,
            reward=reward,
            done=done.astype(float),
        )
        current_frame = self._get_cur_frame(data, info)
        state.metrics["current_frame"] = jp.astype(current_frame, float)
        return state

    def _get_obs(self, data: mjx.Data, info: Mapping[str, Any]) -> Mapping[str, Any]:
        """Build observation dictionary.

        Args:
            data: MJX simulation data.
            info: Episode info dict containing reference_clip and start_frame.

        Returns:
            Mapping[str, Any]: OrderedDict with 'task_obs' and
                'proprioception' entries.
        """
        obs = collections.OrderedDict(
            task_obs=self._get_imitation_target(data, info),
            proprioception=self._get_proprioception(data, info),
        )
        return collections.OrderedDict(state=obs)

    def _get_proprioception(
        self, data: mjx.Data, info: Mapping[str, Any]
    ) -> jp.ndarray:
        """Get proprioceptive observation (joint positions and velocities).

        Args:
            data: MJX simulation data.
            info: Episode info dict.

        Returns:
            jp.ndarray: Concatenated qpos and qvel.
        """
        return jp.concatenate(
            [
                data.qpos,  # Joint positions
                data.qvel,  # Joint velocities
            ]
        )

    def _reset_data(self, clip_idx: int, start_frame: int) -> mjx.Data:
        """Reset simulation data to match reference at given clip/frame.

        Args:
            clip_idx: Index of the reference clip.
            start_frame: Frame index within the clip to initialize from.

        Returns:
            mjx.Data: Simulation data initialized to the reference pose.
        """
        data = mjx.make_data(
            self.mj_model,
            impl=self._config.mujoco_impl,
            naconmax=(
                self._config.naconmax
                if self._config.naconmax is not None
                else self._config.contacts_per_world * self._num_worlds
            ),
            njmax=(
                self._config.njmax
                if self._config.njmax is not None
                else self._config.constraints_per_world
            ),
        )

        reference = self.reference_clips.at(clip=clip_idx, frame=start_frame)
        data = data.replace(qpos=reference.qpos)

        if self._config.qvel_init == "zeros":
            data = data.replace(qvel=jp.zeros(self.mjx_model.nv))
        elif self._config.qvel_init == "reference":
            data = data.replace(qvel=reference.qvel)

        data = mjx.forward(self.mjx_model, data)
        return data

    def null_action(self) -> jp.ndarray:
        """Return zero action.

        Returns:
            jp.ndarray: Zero array of shape (action_size,).
        """
        return jp.zeros(self.action_size)

    def _clip_length(self):
        """Get number of frames per clip.

        Returns:
            int: Number of frames in each reference clip.
        """
        return self.reference_clips.qpos.shape[1]

    def _get_cur_frame(self, data: mjx.Data, info: Mapping[str, Any]) -> int:
        """Get current frame index based on simulation time.

        Args:
            data: MJX simulation data (uses data.time).
            info: Episode info dict containing 'start_frame'.

        Returns:
            int: Current frame index in the reference clip.
        """
        time_in_frames = data.time * self._config.mocap_hz
        return jp.floor(time_in_frames + info["start_frame"]).astype(int)

    def _get_current_target(
        self, data: mjx.Data, info: Mapping[str, Any]
    ) -> ReferenceClips:
        """Get reference data at the current frame.

        Args:
            data: MJX simulation data.
            info: Episode info dict containing 'reference_clip' and 'start_frame'.

        Returns:
            Reference clip sliced to the current frame.
        """
        return self.reference_clips.at(
            clip=info["reference_clip"], frame=self._get_cur_frame(data, info)
        )

    def _get_imitation_reference(
        self, data: mjx.Data, info: Mapping[str, Any]
    ) -> ReferenceClips:
        """Get future reference frames for observation.

        Args:
            data: MJX simulation data.
            info: Episode info dict containing 'reference_clip' and 'start_frame'.

        Returns:
            Slice of ``reference_length`` future frames starting
                from current_frame + 1.
        """
        return self.reference_clips.slice(
            clip=info["reference_clip"],
            start_frame=self._get_cur_frame(data, info) + 1,
            length=self._config.reference_length,
        )

    def _get_imitation_target(
        self, data: mjx.Data, info: Mapping[str, Any]
    ) -> jp.ndarray:
        """Get imitation target (future reference poses relative to current state).

        Args:
            data: MJX simulation data.
            info: Episode info dict containing 'reference_clip' and 'start_frame'.

        Returns:
            jp.ndarray: Flattened concatenation of joint angle deltas and
                body position deltas for all tracked bodies.
        """
        reference = self._get_imitation_reference(data, info)

        # Joint angle targets (difference from current)
        joint_targets = reference.joints - data.qpos

        # Body position deltas for all tracked bodies
        body_deltas = []
        for body_name in self._config.tracked_bodies:
            ref_pos = reference.body_xpos(body_name)
            model_pos = data.xpos[self._body_ids[body_name]]
            body_deltas.append((ref_pos - model_pos).flatten())

        return jp.concatenate([joint_targets.flatten()] + body_deltas)

    @_registry.reward("joints")
    def _joints_reward(self, data, info, metrics, weight, exp_scale) -> float:
        """Reward for matching joint angles."""
        target = self._get_current_target(data, info)
        distance = jp.linalg.norm(target.joints - data.qpos)
        metrics["joint_l2_error"] = distance
        reward = math_utils.gaussian_reward(distance, weight=weight, scale=exp_scale)
        metrics["rewards/joints"] = reward
        return reward

    @_registry.reward("joints_vel")
    def _joints_vel_reward(self, data, info, metrics, weight, exp_scale) -> float:
        """Reward for matching joint velocities."""
        target = self._get_current_target(data, info)
        distance = jp.linalg.norm(target.joints_velocity - data.qvel)
        metrics["joint_vel_l2_error"] = distance
        reward = math_utils.gaussian_reward(distance, weight=weight, scale=exp_scale)
        metrics["rewards/joints_vel"] = reward
        return reward

    @_registry.reward("wrist_pos")
    def _wrist_pos_reward(self, data, info, metrics, weight, exp_scale) -> float:
        """Reward for matching wrist (end effector) position."""
        target = self._get_current_target(data, info)
        wrist_pos = data.xpos[self._wrist_body_id]
        target_wrist = target.body_xpos(self._config.end_effector)
        distance = jp.linalg.norm(wrist_pos - target_wrist)
        metrics["wrist_pos_error"] = distance
        reward = math_utils.gaussian_reward(distance, weight=weight, scale=exp_scale)
        metrics["rewards/wrist_pos"] = reward
        return reward

    @_registry.reward("bodies_pos")
    def _bodies_pos_reward(self, data, info, metrics, weight, exp_scale) -> float:
        """Reward for matching all tracked body positions."""
        target = self._get_current_target(data, info)
        total_dist_sqr = 0.0
        for body_name, body_id in self._body_ids.items():
            body_pos = data.xpos[body_id]
            target_pos = target.body_xpos(body_name)
            dist_sqr = jp.sum((body_pos - target_pos) ** 2)
            metrics[f"body_errors/{body_name}"] = jp.sqrt(dist_sqr)
            total_dist_sqr += dist_sqr
        total_dist = jp.sqrt(total_dist_sqr)
        metrics["body_errors/total"] = total_dist
        reward = math_utils.gaussian_reward(total_dist, weight=weight, scale=exp_scale)
        metrics["rewards/bodies_pos"] = reward
        return reward

    @_registry.reward("control_cost")
    def _control_cost(self, data, info, metrics, weight) -> float:
        """Penalty for control magnitude.

        Args:
            data: MJX simulation data.
            info: Episode info dict.
            metrics: Mutable metrics dict.
            weight: Penalty weight multiplier.

        Returns:
            float: Negative weighted sum of squared action values.
        """
        ctrl_sqr = math_utils.squared_l2_norm(info["action"])
        metrics["ctrl_sqr"] = ctrl_sqr
        cost = weight * ctrl_sqr
        metrics["rewards/control_cost"] = -cost
        return -cost

    @_registry.reward("control_diff_cost")
    def _control_diff_cost(self, data, info, metrics, weight) -> float:
        """Penalty for control rate of change.

        Args:
            data: MJX simulation data.
            info: Episode info dict.
            metrics: Mutable metrics dict.
            weight: Penalty weight multiplier.

        Returns:
            float: Negative weighted sum of squared action deltas.
        """
        ctrl_diff_sqr = math_utils.squared_l2_norm(info["action"] - info["prev_action"])
        metrics["ctrl_diff_sqr"] = ctrl_diff_sqr
        cost = weight * ctrl_diff_sqr
        metrics["rewards/control_diff_cost"] = -cost
        return -cost

    @_registry.termination("pose_error")
    def _bad_pose(self, data, info, max_l2_error) -> bool:
        """Terminate if pose error is too large."""
        target = self._get_current_target(data, info)
        pose_error = jp.linalg.norm(target.joints - data.qpos)
        return pose_error > max_l2_error

    @_registry.termination("nan_termination")
    def _nan_termination(self, data, info) -> bool:
        """Terminate if NaN values appear in simulation."""
        # Deliberately broader than main's `jp.any(jp.isnan(data.qpos))`: this
        # ravels the WHOLE data pytree, so a NaN that appears first in qvel or in
        # the contact arrays is caught before it reaches qpos. Every
        # `nan_termination = 0.0` result quoted for the joystick task was measured
        # under this check. See MERGE_NOTES.md.
        flattened_vals, _ = flatten_util.ravel_pytree(data)
        num_nans = jp.sum(jp.isnan(flattened_vals))
        return num_nans > 0

    # ==================== Rendering ====================

    def render(
        self,
        trajectory: list[mjx_env.State],
        height: int = 480,
        width: int = 640,
        camera: str | None = None,
        scene_option: mujoco.MjvOption | None = None,
        render_ghost: bool = True,
    ) -> Sequence[np.ndarray]:
        """Render a trajectory with optional ghost showing reference motion.

        Args:
            trajectory: List of environment states to render.
            height: Rendered frame height.
            width: Rendered frame width.
            camera: Camera name or None for default.
            scene_option: MuJoCo scene options.
            render_ghost: Whether to render ghost showing reference pose.

        Returns:
            List of rendered frames as numpy arrays.
        """
        if render_ghost:
            # Create model with ghost mouse for visualization
            spec = self._spec.copy()

            # Add ghost mouse (every root body -- e.g. both the arm and the
            # joystick for the v22 model -- so the ghost's qpos, which comes
            # straight from the full reference clip, drives all of them).
            spawn_frame = spec.worldbody.add_frame(pos=[0, 0, 0], quat=[1, 0, 0, 0])

            # Make ghost translucent and non-colliding
            def recolor_geoms(body, rgba):
                for g in body.geoms:
                    g.rgba = rgba
                    g.contype = 0
                    g.conaffinity = 0
                for child in body.bodies:
                    recolor_geoms(child, rgba)

            root_bodies = self._config.root_bodies
            if len(root_bodies) == 1:
                ghost_spec = mujoco.MjSpec.from_file(self._walker_xml_path)
                ghost_body = spawn_frame.attach_body(
                    ghost_spec.body(root_bodies[0]), "", "-ghost"
                )
                recolor_geoms(ghost_body, [0.3, 0.8, 1.0, 0.4])
            else:
                # Whole-model attach (see MouseBaseEnv.add_mouse for why
                # attach_body-per-root collides on assets for multi-root
                # walkers) -- recolor every newly attached top-level body.
                ghost_spec = mujoco.MjSpec.from_file(self._walker_xml_path)
                spec.attach(ghost_spec, prefix="", suffix="-ghost", frame=spawn_frame)
                for body in spec.worldbody.bodies:
                    if body.name.endswith("-ghost"):
                        recolor_geoms(body, [0.3, 0.8, 1.0, 0.4])
            mj_model = spec.compile()
        else:
            mj_model = self.mj_model

        mj_model.vis.global_.offwidth = width
        mj_model.vis.global_.offheight = height
        mj_data = mujoco.MjData(mj_model)
        renderer = mujoco.Renderer(mj_model, height=height, width=width)

        if camera is None:
            camera = self._default_render_camera

        rendered_frames = []
        for state in trajectory:
            frame_idx = self._get_cur_frame(state.data, state.info)
            clip_idx = state.info["reference_clip"]
            ref = self.reference_clips.at(clip=clip_idx, frame=frame_idx)

            if render_ghost:
                mj_data.qpos = jp.concatenate([state.data.qpos, ref.qpos])
                mj_data.qvel = jp.concatenate([state.data.qvel, ref.qvel])
            else:
                mj_data.qpos = state.data.qpos
                mj_data.qvel = state.data.qvel

            mujoco.mj_forward(mj_model, mj_data)
            renderer.update_scene(mj_data, camera=camera, scene_option=scene_option)
            rendered_frames.append(renderer.render())

        return rendered_frames
