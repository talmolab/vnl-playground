"""Rat v2 body and its joint-level action interfaces.

Rat v2 is the rat model of Bhattasali et al. 2026 ("Neural Circuit Architectural Priors
for Rat Locomotion", arXiv:2611.23364, https://github.com/rat-ncap/rat-ncap). It has the
skeleton of ``rodent.xml`` with the tail lumped into 6 segments, recalculated inertia,
15 joint axes flipped, narrower joint ranges, larger limb force limits, and paw and
digit touch sensors, so reference clips must be registered to it. The actuators are
direct torque drives; an *action interface* turns the policy's action into torques at
every physics substep, from the current actuator lengths and velocities. Three
interfaces are ported from rat-ncap (``libs/composer/transforms.py`` and
``projects/rodent/train/configs/body/rat``):

* ``torque``: the action is the torque, as a fraction of the actuator's force limit.
* ``position``: the action is a target position; a proportional controller turns the
  position error into a torque (``ProportionalDerivativeController``, ``undamped``).
* ``flexext``: the action is a flexor and an extensor activation per actuator; each is a
  spring pulling toward one end of the range, so co-activation sets joint stiffness
  (``SpringMuscleController``).
* ``flexext_coact``: the same muscles as ``flexext``, commanded in other coordinates. The
  action is a co-activation and a reciprocal drive per actuator; flexor = co-activation
  - drive, extensor = co-activation + drive. Co-activation then sets the stiffness of a
  spring to the mid pose and the drive pushes away from it (as in the output layer of
  rat-ncap's circuit, where the two muscles of a joint share a bias and every synergy
  drives them with opposite signs). Not in rat-ncap as an interface.

Every interface adds the same passive torques (stiffness toward a mid pose and damping),
and the sum is clipped to the actuator's force limit.

Differences from rat-ncap, which trains locomotion only: rat-ncap drives the limbs and
lumbar spine (31 actuators) and leaves head, neck and tail passive. Imitating grooming
and rearing needs the head and neck, so here all 38 actuators are driven. rat-ncap has
no tuned gain for the 7 actuators it never drives; ``HEAD_NECK_TAIL_GAINS`` lists the
two values it does define for them, and the env config picks one. Their muscle torque
limit is the actuator's force limit.
"""

from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jp
import mujoco
import numpy as np

from vnl_playground.tasks.rodent import consts

RAT_V2_XML_PATH = consts.RODENT_PATH / "xmls" / "rat_v2.xml"

ACTION_INTERFACES = ("torque", "position", "flexext", "flexext_coact")

# Actuators by segment, in model order (rat-ncap ``RAT_ACTUATORS``).
SEGMENT_ACTUATORS: dict[str, tuple[str, ...]] = {
    "head": ("mandible", "atlas"),
    "cervicalE": ("cervical_extend",),
    "cervicalBT": ("cervical_bend", "cervical_twist"),
    "limbFL": (
        "scapula_L_supinate",
        "scapula_L_abduct",
        "scapula_L_extend",
        "shoulder_L_supinate",
        "shoulder_L_extend",
        "elbow_L",
        "wrist_L",
        "finger_L",
    ),
    "limbFR": (
        "scapula_R_supinate",
        "scapula_R_abduct",
        "scapula_R_extend",
        "shoulder_R_supinate",
        "shoulder_R_extend",
        "elbow_R",
        "wrist_R",
        "finger_R",
    ),
    "lumbarE": ("lumbar_extend",),
    "lumbarBT": ("lumbar_bend", "lumbar_twist"),
    "limbHL": (
        "hip_L_supinate",
        "hip_L_abduct",
        "hip_L_extend",
        "knee_L",
        "ankle_L",
        "toe_L",
    ),
    "limbHR": (
        "hip_R_supinate",
        "hip_R_abduct",
        "hip_R_extend",
        "knee_R",
        "ankle_R",
        "toe_R",
    ),
    "tailE": ("tail_extend",),
    "tailB": ("tail_bend",),
}
ACTUATORS: tuple[str, ...] = tuple(a for seg in SEGMENT_ACTUATORS.values() for a in seg)

_FORE = ("limbFL", "limbFR")
_HIND = ("limbHL", "limbHR")


def _per_segment(values: dict[str, list[float]]) -> np.ndarray:
    """Flatten a per-segment table into model actuator order."""
    out = []
    for segment, names in SEGMENT_ACTUATORS.items():
        row = values[segment]
        if len(row) != len(names):
            raise ValueError(f"Segment {segment}: {len(row)} values for {len(names)}.")
        out.extend(row)
    return np.asarray(out, dtype=np.float64)


def _limbs(fore: list[float], hind: list[float]) -> dict[str, list[float]]:
    return {**{s: fore for s in _FORE}, **{s: hind for s in _HIND}}


# Mid pose: target of the passive stiffness and co-contraction equilibrium of the muscles
# (rat-ncap ``RAT_ACTUATORS_POS_MID``; rad for joints, tendon length for tendons).
POS_MID = _per_segment(
    {
        "head": list(np.deg2rad([-36.0, 20.0])),
        "cervicalE": [-0.33],
        "cervicalBT": [0.0, 0.0],
        **_limbs(
            list(np.deg2rad([4.5, 0.0, 0.0, -16.25, 20.0, -2.0, 61.2, -65.0])),
            list(np.deg2rad([-1.5, 12.75, -15.0, -35.2, 14.0, 0.0])),
        ),
        "lumbarE": [0.1],
        "lumbarBT": [0.0, 0.0],
        "tailE": [0.0],
        "tailB": [0.0],
    }
)

# Passive stiffness and damping applied under every interface (rat-ncap ``body/rat/rat.yaml``).
PASSIVE_KP = _per_segment(
    {
        "head": [0.1, 0.05],
        "cervicalE": [4.0],
        "cervicalBT": [4.0, 4.0],
        **_limbs([0.0] * 8, [0.0] * 6),
        "lumbarE": [0.2],
        "lumbarBT": [0.1, 0.1],
        "tailE": [0.1],
        "tailB": [0.1],
    }
)
PASSIVE_KD = _per_segment(
    {
        "head": [0.002, 0.002],
        "cervicalE": [1.0],
        "cervicalBT": [1.0, 1.0],
        **_limbs(
            [0.005, 0.005, 0.005, 0.005, 0.005, 0.003, 0.002, 0.002],
            [0.02, 0.02, 0.02, 0.005, 0.003, 0.001],
        ),
        "lumbarE": [0.1],
        "lumbarBT": [0.1, 0.1],
        "tailE": [0.004],
        "tailB": [0.004],
    }
)

# Position gain of the limbs and lumbar spine (rat-ncap ``controller/pos.yaml``). The
# same numbers are the muscle stiffness at full co-contraction in ``controller/flxext.yaml``.
_NCAP_KP = {
    **_limbs(
        [0.5, 0.5, 0.5, 0.3, 0.3, 0.2, 0.15, 0.03], [0.4, 0.4, 0.6, 0.4, 0.2, 0.03]
    ),
    "lumbarE": [0.1],
    "lumbarBT": [0.1, 0.1],
}
# Segments rat-ncap never drives, and the two gains it defines for them. Used as the
# position gain and as the muscle stiffness at full co-contraction.
HEAD_NECK_TAIL_SEGMENTS = ("head", "cervicalE", "cervicalBT", "tailE", "tailB")
HEAD_NECK_TAIL_GAINS: dict[str, dict[str, list[float]]] = {
    # Gains of rat-ncap's built-in position mode (``RAT_ACTUATORS_KP``; also the
    # position-actuator gains in the XML). For the lumbar spine this table says 20
    # where the tuned config above uses 0.1.
    "position_table": {
        "head": [0.1, 0.05],
        "cervicalE": [20.0],
        "cervicalBT": [20.0, 20.0],
        "tailE": [1.0],
        "tailB": [2.0],
    },
    # rat-ncap's passive stiffness for these segments (``PASSIVE_KP``), closer in scale
    # to its tuned lumbar gain.
    "passive_stiffness": {
        "head": [0.1, 0.05],
        "cervicalE": [4.0],
        "cervicalBT": [4.0, 4.0],
        "tailE": [0.1],
        "tailB": [0.1],
    },
}


def position_gains(head_neck_tail_gains: str) -> np.ndarray:
    """Per-actuator position gain (= muscle stiffness at full co-contraction).

    Args:
        head_neck_tail_gains: Key of ``HEAD_NECK_TAIL_GAINS`` for the segments rat-ncap
            never drives.
    """
    if head_neck_tail_gains not in HEAD_NECK_TAIL_GAINS:
        raise ValueError(
            f"head_neck_tail_gains must be one of {sorted(HEAD_NECK_TAIL_GAINS)}, "
            f"got {head_neck_tail_gains!r}."
        )
    return _per_segment({**HEAD_NECK_TAIL_GAINS[head_neck_tail_gains], **_NCAP_KP})


# Position targets span the actuator range widened by this fraction on each side
# (rat-ncap ``pos_margin``).
POSITION_MARGIN = 0.2

# Fraction of the range kept between the muscle equilibrium and either range end.
MUSCLE_EQ_MARGIN = 0.05
# ``flexext_coact``: co-activation commanded by a zero action. A policy trained with
# ``flexext`` settled at 0.23-0.36 per joint group (rat-ncap starts at 0.8).
COACT_REST = 0.3
# Torque of one fully active muscle at the far end of the range. Limbs and lumbar:
# rat-ncap ``controller/flxext.yaml``. Head, neck and tail: the actuator force limit
# (NaN here, filled in from the model).
_NCAP_TRQ_MAX = {
    **_limbs(
        [0.4, 0.4, 0.4, 1.0, 1.5, 1.0, 0.29, 0.05],
        [0.49, 0.63, 1.58, 1.11, 0.28, 0.08],
    ),
    "lumbarE": [2.0],
    "lumbarBT": [0.2, 0.2],
}
MUSCLE_TRQ_MAX = _per_segment(
    {
        **{s: [np.nan] * len(SEGMENT_ACTUATORS[s]) for s in HEAD_NECK_TAIL_SEGMENTS},
        **_NCAP_TRQ_MAX,
    }
)

# Paw and digit touch sensors of the four limbs.
TOUCH_SENSORS = [
    f"{limb}_touch_{part}"
    for limb in ("FL", "FR", "HL", "HR")
    for part in ("digit", "paw")
]

# Hinge joints in model order (the tail is 6 lumped segments).
JOINTS = [
    "vertebra_1_extend",
    "vertebra_2_bend",
    "vertebra_3_twist",
    "vertebra_4_extend",
    "vertebra_5_bend",
    "vertebra_6_twist",
    "hip_L_supinate",
    "hip_L_abduct",
    "hip_L_extend",
    "knee_L",
    "ankle_L",
    "toe_L",
    "hip_R_supinate",
    "hip_R_abduct",
    "hip_R_extend",
    "knee_R",
    "ankle_R",
    "toe_R",
    "vertebrae_C1C3_extend",
    "vertebrae_C1C3_bend",
    "vertebrae_C4C9_extend",
    "vertebrae_C4C9_bend",
    "vertebrae_C10C15_extend",
    "vertebrae_C10C15_bend",
    "vertebrae_C16C20_extend",
    "vertebrae_C16C20_bend",
    "vertebrae_C21C25_extend",
    "vertebrae_C21C25_bend",
    "vertebrae_C26C30_extend",
    "vertebrae_C26C30_bend",
    "vertebra_cervical_5_extend",
    "vertebra_cervical_4_bend",
    "vertebra_cervical_3_twist",
    "vertebra_cervical_2_extend",
    "vertebra_cervical_1_bend",
    "vertebra_axis_twist",
    "vertebra_atlant_extend",
    "atlas",
    "mandible",
    "scapula_L_supinate",
    "scapula_L_abduct",
    "scapula_L_extend",
    "shoulder_L_supinate",
    "shoulder_L_extend",
    "elbow_L",
    "wrist_L",
    "finger_L",
    "scapula_R_supinate",
    "scapula_R_abduct",
    "scapula_R_extend",
    "shoulder_R_supinate",
    "shoulder_R_extend",
    "elbow_R",
    "wrist_R",
    "finger_R",
]


class ActuatorModel(NamedTuple):
    """Per-actuator quantities read from a compiled model (model actuator order)."""

    length_jacobian: jp.ndarray  # (nu, n_hinge): actuator length = J @ hinge angles
    low: jp.ndarray  # (nu,) lower end of the joint/tendon range
    high: jp.ndarray  # (nu,) upper end of the joint/tendon range
    force_max: jp.ndarray  # (nu,) symmetric torque limit


class MuscleParams(NamedTuple):
    """Spring-muscle parameters derived as in rat-ncap ``SpringMuscleController``."""

    kf: jp.ndarray
    ke: jp.ndarray
    cf: jp.ndarray
    ce: jp.ndarray


def set_direct_drive(spec: mujoco.MjSpec, suffix: str = "") -> None:
    """Turn every actuator into a direct torque drive bounded by its force range.

    Mirrors rat-ncap ``Rat.__init__``: no activation dynamics, unit gain, no bias, and
    the control range equal to the force range. The model file keeps rat-ncap's
    position actuators, as rat-ncap does.

    Args:
        spec: Spec whose only actuators are those of Rat v2.
        suffix: Name suffix the walker was attached with.
    """
    names = tuple(a.name.removesuffix(suffix) for a in spec.actuators)
    if names != ACTUATORS:
        raise ValueError(f"Unexpected actuators: {names}")
    for actuator in spec.actuators:
        actuator.dyntype = mujoco.mjtDyn.mjDYN_NONE
        actuator.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        actuator.biastype = mujoco.mjtBias.mjBIAS_NONE
        gainprm = np.zeros(len(actuator.gainprm))
        gainprm[0] = 1.0
        actuator.gainprm = gainprm
        actuator.biasprm = np.zeros(len(actuator.biasprm))
        actuator.ctrllimited = True
        actuator.ctrlrange = actuator.forcerange


def read_actuator_model(mj_model: mujoco.MjModel, suffix: str = "") -> ActuatorModel:
    """Read ranges, force limits and the length Jacobian of the Rat v2 actuators.

    Actuator length is the joint angle for joint actuators and the fixed-tendon length
    (a weighted sum of joint angles) for tendon actuators, without the actuator gear.

    Args:
        mj_model: Compiled model whose first joint is the free root joint.
        suffix: Name suffix the walker was attached with.
    """
    if mj_model.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError("Expected a free root joint as the first joint.")
    n_hinge = mj_model.nv - 6
    data = mujoco.MjData(mj_model)
    # Fixed tendons are linear in the joint angles, so unit perturbations give the
    # tendon Jacobian exactly.
    tendon_jac = np.zeros((mj_model.ntendon, n_hinge))
    mujoco.mj_forward(mj_model, data)
    length0 = data.ten_length.copy()
    for dof in range(n_hinge):
        data.qpos[:] = mj_model.qpos0
        data.qpos[7 + dof] += 1.0
        mujoco.mj_forward(mj_model, data)
        tendon_jac[:, dof] = data.ten_length - length0

    jac = np.zeros((mj_model.nu, n_hinge))
    low = np.zeros(mj_model.nu)
    high = np.zeros(mj_model.nu)
    for i, name in enumerate(ACTUATORS):
        actuator = mj_model.actuator(f"{name}{suffix}")
        if actuator.id != i:
            raise ValueError(
                f"Actuator {name} is at index {actuator.id}, expected {i}."
            )
        target = int(actuator.trnid[0])
        if actuator.trntype[0] == mujoco.mjtTrn.mjTRN_JOINT:
            jac[i, mj_model.jnt_dofadr[target] - 6] = 1.0
            low[i], high[i] = mj_model.jnt_range[target]
        elif actuator.trntype[0] == mujoco.mjtTrn.mjTRN_TENDON:
            jac[i] = tendon_jac[target]
            low[i], high[i] = mj_model.tendon_range[target]
        else:
            raise ValueError(f"Actuator {name}: unsupported transmission.")
    force = mj_model.actuator_forcerange[: mj_model.nu]
    if not np.allclose(force[:, 0], -force[:, 1]):
        raise ValueError("Expected symmetric actuator force ranges.")
    return ActuatorModel(
        length_jacobian=jp.asarray(jac),
        low=jp.asarray(low),
        high=jp.asarray(high),
        force_max=jp.asarray(force[:, 1]),
    )


def muscle_equilibrium(model: ActuatorModel) -> jp.ndarray:
    """Co-contraction equilibrium of every actuator: the mid pose, kept inside the range."""
    margin = MUSCLE_EQ_MARGIN * (model.high - model.low)
    return jp.clip(jp.asarray(POS_MID), model.low + margin, model.high - margin)


def muscle_params(model: ActuatorModel, keq: np.ndarray) -> MuscleParams:
    """Spring constants and offsets of the flexor and extensor of every actuator.

    Chosen (rat-ncap ``SpringMuscleController``) so that at full co-contraction the
    actuator rests at ``POS_MID`` with stiffness ``keq``, and one fully active muscle
    alone gives ``MUSCLE_TRQ_MAX`` at the far end of the range.
    """
    span = model.high - model.low
    trq_max = jp.where(jp.isnan(MUSCLE_TRQ_MAX), model.force_max, MUSCLE_TRQ_MAX)
    keq = jp.asarray(keq)
    # The equilibrium must lie inside the range for both springs to pull. Only the
    # mandible's mid pose (-36 deg, range -17..15 deg) is outside; rat-ncap never
    # drives it.
    pos_mid = muscle_equilibrium(model)
    # Flexor and extensor share one torque limit, so the limit terms of rat-ncap's
    # formula cancel.
    kf = keq * (pos_mid - model.low) / span
    ke = keq * (model.high - pos_mid) / span
    return MuscleParams(kf=kf, ke=ke, cf=trq_max / kf - span, ce=trq_max / ke - span)


def passive_torque(length: jp.ndarray, velocity: jp.ndarray) -> jp.ndarray:
    """Passive stiffness toward the mid pose plus damping."""
    return PASSIVE_KP * (POS_MID - length) - PASSIVE_KD * velocity


def torque_control(command: jp.ndarray, model: ActuatorModel) -> jp.ndarray:
    """Torque from a command in [-1, 1] (fraction of the force limit)."""
    return command * model.force_max


def position_control(
    command: jp.ndarray, length: jp.ndarray, model: ActuatorModel, kp: np.ndarray
) -> jp.ndarray:
    """Torque from a target-position command in [-1, 1] over the widened range."""
    margin = POSITION_MARGIN * (model.high - model.low)
    low, high = model.low - margin, model.high + margin
    target = low + 0.5 * (command + 1.0) * (high - low)
    torque = kp * (target - length)
    return jp.clip(torque, -model.force_max, model.force_max)


def flexext_control(
    command: jp.ndarray,
    length: jp.ndarray,
    model: ActuatorModel,
    muscles: MuscleParams,
) -> jp.ndarray:
    """Torque from flexor and extensor activations in [0, 1], ``[flx(nu), ext(nu)]``."""
    flx, ext = jp.split(command, 2)
    torque_ext = ext * muscles.ke * (model.high - length + muscles.ce)
    torque_flx = flx * muscles.kf * (length - model.low + muscles.cf)
    return jp.clip(torque_ext - torque_flx, -model.force_max, model.force_max)


def coact_drive_scale(model: ActuatorModel, muscles: MuscleParams) -> jp.ndarray:
    """Reciprocal drive commanded by a drive action of 1 under ``flexext_coact``.

    The drive is half the extensor-minus-flexor activation. Its torque at the muscle
    equilibrium is ``drive * (extensor pull + flexor pull)``; the scale makes a full
    action equal the actuator's force limit there, and is at most 0.5 (one muscle fully
    active and the other relaxed, at co-activation 0.5).
    """
    eq = muscle_equilibrium(model)
    pull = muscles.ke * (model.high - eq + muscles.ce) + muscles.kf * (
        eq - model.low + muscles.cf
    )
    return jp.where(pull > 0, jp.minimum(0.5, model.force_max / pull), 0.5)


def coact_command(action: jp.ndarray, drive_scale: jp.ndarray) -> jp.ndarray:
    """Muscle activations ``[flx(nu), ext(nu)]`` from ``[coact(nu), drive(nu)]`` in [-1, 1].

    Co-activation is ``COACT_REST`` at a zero action and covers [0, 1] over the action
    range (piecewise linear). Activations are clipped to [0, 1], so a drive larger than
    the co-activation relaxes one muscle fully and keeps raising the other.
    """
    coact, drive = jp.split(action, 2)
    coact = COACT_REST + coact * jp.where(coact < 0, COACT_REST, 1.0 - COACT_REST)
    drive = drive_scale * drive
    return jp.concatenate(
        [jp.clip(coact - drive, 0.0, 1.0), jp.clip(coact + drive, 0.0, 1.0)]
    )


def make_interface(
    interface: str, model: ActuatorModel, head_neck_tail_gains: str | None = None
) -> tuple[int, Callable[[jax.Array], jax.Array], Callable[..., jax.Array]]:
    """Build one action interface.

    Args:
        interface: One of ``ACTION_INTERFACES``.
        model: Actuator quantities of the compiled model.
        head_neck_tail_gains: Key of ``HEAD_NECK_TAIL_GAINS``. Required for the position
            and muscle interfaces; the torque interface has no gains.

    Returns:
        ``(action_size, to_command, to_torque)``. ``to_command`` maps a policy action in
        [-1, 1] to the interface's command: a torque fraction or normalised target in
        [-1, 1], or muscle activations in [0, 1]. ``to_torque(command, length,
        velocity)`` gives the actuator torques, including the passive torques and the
        force limit.
    """
    nu = int(model.force_max.shape[0])
    if interface in ("position", "flexext", "flexext_coact"):
        if head_neck_tail_gains is None:
            raise ValueError(
                f"The {interface} interface needs head_neck_tail_gains "
                f"(one of {sorted(HEAD_NECK_TAIL_GAINS)})."
            )
        gains = position_gains(head_neck_tail_gains)
    if interface == "torque":
        action_size = nu

        def active(command, length):
            return torque_control(command, model)

    elif interface == "position":
        action_size = nu

        def active(command, length):
            return position_control(command, length, model, gains)

    elif interface in ("flexext", "flexext_coact"):
        action_size = 2 * nu
        muscles = muscle_params(model, gains)
        drive_scale = coact_drive_scale(model, muscles)

        def active(command, length):
            return flexext_control(command, length, model, muscles)

    else:
        raise ValueError(
            f"Unknown action interface {interface!r}; expected one of {ACTION_INTERFACES}."
        )

    def to_command(action: jax.Array) -> jax.Array:
        action = jp.clip(action, -1.0, 1.0)
        if interface == "flexext":
            return 0.5 * (action + 1.0)
        if interface == "flexext_coact":
            return coact_command(action, drive_scale)
        return action

    def to_torque(command, length, velocity):
        torque = active(command, length) + passive_torque(length, velocity)
        return jp.clip(torque, -model.force_max, model.force_max)

    return action_size, to_command, to_torque
