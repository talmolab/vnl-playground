"""Mileusnic et al. (2006) muscle-spindle afferents as a proprioceptive observation.

Thin adapter onto the `mileusnic` package in the `spindle-models` repo, as
`spindle_obs.py` is for `enander` -- the model itself is NOT forked in here, so
there is one implementation and one set of validation (its README: validated
against the paper's Fig. 3; read "Before you wire this into training"). The
`spindle-models` repo must be importable (PYTHONPATH, as for `spindle_obs.py`).

Two differences from the Enander adapter, both the model's own:

* **The model has state** (each muscle's three intrafusal fibres: tension, its
  rate, fusimotor activation). It lives in the env state's `info` and is reset
  per environment, at the analytic equilibrium for the reset muscle lengths
  with zero fusimotor drive (`reset_state`). Zeros are not a rest state.
* **Fusimotor drive is its own input**, in pulses per second: gamma-static to
  bag2 and chain, gamma-dynamic to bag1. The env passes numbers in [0, 1]
  (policy outputs or fixed values); `step_state` maps them to pps with
  `mileusnic.drive_from_action` (max `max_pps`, default the package's 150).

Afferents are firing rates in pps with no upper bound. The env divides them by
fixed scales before they enter the observation (the paper's Fig. 3 axes: 450
pps for Ia, 150 pps for II); the scales are config fields and must stay frozen
across runs that are to be compared.

Fascicle acceleration is taken as 0 (the package's default): MuJoCo exposes
actuator length and velocity only.
"""

from typing import Tuple

import jax.numpy as jp

try:
    import mileusnic
    from mileusnic import SpindleState
except ImportError as exc:  # pragma: no cover - environment problem, not logic
    raise ImportError(
        "Mileusnic spindle observations need the `spindle-models` repo "
        "importable: add it to PYTHONPATH, or name it in a .pth in the venv's "
        "site-packages"
    ) from exc

SPINDLE_MODES = ("add", "replace")
GAMMA_MODES = ("policy", "fixed")


def build_spindle_params(mj_model, dt: float, substeps: int = mileusnic.DEFAULT_SUBSTEPS):
    """`SpindleParams` for every muscle actuator, built once at env setup.

    `dt` is the control interval the spindle ODE is advanced over each env step.
    """
    return mileusnic.make_params(mj_model, dt=float(dt), substeps=int(substeps))


def _kinematics(data):
    # `data._impl.actuator_*`: the direct spelling is deprecated on mujoco 3.4.0.
    impl = getattr(data, "_impl", data)
    return impl.actuator_length, impl.actuator_velocity


def reset_state(data, params) -> Tuple[SpindleState, jp.ndarray, jp.ndarray]:
    """State at the analytic equilibrium for the reset lengths, zero drive.

    Returns `(state, Ia, II)`; the afferents are the ones that equilibrium gives.
    """
    length, _ = _kinematics(data)
    rest = params.with_drive(jp.zeros(()), jp.zeros(()))
    norm_length = mileusnic.normalise_length(length, rest)
    state = mileusnic.init_state(norm_length, rest)
    ia, ii = mileusnic.afferents_from_tension(state.tension, norm_length, rest)
    return state, ia, ii


def step_state(
    data, state: SpindleState, params, gamma_static, gamma_dynamic,
    max_pps: float = mileusnic.DEFAULT_MAX_DRIVE_PPS,
) -> Tuple[jp.ndarray, jp.ndarray, SpindleState]:
    """Advance the spindles over one control step. Returns `(Ia, II, new_state)`.

    Args:
        data: `mjx.Data` after the physics step (post-step muscle kinematics).
        state: the previous step's `SpindleState`.
        gamma_static, gamma_dynamic: `(nu,)` in [0, 1] (clipped), scaled to pps.
    """
    length, velocity = _kinematics(data)
    gs, gd = mileusnic.drive_from_action(gamma_static, gamma_dynamic, max_pps)
    return mileusnic.spindle_model(length, velocity, state, params.with_drive(gs, gd))
