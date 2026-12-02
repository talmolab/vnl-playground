"""Multi-clip imitation with the Rat v2 body and a joint-level action interface."""

from typing import Any

import jax
import jax.numpy as jp
from ml_collections import config_dict
from mujoco import mjx
from mujoco_playground._src import mjx_env

from vnl_playground.tasks.reference_clips import ReferenceClips

from . import imitation, rat_v2


def default_config() -> config_dict.ConfigDict:
    """Rodent imitation defaults with the Rat v2 body.

    ``action_interface`` has no default: set it to ``"torque"``, ``"position"``,
    ``"flexext"`` or ``"flexext_coact"`` (see ``rat_v2``). All but torque also need
    ``head_neck_tail_gains`` (a key of ``rat_v2.HEAD_NECK_TAIL_GAINS``), which has no
    default either. ``reference_data_path`` has no default because no Rat v2 clips ship
    with the package: set it, or pass ``clips``, with clips registered to this body.
    """
    config = imitation.default_config()
    # Rat v2's actuators are always direct torque drives; the interface decides how the
    # policy commands them.
    del config["torque_actuators"]
    config.walker_xml_path = rat_v2.RAT_V2_XML_PATH
    config.joints = rat_v2.JOINTS
    config.touch_sensors = rat_v2.TOUCH_SENSORS
    config.reference_data_path = None
    config.action_interface = config_dict.placeholder(str)
    config.head_neck_tail_gains = config_dict.placeholder(str)
    # 24 geoms can touch the floor (feet, trunk, upper limbs, tail), capsules with two
    # contact points each.
    config.contacts_per_world = 64
    config.constraints_per_world = 384
    return config


class RatV2Imitation(imitation.Imitation):
    """Imitation environment for the Rat v2 body.

    The policy action lies in [-1, 1] and is turned into actuator torques at every
    physics substep by the configured action interface. ``info["action"]`` and the
    ``prev_action`` observation hold the interface's command (torque fraction,
    normalised position target, or muscle activations in [0, 1]), so the control costs
    are zero for zero torque and for relaxed muscles.
    """

    def __init__(
        self,
        config: config_dict.ConfigDict = default_config(),
        config_overrides: dict[str, str | int | list[Any] | dict] | None = None,
        clips: ReferenceClips | None = None,
        num_worlds: int = 1,
    ) -> None:
        super().__init__(config, config_overrides, clips, num_worlds)
        self._actuators = rat_v2.read_actuator_model(self.mj_model, self._suffix)
        self._action_size, self._to_command, self._to_torque = rat_v2.make_interface(
            self._config.action_interface,
            self._actuators,
            self._config.head_neck_tail_gains,
        )

    def _add_walker(self) -> None:
        self.add_rodent(
            rescale_factor=self._config.rescale_factor,
            torque_actuators=False,
            rgba=(0, 0.5, 0.5, 1),  # Teal color
        )
        rat_v2.set_direct_drive(self._spec, self._suffix)

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        return super().step(state, self._to_command(action))

    def _advance_physics(self, data: mjx.Data, action: jax.Array) -> mjx.Data:
        """Advance one control step, recomputing the torques at every substep."""
        n_steps = int(self._config.ctrl_dt / self._config.sim_dt)
        jacobian = self._actuators.length_jacobian

        def substep(data: mjx.Data, _) -> tuple[mjx.Data, None]:
            length = jacobian @ data.qpos[7:]
            velocity = jacobian @ data.qvel[6:]
            data = data.replace(ctrl=self._to_torque(action, length, velocity))
            return mjx.step(self.mjx_model, data), None

        data, _ = jax.lax.scan(substep, data, (), n_steps)
        return data

    def _get_touch_sensors(self, data: mjx.Data) -> jp.ndarray:
        touches = [
            data.bind(
                self.mjx_model, self._spec.sensor(f"{name}{self._suffix}")
            ).sensordata
            for name in rat_v2.TOUCH_SENSORS
        ]
        return jp.array(touches)

    @property
    def action_size(self) -> int:
        return self._action_size
