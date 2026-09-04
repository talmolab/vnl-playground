"""Base classes for C. elegans environments.

This module provides the core CelegansEnv class and utility functions for
creating and managing C. elegans simulation environments using MuJoCo.
"""

import collections
import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union, Mapping
from xml.etree import ElementTree as ET
from pprint import pformat

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from etils import epath
from ml_collections import config_dict
from mujoco import mjx
from mujoco_playground._src import mjx_env
from vnl_playground.tasks.celegans import consts
from vnl_playground.tasks.utils import _recolour_tree, scale_spec
from vnl_playground.tasks.reward_registry import RewardRegistry


def get_assets() -> Dict[str, bytes]:
    """Get asset files for C. elegans environment.

    Returns:
        Dictionary mapping asset file names to their byte content.
    """
    assets = {}
    mjx_env.update_assets(assets, consts.CELEGANS_PATH / "xmls", "*.xml")
    mjx_env.update_assets(assets, consts.CELEGANS_PATH / "xmls" / "assets")
    return assets


def default_config() -> config_dict.ConfigDict:
    """Create default configuration for C. elegans environment.

    Returns:
        Configuration dictionary with default parameters for the environment.
    """
    return config_dict.create(
        walker_xml_path=consts.CELEGANS_XML_PATH,
        arena_xml_path=consts.ARENA_XML_PATH,
        root_body=consts.ROOT,
        joints=consts.JOINTS,
        bodies=consts.BODIES,
        end_effectors=consts.END_EFFECTORS,
        touch_sensors=consts.TOUCH_SENSORS,
        sensors=consts.SENSORS,
        torque_actuators=False,
        rescale_factor=1.001,
        dim=2,
        trans_joint="slide",
        friction={
            "tan_floor": 0.2,
            "tan_body": 0.9,
            "tor": 0.005,
            "roll_floor": 0.0001,
            "roll_body": 0.0001,
        },
        solimp={"d0": 0.0, "dwidth": 0.95, "width": 0.001, "midpoint": 0.5, "power": 2},
        solref={"timeconst": 0.02, "dampratio": 1},
        solreffriction={"timeconst": 0, "dampratio": 0},
        muscle_config={
            "gear": 1.01,
            "dynprm": {"tausmooth": 0.4},
            "gainprm": {"force": -1},
        },
        joint_config={"hinge": {"damping": 1e-5, "armature": 1e-6}},
        contact_geom="capsule",
        sim_dt=0.01,
        ctrl_dt=0.1,
        integrator="RK4",
        solver="cg",
        iterations=4,
        ls_iterations=4,
        noslip_iterations=0,
        ccd_iterations=35,
        impratio=0.1,
        naconmax=16 * 256,
        njmax=256,
        mujoco_impl="jax",
    )


BASE_CONFIG = default_config()


class CelegansEnv(mjx_env.MjxEnv):
    """Base class for C. Elegans environments."""

    # Subclasses should set this to their RewardRegistry instance
    _registry: RewardRegistry = None
    _default_render_camera: str = "track"

    def __init__(
        self,
        config: config_dict.ConfigDict = default_config(),
        config_overrides: Optional[Dict[str, Union[str, int, List[Any]]]] = None,
    ) -> None:
        """Initialize the CelegansEnv class with only arena.

        Args:
            config: Configuration dictionary for the environment.
            config_overrides: Optional overrides for the configuration.
        """
        super().__init__(config, config_overrides)
        self._walker_xml_path = str(self.get_param("walker_xml_path"))
        self._arena_xml_path = str(self.get_param("arena_xml_path"))
        self._spec = mujoco.MjSpec.from_file(self._arena_xml_path)
        self._compiled = False
        self._n_worms = 0
        self._max_reward = -jp.inf
        self._joint_qadr_cache: Dict[str, int] = {}

    def __repr__(self) -> str:
        xml_paths = pformat(
            {
                "walker_xml_path": self._walker_xml_path,
                "arena_xml_path": self._arena_xml_path,
            }
        )
        body_components = pformat(
            {
                "root_body": self.root_name,
                "joints": self.joint_names,
                "bodies": self.body_names,
                "end_effectors": self.end_eff_names,
                "sensors": self.sensor_names,
                "touch_sensors": self.touch_sensor_names,
            }
        )
        sim_config = pformat(
            {
                "dt": {
                    "sim": self.get_param("sim_dt"),
                    "ctrl": self.get_param("ctrl_dt"),
                },
                "physics_iterations": self.get_param("iterations"),
                "solver_config": {
                    "integrator": self.get_param("integrator"),
                    "solver": self.get_param("solver"),
                    "ls_iterations": self.get_param("ls_iterations"),
                    "noslip_iterations": self.get_param("noslip_iterations"),
                    "naconmax": self.get_param("naconmax"),
                    "njmax": self.get_param("njmax"),
                },
                "mujoco_impl": self.get_param("mujoco_impl"),
            }
        )
        return (
            "C.Elegans("
            f"n_worms={self._n_worms}, "
            f"compiled={self._compiled}, "
            f"xml_paths={xml_paths}, "
            f"body_components={body_components}, "
            f"sim_config={sim_config})"
        )

    def add_worm(
        self,
        torque_actuators: bool,
        rescale_factor: float = 1.0,
        trans_joint: str = "slide",
        pos: Tuple[float, float, float] = (0, 0, 0.05),
        quat: Tuple[float, float, float, float] = (1, 0, 0, 0),
        friction: Tuple[float, ...] = BASE_CONFIG.friction,
        solimp: Tuple[float, ...] = BASE_CONFIG.solimp,
        solref: Tuple[float, ...] = BASE_CONFIG.solref,
        solreffriction: Tuple[float, ...] = BASE_CONFIG.solreffriction,
        muscle_config: Optional[Dict[str, Any]] = BASE_CONFIG.muscle_config,
        joint_config: Optional[Dict[str, Any]] = BASE_CONFIG.joint_config,
        contact_geom: Optional[mujoco.mjtGeom] = mujoco.mjtGeom.mjGEOM_CAPSULE,
        rgba: Optional[Tuple[float, float, float, float]] = None,
        suffix: str = "-worm",
    ) -> None:
        """Adds the c. elegans model to the environment.

        Args:
            torque_actuators: Whether to convert motors to torque-mode actuators.
            rescale_factor: Factor to rescale the c. elegans body. Defaults to 1.0.
            pos: Position (x, y, z) to spawn the c. elegans. Defaults to (0, 0, 0.05).
            quat: Quaternion (w, x, y, z) for c. elegans orientation. Defaults to (1, 0, 0, 0).
            rgba: RGBA color values (red, green, blue, alpha) for recoloring the body.
                If None, no recoloring is applied. Defaults to None.
            suffix: Suffix to append to body names. Defaults to "-worm".
        """
        print(f"Loading worm from {self._walker_xml_path}")
        worm = mujoco.MjSpec.from_file(self._walker_xml_path)

        # a) Convert motors to torque‑mode if requested
        if torque_actuators and hasattr(worm, "actuator"):
            logging.info("Converting to torque actuators")
            for actuator in worm.actuators:  # type: ignore[attr-defined]
                # Set gain to max force; remove bias terms if present
                if actuator.forcerange.size >= 2:
                    actuator.gainprm[0] = actuator.forcerange[1]
                # reset custom bias terms
                actuator.biastype = mujoco.mjtBias.mjBIAS_NONE
                actuator.biasprm = np.zeros((10, 1))

        if rescale_factor != 1.0:
            logging.info(f"Rescaling body tree with scale factor {rescale_factor}")
            worm = scale_spec(worm, rescale_factor)

        # Recolor the body if rgba is specified
        if rgba is not None:
            for body in worm.worldbody.bodies:
                _recolour_tree(body, rgba=rgba)

        spawn_site = self._spec.worldbody.add_frame(
            pos=pos,
            quat=quat,
        )
        root = worm.worldbody.first_body()
        spawn_body = spawn_site.attach_body(root, "", suffix=suffix)
        self._suffix = suffix
        self._n_worms += 1

        slide_config = joint_config.get("slide", {}) if joint_config is not None else {}
        hinge_config = joint_config.get("hinge", {}) if joint_config is not None else {}
        free_body_rot_config = (
            joint_config.get("free_body_rot", {}) if joint_config is not None else {}
        )
        if "free" in trans_joint.lower():
            spawn_body.add_freejoint()
        elif "slide" in trans_joint.lower():
            spawn_body.add_joint(
                axis=(1, 0, 0),
                name="rootx" + suffix,
                type=mujoco.mjtJoint.mjJNT_SLIDE,
                pos=[0, 0, 0],
                **slide_config,
            )

            spawn_body.add_joint(
                axis=(0, 1, 0),
                name="rooty" + suffix,
                type=mujoco.mjtJoint.mjJNT_SLIDE,
                pos=[0, 0, 0],
                **slide_config,
            )

            spawn_body.add_joint(
                axis=(0, 0, 1),
                name="rootz" + suffix,
                type=mujoco.mjtJoint.mjJNT_SLIDE,
                pos=[0, 0, 0],
                **slide_config,
            )

            spawn_body.add_joint(
                axis=(0, 0, 1),
                name="free_body_rot" + suffix,
                type=mujoco.mjtJoint.mjJNT_HINGE,
                pos=[0, 0, 0],
                **free_body_rot_config,
            )

        for body_name in self.body_names:
            body = worm.body(f"{body_name}{suffix}")
            for geom in body.geoms:
                if geom.type == contact_geom:
                    self._spec.add_pair(
                        name=f"{body_name}_floor",
                        geomname1=geom.name,
                        geomname2="floor",
                        condim=3,
                        friction=friction,
                        solimp=solimp,
                        solref=solref,
                        solreffriction=solreffriction,
                    )
        if muscle_config is not None:
            for muscle in worm.actuators:
                for key, value in muscle_config.items():
                    if key == "dynprm":
                        default_dynprm = {
                            "t_act": 0.01,
                            "t_deact": 0.04,
                            "tausmooth": 0,
                        }
                        dynprm = np.zeros_like(muscle.dynprm)
                        for i, (key, default) in enumerate(default_dynprm.items()):
                            dynprm[i] = value.get(key, default)
                        muscle.dynprm = dynprm
                    elif key == "gainprm":
                        gainprm = np.zeros_like(muscle.gainprm)
                        default_gainprm = {
                            "range_min": 0.75,
                            "range_max": 1.05,
                            "force": -1,
                            "scale": 200,
                            "lmin": 0.5,
                            "lmax": 1.6,
                            "vmax": 1.5,
                            "fpmax": 1.3,
                            "fvmax": 1.2,
                        }
                        for i, (key, default) in enumerate(default_gainprm.items()):
                            gainprm[i] = value.get(key, default)
                        muscle.gainprm = gainprm
                        if "biasprm" not in muscle_config.keys():
                            muscle.biasprm = gainprm
                    elif key == "gear":
                        gear = np.zeros_like(muscle.gear)
                        gear[0] = value
                        muscle.gear = gear
                    else:
                        setattr(muscle, key, value)

        if joint_config is not None:
            for joint in worm.joints:
                if (
                    joint.type == mujoco.mjtJoint.mjJNT_HINGE
                    and "free_body_rot" not in joint.name
                ):
                    for key, value in hinge_config.items():
                        if key.lower() == "damping":
                            if isinstance(value, (int, float)):
                                value = np.array(
                                    [float(value), 0.0, 0.0], dtype=np.float64
                                )
                            else:
                                arr = np.zeros(3, dtype=np.float64)
                                arr[: len(value)] = value
                                value = arr
                        try:
                            setattr(joint, key, value)
                        except Exception as e:
                            print(
                                f"Error setting {key} to {value} for joint {joint.name}: {e}"
                            )
                            raise e

    def _add_walls(
        self,
        boxes: Sequence[Tuple[str, Sequence[float], Sequence[float]]],
        friction: Tuple[float, ...] = BASE_CONFIG.friction,
        solimp: Tuple[float, ...] = BASE_CONFIG.solimp,
        solref: Tuple[float, ...] = BASE_CONFIG.solref,
        solreffriction: Tuple[float, ...] = BASE_CONFIG.solreffriction,
        contact_geom: Optional[mujoco.mjtGeom] = mujoco.mjtGeom.mjGEOM_CAPSULE,
        rgba: Tuple[float, float, float, float] = (0.75, 0.75, 0.8, 1.0),
        pair_with_walker: bool = True,
    ) -> List[str]:
        """Adds box wall geoms and pairs them with the walker's contact geoms.

        Shared by :meth:`add_grid_walls` and :meth:`add_border_walls`, which differ only
        in the boxes they lay out.

        Args:
            boxes: One ``(name, pos, half_size)`` per wall, in model units.
            friction, solimp, solref, solreffriction: Contact parameters for the
                walker/wall pairs, in MuJoCo order (see :meth:`add_worm`).
            contact_geom: Walker geom type to pair with the walls.
            rgba: Wall colour.
            pair_with_walker: Add an explicit pair per walker geom / wall so contacts
                use the parameters above. Costs ``n_bodies * n_walls`` pairs; disable to
                fall back on contype/conaffinity filtering with the model's defaults.

        Returns:
            The names of the wall geoms that were added.
        """
        wall_names: List[str] = []
        for name, pos, size in boxes:
            self._spec.worldbody.add_geom(
                name=name,
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=list(pos),
                size=list(size),
                rgba=rgba,
                # Matches the floor: walls never collide with each other, but the
                # walker's contact geoms (contype=1) still hit them.
                contype=0,
                conaffinity=1,
                condim=3,
            )
            wall_names.append(name)

        if not pair_with_walker:
            return wall_names

        for body_name in self.body_names:
            body = self._spec.body(f"{body_name}{self.suffix}")
            for geom in body.geoms:
                if geom.type == contact_geom:
                    for name in wall_names:
                        self._spec.add_pair(
                            name=f"{body_name}_{name}",
                            geomname1=geom.name,
                            geomname2=name,
                            condim=3,
                            friction=friction,
                            solimp=solimp,
                            solref=solref,
                            solreffriction=solreffriction,
                        )
        return wall_names

    def add_grid_walls(
        self,
        n_cells: int = 4,
        cell_size: float = 0.2,
        thickness: float = 0.04,
        height: float = 0.02,
        base_z: float = 0.0,
        **wall_kwargs: Any,
    ) -> List[str]:
        """Add axis-aligned walls dividing the arena into an ``n_cells`` square grid.

        Must be called *after* :meth:`add_worm`, since it pairs every wall with the
        walker's contact geoms by their suffixed names -- the same way
        :meth:`add_worm` pairs those geoms with the floor, so wall contacts inherit
        the task's tuned contact parameters instead of the arena's defaults.

        Args:
            n_cells: Number of cells per side, so ``n_cells + 1`` walls per axis.
            cell_size: Edge length of one cell, in model units.
            thickness: Wall thickness. MuJoCo has no continuous collision detection,
                so keep this above the walker's per-step displacement or a fast
                walker will tunnel through.
            height: How far each wall rises above ``base_z``.
            base_z: Bottom of the walls. Defaults to the floor surface; lower it if
                the walker's resting height sits below the floor plane.
            **wall_kwargs: Contact parameters, colour and pairing -- see
                :meth:`_add_walls`.

        Returns:
            The names of the wall geoms that were added.
        """
        span = n_cells * cell_size
        half = span / 2
        offsets = [-half + i * cell_size for i in range(n_cells + 1)]
        # Overhang the ends by a half thickness so the grid corners close up.
        long_half = half + thickness / 2

        boxes = []
        for axis, label in ((0, "x"), (1, "y")):
            for offset in offsets:
                pos = [0.0, 0.0, base_z + height / 2]
                pos[axis] = offset
                size = [long_half, long_half, height / 2]
                size[axis] = thickness / 2
                boxes.append((f"wall_{label}{offset:+.4g}", pos, size))
        return self._add_walls(boxes, **wall_kwargs)

    def add_border_walls(
        self,
        lx: float,
        ly: float,
        thickness: float = 0.04,
        height: float = 0.02,
        base_z: float = 0.0,
        margin: float = 0.0,
        **wall_kwargs: Any,
    ) -> List[str]:
        """Adds four walls fencing in the rectangle ``|x| <= lx``, ``|y| <= ly``.

        Unlike :meth:`add_grid_walls`, the walls sit *outside* the rectangle rather than
        centred on its edges, so the whole enclosed area stays reachable. Must be called
        after :meth:`add_worm`.

        Args:
            lx, ly: Half-extents of the enclosed rectangle, in model units.
            thickness: Wall thickness. MuJoCo has no continuous collision detection, so
                keep this above the walker's per-step displacement to avoid tunnelling.
            height: How far each wall rises above ``base_z``.
            base_z: Bottom of the walls. Put it below the walker's resting depth if it
                sinks into a soft floor, or the walker slips underneath.
            margin: Slack outside the rectangle before the walls' inner faces.
            **wall_kwargs: Contact parameters, colour and pairing; see
                :meth:`_add_walls`.

        Returns:
            Names of the four wall geoms, ordered ``-x, +x, -y, +y``.
        """
        half_t = thickness / 2
        inner_x, inner_y = lx + margin, ly + margin
        # Overhang the long direction so the corners close up.
        long_x, long_y = inner_x + thickness, inner_y + thickness
        z = base_z + height / 2
        boxes = [
            ("wall_xneg", [-(inner_x + half_t), 0.0, z], [half_t, long_y, height / 2]),
            ("wall_xpos", [inner_x + half_t, 0.0, z], [half_t, long_y, height / 2]),
            ("wall_yneg", [0.0, -(inner_y + half_t), z], [long_x, half_t, height / 2]),
            ("wall_ypos", [0.0, inner_y + half_t, z], [long_x, half_t, height / 2]),
        ]
        return self._add_walls(boxes, **wall_kwargs)

    def add_ghost(
        self,
        rescale_factor: float = 1.0,
        pos: Tuple[float, float, float] = (0, 0, 0.05),
        ghost_rgba: Tuple[float, float, float, float] = (0.8, 0.8, 0.8, 0.3),
        suffix: str = "-ghost",
        trans_joint: str = "slide",
        inplace: bool = False,
    ) -> Optional[Tuple[mujoco.MjSpec, mujoco.MjModel]]:
        """Add a ghost worm model to the environment.

        Args:
            rescale_factor: Factor to rescale the ghost body.
            pos: Position to spawn the ghost worm.
            ghost_rgba: RGBA color values for the ghost.
            suffix: Suffix to append to ghost body names.
            dim: Dimensionality of the environment (2 or 3).
            inplace: Whether to modify the spec in place.

        Returns:
            If not inplace, returns tuple of (spec, compiled_model).
            Otherwise returns None.
        """
        print(f"Loading ghost worm from {self._walker_xml_path}")

        if not inplace:
            spec = self._spec.copy()
        else:
            spec = self._spec

        walker_spec = mujoco.MjSpec.from_file(self._walker_xml_path)
        if rescale_factor != 1.0:
            logging.info(f"Rescaling body tree with scale factor {rescale_factor}")
            walker_spec = scale_spec(walker_spec, rescale_factor)

        # Recolor the body if rgba is specified
        if ghost_rgba is not None:
            for body in walker_spec.worldbody.bodies:
                _recolour_tree(body, rgba=ghost_rgba)

        frame = spec.worldbody.add_frame(pos=pos, quat=[1, 0, 0, 0])
        root = walker_spec.worldbody
        spawn_body = frame.attach_body(root, "", suffix=suffix)

        if "free" in trans_joint.lower():
            spawn_body.add_freejoint()
        elif "slide" in trans_joint.lower():
            spawn_body.add_joint(
                axis=(1, 0, 0),
                name="rootx" + suffix,
                type=mujoco.mjtJoint.mjJNT_SLIDE,
                pos=[0, 0, 0],
            )
            spawn_body.add_joint(
                axis=(0, 1, 0),
                name="rooty" + suffix,
                type=mujoco.mjtJoint.mjJNT_SLIDE,
                pos=[0, 0, 0],
            )
            spawn_body.add_joint(
                axis=(0, 0, 1),
                name="rootz" + suffix,
                type=mujoco.mjtJoint.mjJNT_SLIDE,
                pos=[0, 0, 0],
            )
            spawn_body.add_joint(
                axis=(0, 0, 1),
                name="free_body_rot" + suffix,
                type=mujoco.mjtJoint.mjJNT_HINGE,
                pos=[0, 0, 0],
            )

        if not inplace:
            return spec, spec.compile()

    def compile(self, forced: bool = False) -> None:
        """Compile the model from the mj_spec and put models to mjx.

        Args:
            forced: Whether to force recompilation even if already compiled.
        """
        if not self._compiled or forced:
            self._spec.option.noslip_iterations = self.get_param("noslip_iterations")
            self._spec.option.timestep = self.get_param("sim_dt")
            # Increase offscreen framebuffer size to render at higher resolutions.
            self._spec.visual.global_.offwidth = 3840
            self._spec.visual.global_.offheight = 2160
            self._spec.option.iterations = self.get_param("iterations")
            self._spec.option.ls_iterations = self.get_param("ls_iterations")
            self._spec.option.noslip_iterations = self.get_param("noslip_iterations")
            self._spec.option.ccd_iterations = self.get_param("ccd_iterations")
            self._spec.option.impratio = self.get_param("impratio")
            self._spec.option.integrator = {
                "euler": mujoco.mjtIntegrator.mjINT_EULER,
                "rk4": mujoco.mjtIntegrator.mjINT_RK4,
            }[self.get_param("integrator").lower()]
            self._spec.option.solver = {
                "cg": mujoco.mjtSolver.mjSOL_CG,
                "newton": mujoco.mjtSolver.mjSOL_NEWTON,
            }[self.get_param("solver").lower()]
            self._mj_model = self._spec.compile()
            self._mjx_model = mjx.put_model(
                self._mj_model,
                impl=self.get_param("mujoco_impl"),
            )
            self.default_render_camera = f"{self.default_render_camera}{self._suffix}"
            self._compiled = True

    def _get_reward(
        self, data: mjx.Data, info: Mapping[str, Any], metrics: dict
    ) -> float:
        """Compute total reward from registered reward functions.

        Args:
            data: Simulation data.
            info: State info dictionary.
            metrics: Metrics dictionary for logging.

        Returns:
            Total reward value.
        """
        if self.registry is None:
            raise RuntimeError(
                f"{type(self).__name__} has no RewardRegistry assigned. "
                "Subclasses must set `_registry` as a class attribute."
            )
        net_reward = 0.0
        for name, kwargs in self.config.reward_terms.items():
            if name not in self.rewards:
                raise KeyError(
                    f"Reward '{name}' not found in {type(self).__name__}'s registry. "
                    f"Available: {list(self.rewards.keys())}"
                )
            net_reward += self.rewards[name](self, data, info, metrics, **kwargs)
        metrics["rewards/net"] = metrics["rewards/net/per_step"] = net_reward
        if self.max_reward > 0:
            metrics["rewards/normalized"] = metrics["rewards/normalized/per_step"] = (
                net_reward / self.max_reward
            )
        return net_reward

    def _is_done(self, data: mjx.Data, info: Mapping[str, Any], metrics: dict) -> bool:
        """Check if episode should terminate based on registered criteria.

        Args:
            data: Simulation data.
            info: State info dictionary.
            metrics: Metrics dictionary for logging.

        Returns:
            Boolean indicating if episode should terminate.
        """
        if self.registry is None:
            raise RuntimeError(
                f"{type(self).__name__} has no RewardRegistry assigned. "
                "Subclasses must set `_registry` as a class attribute."
            )
        any_terminated = False
        for name, kwargs in self.config.termination_criteria.items():
            if name not in self.terminations:
                raise KeyError(
                    f"Termination '{name}' not found in {type(self).__name__}'s registry. "
                    f"Available: {list(self.terminations.keys())}"
                )
            terminated = self.terminations[name](self, data, info, **kwargs)
            any_terminated = jp.logical_or(any_terminated, terminated)
            metrics["terminations/" + name] = jp.astype(terminated, float)
        metrics["terminations/any"] = jp.astype(any_terminated, float)
        return any_terminated

    def _get_body(self, data: mjx.Data, body: str) -> mjx.Data:
        """Bind one of the walker's bodies, by unsuffixed name.

        Args:
            data: MuJoCo simulation data.
            body: Body name *without* the walker suffix (e.g. ``"torso1_body"``).

        Returns:
            The bound body view (``xpos``, ``xquat``, ``xmat``, ``subtree_linvel``, ...).
        """
        return data.bind(self.mjx_model, self._spec.body(f"{body}{self.suffix}"))

    def _get_body_pos(self, data: mjx.Data, body: str) -> jp.ndarray:
        """Global position of one of the walker's bodies, by unsuffixed name.

        Args:
            data: MuJoCo simulation data.
            body: Body name *without* the walker suffix.

        Returns:
            Body position ``(x, y, z)`` in global coordinates.
        """
        return self._get_body(data, body).xpos

    def _set_root(
        self,
        data: mjx.Data,
        pos: Union[Sequence[float], jp.ndarray] = (0.0, 0.0, 0.0),
        rot: Union[float, jp.ndarray] = 0.0,
    ) -> mjx.Data:
        """Place the walker's root at world ``pos`` with planar heading ``rot``.

        Writes the root slide joints (``rootx`` / ``rooty`` / ``rootz``) and the
        ``free_body_rot`` hinge that :meth:`add_worm` adds for ``trans_joint="slide"``,
        then runs ``mjx.forward`` so every downstream position read (``xpos``, ``xmat``,
        sensors) reflects the new pose. The forward is required after
        ``mjx.make_data`` regardless, since that does not populate ``xpos`` / ``xmat``.

        Args:
            data: MuJoCo simulation data.
            pos: World ``(x, y, z)`` for the root, each a scalar or traced scalar.
                Defaults to the origin.
            rot: Heading about ``+z`` in radians (the ``free_body_rot`` hinge).
                Defaults to 0, i.e. the model's spawn orientation.

        Returns:
            Data with the new root pose, forwarded.

        Raises:
            ValueError: If the walker has no slide root joints (e.g. it was built with
                ``trans_joint="free"``), whose qpos layout this does not handle.
        """
        qpos = data.qpos
        for name, value in zip(
            ("rootx", "rooty", "rootz", "free_body_rot"), (*pos, rot)
        ):
            qpos = qpos.at[self._joint_qadr(name)].set(value)
        return mjx.forward(self.mjx_model, data.replace(qpos=qpos))

    def _joint_qadr(self, joint: str) -> int:
        """Cached qpos address of one of the walker's joints, by unsuffixed name.

        Static model data, so this is resolved once per joint and reused -- reset()
        paths call it under trace.

        Args:
            joint: Joint name *without* the walker suffix (e.g. ``"rootx"``).

        Returns:
            Index into ``data.qpos`` of the joint's first coordinate.

        Raises:
            ValueError: If the joint does not exist in the compiled model.
        """
        cache = self._joint_qadr_cache
        if joint not in cache:
            jid = mujoco.mj_name2id(
                self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, f"{joint}{self.suffix}"
            )
            if jid < 0:
                raise ValueError(
                    f"Joint '{joint}{self.suffix}' not found in the compiled model. "
                    f"Available joints: {[j.name for j in self._spec.joints]}"
                )
            cache[joint] = int(self.mj_model.jnt_qposadr[jid])
        return cache[joint]

    def _get_root_pos(self, data: mjx.Data) -> jp.ndarray:
        """Get root position from the environment.

        Args:
            data: MuJoCo simulation data.

        Returns:
            Root body position in global coordinates.
        """
        return self.root_body(data).xpos

    def _get_root_quat(self, data: mjx.Data) -> jp.ndarray:
        """Get root quaternion from the environment.

        Args:
            data: MuJoCo simulation data.

        Returns:
            Root body quaternion (w, x, y, z).
        """
        return self.root_body(data).xquat

    def _get_appendages_pos(
        self, data: mjx.Data, flatten: bool = True
    ) -> Union[jp.ndarray, Dict[str, jp.ndarray]]:
        """Get appendages positions from the environment.

        Args:
            data: MuJoCo simulation data.
            flatten: Whether to flatten the output into a single array.

        Returns:
            If flatten=True, returns flattened array of all appendage positions.
            If flatten=False, returns dict mapping appendage names to positions.
        """
        root = self.root_body(data)
        appendages_pos = collections.OrderedDict()
        for apppendage_name in self.end_eff_names:
            global_xpos = self._get_body_pos(data, apppendage_name)
            egocentric_xpos = jp.dot(global_xpos - root.xpos, root.xmat)
            appendages_pos[apppendage_name] = egocentric_xpos
        if flatten:
            appendages_pos, _ = jax.flatten_util.ravel_pytree(appendages_pos)
        return appendages_pos

    def _get_bodies_pos(
        self, data: mjx.Data, flatten: bool = True
    ) -> Union[Dict[str, jp.ndarray], jp.ndarray]:
        """Get global positions of the body parts.

        Args:
            data: MuJoCo simulation data.
            flatten: Whether to flatten the output into a single array.

        Returns:
            If flatten=True, returns flattened array of all body positions.
            If flatten=False, returns dict mapping body names to positions.
        """
        bodies_pos = collections.OrderedDict()
        for body_name in self.body_names:
            bodies_pos[body_name] = self._get_body_pos(data, body_name)
        if flatten:
            bodies_pos, _ = jax.flatten_util.ravel_pytree(bodies_pos)
        return bodies_pos

    def _get_joint_angles(
        self, data: mjx.Data, flatten: bool = True
    ) -> Union[jp.ndarray, Dict[str, jp.ndarray]]:
        """Get joint angles of the body parts.

        Args:
            data: MuJoCo simulation data.
            flatten: Whether to flatten the output into a single array.

        Returns:
            If flatten=True, returns flattened array of all joint angles.
            If flatten=False, returns dict mapping joint names to angles.
        """
        joint_angles = collections.OrderedDict()
        for joint_name in self.joint_names:
            try:
                joint_angles[joint_name] = data.bind(
                    self.mjx_model, self.spec.joint(f"{joint_name}{self.suffix}")
                ).qpos
            except Exception as e:
                print(e)
                raise ValueError(
                    f"Joint {joint_name}{self._suffix} not found in the environment.\nAvailable joints: {[joint.name for joint in self._spec.joints]}"
                )
        if flatten:
            joint_angles, _ = jax.flatten_util.ravel_pytree(joint_angles)
        return joint_angles

    def _get_joint_ang_vels(
        self, data: mjx.Data, flatten: bool = True
    ) -> Union[jp.ndarray, Dict[str, jp.ndarray]]:
        """Get joint angular velocities of the body parts.

        Args:
            data: MuJoCo simulation data.
            flatten: Whether to flatten the output into a single array.

        Returns:
            If flatten=True, returns flattened array of all joint velocities.
            If flatten=False, returns dict mapping joint names to velocities.
        """
        joint_ang_vels = collections.OrderedDict()
        for joint_name in self.joint_names:
            joint_ang_vels[joint_name] = data.bind(
                self.mjx_model, self.spec.joint(f"{joint_name}{self.suffix}")
            ).qvel
        if flatten:
            joint_ang_vels, _ = jax.flatten_util.ravel_pytree(joint_ang_vels)
        return joint_ang_vels

    def _get_actuator_ctrl(self, data: mjx.Data) -> jp.ndarray:
        """Get actuator control forces.

        Args:
            data: MuJoCo simulation data.

        Returns:
            Array of actuator forces.
        """
        return data.qfrc_actuator

    def _get_body_height(self, data: mjx.Data) -> jp.ndarray:
        """Get the height (z-coordinate) of the root body.

        Args:
            data: MuJoCo simulation data.

        Returns:
            Z-coordinate of the root body position.
        """
        return self._get_root_pos(data)[2]

    def _get_world_zaxis(self, data: mjx.Data) -> jp.ndarray:
        """Get the world z-axis in the root body frame.

        Args:
            data: MuJoCo simulation data.

        Returns:
            Z-axis vector in the root body's coordinate frame.
        """
        return self.root_body(data).xmat.flatten()[6:]

    def _get_proprioception(
        self,
        data: mjx.Data,
        info: Mapping[str, Any],
        filter_keys: List[str] = [],
        flatten: bool = True,
    ) -> Union[jp.ndarray, Dict[str, Any]]:
        """Get proprioception data from the environment.

        Args:
            data: MuJoCo simulation data.
            flatten: Whether to flatten the output into a single array.

        Returns:
            If flatten=True, returns flattened array of all proprioceptive data.
            If flatten=False, returns dict with proprioceptive components.
        """
        proprioception = collections.OrderedDict(
            joint_angles=self._get_joint_angles(data),
            joint_ang_vels=self._get_joint_ang_vels(data),
            actuator_ctrl=self._get_actuator_ctrl(data),
            body_height=self._get_body_height(data).reshape(1),
            world_zaxis=self._get_world_zaxis(data),
            appendages_pos=self._get_appendages_pos(data, flatten=flatten),
            kinematic_sensors=self._get_kinematic_sensors(data, flatten=flatten),
            prev_action=info["prev_action"],
        )
        for key in filter_keys:
            proprioception.pop(key)
        if flatten:
            proprioception, _ = jax.flatten_util.ravel_pytree(proprioception)
        return proprioception

    def _get_kinematic_sensors(
        self, data: mjx.Data, flatten: bool = True
    ) -> Union[jp.ndarray, Dict[str, jp.ndarray]]:
        """Get kinematic sensors data from the environment.

        Args:
            data: MuJoCo simulation data.
            flatten: Whether to flatten the output into a single array.

        Returns:
            If flatten=True, returns flattened array of sensor data.
            If flatten=False, returns dict mapping sensor names to data.
        """
        try:
            accelerometer = self.accelerometer(data)
            velocimeter = self.velocimeter(data)
            gyro = self.gyro(data)
        except TypeError as e:
            print(f"Kinematic sensors not found for {self._suffix}")
            print(f"Available sensors: {[s.name for s in self._spec.sensors]}")
            raise e
        sensors = collections.OrderedDict(
            accelerometer=accelerometer,
            velocimeter=velocimeter,
            gyro=gyro,
        )
        if flatten:
            sensors, _ = jax.flatten_util.ravel_pytree(sensors)
        return sensors

    def _get_touch_sensors(self, data: mjx.Data) -> jp.ndarray:
        """Get touch sensors data from the environment.

        Args:
            data: MuJoCo simulation data.

        Returns:
            Flat array of touch sensor readings, one per name in
            ``touch_sensor_names``, empty when the walker has none. Ravelled rather
            than stacked so it concatenates straight into an observation vector.
        """
        touches = [
            data.bind(
                self.mjx_model, self._spec.sensor(f"{name}{self._suffix}")
            ).sensordata
            for name in self.touch_sensor_names
        ]
        if not touches:
            return jp.zeros(0)
        return jp.concatenate([jp.reshape(touch, (-1,)) for touch in touches])

    def _get_origin(self, data: mjx.Data) -> jp.ndarray:
        """Get origin position in the torso frame.

        Args:
            data: MuJoCo simulation data.

        Returns:
            Origin position relative to the torso coordinate frame.
        """
        torso = self.root_body(data)
        torso_frame = torso.xmat
        torso_pos = torso.xpos
        return jp.dot(-torso_pos, torso_frame)

    def _get_egocentric_camera(self, data: mjx.Data) -> None:
        """Get egocentric camera data from the environment.

        Args:
            data: MuJoCo simulation data.

        Raises:
            NotImplementedError: This method is not yet implemented.
        """
        raise NotImplementedError(
            "Egocentric camera is not implemented for this environment."
        )

    def root_body(self, data: mjx.Data) -> mjx.Data:
        """Get the root body from the simulation data.

        Args:
            data: MuJoCo simulation data.

        Returns:
            Root body data.
        """
        # TODO: Double-check which body should be considered the root (walker or torso)
        return self._get_body(data, self.root_name)

    def gyro(self, data: mjx.Data) -> jp.ndarray:
        """Get the gyro sensor data.

        Args:
            data: MuJoCo simulation data.

        Returns:
            Gyro sensor data.
        """
        return data.bind(
            self.mjx_model, self._spec.sensor(f"gyro{self._suffix}")
        ).sensordata

    def accelerometer(self, data: mjx.Data) -> jp.ndarray:
        """Get the accelerometer sensor data.

        Args:
            data: MuJoCo simulation data.

        Returns:
            Accelerometer sensor data.
        """
        return data.bind(
            self.mjx_model, self._spec.sensor(f"accelerometer{self._suffix}")
        ).sensordata

    def velocimeter(self, data: mjx.Data) -> jp.ndarray:
        """Get the velocimeter sensor data.

        Args:
            data: MuJoCo simulation data.

        Returns:
            Velocimeter sensor data.
        """
        return data.bind(
            self.mjx_model, self._spec.sensor(f"velocimeter{self._suffix}")
        ).sensordata

    def subtree_linvel(self, data: mjx.Data, body_name: str = None) -> jp.ndarray:
        """Get the subtree linear velocity sensor data.

        Args:
            data: MuJoCo simulation data.

        Returns:
            Subtree linear velocity sensor data.
        """
        if body_name is not None:
            return self._get_body(data, body_name).subtree_linvel

        return data.bind(
            self.mjx_model, self._spec.sensor(f"subtreelinvel{self._suffix}")
        ).sensordata

    def save_spec(self, path: str, return_str: bool = False) -> Optional[str]:
        """Save the spec to a file.

        Args:
            path: Path where to save the XML specification.
            return_str: Whether to return the XML string.

        Returns:
            XML string if return_str is True, otherwise None.
        """
        xml_str = self._spec.to_xml()
        root = ET.fromstring(xml_str)
        with open(path, "wb") as f:
            f.write(ET.tostring(root, encoding="utf-8", xml_declaration=True))
        print(f"Saved spec to {path}")
        if return_str:
            return xml_str
        else:
            return None

    @property
    def proprioceptive_obs_size(self) -> int:
        obs_size = self.non_flattened_observation_size
        return jp.sum(
            jax.flatten_util.ravel_pytree(obs_size["state"]["proprioception"])[0]
        )

    @property
    def non_proprioceptive_obs_size(self) -> int:
        return self.observation_size - self.proprioceptive_obs_size

    @property
    def observation_size(self):
        obs = self.non_flattened_observation_size
        return jp.sum(jax.flatten_util.ravel_pytree(obs)[0])

    @property
    def non_flattened_observation_size(self):
        abstract_state = jax.eval_shape(self.reset, jax.random.PRNGKey(0))
        obs = abstract_state.obs
        return jax.tree_util.tree_map(lambda x: jp.prod(jp.array(x.shape)), obs)

    @property
    def default_render_camera(self) -> str:
        """Get the default render camera.

        Returns:
            Default render camera name.
        """
        return self._default_render_camera

    @default_render_camera.setter
    def default_render_camera(self, default_render_camera: str) -> None:
        """Set the default render camera.

        Args:
            default_render_camera: Default render camera name.
        """
        if default_render_camera not in self.camera_names:
            raise ValueError(
                f"Camera {default_render_camera} not found in available cameras: {self.camera_names}! (Hint: did you forget the suffix?)"
            )
        self._default_render_camera = default_render_camera

    @property
    def registry(self) -> RewardRegistry:
        """Get the reward registry.

        Returns:
            Reward registry.
        """
        return self._registry

    @registry.setter
    def registry(self, registry: RewardRegistry) -> None:
        """Set the reward registry.

        Args:
            registry: Reward registry.
        """
        self._registry = registry

    @property
    def max_reward(self) -> float:
        """Get the maximum reward.

        Returns:
            Maximum reward.
        """
        return self._max_reward

    @max_reward.setter
    def max_reward(self, max_reward: float) -> None:
        """Set the maximum reward.

        Args:
            max_reward: Maximum reward.
        """
        self._max_reward = max_reward

    @property
    def rewards(self) -> Dict[str, Any]:
        """Get the reward terms.

        Returns:
            Reward terms.
        """
        return self.registry.rewards

    @property
    def costs(self) -> Dict[str, Any]:
        """Get the cost terms.

        Returns:
            Cost terms.
        """
        return self.registry.costs

    @property
    def terminations(self) -> Dict[str, Any]:
        """Get the termination terms.

        Returns:
            Termination terms.
        """
        return self.registry.terminations

    @property
    def action_size(self) -> int:
        """Number of actuated degrees of freedom.

        Returns:
            Dimension of the action space.
        """
        return self._mjx_model.nu

    @property
    def xml_path(self) -> str:
        """Path to the walker XML file.

        Returns:
            String path to the walker XML specification.
        """
        return self._walker_xml_path

    @property
    def walker_xml_path(self) -> str:
        """Path to the walker XML file.

        Returns:
            String path to the walker XML specification.
        """
        return self._walker_xml_path

    @property
    def arena_xml_path(self) -> str:
        """Path to the arena XML file.

        Returns:
            String path to the arena XML specification.
        """
        return self._arena_xml_path

    @property
    def ctrl_dt(self) -> float:
        """Get the control time step.

        Returns:
            Control time step.
        """
        return self._config.ctrl_dt

    @property
    def sim_dt(self) -> float:
        """Get the simulation time step.

        Returns:
            Simulation time step.
        """
        return self._config.sim_dt

    @property
    def mj_model(self) -> mujoco.MjModel:
        """Compiled MuJoCo model.

        Returns:
            The compiled MuJoCo model instance.
        """
        return self._mj_model

    @property
    def mjx_model(self) -> mjx.Model:
        """MuJoCo XLA (JAX) model.

        Returns:
            The MJX model instance for JAX-based simulation.
        """
        return self._mjx_model

    @property
    def spec(self) -> mujoco.MjSpec:
        """Get the MuJoCo specification.

        Returns:
            The MuJoCo specification object.
        """
        return self._spec

    @property
    def is_compiled(self) -> bool:
        """Check if the model has been compiled.

        Returns:
            True if the model has been compiled.
        """
        return self._compiled

    @property
    def suffix(self) -> str:
        """Get the suffix used for body/joint names.

        Returns:
            Suffix string (e.g., "-worm").
        """
        return getattr(self, "_suffix", "")

    @property
    def n_worms(self) -> int:
        """Get the number of worms in the environment.

        Returns:
            Number of worms.
        """
        return self._n_worms

    @property
    def config(self) -> Any:
        """Get the environment configuration.

        Returns:
            The configuration object.
        """
        return self._config

    @property
    def root_name(self) -> str:
        """Get the root body name.

        Returns:
            Name of the root body.
        """
        return self.config.get("root_body", consts.ROOT)

    @property
    def joint_names(self) -> List[str]:
        """Get the list of joint names in the configuration.

        Returns:
            List of joint names.
        """
        return self.config.get("joints", consts.JOINTS)

    @property
    def body_names(self) -> List[str]:
        """Get the list of body names in the configuration.

        Returns:
            List of body names.
        """
        return self.config.get("bodies", consts.BODIES)

    @property
    def end_eff_names(self) -> List[str]:
        """Get the list of end effector names in the configuration.

        Returns:
            List of end effector names.
        """
        return self.config.get("end_effectors", consts.END_EFFECTORS)

    @property
    def touch_sensor_names(self) -> List[str]:
        """Get the list of touch sensor names in the configuration.

        Returns:
            List of touch sensor names.
        """
        return self.config.get("touch_sensors", consts.TOUCH_SENSORS)

    @property
    def sensor_names(self) -> List[str]:
        """Get the list of sensor names in the configuration.

        Returns:
            List of sensor names.
        """
        return self.config.get("sensors", consts.SENSORS)

    @property
    def n_bodies(self) -> int:
        """Get number of bodies in the configuration.

        Returns:
            Number of body parts.
        """
        return len(self.body_names)

    @property
    def n_joints(self) -> int:
        """Get number of joints in the configuration.

        Returns:
            Number of joints.
        """
        return len(self.joint_names)

    @property
    def n_end_effectors(self) -> int:
        """Get number of end effectors.

        Returns:
            Number of end effector bodies.
        """
        return len(self.end_eff_names)

    @property
    def camera_names(self) -> List[str]:
        """Get the list of camera names in the configuration.

        Returns:
            List of camera names.
        """
        return [c.name for c in self.spec.cameras]

    def get_param(self, key: str) -> Any:
        """Get a configuration parameter by key.

        Args:
            key: The name of the configuration parameter.

        Returns:
            The value of the configuration parameter.
        """
        return self.config.get(key, BASE_CONFIG.get(key))
