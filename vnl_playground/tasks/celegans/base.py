"""Base class and helpers for MuJoCo C. elegans environments."""

import collections
import logging
from collections.abc import Mapping, Sequence
from pprint import pformat
from typing import Any
from xml.etree import ElementTree as ET

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from ml_collections import config_dict
from mujoco import mjx
from mujoco_playground._src import mjx_env

from vnl_playground.tasks.celegans import consts
from vnl_playground.tasks.reward_registry import RewardRegistry
from vnl_playground.tasks.utils import _recolour_tree, scale_spec


def get_assets() -> dict[str, bytes]:
    """Asset file names to their byte content."""
    assets = {}
    mjx_env.update_assets(assets, consts.CELEGANS_PATH / "xmls", "*.xml")
    mjx_env.update_assets(assets, consts.CELEGANS_PATH / "xmls" / "assets")
    return assets


def default_config() -> config_dict.ConfigDict:
    """Default C. elegans environment configuration."""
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
        # Flag MuJoCo-Warp buffer overflows in info["overflow"] (warp only): nefc > njmax
        # for this env, or nacon / ncollision > naconmax for the shared contact pool,
        # which can't say whose contacts it dropped, so it flags every env. Needs the env
        # to step through `_physics_step` and call `_record_overflow` in reset, and
        # tasks.wrappers.OverflowTruncationWrapper to turn the flag into a truncation
        # (wrap_for_brax_training(overflow_truncation=True)). Off: unchanged.
        overflow_truncation=False,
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
        config_overrides: dict[str, str | int | list[Any]] | None = None,
    ) -> None:
        """Loads the arena only; call :meth:`add_worm` then :meth:`compile`."""
        super().__init__(config, config_overrides)
        self._overflow_trunc = bool(self.get_param("overflow_truncation"))
        impl = str(self.get_param("mujoco_impl")).lower()
        if self._overflow_trunc and impl != "warp":
            raise ValueError(
                f"overflow_truncation reads MuJoCo-Warp counters; mujoco_impl is {impl!r}."
            )
        self._walker_xml_path = str(self.get_param("walker_xml_path"))
        self._arena_xml_path = str(self.get_param("arena_xml_path"))
        self._spec = mujoco.MjSpec.from_file(self._arena_xml_path)
        self._compiled = False
        self._n_worms = 0
        self._max_reward = -jp.inf
        self._joint_qadr_cache: dict[str, int] = {}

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
        pos: tuple[float, float, float] = (0, 0, 0.05),
        quat: tuple[float, float, float, float] = (1, 0, 0, 0),
        friction: tuple[float, ...] = BASE_CONFIG.friction,
        solimp: tuple[float, ...] = BASE_CONFIG.solimp,
        solref: tuple[float, ...] = BASE_CONFIG.solref,
        solreffriction: tuple[float, ...] = BASE_CONFIG.solreffriction,
        muscle_config: dict[str, Any] | None = BASE_CONFIG.muscle_config,
        joint_config: dict[str, Any] | None = BASE_CONFIG.joint_config,
        contact_geom: mujoco.mjtGeom | None = mujoco.mjtGeom.mjGEOM_CAPSULE,
        rgba: tuple[float, float, float, float] | None = None,
        suffix: str = "-worm",
    ) -> None:
        """Attaches the c. elegans model to the arena.

        Args:
            torque_actuators: Convert the model's motors to torque-mode actuators.
            rescale_factor: Scale factor for the whole body tree.
            trans_joint: Root translation joint, ``"free"`` or ``"slide"``. ``"slide"``
                adds x/y/z slides plus a ``free_body_rot`` hinge about +z.
            pos, quat: Where and how the walker is spawned in the arena.
            friction, solimp, solref, solreffriction: Contact parameters for the
                walker/floor pairs, in MuJoCo order.
            muscle_config, joint_config: Per-actuator and per-joint attribute overrides.
            contact_geom: Which walker geom type to pair with the floor.
            rgba: Recolour the body; None leaves the model's own colours.
            suffix: Appended to every attached body/joint/sensor name.
        """
        print(f"Loading worm from {self._walker_xml_path}")
        worm = mujoco.MjSpec.from_file(self._walker_xml_path)

        # Torque mode: gain becomes the max force and the bias terms are cleared.
        if torque_actuators and hasattr(worm, "actuator"):
            logging.info("Converting to torque actuators")
            for actuator in worm.actuators:  # type: ignore[attr-defined]
                if actuator.forcerange.size >= 2:
                    actuator.gainprm[0] = actuator.forcerange[1]
                actuator.biastype = mujoco.mjtBias.mjBIAS_NONE
                actuator.biasprm = np.zeros((10, 1))

        if rescale_factor != 1.0:
            logging.info(f"Rescaling body tree with scale factor {rescale_factor}")
            worm = scale_spec(worm, rescale_factor)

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
        boxes: Sequence[tuple[str, Sequence[float], Sequence[float]]],
        friction: tuple[float, ...] = BASE_CONFIG.friction,
        solimp: tuple[float, ...] = BASE_CONFIG.solimp,
        solref: tuple[float, ...] = BASE_CONFIG.solref,
        solreffriction: tuple[float, ...] = BASE_CONFIG.solreffriction,
        contact_geom: mujoco.mjtGeom | None = mujoco.mjtGeom.mjGEOM_CAPSULE,
        rgba: tuple[float, float, float, float] = (0.75, 0.75, 0.8, 1.0),
        pair_with_walker: bool = True,
    ) -> list[str]:
        """Adds box wall geoms and pairs them with the walker's contact geoms.

        Shared by :meth:`add_grid_walls` and :meth:`add_border_walls`, which differ only
        in the boxes they lay out. Both must be called *after* :meth:`add_worm`, since
        the pairing is by suffixed geom name. MuJoCo has no continuous collision
        detection, so keep any wall thickness above the walker's per-step displacement
        or a fast walker will tunnel through.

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
        wall_names: list[str] = []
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
    ) -> list[str]:
        """Add axis-aligned walls dividing the arena into an ``n_cells`` square grid.

        Args:
            n_cells: Cells per side, so ``n_cells + 1`` walls per axis.
            cell_size: Edge length of one cell, in model units.
            thickness: Wall thickness; see :meth:`_add_walls` on tunnelling.
            height: How far each wall rises above ``base_z``.
            base_z: Bottom of the walls; lower it below the floor plane if the walker
                rests under it.
            **wall_kwargs: Contact parameters, colour and pairing; see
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
    ) -> list[str]:
        """Adds four walls fencing in the rectangle ``|x| <= lx``, ``|y| <= ly``.

        Unlike :meth:`add_grid_walls`, the walls sit *outside* the rectangle rather than
        centred on its edges, so the whole enclosed area stays reachable.

        Args:
            lx, ly: Half-extents of the enclosed rectangle, in model units.
            thickness: Wall thickness; see :meth:`_add_walls` on tunnelling.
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
        pos: tuple[float, float, float] = (0, 0, 0.05),
        ghost_rgba: tuple[float, float, float, float] = (0.8, 0.8, 0.8, 0.3),
        suffix: str = "-ghost",
        trans_joint: str = "slide",
        inplace: bool = False,
    ) -> tuple[mujoco.MjSpec, mujoco.MjModel] | None:
        """Add a translucent ghost worm (a reference pose overlay) to the spec.

        Args:
            rescale_factor: Scale factor for the ghost body tree.
            pos: Where to spawn the ghost.
            ghost_rgba: Colour to recolour it to.
            suffix: Appended to every ghost body/joint name.
            trans_joint: Root translation joint, ``"free"`` or ``"slide"``.
            inplace: Edit the env's own spec instead of a copy.

        Returns:
            ``(spec, compiled_model)`` unless ``inplace``, in which case None.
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
        """Compile the spec into ``mj_model`` / ``mjx_model``, unless already done."""
        if not self._compiled or forced:
            self._spec.option.noslip_iterations = self.get_param("noslip_iterations")
            self._spec.option.timestep = self.get_param("sim_dt")
            # Room to render at higher resolutions offscreen.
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
        """Sum of the reward terms named in ``config.reward_terms``."""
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
        """True if any criterion in ``config.termination_criteria`` fired.

        Also logs a ``terminations/<name>`` metric per criterion, plus
        ``terminations/any``.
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
        if self._overflow_trunc:
            # The wrapper ends the episode on its first overflow, so the episode sum is
            # a 0/1 "cut short by an overflow" flag.
            metrics["overflow/truncated"] = jp.astype(info["overflow"], float)
        return any_terminated

    def _buffer_overflow(self, data: mjx.Data) -> jax.Array:
        """True if the last physics call dropped constraint rows or contacts.

        MuJoCo-Warp doesn't raise on a full buffer: it drops the excess and lets the
        counter run past the cap, which is what this compares. Under RK4 it sees the
        last stage only; the stages share one sim_dt, so their contact sets match.
        """
        imp = data._impl
        pool = jp.maximum(jp.max(imp.nacon), jp.max(imp.ncollision)) > imp.naconmax
        return jp.logical_or(jp.any(imp.nefc > imp.njmax), pool)

    def _physics_step(
        self, data: mjx.Data, action: jax.Array, n_steps: int, info: dict
    ) -> mjx.Data:
        """``mjx_env.step``; with ``overflow_truncation`` also sets ``info["overflow"]``
        to `_buffer_overflow` OR-ed over the substeps (the counters reset every one)."""
        if not self._overflow_trunc:
            return mjx_env.step(self.mjx_model, data, action, n_steps)

        def substep(carry, _):
            d, overflow = carry
            d = mjx.step(self.mjx_model, d.replace(ctrl=action))
            return (d, jp.logical_or(overflow, self._buffer_overflow(d))), None

        (data, info["overflow"]), _ = jax.lax.scan(
            substep, (data, jp.asarray(False)), (), n_steps
        )
        return data

    def _record_overflow(self, data: mjx.Data, info: dict) -> None:
        """Reset's ``info["overflow"]`` (logged only: the wrapper acts on steps)."""
        if self._overflow_trunc:
            info["overflow"] = self._buffer_overflow(data)

    def _get_body(self, data: mjx.Data, body: str) -> mjx.Data:
        """Bound body view (``xpos``, ``xquat``, ...) by *unsuffixed* name."""
        return data.bind(self.mjx_model, self._spec.body(f"{body}{self.suffix}"))

    def _get_body_pos(self, data: mjx.Data, body: str) -> jp.ndarray:
        """Global ``(x, y, z)`` of one of the walker's bodies, by unsuffixed name."""
        return self._get_body(data, body).xpos

    def _set_root(
        self,
        data: mjx.Data,
        pos: Sequence[float] | jp.ndarray = (0.0, 0.0, 0.0),
        rot: float | jp.ndarray = 0.0,
    ) -> mjx.Data:
        """Place the walker's root at world ``pos`` with planar heading ``rot`` (rad).

        Writes the ``rootx``/``rooty``/``rootz`` slides and the ``free_body_rot`` hinge
        that :meth:`add_worm` adds for ``trans_joint="slide"``, so it raises (via
        :meth:`_joint_qadr`) on a walker built with ``trans_joint="free"``. Ends in
        ``mjx.forward``, which is required after ``mjx.make_data`` regardless -- that
        does not populate ``xpos``/``xmat``.
        """
        qpos = data.qpos
        for name, value in zip(
            ("rootx", "rooty", "rootz", "free_body_rot"), (*pos, rot)
        ):
            qpos = qpos.at[self._joint_qadr(name)].set(value)
        return mjx.forward(self.mjx_model, data.replace(qpos=qpos))

    def _joint_qadr(self, joint: str) -> int:
        """Cached ``data.qpos`` index of one of the walker's joints, unsuffixed name.

        Static model data, so it is resolved once per joint and reused -- reset() paths
        call this under trace. Raises ValueError if the joint is not in the model.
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
        """Global position of the root body."""
        return self.root_body(data).xpos

    def _get_root_quat(self, data: mjx.Data) -> jp.ndarray:
        """Root body orientation as a ``(w, x, y, z)`` quaternion."""
        return self.root_body(data).xquat

    def _get_appendages_pos(
        self, data: mjx.Data, flatten: bool = True
    ) -> jp.ndarray | dict[str, jp.ndarray]:
        """End-effector positions in the root frame, ravelled if ``flatten``."""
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
    ) -> dict[str, jp.ndarray] | jp.ndarray:
        """Global positions of every body in ``body_names``, ravelled if ``flatten``."""
        bodies_pos = collections.OrderedDict()
        for body_name in self.body_names:
            bodies_pos[body_name] = self._get_body_pos(data, body_name)
        if flatten:
            bodies_pos, _ = jax.flatten_util.ravel_pytree(bodies_pos)
        return bodies_pos

    def _get_joint_angles(
        self, data: mjx.Data, flatten: bool = True
    ) -> jp.ndarray | dict[str, jp.ndarray]:
        """Joint angles, ravelled if ``flatten``."""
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
    ) -> jp.ndarray | dict[str, jp.ndarray]:
        """Joint angular velocities, ravelled if ``flatten``."""
        joint_ang_vels = collections.OrderedDict()
        for joint_name in self.joint_names:
            joint_ang_vels[joint_name] = data.bind(
                self.mjx_model, self.spec.joint(f"{joint_name}{self.suffix}")
            ).qvel
        if flatten:
            joint_ang_vels, _ = jax.flatten_util.ravel_pytree(joint_ang_vels)
        return joint_ang_vels

    def _get_actuator_ctrl(self, data: mjx.Data) -> jp.ndarray:
        """Actuator forces."""
        return data.qfrc_actuator

    def _get_body_height(self, data: mjx.Data) -> jp.ndarray:
        """Height (z) of the root body."""
        return self._get_root_pos(data)[2]

    def _get_world_zaxis(self, data: mjx.Data) -> jp.ndarray:
        """World z-axis expressed in the root body frame."""
        return self.root_body(data).xmat.flatten()[6:]

    def _get_proprioception(
        self,
        data: mjx.Data,
        info: Mapping[str, Any],
        filter_keys: list[str] = [],
        flatten: bool = True,
    ) -> jp.ndarray | dict[str, Any]:
        """Proprioceptive observation block, ravelled if ``flatten``.

        ``filter_keys`` drops components by name from the assembled dict.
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
    ) -> jp.ndarray | dict[str, jp.ndarray]:
        """Accelerometer / velocimeter / gyro readings, ravelled if ``flatten``."""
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
        """Touch readings, one per ``touch_sensor_names``, empty if the walker has none.

        Ravelled rather than stacked, so it concatenates into an observation vector.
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
        """World origin expressed in the torso frame."""
        torso = self.root_body(data)
        torso_frame = torso.xmat
        torso_pos = torso.xpos
        return jp.dot(-torso_pos, torso_frame)

    def _get_egocentric_camera(self, data: mjx.Data) -> None:
        """Not implemented."""
        raise NotImplementedError(
            "Egocentric camera is not implemented for this environment."
        )

    def root_body(self, data: mjx.Data) -> mjx.Data:
        """The walker's root body (``config.root_body``)."""
        # TODO: Double-check which body should be considered the root (walker or torso)
        return self._get_body(data, self.root_name)

    def gyro(self, data: mjx.Data) -> jp.ndarray:
        """Gyro sensor reading."""
        return data.bind(
            self.mjx_model, self._spec.sensor(f"gyro{self._suffix}")
        ).sensordata

    def accelerometer(self, data: mjx.Data) -> jp.ndarray:
        """Accelerometer sensor reading."""
        return data.bind(
            self.mjx_model, self._spec.sensor(f"accelerometer{self._suffix}")
        ).sensordata

    def velocimeter(self, data: mjx.Data) -> jp.ndarray:
        """Velocimeter sensor reading."""
        return data.bind(
            self.mjx_model, self._spec.sensor(f"velocimeter{self._suffix}")
        ).sensordata

    def subtree_linvel(self, data: mjx.Data, body_name: str = None) -> jp.ndarray:
        """Subtree linear velocity: of ``body_name`` if given, else from the sensor."""
        if body_name is not None:
            return self._get_body(data, body_name).subtree_linvel

        return data.bind(
            self.mjx_model, self._spec.sensor(f"subtreelinvel{self._suffix}")
        ).sensordata

    def save_spec(self, path: str, return_str: bool = False) -> str | None:
        """Write the spec to ``path`` as XML, returning it too if ``return_str``."""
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
        """The default render camera."""
        return self._default_render_camera

    @default_render_camera.setter
    def default_render_camera(self, default_render_camera: str) -> None:
        """Sets the default render camera."""
        if default_render_camera not in self.camera_names:
            raise ValueError(
                f"Camera {default_render_camera} not found in available cameras: {self.camera_names}! (Hint: did you forget the suffix?)"
            )
        self._default_render_camera = default_render_camera

    @property
    def registry(self) -> RewardRegistry:
        """The reward registry."""
        return self._registry

    @registry.setter
    def registry(self, registry: RewardRegistry) -> None:
        """Sets the reward registry."""
        self._registry = registry

    @property
    def max_reward(self) -> float:
        """The maximum reward."""
        return self._max_reward

    @max_reward.setter
    def max_reward(self, max_reward: float) -> None:
        """Sets the maximum reward."""
        self._max_reward = max_reward

    @property
    def rewards(self) -> dict[str, Any]:
        """The reward terms."""
        return self.registry.rewards

    @property
    def costs(self) -> dict[str, Any]:
        """The cost terms."""
        return self.registry.costs

    @property
    def terminations(self) -> dict[str, Any]:
        """The termination terms."""
        return self.registry.terminations

    @property
    def action_size(self) -> int:
        """Number of actuated degrees of freedom."""
        return self._mjx_model.nu

    @property
    def xml_path(self) -> str:
        """Path to the walker XML file."""
        return self._walker_xml_path

    @property
    def walker_xml_path(self) -> str:
        """Path to the walker XML file."""
        return self._walker_xml_path

    @property
    def arena_xml_path(self) -> str:
        """Path to the arena XML file."""
        return self._arena_xml_path

    @property
    def ctrl_dt(self) -> float:
        """The control time step."""
        return self._config.ctrl_dt

    @property
    def sim_dt(self) -> float:
        """The simulation time step."""
        return self._config.sim_dt

    @property
    def mj_model(self) -> mujoco.MjModel:
        """Compiled MuJoCo model."""
        return self._mj_model

    @property
    def mjx_model(self) -> mjx.Model:
        """MuJoCo XLA (JAX) model."""
        return self._mjx_model

    @property
    def spec(self) -> mujoco.MjSpec:
        """The MuJoCo specification."""
        return self._spec

    @property
    def is_compiled(self) -> bool:
        """Whether the model has been compiled."""
        return self._compiled

    @property
    def suffix(self) -> str:
        """The suffix used for body/joint names."""
        return getattr(self, "_suffix", "")

    @property
    def n_worms(self) -> int:
        """Number of worms in the arena."""
        return self._n_worms

    @property
    def config(self) -> Any:
        """The environment configuration."""
        return self._config

    @property
    def root_name(self) -> str:
        """The root body name."""
        return self.config.get("root_body", consts.ROOT)

    @property
    def joint_names(self) -> list[str]:
        """Joint names from the config."""
        return self.config.get("joints", consts.JOINTS)

    @property
    def body_names(self) -> list[str]:
        """Body names from the config."""
        return self.config.get("bodies", consts.BODIES)

    @property
    def end_eff_names(self) -> list[str]:
        """End-effector names from the config."""
        return self.config.get("end_effectors", consts.END_EFFECTORS)

    @property
    def touch_sensor_names(self) -> list[str]:
        """Touch sensor names from the config."""
        return self.config.get("touch_sensors", consts.TOUCH_SENSORS)

    @property
    def sensor_names(self) -> list[str]:
        """Sensor names from the config."""
        return self.config.get("sensors", consts.SENSORS)

    @property
    def n_bodies(self) -> int:
        """Number of bodies."""
        return len(self.body_names)

    @property
    def n_joints(self) -> int:
        """Number of joints."""
        return len(self.joint_names)

    @property
    def n_end_effectors(self) -> int:
        """Number of end effectors."""
        return len(self.end_eff_names)

    @property
    def camera_names(self) -> list[str]:
        """Camera names defined in the spec."""
        return [c.name for c in self.spec.cameras]

    def get_param(self, key: str) -> Any:
        """Config value for ``key``, falling back to :data:`BASE_CONFIG`."""
        return self.config.get(key, BASE_CONFIG.get(key))
