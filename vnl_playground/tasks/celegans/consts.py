"""Defines C. elegans environment constants.

This module contains path definitions and configuration constants used
throughout the C. elegans simulation environment.
"""

from etils import epath

CELEGANS_PATH: epath.Path = epath.Path(__file__).parent

CELEGANS_XML_PATH: epath.Path = CELEGANS_PATH / "xmls" / "celegans.xml"
CELEGANS_TOUCH_XML_PATH: epath.Path = CELEGANS_PATH / "xmls" / "celegans_touch.xml"
ARENA_XML_PATH: epath.Path = CELEGANS_PATH / "xmls" / "arena.xml"
WHITE_ARENA_XML_PATH: epath.Path = CELEGANS_PATH / "xmls" / "white_arena.xml"
REFERENCE_H5_PATH: epath.Path = CELEGANS_PATH / "reference_data" / "reference.h5"

ROOT: str = "torso13_body"
END_EFFECTORS: list[str] = [
    "torso1_body",
    "torso25_body",
]
# Touch sensor sets defined in the walker XMLs; pass one (or a concatenation) as
# ``touch_sensors``. Figures are measured against ground-truth contact over
# muscle-driven wall presses at five approach angles.

# Per-side capsule sites (0.5r off the axis, radius 1.05r) that also see the floor, so
# each carries a tonic substrate load and rises ~2.3x when its own side meets something.
LATERAL_TOUCH_SENSORS: list[str] = [f"touch{i}_l" for i in range(1, 26)] + [
    f"touch{i}_r" for i in range(1, 26)
]

# Thin coaxial sites (radius 0.5r) that miss the floor: 99.5% precision but 38% recall,
# i.e. a hard-hit channel rather than a contact detector. Baseline-free. Defined only in
# CELEGANS_TOUCH_XML_PATH -- every sensor in a model is evaluated every physics step
# whether the obs reads it or not, and under the mjx jax backend that costs
# O(sites x contacts). Point walker_xml_path at the touch model to use these.
CORE_TOUCH_SENSORS: list[str] = [f"touch{i}_core" for i in range(1, 26)]

# Body-tip spheres: the head-on / tail-first channel, ~30000x higher when that tip loads.
END_TOUCH_SENSORS: list[str] = ["touch_head", "touch_tail"]

# Default set; add CORE_TOUCH_SENSORS for the high-precision deep-hit channel too.
TOUCH_SENSORS = LATERAL_TOUCH_SENSORS + END_TOUCH_SENSORS

BODIES: list[str] = [
    "torso1_body",
    "torso2_body",
    "torso3_body",
    "torso4_body",
    "torso5_body",
    "torso6_body",
    "torso7_body",
    "torso8_body",
    "torso9_body",
    "torso10_body",
    "torso11_body",
    "torso12_body",
    "torso13_body",
    "torso14_body",
    "torso15_body",
    "torso16_body",
    "torso17_body",
    "torso18_body",
    "torso19_body",
    "torso20_body",
    "torso21_body",
    "torso22_body",
    "torso23_body",
    "torso24_body",
    "torso25_body",
]
JOINTS: list[str] = [
    "free_body_rot",
    "motor1_rot",
    "motor2_rot",
    "rot4",
    "rot5",
    "rot6",
    "rot7",
    "rot8",
    "rot9",
    "rot10",
    "rot11",
    "rot12",
    "rot13",
    "rot14",
    "rot15",
    "rot16",
    "rot17",
    "rot18",
    "rot19",
    "rot20",
    "rot21",
    "rot22",
    "rot23",
    "rot24",
    "rot25",
]
SENSORS: list[str] = ["accelerometer", "gyro", "velocimeter"]
