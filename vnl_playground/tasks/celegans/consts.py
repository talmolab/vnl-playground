"""Defines C. elegans environment constants.

This module contains path definitions and configuration constants used
throughout the C. elegans simulation environment.
"""

from typing import List

from etils import epath

CELEGANS_PATH: epath.Path = epath.Path(__file__).parent

CELEGANS_XML_PATH: epath.Path = CELEGANS_PATH / "xmls" / "celegans.xml"
CELEGANS_TOUCH_XML_PATH: epath.Path = CELEGANS_PATH / "xmls" / "celegans_touch.xml"
ARENA_XML_PATH: epath.Path = CELEGANS_PATH / "xmls" / "arena.xml"
WHITE_ARENA_XML_PATH: epath.Path = CELEGANS_PATH / "xmls" / "white_arena.xml"
REFERENCE_H5_PATH: epath.Path = CELEGANS_PATH / "reference_data" / "reference.h5"

ROOT: str = "torso13_body"
END_EFFECTORS: List[str] = [
    "torso1_body",
    "torso25_body",
]
# Touch sensor sets defined in the walker XMLs; pass one (or a concatenation) as
# ``touch_sensors``. Figures below are measured per control step against ground-truth
# contact over muscle-driven wall presses at five approach angles.

# Lateralized body touch: one capsule site per side of each segment, offset 0.5r from
# the axis with radius 1.05r. That window takes the floor contact point (at -0.9r) while
# missing the opposite flank (1.5r away), so every sensor carries a tonic substrate load
# and rises when its own side meets something.
#
# Baseline median 1.6e-4, rising to 3.3e-4 on the touching side (2.3x); 56% of contact
# steps clear twice baseline and no free step does; the same-side rise is ~2.3x the
# opposite side's. That residual is real geometry -- a head-on hit, or a bend putting
# both flanks on the wall, lifts both.
#
# A narrower 0.9r site excluding the floor instead gives a 51x spike but reads exactly
# zero 96% of the time, and its exclusion fails on the thin head capsule. Separability
# works out about the same either way.
LATERAL_TOUCH_SENSORS: List[str] = [f"touch{i}_l" for i in range(1, 26)] + [
    f"touch{i}_r" for i in range(1, 26)
]

# Thin coaxial sites (radius 0.5r about the body axis), sized to see obstacle contacts
# and not the floor: 38% recall, 99.5% precision, +0.88 correlation with contact force.
# Nearly never wrong, but silent through 62% of the steps spent against a wall, since a
# light contact's point sits on the capsule surface rather than near the axis. A "hard
# hit" channel rather than a detector, and baseline-free.
CORE_TOUCH_SENSORS: List[str] = [f"touch{i}_core" for i in range(1, 26)]

# Body-tip spheres: the head-on and tail-first channel. They fire on few contacts
# overall, which is the point -- the head tip reads ~30000x higher on the steps the head
# segment is loaded than on any other.
END_TOUCH_SENSORS: List[str] = ["touch_head", "touch_tail"]

# The default: lateralized flanks plus the two tips (left / right / head-on / tail).
# Add CORE_TOUCH_SENSORS alongside for the high-precision deep-hit channel.
TOUCH_SENSORS = LATERAL_TOUCH_SENSORS + END_TOUCH_SENSORS

BODIES: List[str] = [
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
JOINTS: List[str] = [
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
SENSORS: List[str] = ["accelerometer", "gyro", "velocimeter"]
