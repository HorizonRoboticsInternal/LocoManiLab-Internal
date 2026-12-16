"""HoloMotion v2 simulation support. No model imports at CLI startup."""

from pathlib import Path

BACKEND = "holomotion_v2"
DEX3 = "G1FloatingBody"
REVO2 = "G1Revo2"
PROFILES = {
    DEX3: ("g1_dex3", "g1", 7),
    REVO2: ("g1_revo2_rot0", "g1_revo2", 11),
}
ROWS = 6
REPLAN = 16
P1W = {
    "left": ("-0.029 -0.0075 0.088", "-0.4090088 -0.3442474 0.4420461 0.7202783"),
    "right": ("-0.029 0.0075 0.088", "0.7202783 0.4420461 -0.3442474 -0.4090088"),
}


def description(robot):
    return Path(__file__).with_name(PROFILES[robot][0] + ".urdf")


def check_manifest(config):
    """Structural preflight. Resource hashes are verified by the simulation worker."""
    if not isinstance(config, dict) or config.get("controller") != BACKEND or config.get("link_mode") != "WholeBody-14":
        raise ValueError("HoloMotion v2 requires a WholeBody-14 manifest")
    digests = config.get("sha256")
    for key in ("model", "urdf"):
        if not isinstance(config.get(key), str) or not config[key]:
            raise ValueError(f"Missing HoloMotion v2 {key} path")
        value = digests.get(key) if isinstance(digests, dict) else None
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError(f"Expected sha256.{key} in HoloMotion v2 manifest")
