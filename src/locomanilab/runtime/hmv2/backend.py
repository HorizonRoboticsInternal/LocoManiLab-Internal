"""Simulator-only HoloMotion v2 backend for the pinned G1 bridge."""

import hashlib
from pathlib import Path

import numpy as np
import yaml
from g1_bridge.backends.base import BackendResources
from g1_bridge.backends.holomotion_v14 import HolomotionV14Backend
from g1_bridge.g1_runtime import G1_JOINT_NAMES

from . import check_manifest, BACKEND, DEX3, REVO2, PROFILES, REPLAN, ROWS
from . import policy as v2
from .driver import validate


class Tracking:
    def __init__(self, manifest, inference):
        manifest = Path(manifest).resolve()
        cfg = yaml.safe_load(manifest.read_text())
        check_manifest(cfg)
        if inference not in ("onnx-cpu", "onnx-gpu"):
            raise ValueError("Choose onnx-cpu or onnx-gpu")
        paths = {}
        for key in ("model", "urdf"):
            paths[key] = manifest.parent / cfg[key]
            digest = hashlib.sha256()
            with paths[key].open("rb") as f:
                for block in iter(lambda: f.read(4 << 20), b""):
                    digest.update(block)
            if digest.hexdigest() != cfg["sha256"][key]:
                raise ValueError(f"HoloMotion v2 {key} SHA256 mismatch")
        gpu = inference == "onnx-gpu"
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if gpu else ["CPUExecutionProvider"]
        self.policy = v2.HMV2Policy(str(paths["model"]), str(paths["urdf"]), providers=providers)
        if self.policy.sess.get_providers()[0] != providers[0]:
            raise RuntimeError(f"Requested ONNX provider {providers[0]} is unavailable")
        self.joint_names = tuple(self.policy.joint_names)
        if self.policy.obs_dim != 1448 or self.joint_names != tuple(G1_JOINT_NAMES):
            raise ValueError("Expected model_10000 with 1448 inputs and the G1 body order")
        self.default_dof_angles = self.policy.default.copy()
        self.identity = {k: cfg["sha256"][k] for k in paths}
        print(f"[holomotion_v2] {providers[0]} WholeBody-14 obs=1448 model={self.identity['model']}", flush=True)
        self.reset()

    def reset(self):
        self.policy.reset()
        self.alignment = None
        self.steps = 0

    def step(self, q, dq, quat, gyro, now, window=None, new_chunk=False):
        p = self.policy
        if window is None:
            return p.default.copy(), p.kp.copy(), p.kd.copy()
        if self.alignment is None:
            self.alignment = v2.yaw_quat(v2.yaw_of(v2.q_norm(quat)) - v2.yaw_of(v2.q_norm(window[0, 61:65])))
        ref = np.concatenate((window[:, 58:65], window[:, :29]), axis=1)
        target, _, _, _ = p.step(q, dq, quat, gyro, ref, self.alignment)
        if not np.isfinite(target).all():
            raise FloatingPointError("Nonfinite HoloMotion v2 targets")
        self.steps += 1
        return target, p.kp, p.kd


class HoloMotionV2(HolomotionV14Backend):
    """Reuse the bridge's G1 mappings and clock, without loading any v1.4 tracking policies."""

    name = BACKEND
    POLICY_CONFIGS = {}

    def build_tracking(self, cfg, policy_config_path, inference_backend):
        return BackendResources(tracking=Tracking(policy_config_path, inference_backend), io=None)

    def vla_step(self, ctx, tick, action):
        window = validate(action["reference_window"], self.robot, ROWS)
        step = action["reference_step"]
        new = action["reference_new_chunk"]
        if step != self._last_step + 1 or new != (step % REPLAN == 0):
            raise ValueError("Expected sequential HoloMotion v2 ticks with replanning every 16 steps")
        result = self._run(ctx, tick, window, new)
        self._last_step = step
        self._reference = window[0].copy()
        return result

    def vla_hand_targets(self, action):
        row = validate(action["reference_window"], self.robot, ROWS)[0]
        split = 65 + PROFILES[self.robot][2]
        return row[65:split].copy(), row[split:].copy()


class Dex3(HoloMotionV2):
    robot = DEX3
    vla_action_space = "holomotion_v2_dex3_6x79"


class Revo2(HoloMotionV2):
    robot = REVO2
    vla_action_space = "holomotion_v2_revo2_6x87"


def register(robot):
    from g1_bridge import backends

    cls = {DEX3: Dex3, REVO2: Revo2}[robot]
    target = f"{__name__}:{cls.__name__}"
    existing = backends._BACKEND_MODULES.setdefault(BACKEND, target)
    if existing != target:
        raise ValueError("Choose one HoloMotion v2 robot per simulation process")
