"""Strict 50 Hz references, independent of the model serving implementation."""

import numpy as np
from . import PROFILES, REPLAN, ROWS


def validate(value, robot, rows):
    ref = np.asarray(value, dtype=np.float32)
    width = 65 + 2 * PROFILES[robot][2]
    if ref.shape != (rows, width) or not np.isfinite(ref).all():
        raise ValueError(f"{robot} requires finite reference[{rows},{width}], got {ref.shape}")
    if np.any(np.abs(np.linalg.norm(ref[:, 61:65], axis=1) - 1) > 0.1):
        raise ValueError("HoloMotion root quaternions must be normalized wxyz")
    return ref


class ReferenceDriver:
    replan_steps = REPLAN

    def __init__(self, client, robot):
        self.client = client
        self.robot = robot
        self.reset()

    def reset(self):
        self.index = 0
        self.chunk = None

    def step(self, observation):
        if (
            isinstance(self.client, LocalReference)
            and self.client.data is not None
            and self.index >= len(self.client.data)
        ):
            raise ValueError("Reference exhausted. Reduce --max-steps to the recorded length.")
        i = self.index % REPLAN
        if i == 0:
            action = self.client.get_action(observation)
            keys = [k for k in ("reference", "action.reference") if k in action]
            if len(keys) != 1:
                raise ValueError("Expected one HoloMotion reference chunk")
            self.chunk = validate(action[keys[0]], self.robot, 50)
        result = dict(
            reference_window=self.chunk[i : i + ROWS].copy(), reference_step=self.index, reference_new_chunk=i == 0
        )
        self.index += 1
        return result

    def close(self):
        if hasattr(self.client, "close"):
            self.client.close()


class LocalReference:
    """Fixed pose for smoke tests, or an explicit 50 Hz full reference for offline inference."""

    def __init__(self, robot, path=None):
        self.robot = robot
        self.data = None
        if path:
            data = np.load(path, allow_pickle=False)
            if not len(data):
                raise ValueError("Empty reference")
            self.data = validate(data, robot, len(data))
        self.reset()

    def reset(self):
        self.start = 0
        self.pose = None

    def get_action(self, obs):
        if self.data is None:
            if self.pose is None:
                q = np.asarray(obs["state"]["joints"]).reshape(-1)
                pose = np.asarray(obs["state"]["base_pose"]).reshape(-1)
                self.pose = np.tile(np.r_[q[:29], np.zeros(29), pose, q[29:]], (50, 1))
            return {"reference": self.pose}
        if self.start >= len(self.data):
            raise ValueError("Reference exhausted. Reduce --max-steps to the recorded length.")
        rows = self.data[np.minimum(np.arange(self.start, self.start + 50), len(self.data) - 1)]
        self.start += REPLAN
        return {"reference": rows}
