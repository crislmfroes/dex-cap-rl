from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from dex_cap_rl.sim.mujoco_sim import MujocoSim


@dataclass(frozen=True)
class ObjectSpec:
    """A logical object exposed to generated programs.

    Attributes:
        name: Canonical name used by programs (e.g. ``cube_red``).
        body: MuJoCo body name backing the object (e.g. ``cubeA_main``).
        prompt: Text prompt used by SAM3 (e.g. ``red cube``).
        aliases: Extra names that resolve to this object (e.g. ``cubea``).
    """

    name: str
    body: str | None
    prompt: str
    aliases: tuple[str, ...] = ()


def _quat_to_yaw(quat_wxyz: np.ndarray) -> float:
    """Extract yaw (rotation around Z axis) from a wxyz quaternion.

    Returns yaw in radians in [-pi, pi].
    """
    w, x, y, z = [float(v) for v in quat_wxyz]
    # yaw (z-axis rotation)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


class PerceptionAPI:
    """Simulated perception API.

    This simulates a SAM3 + depth-lifting pipeline by reading ground-truth
    state from the simulator. The interface is intentionally shaped like a
    real perception output so the generated programs transfer to real sensors
    later.

    Exposed methods (available to generated programs):
      - get_object_position(name) -> [x, y, z]
      - get_object_yaw(name) -> yaw_radians
      - get_object_pose(name) -> {"position": [x,y,z], "yaw": float, "quat_wxyz": [w,x,y,z]}
      - list_objects() -> list of known object names
    """

    def __init__(
        self,
        sim: MujocoSim,
        object_bodies: dict[str, str] | None = None,
        *,
        to_base: Callable[[np.ndarray], np.ndarray] | None = None,
    ):
        self.sim = sim
        # logical name -> mujoco body name
        self.object_bodies = object_bodies or {"cube": "cube"}
        # Optional world -> robot-base transform. Robosuite environments pass
        # this so program-visible positions match the IK target frame.
        self._to_base = to_base

    def list_objects(self) -> list[str]:
        return sorted(self.object_bodies.keys())

    def _resolve_body(self, name: str) -> str:
        if name in self.object_bodies:
            return self.object_bodies[name]
        # allow passing the body name directly
        return name

    def _base_point(self, pos: np.ndarray) -> np.ndarray:
        if self._to_base is None:
            return np.asarray(pos, dtype=float).reshape(3)
        return np.asarray(self._to_base(np.asarray(pos, dtype=float).reshape(1, 3)), dtype=float).reshape(3)

    def get_object_position(self, name: str = "cube") -> list[float]:
        body = self._resolve_body(name)
        pos = self._base_point(self.sim.body_pos(body))
        return [float(x) for x in pos]

    def get_object_yaw(self, name: str = "cube") -> float:
        body = self._resolve_body(name)
        quat = self.sim.body_quat(body)
        return float(_quat_to_yaw(quat))

    def get_object_pose(self, name: str = "cube") -> dict[str, Any]:
        body = self._resolve_body(name)
        pos = self._base_point(self.sim.body_pos(body))
        quat = self.sim.body_quat(body)
        return {
            "position": [float(x) for x in pos],
            "yaw": float(_quat_to_yaw(quat)),
            "quat_wxyz": [float(x) for x in quat],
        }
