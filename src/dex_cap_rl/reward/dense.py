from __future__ import annotations

import math
from typing import Any

import numpy as np


def wrap_angle(angle: float) -> float:
    """Wrap angle to [-pi, pi]."""
    return (angle + math.pi) % (2 * math.pi) - math.pi


def inhand_cube_reorientation_reward(
    *,
    yaw: float,
    target_yaw: float,
    initial_yaw: float,
    cube_pos: np.ndarray,
    success_threshold_deg: float = 10.0,
) -> tuple[float, dict[str, Any]]:
    """Dense reward for in-hand cube yaw reorientation.

    Components:
    - progress toward target yaw (main signal)
    - closeness shaping
    - success bonus
    - drop penalty
    - position penalty (cube drifts away from hand)
    """
    err = abs(wrap_angle(target_yaw - yaw))
    initial_err = abs(wrap_angle(target_yaw - initial_yaw))
    progress = (initial_err - err) / (initial_err + 1e-8)

    progress_reward = float(np.clip(progress, -1.0, 1.5))
    closeness = float(math.exp(-2.0 * err))

    success = err < math.radians(success_threshold_deg)
    success_bonus = 1.0 if success else 0.0

    dropped = bool(cube_pos[2] < 0.05)
    drop_penalty = -1.0 if dropped else 0.0

    center = np.array([0.0, 0.0, 0.10])
    dist = float(np.linalg.norm(cube_pos - center))
    position_penalty = -0.5 * max(0.0, dist - 0.08)

    reward = (
        1.0 * progress_reward
        + 0.5 * closeness
        + 1.0 * success_bonus
        + drop_penalty
        + position_penalty
    )

    info = {
        "yaw_rad": float(yaw),
        "yaw_deg": float(math.degrees(yaw)),
        "target_yaw_rad": float(target_yaw),
        "target_yaw_deg": float(math.degrees(target_yaw)),
        "yaw_error_rad": float(err),
        "yaw_error_deg": float(math.degrees(err)),
        "initial_yaw_error_deg": float(math.degrees(initial_err)),
        "progress": float(progress),
        "dropped": dropped,
        "cube_pos": [float(x) for x in cube_pos],
        "success": success,
    }
    return float(reward), info
