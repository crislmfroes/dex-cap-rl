from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np


class Robot(ABC):
    """Abstract robot interface.

    Concrete robots expose joint control and (optionally) end-effector/fingertip
    IK control. The control API layer wraps a Robot + Sim to provide the
    primitives that generated programs call.
    """

    name: str
    joint_names: list[str]

    @abstractmethod
    def get_joint_positions(self) -> dict[str, float]:
        ...

    @abstractmethod
    def set_joint_positions(self, positions: dict[str, float]) -> None:
        """Set desired joint positions (position-control actuators)."""
        ...

    # --- fingertip-style interface (used by dexterous hands) ---

    def finger_names(self) -> list[str]:
        return []

    def get_fingertip_position(self, finger: str) -> np.ndarray:
        raise NotImplementedError(f"Robot '{self.name}' does not expose fingertip control")

    def move_fingertip_ik(self, finger: str, target_pos: Sequence[float], steps: int = 20) -> None:
        raise NotImplementedError(f"Robot '{self.name}' does not expose fingertip IK")

    # --- end-effector interface (used by arms/grippers) ---

    def end_effector_names(self) -> list[str]:
        return []

    def get_end_effector_position(self, name: str = "ee") -> np.ndarray:
        raise NotImplementedError(f"Robot '{self.name}' does not expose end-effector control")

    def move_end_effector_ik(self, name: str, target_pos: Sequence[float], steps: int = 30, target_quat_wxyz: Sequence[float] | None = None) -> None:
        raise NotImplementedError(f"Robot '{self.name}' does not expose end-effector IK")

    def set_gripper(self, value: float) -> None:
        """Set gripper opening (robot-specific scale)."""
        raise NotImplementedError(f"Robot '{self.name}' does not have a gripper")

    def get_gripper_state(self) -> dict[str, float]:
        return {}
