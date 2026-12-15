from __future__ import annotations

from typing import Sequence

import numpy as np

from dex_cap_rl.robots.base import Robot
from dex_cap_rl.sim.mujoco_sim import MujocoSim


class ControlAPI:
    """Low-level control API exposed to generated programs.

    This wraps a Robot + MujocoSim. It is designed to be adaptable to
    different robots by swapping the Robot implementation.

    Capabilities:
      - Direct joint control (per-joint or batch)
      - Fingertip IK control (dexterous hands)
      - End-effector IK + gripper control (arms)
      - Simulation stepping
    """

    def __init__(self, sim: MujocoSim, robot: Robot):
        self.sim = sim
        self.robot = robot

    # --- introspection ---

    def get_joint_names(self) -> list[str]:
        return list(self.robot.joint_names)

    def get_finger_names(self) -> list[str]:
        return self.robot.finger_names()

    def get_end_effector_names(self) -> list[str]:
        return self.robot.end_effector_names()

    # --- direct joint control ---

    def get_joint_positions(self) -> dict[str, float]:
        return self.robot.get_joint_positions()

    def get_joint_position(self, name: str) -> float:
        positions = self.robot.get_joint_positions()
        if name not in positions:
            raise KeyError(f"Unknown joint '{name}'. Available: {self.get_joint_names()}")
        return float(positions[name])

    def set_joint_position(self, name: str, value: float) -> None:
        self.robot.set_joint_positions({name: float(value)})

    def set_joint_positions(self, positions: dict[str, float]) -> None:
        self.robot.set_joint_positions({k: float(v) for k, v in positions.items()})

    # --- fingertip / IK control (hands) ---

    def get_fingertip_position(self, finger: str) -> list[float]:
        pos = self.robot.get_fingertip_position(finger)
        return [float(x) for x in pos]

    def move_fingertip(self, finger: str, target_pos: Sequence[float], steps: int = 20) -> None:
        """Move a fingertip toward an xyz target using the robot's IK solver."""
        self.robot.move_fingertip_ik(finger=finger, target_pos=target_pos, steps=steps)

    # --- end-effector / gripper control (arms) ---

    def get_end_effector_position(self, name: str = "gripper") -> list[float]:
        return [float(x) for x in self.robot.get_end_effector_position(name)]

    def move_end_effector(
        self,
        name: str = "gripper",
        target_pos: Sequence[float] = (0, 0, 0),
        steps: int = 30,
        target_quat_wxyz: Sequence[float] | None = None,
    ) -> None:
        """Move an end effector toward an xyz target using the robot's IK solver.

        If target_quat_wxyz is omitted, the robot preserves its current
        orientation to avoid unnatural drift during position-only moves.
        """
        # Pass orientation through when the robot supports it.
        try:
            self.robot.move_end_effector_ik(
                name=name,
                target_pos=target_pos,
                steps=steps,
                target_quat_wxyz=target_quat_wxyz,
            )
        except TypeError:
            self.robot.move_end_effector_ik(name=name, target_pos=target_pos, steps=steps)

    def set_gripper(self, value: float) -> None:
        """Set gripper opening (0=closed, 1=open)."""
        self.robot.set_gripper(value)

    def get_gripper_state(self) -> dict[str, float]:
        return self.robot.get_gripper_state()

    # --- simulation ---

    def step(self, n: int = 1) -> None:
        """Advance the simulator by n physics steps."""
        self.sim.step(n)

    def hold(self, steps: int = 50) -> None:
        """Hold current control targets for a number of steps."""
        self.sim.step(steps)

    def get_time(self) -> float:
        return self.sim.time
