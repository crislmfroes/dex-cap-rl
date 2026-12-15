from __future__ import annotations

from typing import Sequence

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from dex_cap_rl.robots.base import Robot
from dex_cap_rl.sim.mujoco_sim import MujocoSim


class PandaArm(Robot):
    """Franka Emika Panda (menagerie) robot adapter.

    Exposes:
    - direct joint control for arm joints (joint1..joint7)
    - gripper control via actuator8 (0=closed, 255=open in menagerie convention)
    - end-effector position IK using the hand body
    """

    name = "franka_panda"

    def __init__(self, sim: MujocoSim, ee_body: str = "hand"):
        self.sim = sim
        self.ee_body = ee_body
        self.arm_joint_names = [f"joint{i}" for i in range(1, 8)]
        self.gripper_joint_names = ["finger_joint1", "finger_joint2"]
        self.joint_names = self.arm_joint_names + self.gripper_joint_names
        self._actuator_for_joint = {f"joint{i}": f"actuator{i}" for i in range(1, 8)}
        self._gripper_actuator = "actuator8"

    # --- joints ---

    def get_joint_positions(self) -> dict[str, float]:
        return {j: float(self.sim.joint_qpos(j)[0]) for j in self.joint_names}

    def set_joint_positions(self, positions: dict[str, float]) -> None:
        for joint, value in positions.items():
            if joint in self._actuator_for_joint:
                self.sim.set_ctrl(self._actuator_for_joint[joint], float(value))
            elif joint in self.gripper_joint_names:
                # Map finger joint position (0..0.04) to actuator8 (0..255)
                self.set_gripper(float(value) / 0.04)
            else:
                raise KeyError(f"Unknown joint for robot '{self.name}': {joint}")

    # --- end effector ---

    def end_effector_names(self) -> list[str]:
        return ["gripper"]

    def get_end_effector_position(self, name: str = "gripper") -> np.ndarray:
        if name not in ("gripper", "ee", "hand"):
            raise KeyError(f"Unknown end effector '{name}'")
        return self.sim.body_pos(self.ee_body)

    def move_end_effector_ik(
        self,
        name: str,
        target_pos: Sequence[float],
        steps: int = 30,
        step_size: float = 0.35,
        damping: float = 0.05,
        target_quat_wxyz: Sequence[float] | None = None,
        orientation_weight: float = 0.5,
    ) -> None:
        """Damped-least-squares IK for the Panda end effector.

        Controls position and (by default) preserves the starting orientation to
        prevent unnatural wrist drift. Pass target_quat_wxyz to request a
        specific orientation.
        """
        if name not in ("gripper", "ee", "hand"):
            raise KeyError(f"Unknown end effector '{name}'")
        target = np.asarray(target_pos, dtype=float).reshape(3)
        bid = mujoco.mj_name2id(self.sim.model, mujoco.mjtObj.mjOBJ_BODY, self.ee_body)
        if bid < 0:
            raise KeyError(f"Unknown body: {self.ee_body}")

        dof_indices: list[int] = []
        for j in self.arm_joint_names:
            jid = mujoco.mj_name2id(self.sim.model, mujoco.mjtObj.mjOBJ_JOINT, j)
            dof_indices.append(int(self.sim.model.jnt_dofadr[jid]))

        if target_quat_wxyz is None:
            # Preserve current orientation to avoid drift during position-only moves.
            target_quat_wxyz = self.sim.data.xquat[bid].copy()
        target_rot = Rotation.from_quat(_wxyz_to_xyzw(target_quat_wxyz))

        for _ in range(max(1, steps)):
            mujoco.mj_forward(self.sim.model, self.sim.data)
            current_pos = self.sim.data.xpos[bid].copy()
            pos_err = target - current_pos

            current_quat = self.sim.data.xquat[bid].copy()
            current_rot = Rotation.from_quat(_wxyz_to_xyzw(current_quat))
            # Orientation error as rotation vector in world frame.
            rot_err = (target_rot * current_rot.inv()).as_rotvec()

            err = np.concatenate([pos_err, orientation_weight * rot_err])
            if np.linalg.norm(pos_err) < 0.002 and np.linalg.norm(rot_err) < 0.05:
                break

            jacp = np.zeros((3, self.sim.model.nv))
            jacr = np.zeros((3, self.sim.model.nv))
            mujoco.mj_jacBody(self.sim.model, self.sim.data, jacp, jacr, bid)
            J = np.vstack([jacp[:, dof_indices], orientation_weight * jacr[:, dof_indices]])

            JJt = J @ J.T + (damping**2) * np.eye(6)
            dq = J.T @ np.linalg.solve(JJt, err)

            for j, delta in zip(self.arm_joint_names, dq):
                q = float(self.sim.joint_qpos(j)[0])
                act = self._actuator_for_joint[j]
                self.sim.set_ctrl(act, q + step_size * float(delta))

            self.sim.step(10)

    # --- gripper ---

    def set_gripper(self, value: float) -> None:
        """Set gripper opening.

        value in [0, 1]: 0 = closed, 1 = fully open.
        Maps to menagerie actuator8 ctrlrange [0, 255].
        """
        v = float(np.clip(value, 0.0, 1.0))
        self.sim.set_ctrl(self._gripper_actuator, v * 255.0)

    def get_gripper_state(self) -> dict[str, float]:
        f1 = float(self.sim.joint_qpos("finger_joint1")[0])
        f2 = float(self.sim.joint_qpos("finger_joint2")[0])
        width = f1 + f2  # meters (each 0..0.04)
        return {
            "finger_joint1": f1,
            "finger_joint2": f2,
            "width_m": width,
            "opening": float(np.clip(width / 0.08, 0.0, 1.0)),
        }


def _wxyz_to_xyzw(quat_wxyz: Sequence[float]) -> np.ndarray:
    q = np.asarray(quat_wxyz, dtype=float).reshape(4)
    return np.array([q[1], q[2], q[3], q[0]], dtype=float)
