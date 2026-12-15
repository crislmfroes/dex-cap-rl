from __future__ import annotations

from typing import Sequence

import mujoco
import numpy as np

from dex_cap_rl.robots.base import Robot
from dex_cap_rl.sim.mujoco_sim import MujocoSim


class SimpleHand(Robot):
    """Three-finger hand matching envs/assets/inhand_cube.xml.

    Fingers: finger1 (+Y), finger2 (-Y), thumb (-X).
    Each finger has 2 hinge joints and a position actuator per joint.
    """

    name = "simple_hand"

    def __init__(self, sim: MujocoSim):
        self.sim = sim
        self.joint_names = [
            "finger1_joint1",
            "finger1_joint2",
            "finger2_joint1",
            "finger2_joint2",
            "thumb_joint1",
            "thumb_joint2",
        ]
        self.fingertip_site_names = {
            "finger1": "finger1_tip",
            "finger2": "finger2_tip",
            "thumb": "thumb_tip",
        }
        # joints belonging to each finger (for IK)
        self._finger_joints = {
            "finger1": ["finger1_joint1", "finger1_joint2"],
            "finger2": ["finger2_joint1", "finger2_joint2"],
            "thumb": ["thumb_joint1", "thumb_joint2"],
        }
        # actuator name matches joint name + _act in our MJCF
        self._actuator_for_joint = {j: f"{j}_act" for j in self.joint_names}

    def finger_names(self) -> list[str]:
        return list(self.fingertip_site_names.keys())

    def get_joint_positions(self) -> dict[str, float]:
        return {j: float(self.sim.joint_qpos(j)[0]) for j in self.joint_names}

    def set_joint_positions(self, positions: dict[str, float]) -> None:
        for joint, value in positions.items():
            act = self._actuator_for_joint.get(joint)
            if act is None:
                raise KeyError(f"Unknown joint for robot '{self.name}': {joint}")
            self.sim.set_ctrl(act, float(value))

    def get_joint_position(self, joint: str) -> float:
        return float(self.sim.joint_qpos(joint)[0])

    def set_joint_position(self, joint: str, value: float) -> None:
        act = self._actuator_for_joint.get(joint)
        if act is None:
            raise KeyError(f"Unknown joint for robot '{self.name}': {joint}")
        self.sim.set_ctrl(act, float(value))

    def get_fingertip_position(self, finger: str) -> np.ndarray:
        site = self.fingertip_site_names.get(finger)
        if site is None:
            raise KeyError(f"Unknown finger '{finger}'. Available: {self.finger_names()}")
        return self.sim.site_pos(site)

    def move_fingertip_ik(
        self,
        finger: str,
        target_pos: Sequence[float],
        steps: int = 20,
        step_size: float = 0.5,
        damping: float = 0.05,
    ) -> None:
        """Damped-least-squares IK for a single finger's fingertip site.

        This runs a small internal control loop: compute Jacobian for the site,
        compute joint delta, apply as position targets, and step the sim.
        It is intentionally simple and model-agnostic in structure.
        """
        site_name = self.fingertip_site_names.get(finger)
        if site_name is None:
            raise KeyError(f"Unknown finger '{finger}'. Available: {self.finger_names()}")
        joints = self._finger_joints[finger]
        target = np.asarray(target_pos, dtype=float).reshape(3)

        sid = mujoco.mj_name2id(self.sim.model, mujoco.mjtObj.mjOBJ_SITE, site_name)
        if sid < 0:
            raise KeyError(f"Unknown site: {site_name}")

        dof_indices = []
        for j in joints:
            jid = mujoco.mj_name2id(self.sim.model, mujoco.mjtObj.mjOBJ_JOINT, j)
            dof_indices.append(int(self.sim.model.jnt_dofadr[jid]))

        for _ in range(max(1, steps)):
            mujoco.mj_forward(self.sim.model, self.sim.data)
            current = self.sim.data.site_xpos[sid].copy()
            err = target - current
            if np.linalg.norm(err) < 1e-4:
                break

            jacp = np.zeros((3, self.sim.model.nv))
            jacr = np.zeros((3, self.sim.model.nv))
            mujoco.mj_jacSite(self.sim.model, self.sim.data, jacp, jacr, sid)
            J = jacp[:, dof_indices]  # (3, n_joints)

            # Damped least squares: dq = J^T (J J^T + lambda^2 I)^-1 err
            JJt = J @ J.T + (damping**2) * np.eye(3)
            dq = J.T @ np.linalg.solve(JJt, err)

            for j, delta in zip(joints, dq):
                q = float(self.sim.joint_qpos(j)[0])
                self.set_joint_position(j, q + step_size * float(delta))

            self.sim.step(5)
