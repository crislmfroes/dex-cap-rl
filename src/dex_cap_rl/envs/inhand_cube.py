from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from dex_cap_rl.api.control import ControlAPI
from dex_cap_rl.api.perception import PerceptionAPI, _quat_to_yaw
from dex_cap_rl.envs.base import BaseEnv, Observation
from dex_cap_rl.reward.dense import inhand_cube_reorientation_reward, wrap_angle
from dex_cap_rl.robots.simple_hand import SimpleHand
from dex_cap_rl.sim.mujoco_sim import MujocoSim

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
DEFAULT_MODEL = ASSETS_DIR / "inhand_cube.xml"


def _wrap_angle(angle: float) -> float:
    """Wrap angle to [-pi, pi]."""
    return (angle + math.pi) % (2 * math.pi) - math.pi


class InHandCubeReorientationEnv(BaseEnv):
    """In-hand cube re-orientation task.

    The hand holds a cube. The goal is to rotate the cube to a target yaw
    angle while keeping it in the hand.

    Observation:
      - RGB camera view of the hand and cube
      - Natural language task instruction

    Action (from VLM):
      - Python program that composes perception/control primitives

    Reward (dense, computed at end of program execution):
      - progress toward target yaw
      - closeness bonus
      - penalty for dropping the cube
      - small penalty for large final error
    """

    task_name = "inhand_cube_reorientation"
    max_episode_steps = 3000
    camera_name = "hand_cam"
    image_width = 480
    image_height = 480

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL,
        max_episode_steps: int = 3000,
        camera_name: str = "hand_cam",
        image_size: int = 480,
        seed: int | None = None,
        gui: bool = False,
        realtime: bool | None = None,
    ):
        super().__init__()
        self.model_path = Path(model_path)
        self.max_episode_steps = max_episode_steps
        self.camera_name = camera_name
        self.image_width = image_size
        self.image_height = image_size
        self.rng = np.random.default_rng(seed)

        self.sim = MujocoSim(self.model_path, gui=gui, realtime=realtime)
        self.robot = SimpleHand(self.sim)
        self.perception = PerceptionAPI(self.sim, object_bodies={"cube": "cube"})
        self.control = ControlAPI(self.sim, self.robot)

        self._initial_yaw: float = 0.0
        self._initial_cube_pos: np.ndarray = np.zeros(3)

    def reset(self, seed: int | None = None, task: dict[str, Any] | None = None) -> Observation:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.sim.reset()
        self._apply_initial_grasp()
        self.sim.forward()

        # Let the cube settle in the grasp
        for _ in range(200):
            self.sim.step()

        cube_pos = self.sim.body_pos("cube")
        cube_quat = self.sim.body_quat("cube")
        self._initial_cube_pos = cube_pos.copy()
        self._initial_yaw = _quat_to_yaw(cube_quat)

        if task is not None and ("target_yaw" in task or "target_yaw_rad" in task):
            target_yaw = float(task.get("target_yaw", task.get("target_yaw_rad")))
        else:
            # Sample a relative rotation target. Avoid trivial targets.
            delta = float(self.rng.choice([-1, 1]) * self.rng.uniform(math.pi / 6, math.pi / 2))
            target_yaw = _wrap_angle(self._initial_yaw + delta)

        self.task = {
            "name": self.task_name,
            "target_yaw_rad": float(target_yaw),
            "target_yaw_deg": float(math.degrees(target_yaw)),
            "initial_yaw_rad": float(self._initial_yaw),
            "initial_yaw_deg": float(math.degrees(self._initial_yaw)),
            "initial_cube_pos": [float(x) for x in self._initial_cube_pos],
        }
        return self.get_observation()

    def _apply_initial_grasp(self) -> None:
        """Set a reasonable initial grasp pose so the cube is held."""
        # Close fingers around the cube. Values tuned for the simple hand MJCF.
        grasp = {
            "finger1_joint1": 0.55,
            "finger1_joint2": 0.35,
            "finger2_joint1": 0.55,
            "finger2_joint2": 0.35,
            "thumb_joint1": 0.55,
            "thumb_joint2": 0.35,
        }
        for joint, val in grasp.items():
            act = f"{joint}_act"
            try:
                self.sim.set_ctrl(act, val)
            except KeyError:
                pass

        # Place cube slightly above palm center
        self.sim.set_joint_qpos("cube_joint", [0.0, 0.0, 0.105, 1.0, 0.0, 0.0, 0.0])

    def get_instruction(self) -> str:
        target_deg = self.task.get("target_yaw_deg", 0.0)
        target_rad = self.task.get("target_yaw_rad", 0.0)
        return (
            "You are controlling a dexterous hand in simulation. "
            "Task: in-hand cube reorientation. "
            f"Rotate the cube to a target yaw of {target_deg:.1f} degrees ({target_rad:.3f} radians). "
            "The cube must remain in the hand (do not drop it). "
            "Write Python code that uses the available perception and control primitives to solve the task. "
            "Available perception: get_object_pose(name), get_object_position(name), get_object_yaw(name), list_objects(). "
            "Available control: get_joint_names(), get_finger_names(), get_joint_positions(), get_joint_position(name), "
            "set_joint_position(name, value), set_joint_positions(dict), get_fingertip_position(finger), "
            "move_fingertip(finger, target_pos, steps=20), step(n=1), hold(steps=50), get_time(). "
            "The code will be executed once."
        )

    def compute_reward(self) -> tuple[float, dict[str, Any]]:
        cube_pos = self.sim.body_pos("cube")
        cube_quat = self.sim.body_quat("cube")
        yaw = _quat_to_yaw(cube_quat)
        target_yaw = float(self.task["target_yaw_rad"])
        initial_yaw = float(self.task["initial_yaw_rad"])
        return inhand_cube_reorientation_reward(
            yaw=yaw,
            target_yaw=target_yaw,
            initial_yaw=initial_yaw,
            cube_pos=cube_pos,
            success_threshold_deg=10.0,
        )
