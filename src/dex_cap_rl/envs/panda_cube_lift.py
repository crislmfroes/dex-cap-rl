from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from dex_cap_rl.api.control import ControlAPI
from dex_cap_rl.api.perception import PerceptionAPI
from dex_cap_rl.envs.base import BaseEnv, Observation
from dex_cap_rl.robots.panda import PandaArm
from dex_cap_rl.sim.mujoco_sim import MujocoSim

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
DEFAULT_MODEL = ASSETS_DIR / "menagerie" / "franka_emika_panda" / "cube_lift_scene.xml"


class PandaCubeLiftEnv(BaseEnv):
    """Simple cube lift task with a Franka Panda parallel-jaw gripper.

    Observation:
      - RGB camera view
      - Natural language instruction

    Action (from VLM):
      - Python program composing perception/control primitives

    Reward:
      - dense (default): proximity + lift progress + closeness + success bonus + drop penalty
      - sparse: 1.0 on success, 0.0 otherwise
    """

    task_name = "panda_cube_lift"
    max_episode_steps = 4000
    camera_name = "lift_cam"
    image_width = 480
    image_height = 480

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL,
        max_episode_steps: int = 4000,
        camera_name: str = "lift_cam",
        image_size: int = 480,
        seed: int | None = None,
        reward_mode: str = "dense",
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
        if reward_mode not in ("dense", "sparse"):
            raise ValueError(f"Unknown reward_mode: {reward_mode}")
        self.reward_mode = reward_mode

        self.sim = MujocoSim(self.model_path, gui=gui, realtime=realtime)
        self.robot = PandaArm(self.sim)
        self.perception = PerceptionAPI(self.sim, object_bodies={"cube": "cube"})
        self.control = ControlAPI(self.sim, self.robot)

        self._initial_cube_pos: np.ndarray = np.zeros(3)

    def reset(self, seed: int | None = None, task: dict[str, Any] | None = None) -> Observation:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        # Reset to keyframe if present (sets arm home + cube position)
        try:
            key_id = mujoco_key_id(self.sim, "home_lift")
            self.sim.reset(keyframe_id=key_id)
        except Exception:
            self.sim.reset()

        # Randomize cube position slightly on table
        base = np.array([0.5, 0.0, 0.245])
        task_cube_pos = None
        if task:
            if "cube_pos" in task:
                task_cube_pos = task["cube_pos"]
            elif "initial_cube_pos" in task:
                task_cube_pos = task["initial_cube_pos"]
        if task_cube_pos is not None:
            cube_pos = np.array(task_cube_pos, dtype=float)
        else:
            jitter = np.array([self.rng.uniform(-0.04, 0.04), self.rng.uniform(-0.06, 0.06), 0.0])
            cube_pos = base + jitter
        self.sim.set_joint_qpos("cube_joint", [*cube_pos.tolist(), 1, 0, 0, 0])
        self.sim.forward()

        # Let it settle
        for _ in range(100):
            self.sim.step()

        self._initial_cube_pos = self.sim.body_pos("cube").copy()
        target_height = float(task["target_height"]) if task and "target_height" in task else 0.35

        self.task = {
            "name": self.task_name,
            "target_height": target_height,
            "reward_mode": self.reward_mode,
            "initial_cube_pos": [float(x) for x in self._initial_cube_pos],
            "cube_start_xy": [float(self._initial_cube_pos[0]), float(self._initial_cube_pos[1])],
        }
        return self.get_observation()

    def get_instruction(self) -> str:
        target_h = float(self.task["target_height"])
        return (
            "You are controlling a Franka Panda robot arm with a parallel-jaw gripper in simulation. "
            "The gripper is currently pointing downward, and the grasp point between the fingers is aproximately 0.1m bellow the end-effector frame."
            "Task: lift the cube. "
            f"Lift the cube to a target height of z >= {target_h:.3f} meters. "
            "Keep the cube above the table and do not drop it. "
            "Write Python code that uses the available perception and control primitives to solve the task. "
            "Available perception: get_object_pose(name), get_object_position(name), get_object_yaw(name), list_objects(). "
            "Available control: get_joint_names(), get_joint_positions(), get_joint_position(name), "
            "set_joint_position(name, value), set_joint_positions(dict), "
            "get_end_effector_position(name='gripper'), move_end_effector(name='gripper', target_pos=[x,y,z], steps=30), "
            "set_gripper(value), get_gripper_state(), step(n=1), hold(steps=50), get_time(). "
            "Gripper: set_gripper(0.0) closes, set_gripper(1.0) opens. "
            "The code will be executed once."
        )

    def compute_reward(self) -> tuple[float, dict[str, Any]]:
        cube_pos = self.sim.body_pos("cube")
        ee_pos = self.robot.get_end_effector_position("gripper")
        initial = self._initial_cube_pos
        target_h = float(self.task["target_height"])

        lift = float(cube_pos[2] - initial[2])
        target_lift = max(0.01, target_h - initial[2])
        lift_progress = float(np.clip(lift / target_lift, -0.5, 1.5))

        # proximity shaping (helps early learning)
        dist_ee_cube = float(np.linalg.norm(ee_pos - cube_pos))
        proximity = float(np.exp(-5.0 * dist_ee_cube))

        # success: cube clearly lifted and still over the table area.
        xy_drift = float(np.linalg.norm(cube_pos[:2] - initial[:2]))
        # Tolerance accounts for grasp geometry (cube center sits below gripper frame).
        # Also accept a clear relative lift to avoid false negatives when target is high.
        lifted = bool(cube_pos[2] >= (target_h - 0.01) or lift >= 0.10)
        stable = bool(xy_drift < 0.15)
        success = bool(lifted and stable)

        # penalties / shaping terms (used by dense reward)
        closeness = float(np.exp(-8.0 * max(0.0, target_h - cube_pos[2])))
        dropped = bool(cube_pos[2] < 0.18)  # below table top
        off_table = bool(abs(cube_pos[0] - 0.5) > 0.35 or abs(cube_pos[1]) > 0.45)
        drop_penalty = -1.5 if (dropped or off_table) else 0.0
        drift_penalty = -0.5 * max(0.0, xy_drift - 0.15)

        if self.reward_mode == "sparse":
            reward = 1.0 if success else 0.0
        else:
            success_bonus = 1.5 if success else 0.0
            reward = (
                1.5 * lift_progress
                + 0.3 * proximity
                + 0.5 * closeness
                + success_bonus
                + drop_penalty
                + drift_penalty
            )

        info = {
            "cube_pos": [float(x) for x in cube_pos],
            "initial_cube_pos": [float(x) for x in initial],
            "ee_pos": [float(x) for x in ee_pos],
            "lift_m": lift,
            "target_height": target_h,
            "xy_drift": xy_drift,
            "dist_ee_cube": dist_ee_cube,
            "lifted": lifted,
            "dropped": dropped or off_table,
            "success": success,
            "reward_mode": self.reward_mode,
        }
        return float(reward), info


def mujoco_key_id(sim: MujocoSim, name: str) -> int:
    # Avoid importing mujoco at module top-level in a way that breaks linting tools
    import mujoco

    kid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_KEY, name)
    if kid < 0:
        raise KeyError(f"Unknown keyframe: {name}")
    return int(kid)
