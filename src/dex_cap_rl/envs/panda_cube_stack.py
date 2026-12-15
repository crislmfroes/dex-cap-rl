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
DEFAULT_MODEL = ASSETS_DIR / "menagerie" / "franka_emika_panda" / "cube_stack_scene.xml"

CUBE_SIZE = 0.025  # half-extent (m)
CUBE_Z = CUBE_SIZE  # cube center height when resting on table top (table top at 0.22m => center 0.245)


class PandaCubeStackEnv(BaseEnv):
    """Stack three colored cubes into a tower with a Franka Panda + parallel gripper.

    Cubes: cube_red, cube_green, cube_blue.
    Goal: red on table as base, green stacked on red, blue stacked on green.

    Reward:
      - dense (default): shaping for placing green on red, then blue on green + success bonus
      - sparse: 1.0 on success, 0.0 otherwise
    """

    task_name = "panda_cube_stack"
    max_episode_steps = 6000
    camera_name = "stack_cam"
    image_width = 480
    image_height = 480

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL,
        max_episode_steps: int = 6000,
        camera_name: str = "stack_cam",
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
        self.perception = PerceptionAPI(
            self.sim,
            object_bodies={
                "cube_red": "cube_red",
                "cube_green": "cube_green",
                "cube_blue": "cube_blue",
            },
        )
        self.control = ControlAPI(self.sim, self.robot)

        self._initial_positions: dict[str, np.ndarray] = {}

    def reset(self, seed: int | None = None, task: dict[str, Any] | None = None) -> Observation:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        try:
            key_id = mujoco_key_id(self.sim, "home_stack")
            self.sim.reset(keyframe_id=key_id)
        except Exception:
            self.sim.reset()

        # Default positions (on table). Randomize slightly unless task specifies.
        defaults = {
            "cube_red": np.array([0.45, -0.10, 0.245]),
            "cube_green": np.array([0.55, 0.00, 0.245]),
            "cube_blue": np.array([0.45, 0.10, 0.245]),
        }
        initial_positions = (task or {}).get("initial_positions", {})
        for name, base in defaults.items():
            task_pos = None
            if task and f"{name}_pos" in task:
                task_pos = task[f"{name}_pos"]
            elif isinstance(initial_positions, dict) and name in initial_positions:
                task_pos = initial_positions[name]
            if task_pos is not None:
                pos = np.array(task_pos, dtype=float)
            else:
                jitter = np.array([self.rng.uniform(-0.03, 0.03), self.rng.uniform(-0.03, 0.03), 0.0])
                pos = base + jitter
                # Keep on table workspace
                pos[0] = float(np.clip(pos[0], 0.35, 0.65))
                pos[1] = float(np.clip(pos[1], -0.22, 0.22))
                pos[2] = 0.245
            self.sim.set_joint_qpos(f"{name}_joint", [*pos.tolist(), 1, 0, 0, 0])

        self.sim.forward()
        for _ in range(100):
            self.sim.step()

        self._initial_positions = {
            name: self.sim.body_pos(name).copy() for name in defaults
        }

        self.task = {
            "name": self.task_name,
            "reward_mode": self.reward_mode,
            "stack_order_bottom_to_top": ["cube_red", "cube_green", "cube_blue"],
            "initial_positions": {k: [float(x) for x in v] for k, v in self._initial_positions.items()},
        }
        return self.get_observation()

    def get_instruction(self) -> str:
        return (
            "You are controlling a Franka Panda robot arm with a parallel-jaw gripper in simulation. "
            "The gripper is currently pointing downward, and the grasp point between the fingers is aproximately 0.1m bellow the end-effector frame."
            "Task: stack the three colored cubes into a tower. "
            "The cubes are named cube_red, cube_green, and cube_blue. "
            "Build a tower with cube_red on the bottom (on the table), cube_green stacked on top of cube_red, "
            "and cube_blue stacked on top of cube_green. "
            "The cubes should be stable and aligned as a vertical stack. "
            "Write Python code that uses the available perception and control primitives to solve the task. "
            "Available perception: get_object_pose(name), get_object_position(name), get_object_yaw(name), list_objects(). "
            "Available control: get_joint_names(), get_joint_positions(), get_joint_position(name), "
            "set_joint_position(name, value), set_joint_positions(dict), "
            "get_end_effector_position(name='gripper'), move_end_effector(name='gripper', target_pos=[x,y,z], steps=30), "
            "set_gripper(value), get_gripper_state(), step(n=1), hold(steps=50), get_time(). "
            "Gripper: set_gripper(0.0) closes, set_gripper(1.0) opens. "
            "The code will be executed once."
        )

    def _on_top_of(self, top: np.ndarray, bottom: np.ndarray, xy_tol: float = 0.04, z_tol: float = 0.03) -> bool:
        expected_z = bottom[2] + (2 * CUBE_SIZE)
        xy_close = float(np.linalg.norm(top[:2] - bottom[:2])) <= xy_tol
        z_close = abs(float(top[2] - expected_z)) <= z_tol
        above = float(top[2]) > float(bottom[2]) + CUBE_SIZE
        return bool(xy_close and z_close and above)

    def compute_reward(self) -> tuple[float, dict[str, Any]]:
        red = self.sim.body_pos("cube_red").copy()
        green = self.sim.body_pos("cube_green").copy()
        blue = self.sim.body_pos("cube_blue").copy()
        ee = self.robot.get_end_effector_position("gripper")
        table_z = 0.245

        red_on_table = bool(abs(float(red[2]) - table_z) < 0.04 and red[2] > 0.20)
        green_on_red = self._on_top_of(green, red)
        blue_on_green = self._on_top_of(blue, green)

        success = bool(red_on_table and green_on_red and blue_on_green)

        # Dense shaping
        # 1) keep/make red as stable base near table
        red_base = float(np.exp(-10.0 * abs(red[2] - table_z)))
        # 2) green placement relative to red top
        green_target = red + np.array([0.0, 0.0, 2 * CUBE_SIZE])
        green_dist = float(np.linalg.norm(green - green_target))
        green_place = float(np.exp(-8.0 * green_dist))
        # 3) blue placement relative to green top (use actual green if green is placed; still informative)
        blue_target = green + np.array([0.0, 0.0, 2 * CUBE_SIZE])
        blue_dist = float(np.linalg.norm(blue - blue_target))
        blue_place = float(np.exp(-8.0 * blue_dist))

        # Mild proximity shaping to encourage interaction (helps bootstrap)
        d_ee_green = float(np.linalg.norm(ee - green))
        d_ee_blue = float(np.linalg.norm(ee - blue))
        prox = float(0.05 * (np.exp(-4.0 * d_ee_green) + np.exp(-4.0 * d_ee_blue)))

        # Penalties for cubes falling off table
        def off_table(p: np.ndarray) -> bool:
            return bool(p[2] < 0.18 or abs(p[0] - 0.5) > 0.30 or abs(p[1]) > 0.40)

        drop_penalty = 0.0
        for p in (red, green, blue):
            if off_table(p):
                drop_penalty -= 0.5

        if self.reward_mode == "sparse":
            reward = 1.0 if success else 0.0
        else:
            reward = (
                0.2 * red_base
                + 0.8 * green_place
                + 0.8 * blue_place
                + 0.6 * float(green_on_red)
                + 0.8 * float(blue_on_green)
                + prox
                + drop_penalty
                + (2.0 if success else 0.0)
            )

        info = {
            "cube_red_pos": [float(x) for x in red],
            "cube_green_pos": [float(x) for x in green],
            "cube_blue_pos": [float(x) for x in blue],
            "ee_pos": [float(x) for x in ee],
            "red_on_table": red_on_table,
            "green_on_red": green_on_red,
            "blue_on_green": blue_on_green,
            "green_target_dist": green_dist,
            "blue_target_dist": blue_dist,
            "success": success,
            "reward_mode": self.reward_mode,
        }
        return float(reward), info


def mujoco_key_id(sim: MujocoSim, name: str) -> int:
    import mujoco

    kid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_KEY, name)
    if kid < 0:
        raise KeyError(f"Unknown keyframe: {name}")
    return int(kid)
