from __future__ import annotations


def _preload_bitsandbytes() -> None:
    """Import bitsandbytes before any OpenGL/OSMesa render context exists.

    On some systems (observed with MuJoCo's OSMesa backend) importing
    bitsandbytes *after* a render context has been created segfaults.  Importing
    it once up front avoids that; failures are ignored when it is unavailable.
    """
    try:
        import bitsandbytes  # noqa: F401
    except Exception:
        pass


_preload_bitsandbytes()

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image

from dex_cap_rl.api.control import ControlAPI
from dex_cap_rl.api.perception import PerceptionAPI
from dex_cap_rl.api.primitives import ProgramResult, execute_program
from dex_cap_rl.sim.mujoco_sim import MujocoSim


@dataclass
class Observation:
    image: Image.Image  # rendered camera view
    instruction: str
    info: dict[str, Any] = field(default_factory=dict)


@dataclass
class StepResult:
    observation: Observation
    reward: float
    success: bool
    done: bool
    info: dict[str, Any] = field(default_factory=dict)
    program_result: ProgramResult | None = None


class BaseEnv:
    """Base class for manipulation environments.

    Subclasses define the scene, task sampling, and reward.
    """

    task_name: str = "base"
    max_episode_steps: int = 2000
    max_loop_iterations: int = 100000
    camera_name: str = "hand_cam"
    image_width: int = 480
    image_height: int = 480

    def __init__(self):
        self.sim: MujocoSim | None = None
        self.robot = None
        self.perception: PerceptionAPI | None = None
        self.control: ControlAPI | None = None
        self.task: dict[str, Any] = {}

    def reset(self, seed: int | None = None, task: dict[str, Any] | None = None) -> Observation:
        raise NotImplementedError

    def get_observation(self) -> Observation:
        assert self.sim is not None
        render = self.sim.render(
            camera=self.camera_name, width=self.image_width, height=self.image_height
        )
        image = Image.fromarray(render.rgb, mode="RGB")
        instruction = self.get_instruction()
        return Observation(
            image=image,
            instruction=instruction,
            info={"task": dict(self.task), "time": self.sim.time},
        )

    def get_instruction(self) -> str:
        raise NotImplementedError

    def compute_reward(self) -> tuple[float, dict[str, Any]]:
        raise NotImplementedError

    def run_program(self, code: str) -> StepResult:
        """Execute a generated program and return reward from final state.

        Also tracks whether success was ever achieved during execution/settle.
        """
        assert self.sim is not None
        assert self.perception is not None
        assert self.control is not None

        original_step = self.sim.step
        steps_used = {"n": 0}
        budget = int(self.max_episode_steps)
        ever_success = {"v": False, "step": None}

        def _check_success() -> None:
            if ever_success["v"]:
                return
            try:
                _, rinfo = self.compute_reward()
                if bool(rinfo.get("success", False)):
                    ever_success["v"] = True
                    ever_success["step"] = steps_used["n"]
            except Exception:
                pass

        def budgeted_step(n: int = 1) -> None:
            n = max(1, int(n))
            remaining = budget - steps_used["n"]
            if remaining <= 0:
                raise RuntimeError(f"Simulation step budget exceeded ({budget} steps)")
            take = min(n, remaining)
            original_step(take)
            steps_used["n"] += take
            _check_success()
            if take < n:
                raise RuntimeError(f"Simulation step budget exceeded ({budget} steps)")

        self.sim.step = budgeted_step  # type: ignore[method-assign]
        try:
            program_result = execute_program(
                code,
                self.perception,
                self.control,
                max_loop_iterations=getattr(self, "max_loop_iterations", 100000),
            )
        finally:
            self.sim.step = original_step  # type: ignore[method-assign]

        # Let physics settle after program end (important for lifts/contacts).
        settle_steps = min(100, max(0, budget - steps_used["n"]))
        for _ in range(settle_steps):
            original_step(1)
            steps_used["n"] += 1
            _check_success()

        reward, reward_info = self.compute_reward()
        obs = self.get_observation()
        info = {
            "program_success": program_result.success,
            "program_error": program_result.error,
            "steps_used": steps_used["n"],
            "ever_success": ever_success["v"],
            "ever_success_step": ever_success["step"],
            **reward_info,
        }
        # Prefer final-state success; keep ever_success for diagnostics.
        success = bool(reward_info.get("success", False))
        print(program_result)
        return StepResult(
            observation=obs,
            reward=reward,
            success=success,
            done=True,
            info=info,
            program_result=program_result,
        )
    
    def close(self):
        pass
