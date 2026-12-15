from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import numpy as np
from datasets import Dataset

from dex_cap_rl.envs.base import BaseEnv
from dex_cap_rl.envs.inhand_cube import InHandCubeReorientationEnv
from dex_cap_rl.envs.panda_cube_lift import PandaCubeLiftEnv
from dex_cap_rl.envs.panda_cube_stack import PandaCubeStackEnv
from dex_cap_rl.training.prompt import build_messages


_PERCEPTION_KEYS = (
    "perception_mode",
    "sam3_model",
    "sam3_4bit",
    "sam3_device",
    "sam3_threshold",
    "sam3_mask_threshold",
    "sam3_resolution",
)


def make_env(task: str = "inhand_cube_reorientation", **kwargs: Any) -> BaseEnv:
    if task == "inhand_cube_reorientation":
        kwargs.pop("reward_mode", None)
        for key in _PERCEPTION_KEYS:
            kwargs.pop(key, None)
        return InHandCubeReorientationEnv(**kwargs)
    if task == "panda_cube_lift":
        for key in _PERCEPTION_KEYS:
            kwargs.pop(key, None)
        return PandaCubeLiftEnv(**kwargs)
    if task == "panda_cube_stack":
        for key in _PERCEPTION_KEYS:
            kwargs.pop(key, None)
        return PandaCubeStackEnv(**kwargs)
    if task.startswith("robosuite_"):
        from dex_cap_rl.envs.robosuite_env import RobosuiteTaskEnv
        env_name = task[len("robosuite_"):]
        kwargs["realtime"] = True
        return RobosuiteTaskEnv(env_name=env_name, **kwargs)
    raise ValueError(
        f"Unknown task: {task}. Available: inhand_cube_reorientation, panda_cube_lift, panda_cube_stack, robosuite_<EnvName>"
    )


def _close_env(env: BaseEnv) -> None:
    """Best-effort teardown for native and robosuite-backed envs."""
    # RobosuiteTaskEnv.close() tears down both the adapter and robosuite's sim.
    if getattr(env, "rs_env", None) is not None and hasattr(env, "close"):
        try:
            env.close()
            return
        except Exception:
            pass
    sim = getattr(env, "sim", None)
    if sim is not None:
        try:
            sim.close()
        except Exception:
            pass


def _make_row(task: str, obs: Any) -> dict[str, Any]:
    task_json = json.dumps(obs.info["task"])
    prompt = build_messages(obs.instruction, obs.image)
    # Embed task metadata for rollout_func (extra keys ignored by chat templates).
    prompt[0]["task_json"] = task_json
    prompt[0]["task_name"] = task
    return {
        "prompt": prompt,
        "image": obs.image,
        "images": [obs.image],
        "instruction": obs.instruction,
        "task_json": task_json,
        "task_name": task,
    }


def _curriculum_stages(task_list: list[str]) -> list[list[str]]:
    """Group tasks into cumulative curriculum stages (easiest first).

    Tasks with the same difficulty rank share a stage; each stage includes all
    tasks from previous stages.
    """
    from dex_cap_rl.training.tasks import task_difficulty

    ranked = sorted(task_list, key=lambda t: (task_difficulty(t), t))
    levels: list[int] = []
    for t in ranked:
        d = task_difficulty(t)
        if not levels or d != levels[-1]:
            levels.append(d)

    stages: list[list[str]] = []
    for level in levels:
        stages.append([t for t in ranked if task_difficulty(t) <= level])
    return stages or [ranked]


def _collect_rows_for_task(
    *,
    task: str,
    count: int,
    task_index: int,
    seed: int,
    image_size: int,
    reward_mode: str,
    gui: bool,
    perception_mode: str,
    sam3_model: str,
    sam3_4bit: bool,
    sam3_device: str | None,
    sam3_threshold: float,
    sam3_mask_threshold: float,
    sam3_resolution: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if count <= 0:
        return rows
    task_seed = seed + task_index * 1_000_003
    np.random.seed(task_seed % (2**32))
    env = make_env(
        task=task,
        image_size=image_size,
        seed=task_seed,
        reward_mode=reward_mode,
        gui=gui,
        perception_mode=perception_mode,
        sam3_model=sam3_model,
        sam3_4bit=sam3_4bit,
        sam3_device=sam3_device,
        sam3_threshold=sam3_threshold,
        sam3_mask_threshold=sam3_mask_threshold,
        sam3_resolution=sam3_resolution,
    )
    try:
        for i in range(count):
            # Deterministic and disjoint per-task seed streams.
            sample_seed = task_seed + i
            np.random.seed(sample_seed % (2**32))
            obs = env.reset(seed=sample_seed)
            rows.append(_make_row(task, obs))
    finally:
        _close_env(env)
    return rows


def make_multi_task_dataset(
    tasks: Sequence[str],
    num_samples: int = 64,
    seed: int = 0,
    image_size: int = 480,
    reward_mode: str = "dense",
    gui: bool = False,
    *,
    perception_mode: str = "sam3",
    sam3_model: str = "unsloth/sam3.1",
    sam3_4bit: bool = True,
    sam3_device: str | None = None,
    sam3_threshold: float = 0.3,
    sam3_mask_threshold: float = 0.5,
    sam3_resolution: int = 256,
    curriculum: bool = False,
) -> Dataset:
    """Create a mixed-task dataset of (prompt, image, task_json) examples for GRPO.

    ``num_samples`` is distributed as evenly as possible across ``tasks``
    (round-robin: the first tasks get one extra sample when it does not divide
    evenly). Samples are interleaved across tasks so every training batch tends
    to see multiple tasks. Per-task seeds are deterministic.

    When ``curriculum`` is True, tasks are ordered by difficulty (easiest first)
    and the dataset is emitted in cumulative stages: early samples contain only
    easy tasks, later stages progressively include harder tasks while retaining
    easier ones.

    Each example includes the task spec so the reward function and multi-turn
    rollout can reset the correct environment when scoring a completion.
    """
    task_list = list(tasks)
    if not task_list:
        raise ValueError("tasks must contain at least one task")
    if num_samples <= 0:
        raise ValueError("num_samples must be > 0")

    # Robosuite draws robot initialization noise at construction time and object
    # placements at reset time from numpy's global RNG. Seed it around both
    # (then restore) so datasets are reproducible across runs.
    np_state = np.random.get_state()
    try:
        if curriculum and len(task_list) > 1:
            stages = _curriculum_stages(task_list)
            stage_base, stage_rem = divmod(num_samples, len(stages))
            stage_counts = [stage_base + (1 if i < stage_rem else 0) for i in range(len(stages))]

            # Precompute total rows needed per task across all stages.
            total_counts = {task: 0 for task in task_list}
            for stage_tasks, stage_count in zip(stages, stage_counts):
                base, rem = divmod(stage_count, len(stage_tasks))
                for i, task in enumerate(stage_tasks):
                    total_counts[task] += base + (1 if i < rem else 0)

            per_task_rows: dict[str, list[dict[str, Any]]] = {}
            for task_index, task in enumerate(task_list):
                per_task_rows[task] = _collect_rows_for_task(
                    task=task,
                    count=total_counts.get(task, 0),
                    task_index=task_index,
                    seed=seed,
                    image_size=image_size,
                    reward_mode=reward_mode,
                    gui=gui,
                    perception_mode=perception_mode,
                    sam3_model=sam3_model,
                    sam3_4bit=sam3_4bit,
                    sam3_device=sam3_device,
                    sam3_threshold=sam3_threshold,
                    sam3_mask_threshold=sam3_mask_threshold,
                    sam3_resolution=sam3_resolution,
                )

            merged: list[dict[str, Any]] = []
            offsets = {task: 0 for task in task_list}
            for stage_tasks, stage_count in zip(stages, stage_counts):
                base, rem = divmod(stage_count, len(stage_tasks))
                stage_take = {task: base + (1 if i < rem else 0) for i, task in enumerate(stage_tasks)}
                # Interleave within stage.
                stage_rows: list[list[dict[str, Any]]] = []
                for task in stage_tasks:
                    n = stage_take[task]
                    start = offsets[task]
                    stage_rows.append(per_task_rows[task][start : start + n])
                    offsets[task] = start + n
                for i in range(max((len(rows) for rows in stage_rows), default=0)):
                    for rows in stage_rows:
                        if i < len(rows):
                            merged.append(rows[i])
            return Dataset.from_list(merged)

        base, remainder = divmod(num_samples, len(task_list))
        counts = [base + (1 if i < remainder else 0) for i in range(len(task_list))]

        per_task_rows_list: list[list[dict[str, Any]]] = []
        for task_index, (task, count) in enumerate(zip(task_list, counts)):
            per_task_rows_list.append(
                _collect_rows_for_task(
                    task=task,
                    count=count,
                    task_index=task_index,
                    seed=seed,
                    image_size=image_size,
                    reward_mode=reward_mode,
                    gui=gui,
                    perception_mode=perception_mode,
                    sam3_model=sam3_model,
                    sam3_4bit=sam3_4bit,
                    sam3_device=sam3_device,
                    sam3_threshold=sam3_threshold,
                    sam3_mask_threshold=sam3_mask_threshold,
                    sam3_resolution=sam3_resolution,
                )
            )
    finally:
        np.random.set_state(np_state)

    # Interleave tasks (round-robin over each task's rows).
    merged_rows: list[dict[str, Any]] = []
    for i in range(max((len(rows) for rows in per_task_rows_list), default=0)):
        for rows in per_task_rows_list:
            if i < len(rows):
                merged_rows.append(rows[i])
    return Dataset.from_list(merged_rows)


def make_task_dataset(
    task: str = "inhand_cube_reorientation",
    num_samples: int = 64,
    seed: int = 0,
    image_size: int = 480,
    reward_mode: str = "dense",
    gui: bool = False,
) -> Dataset:
    """Create a dataset for a single task (kept for backward compatibility)."""
    return make_multi_task_dataset(
        tasks=[task],
        num_samples=num_samples,
        seed=seed,
        image_size=image_size,
        reward_mode=reward_mode,
        gui=gui,
    )


# Backward-compatible alias
def make_reorientation_dataset(num_samples: int = 64, seed: int = 0, image_size: int = 480) -> Dataset:
    return make_task_dataset(
        task="inhand_cube_reorientation",
        num_samples=num_samples,
        seed=seed,
        image_size=image_size,
    )
