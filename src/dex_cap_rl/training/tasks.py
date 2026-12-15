from __future__ import annotations

"""Task presets used by the training script.

Tasks are identified by the same strings accepted by the environments:

* ``inhand_cube_reorientation``
* ``panda_cube_lift``
* ``panda_cube_stack``
* ``robosuite_<EnvName>`` (e.g. ``robosuite_Lift``)
"""

#: Robosuite tasks that can be constructed with a single Panda arm. Two-arm
#: tasks (``TwoArm*``) are excluded because they require bimanual robots.
ALL_ROBOSUITE_TASKS: tuple[str, ...] = (
    "Door",
    "Lift",
    "NutAssembly",
    "NutAssemblyRound",
    "NutAssemblySingle",
    "NutAssemblySquare",
    "PickPlace",
    "PickPlaceBread",
    "PickPlaceCan",
    "PickPlaceCereal",
    "PickPlaceMilk",
    "PickPlaceSingle",
    "Stack",
    "ToolHang",
    "Wipe",
)

#: Easiest-to-hardest ordering for the single-arm robosuite tasks.
#: Used by the curriculum training option.
ROBOSUITE_TASK_DIFFICULTY: dict[str, int] = {
    # Easy: single object, clear success criterion.
    "Lift": 0,
    "Stack": 10,
    "Door": 20,
    # Medium: single object but more precise control.
    "PickPlaceSingle": 30,
    "PickPlaceCan": 35,
    "PickPlaceBread": 35,
    "PickPlaceMilk": 35,
    "PickPlaceCereal": 35,
    "NutAssemblySingle": 40,
    # Hard: multi-object / tighter tolerances.
    "PickPlace": 50,
    "NutAssemblySquare": 55,
    "NutAssemblyRound": 55,
    "NutAssembly": 60,
    # Very hard: contact-rich / long-horizon.
    "Wipe": 70,
    "ToolHang": 80,
}

ALL_ROBOSUITE_TASKS_CURRICULUM: tuple[str, ...] = tuple(
    sorted(ALL_ROBOSUITE_TASKS, key=lambda name: (ROBOSUITE_TASK_DIFFICULTY.get(name, 999), name))
)

#: Named task groups. Values are full task identifiers.
TASK_PRESETS: dict[str, tuple[str, ...]] = {
    "all_robosuite": tuple(f"robosuite_{name}" for name in ALL_ROBOSUITE_TASKS),
    "all_robosuite_curriculum": tuple(
        f"robosuite_{name}" for name in ALL_ROBOSUITE_TASKS_CURRICULUM
    ),
}


def task_difficulty(task: str) -> int:
    """Return a curriculum difficulty rank for a task (lower = easier).

    Unknown tasks get a large default so they appear at the end.
    """
    name = str(task)
    if name.startswith("robosuite_"):
        env_name = name[len("robosuite_") :]
        return ROBOSUITE_TASK_DIFFICULTY.get(env_name, 999)
    # Native tasks (rough defaults).
    native = {
        "inhand_cube_reorientation": 20,
        "panda_cube_lift": 10,
        "panda_cube_stack": 30,
    }
    return native.get(name, 999)


def sort_tasks_by_difficulty(tasks: list[str]) -> list[str]:
    """Stable-sort tasks by curriculum difficulty (easiest first)."""
    return sorted(tasks, key=lambda t: (task_difficulty(t), t))


def resolve_tasks(task: str | None = None, preset: str | None = None) -> list[str]:
    """Resolve CLI ``--task``/``--preset`` values into a list of task names.

    ``task`` may be a single task, a comma-separated list, or a preset name.
    Presets passed via ``preset`` (and preset names passed via ``task`` for
    convenience) are expanded in order. Duplicates are removed while preserving
    first-seen order.

    Falls back to ``inhand_cube_reorientation`` when nothing is provided.
    """
    tasks: list[str] = []

    if preset is not None:
        key = preset.strip()
        if not key:
            pass
        elif key not in TASK_PRESETS:
            raise ValueError(
                f"Unknown task preset: {preset!r}. Available presets: {sorted(TASK_PRESETS)}"
            )
        else:
            tasks.extend(TASK_PRESETS[key])

    if task is not None:
        for part in str(task).split(","):
            name = part.strip()
            if not name:
                continue
            if name in TASK_PRESETS:
                tasks.extend(TASK_PRESETS[name])
            else:
                tasks.append(name)

    if not tasks:
        tasks.append("inhand_cube_reorientation")

    seen: set[str] = set()
    unique: list[str] = []
    for name in tasks:
        if name not in seen:
            seen.add(name)
            unique.append(name)
    return unique
