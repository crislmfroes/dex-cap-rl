from __future__ import annotations

import ast
import math
import re
import traceback
from dataclasses import dataclass
from typing import Any

import numpy as np

from dex_cap_rl.api.control import ControlAPI
from dex_cap_rl.api.perception import PerceptionAPI

import smolagents.local_python_executor as _smol
from smolagents.local_python_executor import (
    BASE_BUILTIN_MODULES,
    InterpreterError,
    evaluate_python_code,
)

_DEFAULT_MAX_LOOP_ITERATIONS = 100000


def _set_max_loop_iterations(limit: int) -> int:
    """Configure smolagents loop limits (process-global).

    smolagents enforces while-loop iterations via ``MAX_WHILE_ITERATIONS`` but
    does not limit for-loops. We set the while limit and monkeypatch
    ``evaluate_for`` to enforce the same per-loop iteration cap.
    """
    limit = int(limit)
    if limit < 1:
        raise ValueError(f"max_loop_iterations must be >= 1, got {limit}")
    _smol.MAX_WHILE_ITERATIONS = limit

    def _evaluate_for_limited(
        for_loop: ast.For,
        state: dict[str, Any],
        static_tools: dict[str, Any],
        custom_tools: dict[str, Any],
        authorized_imports: list[str],
    ) -> Any:
        result = None
        iterator = _smol.evaluate_ast(for_loop.iter, state, static_tools, custom_tools, authorized_imports)
        iterations = 0
        for counter in iterator:
            iterations += 1
            if iterations > limit:
                raise InterpreterError(
                    f"Maximum number of {limit} iterations in For loop exceeded"
                )
            _smol.set_value(
                for_loop.target,
                counter,
                state,
                static_tools,
                custom_tools,
                authorized_imports,
            )
            broke = False
            for node in for_loop.body:
                try:
                    line_result = _smol.evaluate_ast(node, state, static_tools, custom_tools, authorized_imports)
                    if line_result is not None:
                        result = line_result
                except _smol.BreakException:
                    broke = True
                    break
                except _smol.ContinueException:
                    break
            if broke:
                return result
        else:
            if for_loop.orelse:
                for node in for_loop.orelse:
                    line_result = _smol.evaluate_ast(node, state, static_tools, custom_tools, authorized_imports)
                    if line_result is not None:
                        result = line_result
        return result

    _smol.evaluate_for = _evaluate_for_limited
    return limit


# Configure a sane default on import.
_MAX_LOOP_ITERATIONS = _set_max_loop_iterations(_DEFAULT_MAX_LOOP_ITERATIONS)


@dataclass
class ProgramResult:
    success: bool
    error: str | None = None
    stdout: str = ""
    stderr: str = ""


def build_program_globals(perception: PerceptionAPI, control: ControlAPI) -> dict[str, Any]:
    """Build the global namespace exposed to model-generated programs.

    The program is expected to be plain Python that composes these primitives.
    This is kept for compatibility/introspection; execution uses the smolagents
    sandbox.
    """
    allowed_modules = {
        "math": math,
        "numpy": np,
        "np": np,
    }

    def _safe_import(name: str, globals: Any = None, locals: Any = None, fromlist: Any = (), level: int = 0):
        root = name.split(".")[0]
        if root in allowed_modules:
            mod = allowed_modules[root]
            if name == "numpy":
                return np
            if name == "math":
                return math
            return mod
        raise ImportError(f"Import of '{name}' is not allowed in generated programs. Available: math, numpy")

    safe_builtins = {
        "abs": abs,
        "min": min,
        "max": max,
        "sum": sum,
        "range": range,
        "len": len,
        "enumerate": enumerate,
        "zip": zip,
        "print": print,
        "float": float,
        "int": int,
        "bool": bool,
        "list": list,
        "dict": dict,
        "tuple": tuple,
        "round": round,
        "sorted": sorted,
        "reversed": reversed,
        "any": any,
        "all": all,
        "map": map,
        "filter": filter,
        "__import__": _safe_import,
    }

    g: dict[str, Any] = {
        "__builtins__": safe_builtins,
        "np": np,
        "numpy": np,
        "math": math,
        # perception (ground-truth and/or visual, depending on the env)
        "get_object_pose": perception.get_object_pose,
        "get_object_position": perception.get_object_position,
        "get_object_yaw": perception.get_object_yaw,
        # control (generic)
        "get_joint_names": control.get_joint_names,
        "get_finger_names": control.get_finger_names,
        "get_end_effector_names": control.get_end_effector_names,
        "get_joint_positions": control.get_joint_positions,
        "get_joint_position": control.get_joint_position,
        "set_joint_position": control.set_joint_position,
        "set_joint_positions": control.set_joint_positions,
        # hand-style
        "get_fingertip_position": control.get_fingertip_position,
        "move_fingertip": control.move_fingertip,
        # arm-style
        "get_end_effector_position": control.get_end_effector_position,
        "move_end_effector": control.move_end_effector,
        "set_gripper": control.set_gripper,
        "get_gripper_state": control.get_gripper_state,
        # sim
        "step": control.step,
        "hold": control.hold,
        "get_time": control.get_time,
    }

    # Visual-perception extras (SAM3 + depth lifting) are only exposed when the
    # active perception backend implements them (robosuite environments).
    for name in (
        "get_object_mask",
        "get_object_bbox_2d",
        "get_object_point_cloud",
        "get_object_bbox_3d",
        "get_object_detection",
        "get_object_score",
        "project_2d_point_to_3d",
        "segment_point_to_3d",
    ):
        fn = getattr(perception, name, None)
        if callable(fn):
            g[name] = fn

    return g


def _program_tools(perception: PerceptionAPI, control: ControlAPI) -> dict[str, Any]:
    """Functions exposed to the smolagents sandbox."""
    g = build_program_globals(perception, control)
    # build_program_globals includes non-functions (__builtins__, np, math).
    tools: dict[str, Any] = {}
    for k, v in g.items():
        if k == "__builtins__":
            continue
        if callable(v) or k in ("np", "numpy", "math"):
            # smolagents static tools should be callables; modules/constants go in state.
            if callable(v):
                tools[k] = v
    return tools


def _maybe_autocall_main(code: str) -> str:
    """Append a call to solve/main/run if the model defined but never called it."""
    for name in ("solve", "main", "run"):
        if not re.search(rf"\bdef\s+{name}\s*\(", code):
            continue
        # Ignore the definition itself; look for an actual call like solve()
        # (possibly with args) that is not `def solve(...):`.
        calls = [m for m in re.finditer(rf"\b{name}\s*\(", code)]
        def_calls = [m for m in re.finditer(rf"\bdef\s+{name}\s*\(", code)]
        if len(calls) <= len(def_calls):
            return code + f"\n\n{name}()\n"
    return code


def execute_program(
    code: str,
    perception: PerceptionAPI,
    control: ControlAPI,
    *,
    max_steps_budget: int | None = None,
    timeout_s: float | None = None,  # deprecated; ignored (kept for compat)
    max_loop_iterations: int | None = None,
) -> ProgramResult:
    """Execute a model-generated Python program against the live sim APIs.

    The code runs in-process inside the smolagents local Python executor (AST
    sandbox). For research use only; do not treat this as a hardened security
    boundary.

    ``max_steps_budget`` is enforced by the environment/control layer (the sim
    step wrapper). ``max_loop_iterations`` caps consecutive iterations for each
    ``for``/``while`` loop to prevent non-terminating programs.

    ``timeout_s`` is accepted for backward compatibility but ignored.
    """
    del timeout_s  # timeout removed; loop iteration limit is used instead
    del max_steps_budget  # enforced by env step wrapper

    limit = _DEFAULT_MAX_LOOP_ITERATIONS if max_loop_iterations is None else int(max_loop_iterations)
    _set_max_loop_iterations(limit)

    tools = _program_tools(perception, control)
    # Provide smolagents base python tools (print, range, len, etc.) plus our API.
    static_tools = {**_smol.BASE_PYTHON_TOOLS.copy(), **tools}
    # Provide common modules/names in state so code can use them without imports.
    state: dict[str, Any] = {
        "__name__": "__main__",
        "np": np,
        "numpy": np,
        "math": math,
    }
    # Also expose tools as variables.
    state.update(tools)

    code_to_run = _maybe_autocall_main(code)
    try:
        result, _is_final_answer = evaluate_python_code(
            code_to_run,
            static_tools=static_tools,
            custom_tools={},
            state=state,
            authorized_imports=list(set(BASE_BUILTIN_MODULES) | {"numpy"}),
            max_print_outputs_length=50000,
            timeout_seconds=None,
        )
        logs = str(state.get("_print_outputs", ""))
        return ProgramResult(success=True, stdout=logs, stderr="", error=None)
    except BaseException:
        logs = ""
        try:
            logs = str(state.get("_print_outputs", ""))
        except Exception:
            pass
        return ProgramResult(
            success=False,
            error=traceback.format_exc(),
            stdout=logs,
            stderr="",
        )
