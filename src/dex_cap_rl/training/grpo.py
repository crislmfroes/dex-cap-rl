from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from dex_cap_rl.envs.base import BaseEnv
from dex_cap_rl.envs.inhand_cube import InHandCubeReorientationEnv
from dex_cap_rl.envs.panda_cube_lift import PandaCubeLiftEnv
from dex_cap_rl.envs.panda_cube_stack import PandaCubeStackEnv


def extract_python_code(text: str) -> str:
    """Extract Python code from a model completion.

    Handles raw code, ```python fences, or ``` fences.
    For multi-turn completions, prefers the last fenced block / last turn segment.
    """
    if not text:
        return ""
    # Multi-turn: feedback marker indicates next turn starts after it.
    marker = "Output only Python code."
    if marker in text:
        text = text.rsplit(marker, 1)[-1]
    # Prefer fenced python blocks; use last one
    py_blocks = re.findall(r"```python\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if py_blocks:
        return py_blocks[-1].strip()
    blocks = re.findall(r"```\s*(.*?)```", text, re.DOTALL)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


@dataclass
class RewardConfig:
    task: str = "inhand_cube_reorientation"
    image_size: int = 480
    max_episode_steps: int = 3000
    reward_mode: str = "dense"
    gui: bool = False
    max_loop_iterations: int = 100000
    max_turns: int = 1
    syntax_penalty: float = -1.0
    runtime_penalty: float = -0.5
    # Rollout video logging (stored in-memory pending buffer, flushed to wandb by a trainer callback).
    log_videos: bool = False
    video_log_every: int = 10  # capture videos every N reward calls (~training steps)
    video_max_per_log: int = 1  # max videos captured per logging batch
    video_stride: int = 5  # capture a frame every N sim steps
    video_max_frames: int = 240
    video_fps: int = 20
    video_size: int = 320
    video_camera: str | None = None
    # Robosuite perception backend.
    perception_mode: str = "sam3"
    sam3_model: str = "unsloth/sam3.1"
    sam3_4bit: bool = True
    sam3_device: str | None = None
    sam3_threshold: float = 0.3
    sam3_mask_threshold: float = 0.5
    sam3_resolution: int = 256


def _make_env(
    task: str,
    image_size: int,
    max_episode_steps: int,
    reward_mode: str = "dense",
    gui: bool = False,
    max_loop_iterations: int = 100000,
    *,
    perception_mode: str = "sam3",
    sam3_model: str = "unsloth/sam3.1",
    sam3_4bit: bool = True,
    sam3_device: str | None = None,
    sam3_threshold: float = 0.3,
    sam3_mask_threshold: float = 0.5,
    sam3_resolution: int = 256,
) -> BaseEnv:
    if task == "inhand_cube_reorientation":
        env = InHandCubeReorientationEnv(image_size=image_size, max_episode_steps=max_episode_steps, gui=gui)
    elif task == "panda_cube_lift":
        env = PandaCubeLiftEnv(image_size=image_size, max_episode_steps=max_episode_steps, reward_mode=reward_mode, gui=gui)
    elif task == "panda_cube_stack":
        env = PandaCubeStackEnv(image_size=image_size, max_episode_steps=max_episode_steps, reward_mode=reward_mode, gui=gui)
    elif task.startswith("robosuite_"):
        from dex_cap_rl.envs.robosuite_env import RobosuiteTaskEnv
        env_name = task[len("robosuite_"):]
        env = RobosuiteTaskEnv(
            env_name=env_name,
            image_size=image_size,
            max_episode_steps=max_episode_steps,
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
    else:
        raise ValueError(f"Unknown task: {task}")
    env.max_loop_iterations = int(max_loop_iterations)
    return env


class ProgramReward:
    """Stateful reward function for single-turn GRPO.

    TRL calls reward functions with keyword args including completions and any
    dataset columns (e.g. task_json). This class keeps simulator envs and
    scores each completion by executing the generated program.
    """

    def __init__(self, config: RewardConfig | None = None):
        self.config = config or RewardConfig()
        self._envs: dict[str, BaseEnv] = {}
        self._reward_call_count = 0
        self._pending_videos: list[dict[str, Any]] = []

    def _get_env(self, task: str) -> BaseEnv:
        if task not in self._envs:
            self._envs[task] = _make_env(
                task,
                self.config.image_size,
                self.config.max_episode_steps,
                self.config.reward_mode,
                gui=self.config.gui,
                max_loop_iterations=self.config.max_loop_iterations,
                perception_mode=self.config.perception_mode,
                sam3_model=self.config.sam3_model,
                sam3_4bit=self.config.sam3_4bit,
                sam3_device=self.config.sam3_device,
                sam3_threshold=self.config.sam3_threshold,
                sam3_mask_threshold=self.config.sam3_mask_threshold,
                sam3_resolution=self.config.sam3_resolution,
            )
        return self._envs[task]

    def __call__(
        self,
        completions: list[Any],
        task_json: list[str] | None = None,
        task_name: list[str] | None = None,
        **kwargs: Any,
    ) -> list[float]:
        rewards: list[float] = []
        n = len(completions)
        task_json = task_json or ["{}"] * n
        task_name = task_name or [self.config.task] * n

        capture_flags = [False] * n
        if self.config.log_videos and n > 0:
            every = max(1, int(self.config.video_log_every))
            if self._reward_call_count % every == 0:
                k = min(max(0, int(self.config.video_max_per_log)), n)
                for i in range(k):
                    capture_flags[i] = True
            self._reward_call_count += 1

        for i, (completion, task_str, tname) in enumerate(zip(completions, task_json, task_name)):
            rewards.append(self._score_one(completion, task_str, tname, capture_video=capture_flags[i]))
        return rewards

    def pop_pending_videos(self) -> list[dict[str, Any]]:
        """Return and clear videos captured by recent reward calls."""
        videos = self._pending_videos
        self._pending_videos = []
        return videos

    def close(self) -> None:
        """Release cached environments (and their render contexts)."""
        for env in self._envs.values():
            try:
                env.close()
            except Exception:
                pass
            sim = getattr(env, "sim", None)
            if sim is not None:
                try:
                    sim.close()
                except Exception:
                    pass
        self._envs.clear()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _completion_to_text(self, completion: Any) -> str:
        # TRL may pass a string or a chat-style list of messages/parts
        if isinstance(completion, str):
            return completion
        if isinstance(completion, list):
            parts: list[str] = []
            for item in completion:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    content = item.get("content", "")
                    if isinstance(content, str):
                        parts.append(content)
                    elif isinstance(content, list):
                        for p in content:
                            if isinstance(p, dict) and p.get("type") == "text":
                                parts.append(p.get("text", ""))
                            elif isinstance(p, str):
                                parts.append(p)
            return "\n".join(parts)
        return str(completion)

    def _score_one(
        self,
        completion: Any,
        task_str: str,
        task_name: str,
        capture_video: bool = False,
    ) -> float:
        text = self._completion_to_text(completion)
        code = extract_python_code(text)
        print('----------------')
        print(code)
        if not code:
            return float(self.config.syntax_penalty)

        try:
            task = json.loads(task_str)
        except Exception:
            task = {}

        name = task.get("name") or task_name or self.config.task
        env = self._get_env(name)

        # Reset env to the same task the prompt was built for.
        env.reset(task=task)

        recorder = None
        if capture_video and self.config.log_videos:
            try:
                from dex_cap_rl.training.video import FrameRecorder

                recorder = FrameRecorder(
                    env,
                    camera=self.config.video_camera or getattr(env, "camera_name", None),
                    width=self.config.video_size,
                    height=self.config.video_size,
                    stride=self.config.video_stride,
                    max_frames=self.config.video_max_frames,
                    fps=self.config.video_fps,
                )
                recorder.start()
            except Exception:
                recorder = None

        result = None
        try:
            result = env.run_program(code)
        finally:
            if recorder is not None:
                try:
                    recorder.stop()
                except Exception:
                    recorder = None

        assert result is not None
        reward = float(result.reward)
        if not result.program_result or not result.program_result.success:
            # Program crashed or hit budget; keep dense env reward but add penalty.
            reward += float(self.config.runtime_penalty)
        # Small bonus for producing syntactically valid, executable code.
        if result.program_result and result.program_result.success:
            reward += 0.1

        if recorder is not None and self.config.log_videos:
            try:
                video = recorder.encode(tag=f"rollout_{name}")
                if video is not None:
                    success = bool(result.info.get("success", False))
                    video["task"] = name
                    video["reward"] = float(reward)
                    video["success"] = success
                    video["caption"] = f"task={name} reward={float(reward):.3f} success={success}"
                    self._pending_videos.append(video)
            except Exception:
                pass

        return float(reward)
    
    @property
    def __name__(self):
        return "ProgramReward"


def make_reward_fn(config: RewardConfig | None = None):
    """Return a callable reward function suitable for TRL GRPOTrainer."""
    scorer = ProgramReward(config=config)
    return scorer


def make_multi_turn_rollout_func(config: RewardConfig | None = None, dataset: Any | None = None):
    """Create a TRL GRPO rollout_func for multi-turn code execution feedback.

    The model generates Python code, the env executes it, and execution feedback
    is appended as a user message for the next turn (up to max_turns).
    """
    cfg = config or RewardConfig()
    scorer = ProgramReward(cfg)

    # Lookup PIL images by (task_name, task_json) (dataset may serialize nested
    # PIL objects). The composite key avoids cross-task collisions.
    image_by_key: dict[tuple[str, str], Any] = {}
    if dataset is not None:
        try:
            for row in dataset:
                tj = row.get("task_json")
                tn = row.get("task_name")
                img = row.get("image")
                if isinstance(tj, str) and img is not None:
                    image_by_key[(str(tn), tj)] = img
        except Exception:
            pass

    def rollout_func(prompts: list, trainer):
        import torch

        processing_class = trainer.processing_class
        model = trainer.model
        device = trainer.accelerator.device
        tokenizer = getattr(processing_class, "tokenizer", processing_class)

        max_turns = max(1, int(cfg.max_turns))
        max_completion_length = int(getattr(trainer.args, "max_completion_length", 512))
        temperature = float(getattr(trainer.args, "temperature", 0.8))
        top_p = getattr(trainer.args, "top_p", None)

        def _clean_messages(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
            meta: dict[str, Any] = {}
            cleaned = []
            for msg in messages:
                if not isinstance(msg, dict):
                    cleaned.append(msg)
                    continue
                m = dict(msg)
                for k in ("task_json", "task_name", "_pil_image"):
                    if k in m and k not in meta:
                        meta[k] = m.pop(k)
                cleaned.append(m)
            return cleaned, meta

        def _extract_images(messages: list[dict[str, Any]], meta: dict[str, Any] | None = None) -> list[Any]:
            images: list[Any] = []
            # Prefer dataset lookup by (task_name, task_json) (nested PIL images
            # may be serialized by datasets).
            if meta:
                tj = meta.get("task_json")
                tn = str(meta.get("task_name") or cfg.task)
                if isinstance(tj, str) and (tn, tj) in image_by_key:
                    images.append(image_by_key[(tn, tj)])
                    return images
                img = meta.get("_pil_image")
                if img is not None:
                    # Handle HF dict-serialized image
                    if isinstance(img, dict) and "bytes" in img and img["bytes"] is not None:
                        from PIL import Image as _Image
                        import io as _io
                        img = _Image.open(_io.BytesIO(img["bytes"]))
                    elif isinstance(img, dict) and "path" in img and img["path"]:
                        from PIL import Image as _Image
                        img = _Image.open(img["path"])
                    if not isinstance(img, dict):
                        images.append(img)
                        return images
            for m in messages:
                content = m.get("content", []) if isinstance(m, dict) else []
                if isinstance(content, list):
                    for part in content:
                        if isinstance(part, dict) and part.get("type") == "image":
                            img = part.get("image")
                            if img is not None and not isinstance(img, str):
                                images.append(img)
            return images

        def _tokenize_messages(messages: list[dict[str, Any]], add_generation_prompt: bool, meta: dict[str, Any] | None = None) -> dict[str, Any]:
            text = processing_class.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=add_generation_prompt
            )
            images = _extract_images(messages, meta)
            kwargs: dict[str, Any] = dict(text=[text], return_tensors="pt", padding=False)
            if images:
                kwargs["images"] = images
            proc = processing_class(**kwargs)
            return {k: v.to(device) if hasattr(v, "to") else v for k, v in proc.items()}

        all_prompt_ids = []
        all_completion_ids = []
        all_logprobs = []
        all_env_mask = []

        for prompt in prompts:
            raw_messages = list(prompt) if isinstance(prompt, list) else [{"role": "user", "content": [{"type": "text", "text": str(prompt)}]}]
            messages, meta = _clean_messages(raw_messages)

            task_name = meta.get("task_name") or cfg.task
            task_str = meta.get("task_json") or "{}"
            try:
                task = json.loads(task_str)
            except Exception:
                task = {}
            name = task.get("name") or task_name or cfg.task
            env = scorer._get_env(name)
            env.reset(task=task)

            prompt_inputs = _tokenize_messages(messages, add_generation_prompt=True, meta=meta)
            prompt_ids = prompt_inputs["input_ids"][0].detach().cpu().tolist()

            completion_ids: list[int] = []
            completion_logprobs: list[float] = []
            env_mask: list[int] = []
            conversation = list(messages)

            for turn in range(max_turns):
                model_inputs = _tokenize_messages(conversation, add_generation_prompt=True, meta=meta)
                input_len = int(model_inputs["input_ids"].shape[-1])

                gen_kwargs: dict[str, Any] = {
                    "max_new_tokens": max_completion_length,
                    "do_sample": temperature > 0,
                    "return_dict_in_generate": True,
                    "output_scores": True,
                }
                if temperature > 0:
                    gen_kwargs["temperature"] = temperature
                if top_p is not None:
                    gen_kwargs["top_p"] = top_p
                pad_id = getattr(tokenizer, "pad_token_id", None)
                eos_id = getattr(tokenizer, "eos_token_id", None)
                if pad_id is not None:
                    gen_kwargs["pad_token_id"] = pad_id
                if eos_id is not None:
                    gen_kwargs["eos_token_id"] = eos_id

                with torch.no_grad():
                    outputs = model.generate(**model_inputs, **gen_kwargs)

                seq = outputs.sequences[0]
                gen_ids = seq[input_len:].detach().cpu().tolist()
                gen_logprobs = [0.0] * len(gen_ids)
                try:
                    scores = getattr(outputs, "scores", None)
                    if scores:
                        for i, score in enumerate(scores[: len(gen_ids)]):
                            tok = int(gen_ids[i])
                            lp = torch.log_softmax(score[0].float(), dim=-1)[tok].item()
                            gen_logprobs[i] = float(lp)
                except Exception:
                    pass

                completion_ids.extend(gen_ids)
                completion_logprobs.extend(gen_logprobs)
                env_mask.extend([1] * len(gen_ids))

                gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
                code = extract_python_code(gen_text)
                result = env.run_program(code) if code else None
                env.close()

                if turn == max_turns - 1:
                    break

                if result is None:
                    feedback = "No executable Python code was found. Please output only Python code."
                else:
                    err = result.info.get("program_error")
                    feedback = (
                        f"Execution feedback (turn {turn + 1}/{max_turns}):\n"
                        f"program_success={result.info.get('program_success')}\n"
                        f"reward={float(result.reward):.4f}\n"
                        f"success={bool(result.info.get('success', False))}\n"
                        f"steps_used={result.info.get('steps_used')}\n"
                    )
                    if err:
                        feedback += f"error={str(err).strip()[-800:]}\n"
                    feedback += "Use this feedback and write an improved Python program. Output only Python code."

                conversation.append({"role": "assistant", "content": [{"type": "text", "text": gen_text}]})
                conversation.append({"role": "user", "content": [{"type": "text", "text": feedback}]})

                # Tokenize the conversation up to next generation prompt and take delta as env tokens.
                next_inputs = _tokenize_messages(conversation, add_generation_prompt=True, meta=meta)
                next_prompt_ids = next_inputs["input_ids"][0].detach().cpu().tolist()
                prev_len = len(prompt_ids) + len(completion_ids)
                if len(next_prompt_ids) > prev_len:
                    delta_ids = next_prompt_ids[prev_len:]
                else:
                    # Fallback: tokenize feedback only (less accurate but keeps training running)
                    delta_ids = tokenizer(feedback, add_special_tokens=False)["input_ids"]
                completion_ids.extend(delta_ids)
                completion_logprobs.extend([0.0] * len(delta_ids))
                env_mask.extend([0] * len(delta_ids))

            all_prompt_ids.append(prompt_ids)
            all_completion_ids.append(completion_ids)
            all_logprobs.append(completion_logprobs)
            all_env_mask.append(env_mask)

        return {
            "prompt_ids": all_prompt_ids,
            "completion_ids": all_completion_ids,
            "logprobs": all_logprobs,
            "env_mask": all_env_mask,
        }

    # Expose cleanup so callers can release cached sims/render contexts.
    rollout_func.close = scorer.close  # type: ignore[attr-defined]
    return rollout_func
