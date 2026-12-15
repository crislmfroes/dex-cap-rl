from __future__ import annotations

"""Rollout video capture utilities used during GRPO training.

The recorder wraps ``env.sim.step`` so any sim step performed while a generated
program runs (including IK helpers that step internally) is captured at a fixed
stride. Frames are encoded to mp4 when an ffmpeg backend is available, otherwise
to GIF.
"""

import tempfile
import uuid
from pathlib import Path
from typing import Any

import numpy as np


def save_frames_to_video(
    frames: list[np.ndarray],
    path: str | Path,
    fps: int = 20,
) -> Path | None:
    """Encode frames (HxWx3 uint8) to mp4, falling back to GIF if needed."""
    if not frames:
        return None
    import imageio.v2 as imageio

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        writer = imageio.get_writer(str(path), fps=fps)
        try:
            for frame in frames:
                writer.append_data(frame)
        finally:
            writer.close()
        return path
    except Exception:
        try:
            path.unlink(missing_ok=True)
        except Exception:
            pass
        gif_path = path.with_suffix(".gif")
        try:
            imageio.mimsave(str(gif_path), frames, fps=fps)
            return gif_path
        except Exception:
            try:
                gif_path.unlink(missing_ok=True)
            except Exception:
                pass
            return None


class FrameRecorder:
    """Capture rendered frames while a program executes.

    Usage::

        rec = FrameRecorder(env, stride=5, max_frames=240)
        rec.start()
        try:
            env.run_program(code)
        finally:
            frames = rec.stop()
    """

    def __init__(
        self,
        env: Any,
        camera: str | None = None,
        width: int = 320,
        height: int = 320,
        stride: int = 5,
        max_frames: int = 240,
        fps: int = 20,
    ):
        self.env = env
        self.sim = env.sim
        self.camera = camera or getattr(env, "camera_name", "hand_cam")
        self.width = int(width)
        self.height = int(height)
        self.stride = max(1, int(stride))
        self.max_frames = max(1, int(max_frames))
        self.fps = int(fps)
        self.frames: list[np.ndarray] = []
        self._orig_step = None
        self._count = 0

    def _capture(self) -> None:
        if len(self.frames) >= self.max_frames:
            return
        try:
            render = self.sim.render(camera=self.camera, width=self.width, height=self.height)
            self.frames.append(np.asarray(render.rgb).copy())
        except Exception:
            # Rendering should never crash training.
            pass

    def start(self) -> None:
        self._capture()
        self._orig_step = self.sim.step

        def step(n: int = 1) -> None:
            self._orig_step(n)
            self._count += max(1, int(n))
            if self._count % self.stride == 0:
                self._capture()

        self.sim.step = step  # type: ignore[method-assign]

    def stop(self) -> list[np.ndarray]:
        if self._orig_step is not None:
            self.sim.step = self._orig_step  # type: ignore[method-assign]
            self._orig_step = None
        self._capture()
        return self.frames

    def encode(self, tag: str = "rollout") -> dict[str, Any] | None:
        """Encode captured frames to a temp video file."""
        if not self.frames:
            return None
        tmp_dir = Path(tempfile.gettempdir()) / "dex_cap_rl_videos"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{tag}_{uuid.uuid4().hex[:12]}"
        path = save_frames_to_video(self.frames, tmp_dir / f"{stem}.mp4", fps=self.fps)
        if path is None:
            return None
        fmt = path.suffix.lstrip(".").lower() or "mp4"
        return {
            "path": str(path),
            "format": fmt,
            "fps": self.fps,
            "num_frames": len(self.frames),
        }


def make_wandb_video_callback(reward_fn):
    """Create a TrainerCallback that flushes pending rollout videos to wandb.

    The reward function captures videos into an in-memory pending buffer. This
    callback logs them at the end of each training step (and at train end) when
    a wandb run is active, then removes the temporary video files.
    """
    from transformers import TrainerCallback

    class WandbRolloutVideoCallback(TrainerCallback):
        @staticmethod
        def _cleanup(videos):
            for v in videos:
                try:
                    Path(v["path"]).unlink(missing_ok=True)
                except Exception:
                    pass

        def _flush(self, state, control):
            try:
                videos = reward_fn.pop_pending_videos()
            except Exception:
                videos = []
            if not videos:
                return control

            try:
                import wandb
            except Exception:
                wandb = None

            is_main = bool(getattr(state, "is_world_process_zero", True))
            if wandb is None or getattr(wandb, "run", None) is None or not is_main:
                self._cleanup(videos)
                return control

            logs = {}
            for i, v in enumerate(videos):
                try:
                    logs[f"rollout/video_{i}"] = wandb.Video(
                        v["path"],
                        fps=int(v.get("fps", 20)),
                        format=v.get("format", "mp4"),
                        caption=v.get("caption", ""),
                    )
                except Exception:
                    pass
            if logs:
                try:
                    wandb.log(logs, step=int(getattr(state, "global_step", 0)))
                except Exception:
                    pass
            self._cleanup(videos)
            return control

        def on_step_end(self, args, state, control, **kwargs):
            return self._flush(state, control)

        def on_train_end(self, args, state, control, **kwargs):
            return self._flush(state, control)

    return WandbRolloutVideoCallback()
