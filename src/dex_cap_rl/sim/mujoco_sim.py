from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import mujoco
import numpy as np


@dataclass
class CameraRender:
    rgb: np.ndarray  # HxWx3 uint8
    width: int
    height: int
    camera_name: str


class MujocoSim:
    """Thin wrapper around MuJoCo model/data with rendering and state access."""

    def __init__(self, model_path: str | Path, gui: bool = False, realtime: bool | None = None):
        self.model_path = Path(model_path)
        self.model = mujoco.MjModel.from_xml_path(str(self.model_path))
        self.data = mujoco.MjData(self.model)
        self._renderer: mujoco.Renderer | None = None
        self._renderer_size: tuple[int, int] | None = None
        self._viewer = None
        self._gui = bool(gui)
        # Default to realtime pacing when GUI is enabled so motion is visible.
        self._realtime = bool(gui) if realtime is None else bool(realtime)
        if self._gui:
            self.launch_viewer()

    def launch_viewer(self) -> None:
        if self._viewer is not None:
            return
        import mujoco.viewer  # local import so headless runs don't require a viewer

        self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
        self.sync_viewer()

    def sync_viewer(self) -> None:
        if self._viewer is None:
            return
        if hasattr(self._viewer, "is_running") and not self._viewer.is_running():
            return
        self._viewer.sync()

    def close_viewer(self) -> None:
        if self._viewer is not None:
            try:
                self._viewer.close()
            except Exception:
                pass
            self._viewer = None

    def reset(self, keyframe_id: int | None = None) -> None:
        if keyframe_id is not None:
            mujoco.mj_resetDataKeyframe(self.model, self.data, keyframe_id)
        else:
            mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self.sync_viewer()

    def step(self, n: int = 1) -> None:
        for _ in range(max(1, n)):
            mujoco.mj_step(self.model, self.data)
            if self._viewer is not None:
                self.sync_viewer()
                if self._realtime:
                    time.sleep(float(self.model.opt.timestep))

    def forward(self) -> None:
        mujoco.mj_forward(self.model, self.data)
        self.sync_viewer()

    @property
    def time(self) -> float:
        return float(self.data.time)

    # --- state access ---

    def body_pos(self, name: str) -> np.ndarray:
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid < 0:
            raise KeyError(f"Unknown body: {name}")
        return self.data.xpos[bid].copy()

    def body_quat(self, name: str) -> np.ndarray:
        """Quaternion in wxyz format."""
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid < 0:
            raise KeyError(f"Unknown body: {name}")
        return self.data.xquat[bid].copy()

    def site_pos(self, name: str) -> np.ndarray:
        sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, name)
        if sid < 0:
            raise KeyError(f"Unknown site: {name}")
        return self.data.site_xpos[sid].copy()

    def joint_qpos(self, name: str) -> np.ndarray:
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            raise KeyError(f"Unknown joint: {name}")
        adr = int(self.model.jnt_qposadr[jid])
        dim = int(self.model.nq - adr) if jid == self.model.njnt - 1 else int(self.model.jnt_qposadr[jid + 1] - adr)
        return self.data.qpos[adr : adr + dim].copy()

    def joint_qvel(self, name: str) -> np.ndarray:
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            raise KeyError(f"Unknown joint: {name}")
        adr = self.model.jnt_dofadr[jid]
        if jid == self.model.njnt - 1:
            dim = self.model.nv - adr
        else:
            dim = self.model.jnt_dofadr[jid + 1] - adr
        return self.data.qvel[adr : adr + dim].copy()

    def set_joint_qpos(self, name: str, value: Sequence[float] | float) -> None:
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            raise KeyError(f"Unknown joint: {name}")
        adr = self.model.jnt_qposadr[jid]
        val = np.atleast_1d(np.asarray(value, dtype=float))
        self.data.qpos[adr : adr + len(val)] = val

    def joint_names(self) -> list[str]:
        names: list[str] = []
        for i in range(self.model.njnt):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, i)
            if name:
                names.append(name)
        return names

    def actuator_names(self) -> list[str]:
        names: list[str] = []
        for i in range(self.model.nu):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
            if name:
                names.append(name)
        return names

    # --- control ---

    def set_ctrl(self, name: str, value: float) -> None:
        aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        if aid < 0:
            raise KeyError(f"Unknown actuator: {name}")
        lo, hi = self.model.actuator_ctrlrange[aid]
        self.data.ctrl[aid] = float(np.clip(value, lo, hi))

    def get_ctrl(self, name: str) -> float:
        aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        if aid < 0:
            raise KeyError(f"Unknown actuator: {name}")
        return float(self.data.ctrl[aid])

    def set_ctrl_vector(self, values: Sequence[float]) -> None:
        arr = np.asarray(values, dtype=float)
        n = min(len(arr), self.model.nu)
        self.data.ctrl[:n] = arr[:n]

    def get_ctrl_vector(self) -> np.ndarray:
        return self.data.ctrl.copy()

    # --- rendering ---

    def render(self, camera: str = "hand_cam", width: int = 480, height: int = 480) -> CameraRender:
        if self._renderer is None or self._renderer_size != (width, height):
            if self._renderer is not None:
                self._renderer.close()
            self._renderer = mujoco.Renderer(self.model, height=height, width=width)
            self._renderer_size = (width, height)
        self._renderer.update_scene(self.data, camera=camera)
        rgb = self._renderer.render().copy()
        return CameraRender(rgb=rgb, width=width, height=height, camera_name=camera)

    def close(self) -> None:
        self.close_viewer()
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
