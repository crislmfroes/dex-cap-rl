from __future__ import annotations

"""Robosuite task wrappers.

Provides a generic BaseEnv wrapper around robosuite manipulation tasks so they
can be used with the same program-execution / reward pipeline as native envs.
"""

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from PIL import Image

from dex_cap_rl.api.control import ControlAPI
from dex_cap_rl.api.perception import ObjectSpec, PerceptionAPI
from dex_cap_rl.envs.base import BaseEnv, Observation
from dex_cap_rl.sim.camera import (
    CameraPose,
    RGBDFrame,
    camera_cv_pose,
    intrinsics_from_fovy,
)
@dataclass
class CameraRender:
    rgb: np.ndarray
    width: int = 0
    height: int = 0
    camera_name: str = "" 

# --- quaternion helpers for optional orientation control ---------------------

def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product, wxyz convention."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])


def _quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]])


def _quat_to_axis_angle(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    n = float(np.linalg.norm(q))
    if n < 1e-9:
        return np.zeros(3)
    q = q / n
    w = float(np.clip(q[0], -1.0, 1.0))
    angle = 2.0 * np.arccos(w)
    s = float(np.sqrt(max(0.0, 1.0 - w * w)))
    if s < 1e-6:
        return np.zeros(3)
    axis = q[1:4] / s
    if angle > np.pi:
        angle = 2 * np.pi - angle
        axis = -axis
    return axis * angle


def _patch_robosuite_mujoco4_compat() -> None:
    """Patch robosuite binding utils for mujoco 4.x API changes (best-effort)."""
    try:
        from robosuite.utils import binding_utils
        import mujoco
    except Exception:
        return

    MjModel = binding_utils.MjModel
    MjData = binding_utils.MjData

    if not getattr(MjModel.get_joint_qpos_addr, "_dex_cap_rl_patched", False):
        def get_joint_qpos_addr(self, name):
            joint_id = self.joint_name2id(name)
            joint_type = int(self.jnt_type[joint_id])
            joint_addr = int(self.jnt_qposadr[joint_id])
            if joint_type == int(mujoco.mjtJoint.mjJNT_FREE):
                ndim = 7
            elif joint_type == int(mujoco.mjtJoint.mjJNT_BALL):
                ndim = 4
            else:
                assert joint_type in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
                ndim = 1
            if ndim == 1:
                return joint_addr
            return (joint_addr, joint_addr + ndim)

        def get_joint_qvel_addr(self, name):
            joint_id = self.joint_name2id(name)
            joint_type = int(self.jnt_type[joint_id])
            joint_addr = int(self.jnt_dofadr[joint_id])
            if joint_type == int(mujoco.mjtJoint.mjJNT_FREE):
                ndim = 6
            elif joint_type == int(mujoco.mjtJoint.mjJNT_BALL):
                ndim = 3
            else:
                assert joint_type in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
                ndim = 1
            if ndim == 1:
                return joint_addr
            return (joint_addr, joint_addr + ndim)

        get_joint_qpos_addr._dex_cap_rl_patched = True  # type: ignore[attr-defined]
        get_joint_qvel_addr._dex_cap_rl_patched = True  # type: ignore[attr-defined]
        MjModel.get_joint_qpos_addr = get_joint_qpos_addr
        MjModel.get_joint_qvel_addr = get_joint_qvel_addr

    # mujoco 4.x: qM renamed/changed; some robosuite code expects .qM
    if not hasattr(MjData, "qM"):
        try:
            MjData.qM = property(lambda self: self._data.M)
        except Exception:
            pass

    # mj_fullM signature changed in mujoco 4.x: (M, D, dst) or (m, dst, d)
    if not getattr(mujoco, "_dex_cap_rl_fullm_patched", False):
        _orig_fullM = mujoco.mj_fullM
        def _compat_fullM(*args):
            try:
                return _orig_fullM(*args)
            except TypeError:
                # robosuite older call style: mj_fullM(model, dst, qM_array) not supported
                # Try mujoco 4.x style: mj_fullM(model, dst, data)
                if len(args) == 3:
                    m, dst, third = args
                    # third may be qM array; try passing data-like is impossible here.
                    # Fallback: fill via mj_fullM(model, dst, data) if a data is attached.
                    raise
                raise
        # don't replace globally; too risky
        mujoco._dex_cap_rl_fullm_patched = True


_patch_robosuite_mujoco4_compat()


# --- object naming / prompts ------------------------------------------------


def _rgba_to_color(rgba: Any) -> str | None:
    """Best-effort color name from an object's RGBA value."""
    if rgba is None:
        return None
    try:
        arr = np.asarray(rgba, dtype=float).reshape(-1)
    except Exception:
        return None
    if arr.size < 3:
        return None
    r, g, b = float(arr[0]), float(arr[1]), float(arr[2])
    peak = max(r, g, b)
    if peak < 0.35:
        return None
    if r > 0.6 and g < 0.45 and b < 0.45:
        return "red"
    if g > 0.6 and r < 0.45 and b < 0.45:
        return "green"
    if b > 0.6 and r < 0.45 and g < 0.45:
        return "blue"
    if r > 0.6 and g > 0.6 and b < 0.4:
        return "yellow"
    return None


_KNOWN_OBJECT_NOUNS = (
    "cube",
    "can",
    "milk",
    "bread",
    "cereal",
    "hammer",
    "nut",
    "peg",
    "door",
    "handle",
)


def _object_noun(name: str) -> str:
    """Map an attribute/body stem to a human/SAM3-friendly object noun."""
    key = str(name).strip().lower().replace("-", "_")
    for noun in _KNOWN_OBJECT_NOUNS:
        if key.startswith(noun):
            if noun == "milk":
                return "milk carton"
            if noun == "cereal":
                return "cereal box"
            if noun == "handle":
                return "door handle"
            return noun
    return key


class RobosuiteSimAdapter:
    """Duck-typed adapter making a robosuite sim look like dex_cap_rl MujocoSim."""

    def __init__(
        self,
        rs_sim: Any,
        *,
        gui: bool = False,
        realtime: bool | None = None,
        render_visual_mesh: bool = True,
        render_collision_mesh: bool = False,
        rs_env: Any = None,
    ):
        import mujoco

        self.rs_sim = rs_sim
        self.model = rs_sim.model._model if hasattr(rs_sim.model, "_model") else rs_sim.model
        self.data = rs_sim.data._data if hasattr(rs_sim.data, "_data") else rs_sim.data
        self._renderer: mujoco.Renderer | None = None
        self._renderer_size: tuple[int, int] | None = None
        self._rgbd_renderer: mujoco.Renderer | None = None
        self._rgbd_renderer_size: tuple[int, int] | None = None
        self._seg_renderer: mujoco.Renderer | None = None
        self._seg_renderer_size: tuple[int, int] | None = None
        self.gui = gui
        self.realtime = bool(gui) if realtime is None else bool(realtime)
        self._viewer = None
        self._step_dt = float(self.model.opt.timestep)
        self._last_step_wall: float | None = None

        # When set, `step()` routes through robosuite's controller (`rs_env.step`)
        # rather than a raw `mj_step`.  Required for OSC_POSE so that torques are
        # recomputed from the commanded delta every step.
        self._rs_env = rs_env
        # Current gripper command in robosuite convention: -1 = close, +1 = open,
        # 0 = hold.  Tracked here so IK loops and `step()` don't clobber it.
        self._gripper_action: float = 0.0

        self.render_visual_mesh = bool(render_visual_mesh)
        self.render_collision_mesh = bool(render_collision_mesh)
        self._vopt = mujoco.MjvOption()
        self._vopt.geomgroup[0] = 1 if self.render_collision_mesh else 0
        self._vopt.geomgroup[1] = 1 if self.render_visual_mesh else 0

        if self.gui:
            self.launch_viewer()

    @property
    def time(self) -> float:
        return float(self.data.time)

    def launch_viewer(self) -> None:
        if self._viewer is not None:
            return
        import mujoco.viewer  # local import so headless runs don't require a viewer

        self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
        # Match the offscreen renderer's geom groups in the interactive viewer,
        # otherwise the GUI draws collision meshes over the visual meshes.
        try:
            self._viewer.opt.geomgroup[:] = self._vopt.geomgroup[:]
        except Exception:
            pass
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

     # --- step routing --------------------------------------------------------

    def set_gripper_action(self, value: float) -> None:
        """Record the desired gripper command (-1 close … +1 open)."""
        self._gripper_action = float(np.clip(value, -1.0, 1.0))

    def _neutral_action(self) -> np.ndarray:
        """Zero-delta EEF action that holds the pose and the current gripper."""
        action = np.zeros(self._rs_env.action_dim)
        action[-1] = self._gripper_action
        return action

    def step(self, n: int = 1) -> None:
        import time
        n = max(1, int(n))
        if self._rs_env is not None:
            # Route through robosuite's controller so the OSC/gripper
            # integration runs each step.  A neutral action holds the pose.
            action = self._neutral_action()
            ctrl_dt = 1.0 / float(getattr(self._rs_env, "control_freq", 20))
            for _ in range(n):
                self._rs_env.step(action)
                self.sync_viewer()
                if self.realtime:
                    now = time.perf_counter()
                    if self._last_step_wall is not None:
                        sleep_s = ctrl_dt - (now - self._last_step_wall)
                        if sleep_s > 0:
                            time.sleep(sleep_s)
                    self._last_step_wall = time.perf_counter()
        else:
            import mujoco
            for _ in range(n):
                mujoco.mj_step(self.model, self.data)
                self.sync_viewer()
                if self.realtime:
                    now = time.perf_counter()
                    if self._last_step_wall is not None:
                        sleep_s = self._step_dt - (now - self._last_step_wall)
                        if sleep_s > 0:
                            time.sleep(sleep_s)
                    self._last_step_wall = time.perf_counter()

    def reset(self, keyframe_id: int | None = None) -> None:
        import mujoco

        if keyframe_id is None:
            mujoco.mj_resetData(self.model, self.data)
        else:
            mujoco.mj_resetDataKeyframe(self.model, self.data, keyframe_id)
        mujoco.mj_forward(self.model, self.data)

    def forward(self) -> None:
        import mujoco

        mujoco.mj_forward(self.model, self.data)

    def step(self, n: int = 1) -> None:
        import mujoco
        import time

        for _ in range(max(1, int(n))):
            mujoco.mj_step(self.model, self.data)
            self.sync_viewer()
            if self.realtime:
                now = time.perf_counter()
                if self._last_step_wall is not None:
                    sleep_s = self._step_dt - (now - self._last_step_wall)
                    if sleep_s > 0:
                        time.sleep(sleep_s)
                self._last_step_wall = time.perf_counter()

    def _get_renderer(self, width: int, height: int):
        import mujoco

        key = (width, height)
        if self._renderer is None or self._renderer_size != key:
            if self._renderer is not None:
                self._renderer.close()
            self._renderer = mujoco.Renderer(self.model, height=height, width=width)
            self._renderer_size = key
        return self._renderer

    def render(self, camera: str | None = None, width: int = 480, height: int = 480) -> CameraRender:
        import mujoco

        renderer = self._get_renderer(width, height)
        if camera is None:
            renderer.update_scene(self.data, scene_option=self._vopt)
        else:
            cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
            if cam_id < 0:
                raise ValueError(f"Unknown camera '{camera}'")
            renderer.update_scene(self.data, camera=camera, scene_option=self._vopt)
        rgb = renderer.render().copy()
        return CameraRender(rgb=rgb, width=width, height=height, camera_name=camera or "")

    def _camera_id(self, camera: str) -> int:
        import mujoco

        cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
        if cam_id < 0:
            raise ValueError(f"Unknown camera '{camera}'")
        return int(cam_id)

    def _get_rgbd_renderer(self, width: int, height: int):
        import mujoco

        key = (width, height)
        if self._rgbd_renderer is None or self._rgbd_renderer_size != key:
            if self._rgbd_renderer is not None:
                self._rgbd_renderer.close()
            self._rgbd_renderer = mujoco.Renderer(self.model, height=height, width=width)
            self._rgbd_renderer_size = key
        return self._rgbd_renderer

    def _get_seg_renderer(self, width: int, height: int):
        import mujoco

        key = (width, height)
        if self._seg_renderer is None or self._seg_renderer_size != key:
            if self._seg_renderer is not None:
                self._seg_renderer.close()
            self._seg_renderer = mujoco.Renderer(self.model, height=height, width=width)
            self._seg_renderer_size = key
        return self._seg_renderer

    def render_rgbd(
        self, camera: str = "agentview", width: int = 256, height: int = 256
    ) -> RGBDFrame:
        """Render RGB + metric depth and return the matching camera calibration."""
        renderer = self._get_rgbd_renderer(width, height)
        cam_id = self._camera_id(camera)
        renderer.update_scene(self.data, camera=camera, scene_option=self._vopt)
        rgb = renderer.render().copy()

        renderer.enable_depth_rendering()
        try:
            depth = renderer.render().copy()
        finally:
            try:
                renderer.disable_depth_rendering()
            except Exception:
                pass

        intrinsics = intrinsics_from_fovy(
            float(self.model.cam_fovy[cam_id]), width, height
        )
        pose = camera_cv_pose(self.data.cam_xpos[cam_id], self.data.cam_xmat[cam_id])
        return RGBDFrame(
            rgb=rgb,
            depth=depth,
            intrinsics=intrinsics,
            pose=pose,
            camera_name=camera,
        )

    def render_segmentation(
        self, camera: str = "agentview", width: int = 256, height: int = 256
    ) -> np.ndarray:
        """Render MuJoCo's ``(H, W, 2)`` ground-truth segmentation buffer."""
        renderer = self._get_seg_renderer(width, height)
        self._camera_id(camera)
        renderer.enable_segmentation_rendering()
        try:
            renderer.update_scene(self.data, camera=camera, scene_option=self._vopt)
            seg = renderer.render().copy()
        finally:
            try:
                renderer.disable_segmentation_rendering()
            except Exception:
                pass
        return seg

    def close(self) -> None:
        for name in ("_renderer", "_rgbd_renderer", "_seg_renderer"):
            renderer = getattr(self, name, None)
            if renderer is not None:
                try:
                    renderer.close()
                except Exception:
                    pass
                setattr(self, name, None)
        self.close_viewer()

    # --- name/index helpers ---
    def _id(self, objtype: Any, name: str) -> int:
        import mujoco

        idx = mujoco.mj_name2id(self.model, objtype, name)
        if idx < 0:
            raise KeyError(f"Unknown {objtype} name: {name}")
        return int(idx)

    def body_id(self, name: str) -> int:
        import mujoco

        return self._id(mujoco.mjtObj.mjOBJ_BODY, name)

    def site_id(self, name: str) -> int:
        import mujoco

        return self._id(mujoco.mjtObj.mjOBJ_SITE, name)

    def geom_id(self, name: str) -> int:
        import mujoco

        return self._id(mujoco.mjtObj.mjOBJ_GEOM, name)

    def joint_id(self, name: str) -> int:
        import mujoco

        return self._id(mujoco.mjtObj.mjOBJ_JOINT, name)

    def actuator_id(self, name: str) -> int:
        import mujoco

        return self._id(mujoco.mjtObj.mjOBJ_ACTUATOR, name)

    def body_pos(self, name: str) -> np.ndarray:
        return self.data.xpos[self.body_id(name)].copy()

    def body_quat(self, name: str) -> np.ndarray:
        return self.data.xquat[self.body_id(name)].copy()

    def geom_pos(self, name: str) -> np.ndarray:
        return self.data.geom_xpos[self.geom_id(name)].copy()

    def site_pos(self, name: str) -> np.ndarray:
        return self.data.site_xpos[self.site_id(name)].copy()

    def joint_qpos(self, name: str) -> np.ndarray:
        import mujoco

        jid = self.joint_id(name)
        adr = int(self.model.jnt_qposadr[jid])
        jtype = int(self.model.jnt_type[jid])
        dim = {int(mujoco.mjtJoint.mjJNT_FREE): 7, int(mujoco.mjtJoint.mjJNT_BALL): 4}.get(jtype, 1)
        return self.data.qpos[adr: adr + dim].copy()

    def set_joint_qpos(self, name: str, value: Any) -> None:
        import mujoco

        jid = self.joint_id(name)
        adr = int(self.model.jnt_qposadr[jid])
        jtype = int(self.model.jnt_type[jid])
        dim = {int(mujoco.mjtJoint.mjJNT_FREE): 7, int(mujoco.mjtJoint.mjJNT_BALL): 4}.get(jtype, 1)
        val = np.atleast_1d(np.asarray(value, dtype=float))
        if val.shape != (dim,):
            raise ValueError(f"Joint {name} expects qpos dim {dim}, got {val.shape}")
        self.data.qpos[adr: adr + dim] = val

    def get_ctrl(self, name: str) -> float:
        return float(self.data.ctrl[self.actuator_id(name)])

    def set_ctrl(self, name: str, value: float) -> None:
        self.data.ctrl[self.actuator_id(name)] = float(value)

    def ctrl_names(self) -> list[str]:
        import mujoco

        return [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or f"actuator_{i}" for i in range(self.model.nu)]

    def joint_names(self) -> list[str]:
        import mujoco

        return [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, i) or f"joint_{i}" for i in range(self.model.njnt)]

    def body_names(self) -> list[str]:
        import mujoco

        return [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, i) or f"body_{i}" for i in range(self.model.nbody)]

    def geom_names(self) -> list[str]:
        import mujoco

        return [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, i) or f"geom_{i}" for i in range(self.model.ngeom)]


class RobosuiteRobotAdapter:
    """Best-effort robot adapter over a robosuite-controlled MuJoCo model.

    EEF motion uses robosuite's native delta end-effector action space
    (``OSC_POSE``): each step emits a normalized ``[dx, dy, dz, dax, day, daz,
    gripper]`` action and loops until the world-frame pose error is below
    tolerance.
    """

    def __init__(self, sim: RobosuiteSimAdapter, rs_env: Any):
        self.sim = sim
        self.rs_env = rs_env
        self.name = "robosuite_robot"
        self._joint_names = self._infer_joint_names()
        self._actuator_for_joint = {j: j for j in self._joint_names}
        self._gripper_actuators = [
            n for n in sim.ctrl_names()
            if "gripper" in n.lower() or "finger" in n.lower()
        ]
        self._ee_site = self._infer_ee_site()
        self._ee_body = self._infer_ee_body()

        robot = getattr(rs_env, "robots", [None])[0]
        base_pos = getattr(robot, "base_pos", None)
        base_ori = getattr(robot, "base_ori", None)
        self.base_pos = (
            np.asarray(base_pos, dtype=float).reshape(3)
            if base_pos is not None else np.zeros(3)
        )
        self.base_ori = (
            np.asarray(base_ori, dtype=float).reshape(3, 3)
            if base_ori is not None else np.eye(3)
        )

    # --- frame conversions ---

    def to_base(self, points: Any) -> np.ndarray:
        pts = np.asarray(points, dtype=float)
        single = pts.ndim == 1
        pts = pts.reshape(-1, 3)
        out = (pts - self.base_pos) @ self.base_ori
        return out[0] if single else out

    def to_world(self, points: Any) -> np.ndarray:
        pts = np.asarray(points, dtype=float)
        single = pts.ndim == 1
        pts = pts.reshape(-1, 3)
        out = pts @ self.base_ori.T + self.base_pos
        return out[0] if single else out

    # --- name inference (unchanged) ---

    def _infer_joint_names(self) -> list[str]:
        names = []
        for n in self.sim.joint_names():
            nl = n.lower()
            if "joint" in nl and "gripper" not in nl and "finger" not in nl:
                if "robot0" in nl or "panda" in nl or len(names) < 7:
                    names.append(n)
        if not names:
            import mujoco
            for i in range(self.sim.model.njnt):
                if int(self.sim.model.jnt_type[i]) != int(mujoco.mjtJoint.mjJNT_FREE):
                    names.append(self.sim.joint_names()[i])
            names = names[:7]
        return names[:7]

    def _infer_ee_site(self) -> str | None:
        import mujoco
        candidates = ["gripper0_grip_site", "grip_site", "ee_site", "robot0_right_hand"]
        for c in candidates:
            if mujoco.mj_name2id(self.sim.model, mujoco.mjtObj.mjOBJ_SITE, c) >= 0:
                return c
        for i in range(self.sim.model.nsite):
            n = mujoco.mj_id2name(self.sim.model, mujoco.mjtObj.mjOBJ_SITE, i) or ""
            if "grip" in n.lower() or "eef" in n.lower():
                return n
        return None

    def _infer_ee_body(self) -> str | None:
        import mujoco
        candidates = ["gripper0_right_hand", "robot0_right_hand", "right_hand", "panda_hand"]
        for c in candidates:
            if mujoco.mj_name2id(self.sim.model, mujoco.mjtObj.mjOBJ_BODY, c) >= 0:
                return c
        for i in range(self.sim.model.nbody):
            n = mujoco.mj_id2name(self.sim.model, mujoco.mjtObj.mjOBJ_BODY, i) or ""
            if "hand" in n.lower() or "eef" in n.lower():
                return n
        return None

    # --- accessors ---

    def list_joints(self) -> list[str]:
        return list(self._joint_names)

    def list_actuators(self) -> list[str]:
        return self.sim.ctrl_names()

    def list_fingers(self) -> list[str]:
        return [n for n in self.sim.joint_names() if "finger" in n.lower()]

    def get_joint_positions(self) -> dict[str, float]:
        return {j: float(self.sim.joint_qpos(j)[0]) for j in self._joint_names}

    def set_joint_positions(self, values: dict[str, float]) -> None:
        # NOTE: with OSC_POSE the underlying `data.ctrl` entries are torques, not
        # joint angles.  Sending joint positions through `data.ctrl` is therefore
        # not meaningful; joint control is only valid with a JOINT_POSITION
        # controller.  For EEF control use `move_end_effector_ik` instead.
        for name, value in values.items():
            if name in self.sim.ctrl_names():
                self.sim.set_ctrl(name, float(value))
            elif name in self._joint_names:
                try:
                    self.sim.set_ctrl(name, float(value))
                except Exception:
                    pass

    def get_fingertip_position(self, finger_name: str) -> np.ndarray:
        if self._ee_site:
            return self.to_base(self.sim.site_pos(self._ee_site))
        if self._ee_body:
            return self.to_base(self.sim.body_pos(self._ee_body))
        raise KeyError("Unknown fingertip/end-effector for robot")

    def get_end_effector_position(self, name: str = "gripper") -> np.ndarray:
        if self._ee_site:
            return self.to_base(self.sim.site_pos(self._ee_site))
        if self._ee_body:
            return self.to_base(self.sim.body_pos(self._ee_body))
        raise KeyError("No end-effector site/body found")

    # --- gripper -------------------------------------------------------------

    def set_gripper(self, value: float) -> None:
        """Command the gripper: ``0.0`` closes, ``1.0`` opens.

        The command is stored on the sim adapter (so it persists during later
        EEF IK loops / `step()` calls) and applied immediately via one
        controller step so the gripper starts moving right away.
        """
        v = float(np.clip(value, 0.0, 1.0))
        # Map [0=closed … 1=open] to robosuite's [-1=close … +1=open].
        gripper_action = 2.0 * v - 1.0
        self.sim.set_gripper_action(gripper_action)
        try:
            action = np.zeros(self.rs_env.action_dim)
            action[-1] = gripper_action
            for _ in range(20):
                self.rs_env.step(action)
        except Exception:
            pass

    def get_gripper_state(self) -> dict[str, float]:
        state = {}
        for j in self.sim.joint_names():
            if "finger" in j.lower() or "gripper" in j.lower():
                try:
                    state[j] = float(self.sim.joint_qpos(j)[0])
                except Exception:
                    pass
        return state

    # --- EEF motion via native delta action space ---------------------------

    def _current_eef_pos_world(self) -> np.ndarray | None:
        if self._ee_site:
            return self.sim.site_pos(self._ee_site)
        if self._ee_body:
            return self.sim.body_pos(self._ee_body)
        return None

    def _current_eef_quat_wxyz(self) -> np.ndarray | None:
        if self._ee_body:
            return self.sim.body_quat(self._ee_body)
        return None

    def _input_limits(self) -> tuple[np.ndarray, np.ndarray]:
        """Return per-step max translation (m) and rotation (rad) deltas."""
        try:
            ctrl = self.rs_env.robots[0].controller
            max_trans = np.asarray(ctrl.input_max[:3], dtype=float)
            max_rot = np.asarray(ctrl.input_max[3:6], dtype=float)
            if max_trans.shape != (3,) or max_rot.shape != (3,):
                raise ValueError("bad controller input_max")
            return max_trans, max_rot
        except Exception:
            # Sensible defaults for robosuite Panda OSC_POSE.
            return np.array([0.05, 0.05, 0.05]), np.array([0.5, 0.5, 0.5])

    def move_fingertip_ik(
        self, finger_name: str, target_pos: Any, steps: int = 30
    ) -> None:
        self.move_end_effector_ik("gripper", target_pos, steps=steps)

    def move_end_effector_ik(
        self,
        name: str,
        target_pos: Any,
        steps: int = 30,
        target_quat_wxyz: Any = None,
        tol: float = 0.005,
    ) -> None:
        """Move the EEF to ``target_pos`` (robot-base frame) via robosuite's
        native delta end-effector action space.

        Each iteration emits a normalized ``[dx, dy, dz, dax, day, daz, grip]``
        action (values in [-1, 1] scaled by the controller's ``input_max``) and
        steps ``rs_env``.  Loops until the world-frame position error (and, if
        requested, orientation error) is below ``tol`` or ``steps`` is reached.
        """
        target_base = np.asarray(target_pos, dtype=float).reshape(3)
        target_world = self.to_world(target_base)

        max_trans, max_rot = self._input_limits()
        action_dim = int(self.rs_env.action_dim)

        target_quat_wxyz_arr = (
            None if target_quat_wxyz is None
            else np.asarray(target_quat_wxyz, dtype=float).reshape(4)
        )

        for _ in range(max(1, int(steps))):
            cur_world = self._current_eef_pos_world()
            if cur_world is None:
                return

            pos_err = target_world - cur_world
            pos_done = float(np.linalg.norm(pos_err)) < tol

            rot_cmd = np.zeros(3)
            rot_done = True
            if target_quat_wxyz_arr is not None:
                cur_quat = self._current_eef_quat_wxyz()
                if cur_quat is not None:
                    dq = _quat_mul(target_quat_wxyz_arr, _quat_conj(cur_quat))
                    rot_cmd = _quat_to_axis_angle(dq)
                    rot_done = float(np.linalg.norm(rot_cmd)) < tol
                else:
                    rot_done = True

            if pos_done and rot_done:
                break

            action = np.zeros(action_dim)
            # Normalized delta: multiply by controller input_max inside OSC.
            action[0:3] = np.clip(pos_err / (max_trans + 1e-12), -1.0, 1.0)
            action[3:6] = np.clip(rot_cmd / (max_rot + 1e-12), -1.0, 1.0)
            action[-1] = self.sim._gripper_action
            self.rs_env.step(action)


class RobosuiteTaskEnv(BaseEnv):
    """Generic wrapper around robosuite manipulation environments.

    This adapts robosuite tasks to the dex_cap_rl BaseEnv interface used by
    rollout/evaluation and GRPO program execution.
    """

    task_name = "robosuite_task"
    camera_name = "agentview"
    image_width = 480
    image_height = 480

    def __init__(
        self,
        env_name: str = "Lift",
        robots: str = "Panda",
        image_size: int = 480,
        max_episode_steps: int = 500,
        reward_mode: str = "dense",
        camera_name: str = "agentview",
        gui: bool = False,
        realtime: bool | None = None,
        seed: int | None = None,
        hard_reset: bool = False,
        render_visual_mesh: bool = True,
        render_collision_mesh: bool = False,
        controller_configs: Any = None,
        perception_mode: str = "sam3",
        sam3_model: str = "unsloth/sam3.1",
        sam3_4bit: bool = True,
        sam3_device: str | None = None,
        sam3_threshold: float = 0.3,
        sam3_mask_threshold: float = 0.5,
        sam3_resolution: int = 256,
        **make_kwargs: Any,
    ):
        super().__init__()
        import robosuite
        from robosuite.controllers import load_composite_controller_config

        if reward_mode not in ("dense", "sparse"):
            raise ValueError(f"Unknown reward_mode: {reward_mode}")
        if perception_mode not in ("sam3", "sim_segmentation", "ground_truth"):
            raise ValueError(
                f"Unknown perception_mode: {perception_mode!r}. "
                "Choose from: sam3, sim_segmentation, ground_truth"
            )

        self.rs_env_name = env_name
        self.task_name = f"robosuite_{env_name}"
        self.reward_mode = reward_mode
        self.camera_name = camera_name
        self.image_width = image_size
        self.image_height = image_size
        self.max_episode_steps = max_episode_steps
        self.gui = gui
        self.realtime = realtime
        self._seed = seed
        self.hard_reset = hard_reset
        self.render_visual_mesh = bool(render_visual_mesh)
        self.render_collision_mesh = bool(render_collision_mesh)

        self.perception_mode = str(perception_mode)
        self.sam3_model = str(sam3_model)
        self.sam3_4bit = bool(sam3_4bit)
        self.sam3_device = sam3_device
        self.sam3_threshold = float(sam3_threshold)
        self.sam3_mask_threshold = float(sam3_mask_threshold)
        self.sam3_resolution = int(sam3_resolution)

        if controller_configs is None:
            # OSC_POSE gives us a delta EEF action space:
            #   [dx, dy, dz, dax, day, daz, gripper] in [-1, 1]
            # which is exactly what RobosuiteRobotAdapter.move_end_effector_ik
            # drives in a loop until the target pose is reached.
            try:
                controller_configs = load_composite_controller_config(
                    controller="OSC_POSE", robot=robots
                )
            except Exception:
                controller_configs = load_composite_controller_config(
                    controller=None, robot=robots
                )

        make_args = dict(
            env_name=env_name,
            robots=robots,
            controller_configs=controller_configs,
            has_renderer=False,
            has_offscreen_renderer=False,
            use_camera_obs=False,
            use_object_obs=True,
            reward_shaping=(reward_mode == "dense"),
            control_freq=20,
            horizon=max_episode_steps,
            ignore_done=True,
            hard_reset=hard_reset,
            render_visual_mesh=self.render_visual_mesh,
            render_collision_mesh=self.render_collision_mesh,
        )
        make_args.update(make_kwargs)
        self._make_args = dict(make_args)
        self.rs_env = robosuite.make(**make_args)
        if seed is not None:
            self.rs_env.seed = int(seed)
            self.rs_env.rng = np.random.default_rng(int(seed))

        self.sim = RobosuiteSimAdapter(
            self.rs_env.sim,
            gui=gui,
            realtime=realtime,
            render_visual_mesh=self.render_visual_mesh,
            render_collision_mesh=self.render_collision_mesh,
            rs_env=self.rs_env,  # NEW: enables controller-routed stepping
        )
        self.robot = RobosuiteRobotAdapter(self.sim, self.rs_env)
        self.perception = self._build_perception()
        self.control = ControlAPI(self.sim, self.robot)

        self._last_obs: dict[str, Any] | None = None
        self._last_info: dict[str, Any] = {}
        self._initial_qpos: np.ndarray | None = None
        self._initial_qvel: np.ndarray | None = None
        self._initial_ctrl: np.ndarray | None = None

    def _recreate_rs_env(self) -> None:
        """Recreate robosuite env after it was closed/destroyed unexpectedly."""
        import robosuite

        try:
            old = getattr(self, "rs_env", None)
            if old is not None:
                try:
                    old.close()
                except Exception:
                    pass
        except Exception:
            pass

        self.rs_env = robosuite.make(**self._make_args)
        if self._seed is not None:
            self.rs_env.seed = int(self._seed)
            self.rs_env.rng = np.random.default_rng(int(self._seed))

        # Force rebind to the new sim.
        rs_sim = self.rs_env.sim
        self.sim = RobosuiteSimAdapter(
            rs_sim,
            gui=self.gui,
            realtime=self.realtime,
            render_visual_mesh=self.render_visual_mesh,
            render_collision_mesh=self.render_collision_mesh,
            rs_env=self.rs_env,
        )
        self.robot = RobosuiteRobotAdapter(self.sim, self.rs_env)
        self.perception = self._build_perception()
        self.control = ControlAPI(self.sim, self.robot)

    def _build_perception(self) -> Any:
        """Create the configured perception backend."""
        specs = self._infer_objects()
        self._object_specs = specs

        if self.perception_mode == "ground_truth":
            bodies: dict[str, str] = {}
            for spec in specs.values():
                bodies[spec.name] = spec.body
                for alias in spec.aliases:
                    bodies[alias] = spec.body
            return PerceptionAPI(
                self.sim, object_bodies=bodies, to_base=self.robot.to_base
            )

        from dex_cap_rl.api.sam3_perception import (
            Sam3Config,
            Sam3MaskProvider,
            SimSegmentationMaskProvider,
            VisualPerceptionAPI,
        )

        if self.perception_mode == "sim_segmentation":
            provider = SimSegmentationMaskProvider(self.sim)
        else:
            provider = Sam3MaskProvider(
                Sam3Config(
                    model=self.sam3_model,
                    load_in_4bit=self.sam3_4bit,
                    device=self.sam3_device,
                    threshold=self.sam3_threshold,
                    mask_threshold=self.sam3_mask_threshold,
                )
            )

        return VisualPerceptionAPI(
            self.sim,
            specs,
            provider=provider,
            camera=self.camera_name,
            width=self.sam3_resolution,
            height=self.sam3_resolution,
            to_base=self.robot.to_base,
        )

    def _infer_objects(self) -> dict[str, ObjectSpec]:
        """Infer logical objects, their bodies, colors, and SAM3 prompts."""
        try:
            body_names = set(self.sim.body_names())
        except Exception:
            return {}

        body_rgba: dict[str, Any] = {}
        attr_bodies: list[tuple[str, str]] = []
        for attr in dir(self.rs_env):
            if attr.startswith("_"):
                continue
            try:
                obj = getattr(self.rs_env, attr)
            except Exception:
                continue
            root = getattr(obj, "root_body", None)
            if isinstance(root, str) and root in body_names:
                attr_bodies.append((attr, root))
                rgba = getattr(obj, "rgba", None)
                if rgba is not None:
                    body_rgba[root] = rgba

        # Fallback: any ``*_main`` body that is not a robot/arena part.
        represented = {body for _, body in attr_bodies}
        for body in sorted(body_names):
            nl = body.lower()
            if not nl.endswith("_main") or body in represented:
                continue
            stem = nl[:-5]
            if stem.startswith(("robot", "gripper", "mount", "table", "world", "camera")):
                continue
            attr_bodies.append((stem, body))

        entries: list[tuple[str, str, str, str | None]] = []
        for attr, body in attr_bodies:
            noun = _object_noun(attr)
            color = _rgba_to_color(body_rgba.get(body))
            entries.append((attr, body, noun, color))

        cube_entries = [e for e in entries if e[2] == "cube"]
        single_cube = len(cube_entries) == 1

        specs: dict[str, ObjectSpec] = {}
        used_names: set[str] = set()
        for attr, body, noun, color in entries:
            if noun == "cube" and color and not single_cube:
                name = f"cube_{color}"
            elif noun == "cube":
                name = "cube"
            else:
                name = noun
            if name in used_names:
                suffix = 2
                while f"{name}_{suffix}" in used_names:
                    suffix += 1
                name = f"{name}_{suffix}"
            used_names.add(name)

            if noun == "cube":
                prompt = f"{color} cube" if color else "cube"
            elif color and noun not in ("door", "door handle"):
                prompt = f"{color} {noun}"
            else:
                prompt = noun

            stem = body[:-5] if body.lower().endswith("_main") else body
            aliases = {attr.lower(), body.lower(), stem.lower(), noun}
            if noun == "cube":
                if color:
                    aliases.update({f"{color} cube", f"{color}_cube"})
                # robosuite Stack objects are cubeA/cubeB rather than cube_red.
                compact = attr.lower().replace("_", "")
                aliases.add(compact)
            aliases.discard(name)
            specs[name] = ObjectSpec(
                name=name,
                body=body,
                prompt=prompt,
                aliases=tuple(sorted(a for a in aliases if a)),
            )

        # Resolve a generic ``cube`` to a sensible cube when there are several
        # (robosuite Stack has a red cubeA and a green cubeB).
        if "cube" not in specs:
            cube_names = [n for n in specs if n.startswith("cube_")]
            if cube_names:
                priority = {"cube_red": 0, "cube_green": 1, "cube_blue": 2}
                chosen = sorted(cube_names, key=lambda n: (priority.get(n, 99), n))[0]
                spec = specs[chosen]
                specs[chosen] = replace(spec, aliases=tuple(sorted(set(spec.aliases) | {"cube"})))

        return specs

    def _rebind_sim(self) -> None:
        rs_sim = self.rs_env.sim
        model = rs_sim.model._model if hasattr(rs_sim.model, "_model") else rs_sim.model
        data = rs_sim.data._data if hasattr(rs_sim.data, "_data") else rs_sim.data
        current = getattr(self, "sim", None)
        if (
            current is not None
            and getattr(current, "model", None) is model
            and getattr(current, "data", None) is data
        ):
            return

        if current is not None:
            try:
                current.close()
            except Exception:
                pass

        self.sim = RobosuiteSimAdapter(
            rs_sim,
            gui=self.gui,
            realtime=self.realtime,
            render_visual_mesh=self.render_visual_mesh,
            render_collision_mesh=self.render_collision_mesh,
            rs_env=self.rs_env,  # NEW
        )
        self.robot = RobosuiteRobotAdapter(self.sim, self.rs_env)
        self.perception = self._build_perception()
        self.control = ControlAPI(self.sim, self.robot)

    def reset(self, seed: int | None = None, task: dict[str, Any] | None = None) -> Observation:
        # If a previous close/destroy left the robosuite env unusable, recreate it.
        if getattr(self, "rs_env", None) is None or getattr(self.rs_env, "sim", None) is None:
            self._recreate_rs_env()

        if seed is not None:
            self.rs_env.seed = int(seed)
            self.rs_env.rng = np.random.default_rng(int(seed))

        if self.hard_reset:
            try:
                self.rs_env._destroy_sim()
            except Exception:
                pass

        def _do_reset():
            try:
                return self.rs_env.reset()
            except AttributeError:
                # Robosuite can end up with sim=None after an unexpected close.
                self._recreate_rs_env()
                return self.rs_env.reset()

        if task and "initial_qpos" in task and "initial_qvel" in task:
            obs = _do_reset()
            self._rebind_sim()
            qpos = np.array(task["initial_qpos"], dtype=float)
            qvel = np.array(task["initial_qvel"], dtype=float)
            self.sim.data.qpos[:] = qpos
            self.sim.data.qvel[:] = qvel
            if "initial_ctrl" in task:
                ctrl = np.array(task["initial_ctrl"], dtype=float)
                self.sim.data.ctrl[:] = ctrl
            self.sim.forward()

            # Re-sync the controller with the overridden state so the neutral
            # action holds the new pose rather than the one from `reset()`.
            try:
                for rb in getattr(self.rs_env, "robots", []):
                    ctrl_obj = getattr(rb, "controller", None)
                    if ctrl_obj is None:
                        continue
                    if hasattr(ctrl_obj, "update"):
                        try:
                            ctrl_obj.update(force=True)
                        except TypeError:
                            ctrl_obj.update()
                    elif hasattr(ctrl_obj, "update_state"):
                        ctrl_obj.update_state()
            except Exception:
                pass

            # Let the sim settle via the controller (neutral action = hold).
            for _ in range(5):
                self.sim.step(1)
            self._last_obs = obs
        else:
            obs = _do_reset()
            self._rebind_sim()
            self._last_obs = obs

        self._initial_qpos = self.sim.data.qpos.copy()
        self._initial_qvel = self.sim.data.qvel.copy()
        self._initial_ctrl = self.sim.data.ctrl.copy()

        self.task = {
            "name": self.task_name,
            "env_name": self.rs_env_name,
            "reward_mode": self.reward_mode,
            "initial_qpos": [float(x) for x in self._initial_qpos],
            "initial_qvel": [float(x) for x in self._initial_qvel],
            "initial_ctrl": [float(x) for x in self._initial_ctrl],
        }
        if task:
            for k, v in task.items():
                if k not in self.task:
                    self.task[k] = v
        return self.get_observation()

    def get_instruction(self) -> str:
        env_name = self.rs_env_name
        #objects = sorted(getattr(self, "_object_specs", {}))
        #object_text = ", ".join(objects) if objects else "(none detected)"
        base = (
            f"You are controlling a Franka Panda robot in a robosuite '{env_name}' simulation task. "
            f"Write Python code that uses the available perception and control primitives to solve the task. "
            "Perception (visual: SAM3 masks lifted to 3D with depth; all coordinates are in the robot BASE / IK frame): "
            "get_object_position(name) -> [x,y,z]; get_object_yaw(name) -> radians; "
            "get_object_pose(name) -> {position, yaw, quat_wxyz}; "
            "get_object_mask(name) -> 2D boolean mask [H,W]; get_object_bbox_2d(name) -> [x1,y1,x2,y2] pixels; "
            "get_object_point_cloud(name) -> Nx3 numpy array in the IK frame; "
            "get_object_bbox_3d(name) -> {center, size, min, max, corners, yaw, frame}; "
            "get_object_detection(name) -> all of the above in one dict. "
            "project_2d_point_to_3d(point) -> [x,y,z] in robot BASE / IK frame; point=[x,y] in relative image coords 0-1000 ([0,0]=top-left, [1000,1000]=bottom-right). "
            "segment_point_to_3d(point, prompt=None) -> SAM3-segments the object at that 2D point (same 0-1000 coords), lifts mask to 3D, returns {mask,bbox_2d,point_cloud,bbox_3d,position,yaw,score}. "
            "Control: get_joint_names(), get_joint_positions(), get_joint_position(name), "
            "set_joint_position(name, value), set_joint_positions(dict), "
            "get_end_effector_position(name='gripper'), move_end_effector(name='gripper', target_pos=[x,y,z], steps=30), "
            "set_gripper(value), get_gripper_state(), step(n=1), hold(steps=50), get_time(). "
            "move_end_effector targets are also in the robot BASE frame, so perception positions can be passed directly. "
            "Gripper: set_gripper(0.0) closes, set_gripper(1.0) opens. "
            "The code will be executed once."
        )
        # Add task-specific hints
        hints = {
            "Lift": "Task: lift the cube/object above the table to a successful lift height.",
            "Stack": "Task: stack the red cube on top of the green cube.",
            "Door": "Task: open the door by turning the handle and pulling.",
            "NutAssembly": "Task: assemble the nut onto the peg.",
            "PickPlace": "Task: pick objects and place them into their target bins/areas.",
            "Wipe": "Task: wipe the dirty area on the table.",
        }
        for k, v in hints.items():
            if k.lower() in env_name.lower():
                base = base + " " + v
                break
        return base

    def compute_reward(self) -> tuple[float, dict[str, Any]]:
        # Use robosuite reward/success if available.
        reward = 0.0
        success = False
        info: dict[str, Any] = {}

        try:
            # robosuite reward() takes action in some versions; handle both
            try:
                reward = float(self.rs_env.reward(action=np.zeros(self.rs_env.action_dim)))
            except TypeError:
                reward = float(self.rs_env.reward())
        except Exception:
            reward = 0.0

        try:
            success = bool(self.rs_env._check_success())
        except Exception:
            # fall back to info from last step
            success = bool(self._last_info.get("success", False))

        if self.reward_mode == "sparse":
            reward = 1.0 if success else 0.0

        info.update({
            "success": success,
            "reward_mode": self.reward_mode,
            "env_name": self.rs_env_name,
            "perception_mode": self.perception_mode,
        })
        # Cheap ground-truth body positions for diagnostics.  The (potentially
        # expensive) visual perception pipeline is only used by generated code.
        for name, spec in getattr(self, "_object_specs", {}).items():
            try:
                info[f"{name}_pos_world"] = [
                    float(x) for x in self.sim.body_pos(spec.body)
                ]
            except Exception:
                pass
        return float(reward), info

    def close(self):
        # Close our renderer/viewer first, then let robosuite free its MjSim
        # (including the offscreen render context).
        perception = getattr(self, "perception", None)
        if perception is not None and hasattr(perception, "close"):
            try:
                perception.close()
            except Exception:
                pass
        sim = getattr(self, "sim", None)
        if sim is not None:
            try:
                sim.close()
            except Exception:
                pass
        try:
            self.rs_env.close()
        except Exception:
            pass