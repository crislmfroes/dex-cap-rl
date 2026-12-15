from __future__ import annotations

"""Camera intrinsics/extrinsics and depth unprojection helpers.

The helpers here are shared by the robosuite adapter (which renders RGBD with
``mujoco.Renderer``) and the visual perception API (which lifts 2D masks to 3D
point clouds).

Coordinate conventions
----------------------
* MuJoCo stores a camera's world pose in ``data.cam_xpos`` / ``data.cam_xmat``
  where the camera's local axes are ``+x`` right, ``+y`` up, ``+z`` backwards
  (OpenGL convention).
* ``mujoco.Renderer`` returns images in the usual upright orientation, i.e. the
  OpenCV convention with ``+x`` right, ``+y`` down, ``+z`` forward.  The
  corresponding camera-to-world rotation is therefore
  ``[cam_x, -cam_y, -cam_z]``.
* Depth from ``mujoco.Renderer`` is the metric distance along the camera's
  forward axis (``+z`` in the OpenCV frame).
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole camera intrinsics for a rendered image."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    def as_matrix(self) -> np.ndarray:
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=float,
        )


@dataclass(frozen=True)
class CameraPose:
    """Camera-to-world pose in the OpenCV convention."""

    position: np.ndarray  # (3,)
    rotation: np.ndarray  # (3, 3), camera -> world


@dataclass(frozen=True)
class RGBDFrame:
    """A rendered RGB image plus metric depth and camera calibration."""

    rgb: np.ndarray  # (H, W, 3) uint8
    depth: np.ndarray  # (H, W) float32/float64, forward distance
    intrinsics: CameraIntrinsics
    pose: CameraPose
    camera_name: str = ""


def intrinsics_from_fovy(fovy_deg: float, width: int, height: int) -> CameraIntrinsics:
    """Build pinhole intrinsics from MuJoCo's vertical field of view."""
    fovy = float(np.deg2rad(float(fovy_deg)))
    fy = 0.5 * float(height) / float(np.tan(0.5 * fovy))
    fx = fy  # square pixels
    return CameraIntrinsics(
        width=int(width),
        height=int(height),
        fx=float(fx),
        fy=float(fy),
        cx=0.5 * float(width),
        cy=0.5 * float(height),
    )


def camera_cv_pose(cam_xpos: np.ndarray, cam_xmat: np.ndarray) -> CameraPose:
    """Convert MuJoCo's OpenGL camera pose to an OpenCV camera pose."""
    pos = np.asarray(cam_xpos, dtype=float).reshape(3).copy()
    mat = np.asarray(cam_xmat, dtype=float).reshape(3, 3)
    # OpenCV axes: right, down, forward.
    rot = np.stack([mat[:, 0], -mat[:, 1], -mat[:, 2]], axis=1)
    return CameraPose(position=pos, rotation=rot)


def unproject_mask(
    depth: np.ndarray,
    mask: np.ndarray,
    intrinsics: CameraIntrinsics,
    pose: CameraPose,
    *,
    depth_min: float = 0.02,
    depth_max: float = 100.0,
) -> np.ndarray:
    """Lift a boolean 2D mask to metric 3D points in the world frame.

    Returns an ``(N, 3)`` float array.  Pixels with invalid/out-of-range depth
    are dropped.
    """
    depth = np.asarray(depth, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    if depth.shape[:2] != mask.shape[:2]:
        raise ValueError(
            f"Depth/mask shape mismatch: depth={depth.shape}, mask={mask.shape}"
        )

    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return np.zeros((0, 3), dtype=float)

    d = depth[ys, xs]
    valid = np.isfinite(d) & (d > float(depth_min)) & (d < float(depth_max))
    if not np.any(valid):
        return np.zeros((0, 3), dtype=float)

    xs = xs[valid].astype(float)
    ys = ys[valid].astype(float)
    d = d[valid].astype(float)

    # Pixel centres are at +0.5; unproject through the pinhole model.
    x_cam = (xs + 0.5 - intrinsics.cx) * d / intrinsics.fx
    y_cam = (ys + 0.5 - intrinsics.cy) * d / intrinsics.fy
    z_cam = d
    points_cam = np.stack([x_cam, y_cam, z_cam], axis=1)

    return points_cam @ pose.rotation.T + pose.position


def transform_points(
    points: np.ndarray, rotation: np.ndarray, translation: np.ndarray
) -> np.ndarray:
    """Apply ``p' = R @ p + t`` to an ``(N, 3)`` array."""
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    rot = np.asarray(rotation, dtype=float).reshape(3, 3)
    trans = np.asarray(translation, dtype=float).reshape(3)
    return pts @ rot.T + trans


def invert_transform_points(
    points: np.ndarray, rotation: np.ndarray, translation: np.ndarray
) -> np.ndarray:
    """Apply ``p' = R.T @ (p - t)`` to an ``(N, 3)`` array."""
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    rot = np.asarray(rotation, dtype=float).reshape(3, 3)
    trans = np.asarray(translation, dtype=float).reshape(3)
    return (pts - trans) @ rot


def mask_bbox_xyxy(mask: np.ndarray) -> np.ndarray:
    """Return the tight ``[x1, y1, x2, y2]`` bbox of a 2D mask (pixel units)."""
    mask = np.asarray(mask, dtype=bool)
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return np.zeros((4,), dtype=float)
    return np.array(
        [xs.min(), ys.min(), xs.max(), ys.max()],
        dtype=float,
    )


def principal_yaw_xy(points: np.ndarray) -> float:
    """Estimate a yaw angle about +Z from the XY spread of a point cloud.

    The result is in ``[-pi, pi)``.  For square/box-like objects this is only
    identifiable modulo 90 degrees, which is fine for top-down grasps.
    """
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    if pts.shape[0] < 3:
        return 0.0
    xy = pts[:, :2]
    centered = xy - xy.mean(axis=0, keepdims=True)
    cov = centered.T @ centered
    try:
        _, eigvecs = np.linalg.eigh(cov)
    except np.linalg.LinAlgError:
        return 0.0
    axis = eigvecs[:, -1]
    if not np.all(np.isfinite(axis)) or np.linalg.norm(axis) < 1e-9:
        return 0.0
    return float(np.arctan2(axis[1], axis[0]))


def aabb_bbox_3d(points: np.ndarray, *, yaw: float | None = None) -> dict[str, object]:
    """Compute a 3D axis-aligned bbox plus corner points from a point cloud."""
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    if pts.shape[0] == 0:
        raise ValueError("Cannot compute a 3D bounding box from an empty point cloud")

    lo = pts.min(axis=0)
    hi = pts.max(axis=0)
    center = 0.5 * (lo + hi)
    size = hi - lo
    if yaw is None:
        yaw = principal_yaw_xy(pts)

    corners = np.array(
        [
            [lo[0], lo[1], lo[2]],
            [hi[0], lo[1], lo[2]],
            [hi[0], hi[1], lo[2]],
            [lo[0], hi[1], lo[2]],
            [lo[0], lo[1], hi[2]],
            [hi[0], lo[1], hi[2]],
            [hi[0], hi[1], hi[2]],
            [lo[0], hi[1], hi[2]],
        ],
        dtype=float,
    )

    return {
        "center": center.copy(),
        "size": size.copy(),
        "min": lo.copy(),
        "max": hi.copy(),
        "corners": corners,
        "yaw": float(yaw),
        "frame": "robot_base",
    }
