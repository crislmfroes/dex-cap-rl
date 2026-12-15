"""Visual perception for robosuite: SAM3 masks + depth lifting.

Pipeline:

1. Render an RGB image and metric depth from the active robosuite camera.
2. Run SAM3 (optionally 4-bit quantized) with a per-object text prompt to get a
   2D instance mask.
3. Back-project the masked depth pixels through the camera intrinsics into a
   metric 3D point cloud.
4. Transform the cloud from world coordinates into the robot base frame used by
   the IK/control primitives.
5. Return the 2D mask/bbox, the 3D point cloud, and a 3D bounding box.

A simulator-segmentation provider is included as a fast/geometry-only
alternative (useful for debugging the depth lifting).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from dex_cap_rl.api.perception import ObjectSpec
from dex_cap_rl.sim.camera import (
    CameraPose,
    RGBDFrame,
    aabb_bbox_3d,
    mask_bbox_xyxy,
    principal_yaw_xy,
    unproject_mask,
)


@dataclass(frozen=True)
class MaskResult:
    """A single-object 2D detection."""

    mask: np.ndarray  # (H, W) bool
    score: float
    box_xyxy: np.ndarray  # [x1, y1, x2, y2] in pixels


@dataclass
class ObjectMeasurement:
    """Everything perceived about one object in one scene frame."""

    spec: ObjectSpec
    mask_result: MaskResult
    points_world: np.ndarray  # (N, 3)
    points_base: np.ndarray  # (N, 3)
    bbox3d: dict[str, Any]
    yaw: float


class MaskProvider:
    """Interface for turning an RGB frame into per-object masks."""

    def segment(self, frame: RGBDFrame, specs: Sequence[ObjectSpec]) -> dict[str, MaskResult]:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# SAM3
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Sam3Config:
    model: str = "unsloth/sam3.1"
    load_in_4bit: bool = True
    device: str | None = None
    threshold: float = 0.3
    mask_threshold: float = 0.5


def _resolve_device(device: str | None) -> str:
    import torch

    if device:
        return str(device)
    return "cuda" if torch.cuda.is_available() else "cpu"


class Sam3Segmenter:
    """A lazy-loaded SAM3 model/processor pair.

    Instances are expensive (~0.5 GB GPU memory and ~30 s load).  Use
    :func:`get_sam3_segmenter` so all environments share one instance.
    """

    def __init__(self, config: Sam3Config):
        import torch
        from transformers import Sam3Model, Sam3Processor

        self.config = config
        self.device = _resolve_device(config.device)
        self._torch = torch

        self.processor = Sam3Processor.from_pretrained(config.model)

        load_kwargs: dict[str, Any] = {"device_map": {"": self.device}}
        use_4bit = bool(config.load_in_4bit) and self.device.startswith("cuda")
        if use_4bit:
            from transformers import BitsAndBytesConfig

            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        else:
            if self.device.startswith("cuda"):
                load_kwargs["torch_dtype"] = torch.bfloat16
            else:
                load_kwargs["torch_dtype"] = torch.float32

        self.model = Sam3Model.from_pretrained(config.model, **load_kwargs)
        self.model.eval()

    def close(self) -> None:
        self.model = None
        self.processor = None
        try:
            self._torch.cuda.empty_cache()
        except Exception:
            pass

    def segment(
        self,
        rgb: np.ndarray,
        prompts: Mapping[str, str],
        *,
        threshold: float = 0.3,
        mask_threshold: float = 0.5,
    ) -> dict[str, MaskResult]:
        from PIL import Image

        image = Image.fromarray(np.asarray(rgb, dtype=np.uint8), mode="RGB")
        by_prompt: dict[str, MaskResult] = {}
        results: dict[str, MaskResult] = {}
        for name, prompt in prompts.items():
            prompt = str(prompt)
            if prompt not in by_prompt:
                by_prompt[prompt] = self._segment_prompt(
                    image, prompt, threshold=threshold, mask_threshold=mask_threshold
                )
            results[name] = by_prompt[prompt]
        return results

    def _segment_prompt(
        self,
        image: Any,
        prompt: str,
        *,
        threshold: float,
        mask_threshold: float,
    ) -> MaskResult:
        torch = self._torch
        width, height = image.size

        inputs = self.processor(images=image, text=prompt, return_tensors="pt")
        inputs = {
            k: (v.to(self.device) if hasattr(v, "to") else v) for k, v in inputs.items()
        }
        with torch.inference_mode():
            outputs = self.model(**inputs)

        result = self.processor.post_process_instance_segmentation(
            outputs,
            threshold=float(threshold),
            mask_threshold=float(mask_threshold),
            target_sizes=[(height, width)],
        )[0]

        scores = result.get("scores")
        masks = result.get("masks")
        if scores is None or masks is None or len(scores) == 0:
            return MaskResult(
                mask=np.zeros((height, width), dtype=bool),
                score=0.0,
                box_xyxy=np.zeros((4,), dtype=float),
            )

        score_values = scores.detach().float().cpu().numpy()
        best = int(np.argmax(score_values))
        mask = masks[best]
        if hasattr(mask, "detach"):
            mask = mask.detach().cpu().numpy()
        mask = np.asarray(mask).astype(bool)
        if mask.shape != (height, width):
            from PIL import Image as PILImage

            mask = (
                np.asarray(
                    PILImage.fromarray((mask.astype(np.uint8) * 255)).resize(
                        (width, height), resample=PILImage.NEAREST
                    )
                )
                > 127
            )
        return MaskResult(
            mask=mask,
            score=float(score_values[best]),
            box_xyxy=mask_bbox_xyxy(mask),
        )


_SEGMENTER_LOCK = threading.Lock()
_SEGMENTER: Sam3Segmenter | None = None
_SEGMENTER_KEY: tuple[Any, ...] | None = None


def get_sam3_segmenter(config: Sam3Config) -> Sam3Segmenter:
    """Return the process-wide SAM3 segmenter, loading it on first use."""
    global _SEGMENTER, _SEGMENTER_KEY

    device = _resolve_device(config.device)
    key = (config.model, bool(config.load_in_4bit), device)
    with _SEGMENTER_LOCK:
        if _SEGMENTER is not None and _SEGMENTER_KEY == key:
            return _SEGMENTER
        if _SEGMENTER is not None:
            try:
                _SEGMENTER.close()
            except Exception:
                pass
        _SEGMENTER = Sam3Segmenter(config)
        _SEGMENTER_KEY = key
        return _SEGMENTER


def clear_sam3_segmenter() -> None:
    """Release the global SAM3 model (mostly useful in tests)."""
    global _SEGMENTER, _SEGMENTER_KEY
    with _SEGMENTER_LOCK:
        if _SEGMENTER is not None:
            try:
                _SEGMENTER.close()
            except Exception:
                pass
        _SEGMENTER = None
        _SEGMENTER_KEY = None


class Sam3MaskProvider(MaskProvider):
    """Mask provider backed by a shared 4-bit SAM3 model."""

    def __init__(self, config: Sam3Config | None = None):
        self.config = config or Sam3Config()
        # Load eagerly so the first program cannot hit its wall-clock timeout
        # while the model is being loaded.
        self.segmenter = get_sam3_segmenter(self.config)

    def segment(self, frame: RGBDFrame, specs: Sequence[ObjectSpec]) -> dict[str, MaskResult]:
        prompts = {spec.name: spec.prompt for spec in specs}
        return self.segmenter.segment(
            frame.rgb,
            prompts,
            threshold=self.config.threshold,
            mask_threshold=self.config.mask_threshold,
        )


class SimSegmentationMaskProvider(MaskProvider):
    """Mask provider backed by MuJoCo's ground-truth segmentation renderer."""

    def __init__(self, sim: Any):
        self.sim = sim

    def segment(self, frame: RGBDFrame, specs: Sequence[ObjectSpec]) -> dict[str, MaskResult]:
        import mujoco

        seg = self.sim.render_segmentation(
            camera=frame.camera_name,
            width=frame.intrinsics.width,
            height=frame.intrinsics.height,
        )
        model = self.sim.model
        geom_obj = int(mujoco.mjtObj.mjOBJ_GEOM)

        geom_ids = np.asarray(seg[..., 0])
        obj_types = np.asarray(seg[..., 1])
        valid = (
            (obj_types == geom_obj)
            & (geom_ids >= 0)
            & (geom_ids < int(model.ngeom))
        )
        body_ids = np.full(geom_ids.shape, -1, dtype=np.int32)
        if np.any(valid):
            body_ids[valid] = np.asarray(model.geom_bodyid)[geom_ids[valid]]

        results: dict[str, MaskResult] = {}
        for spec in specs:
            body_id = int(self.sim.body_id(spec.body))
            mask = valid & (body_ids == body_id)
            results[spec.name] = MaskResult(
                mask=mask,
                score=1.0 if np.any(mask) else 0.0,
                box_xyxy=mask_bbox_xyxy(mask),
            )
        return results


# ---------------------------------------------------------------------------
# Visual perception API exposed to generated programs
# ---------------------------------------------------------------------------


class VisualPerceptionAPI:
    """SAM3 + depth-based perception in the robot base / IK frame.

    Program-visible methods:
      * ``get_object_pose(name)``
      * ``get_object_position(name)``
      * ``get_object_yaw(name)``
      * ``list_objects()``
      * ``get_object_mask(name)`` -> bool array ``(H, W)``
      * ``get_object_bbox_2d(name)`` -> ``[x1, y1, x2, y2]``
      * ``get_object_point_cloud(name)`` -> ``(N, 3)`` in IK frame
      * ``get_object_bbox_3d(name)`` -> dict (center/size/min/max/corners/yaw)
      * ``get_object_detection(name)`` -> all of the above in one dict
      * ``get_object_score(name)`` -> SAM3 score
    """

    def __init__(
        self,
        sim: Any,
        objects: Mapping[str, ObjectSpec] | Iterable[ObjectSpec],
        *,
        provider: MaskProvider,
        camera: str = "agentview",
        width: int = 256,
        height: int = 256,
        to_base: Callable[[np.ndarray], np.ndarray] | None = None,
        depth_min: float = 0.02,
        depth_max: float = 100.0,
        cache: bool = True,
    ):
        self.sim = sim
        self.provider = provider
        self.camera = str(camera)
        self.width = int(width)
        self.height = int(height)
        self._to_base = to_base
        self.depth_min = float(depth_min)
        self.depth_max = float(depth_max)
        self.cache = bool(cache)

        specs = list(objects.values()) if isinstance(objects, Mapping) else list(objects)
        self._specs: dict[str, ObjectSpec] = {}
        self._aliases: dict[str, ObjectSpec] = {}
        for spec in specs:
            if not isinstance(spec, ObjectSpec):
                raise TypeError(f"Expected ObjectSpec, got {type(spec)!r}")
            if spec.name in self._specs:
                raise ValueError(f"Duplicate object name: {spec.name!r}")
            self._specs[spec.name] = spec
            aliases = {
                spec.name,
                spec.body,
                spec.body[:-5] if spec.body.lower().endswith("_main") else spec.body,
                *spec.aliases,
            }
            for alias in aliases:
                if alias:
                    self._aliases.setdefault(str(alias).lower(), spec)

        self._scene: RGBDFrame | None = None
        self._scene_key: Any = None
        self._measurements: dict[str, ObjectMeasurement] = {}

    # -- introspection -----------------------------------------------------

    def list_objects(self) -> list[str]:
        return sorted(self._specs)

    def get_object_spec(self, name: str) -> ObjectSpec:
        return self._resolve(name)

    def _resolve(self, name: str) -> ObjectSpec:
        return ObjectSpec(name=name, body=None, prompt=f"a {name.replace('_', ' ')}")
        '''key = str(name).lower()
        if key in self._aliases:
            return self._aliases[key]
        raise KeyError(
            f"Unknown object {name!r}. Available: {self.list_objects()} "
            f"(aliases: {sorted(self._aliases)})"
        )'''

    # -- scene + measurement cache ----------------------------------------

    def _current_scene_key(self) -> Any:
        try:
            data = self.sim.data
            qpos_hash = hash(np.asarray(data.qpos).tobytes())
            return (round(float(self.sim.time), 9), qpos_hash)
        except Exception:
            return round(float(self.sim.time), 9)

    def _get_scene(self) -> RGBDFrame:
        key = self._current_scene_key()
        if self.cache and self._scene is not None and self._scene_key == key:
            return self._scene
        frame = self.sim.render_rgbd(
            camera=self.camera, width=self.width, height=self.height
        )
        self._scene = frame
        self._scene_key = key
        self._measurements = {}
        return frame

    def _measure(self, name: str) -> ObjectMeasurement:
        spec = self._resolve(name)
        self._get_scene()
        if self.cache and spec.name in self._measurements:
            return self._measurements[spec.name]

        mask_result = self.provider.segment(self._scene, [spec])[spec.name]
        if not np.any(mask_result.mask):
            raise ValueError(
                f"Object {name!r} was not detected (SAM3 prompt={spec.prompt!r}, "
                f"score={mask_result.score:.3f}). Try a different name."
            )

        points_world = unproject_mask(
            self._scene.depth,
            mask_result.mask,
            self._scene.intrinsics,
            self._scene.pose,
            depth_min=self.depth_min,
            depth_max=self.depth_max,
        )
        if points_world.shape[0] == 0:
            raise ValueError(
                f"Object {name!r} mask had no valid depth pixels; cannot lift to 3D."
            )

        if self._to_base is not None:
            points_base = np.asarray(self._to_base(points_world), dtype=float).reshape(-1, 3)
        else:
            points_base = points_world

        yaw = principal_yaw_xy(points_base)
        bbox3d = aabb_bbox_3d(points_base, yaw=yaw)

        measurement = ObjectMeasurement(
            spec=spec,
            mask_result=mask_result,
            points_world=points_world,
            points_base=points_base,
            bbox3d=bbox3d,
            yaw=float(yaw),
        )
        if self.cache:
            self._measurements[spec.name] = measurement
        return measurement

    # -- public API --------------------------------------------------------

    def get_object_position(self, name: str = "cube") -> list[float]:
        center = self._measure(name).bbox3d["center"]
        return [float(x) for x in np.asarray(center).reshape(3)]

    def get_object_yaw(self, name: str = "cube") -> float:
        return float(self._measure(name).yaw)

    def get_object_pose(self, name: str = "cube") -> dict[str, Any]:
        measurement = self._measure(name)
        center = np.asarray(measurement.bbox3d["center"], dtype=float).reshape(3)
        yaw = float(measurement.yaw)
        return {
            "position": [float(x) for x in center],
            "yaw": yaw,
            "quat_wxyz": [
                float(np.cos(0.5 * yaw)),
                0.0,
                0.0,
                float(np.sin(0.5 * yaw)),
            ],
        }

    def get_object_mask(self, name: str = "cube") -> np.ndarray:
        return np.asarray(self._measure(name).mask_result.mask, dtype=bool).copy()

    def get_object_bbox_2d(self, name: str = "cube") -> list[float]:
        box = np.asarray(self._measure(name).mask_result.box_xyxy, dtype=float)
        return [float(x) for x in box.reshape(4)]

    def get_object_point_cloud(self, name: str = "cube") -> np.ndarray:
        return np.asarray(self._measure(name).points_base, dtype=np.float32).copy()

    def get_object_bbox_3d(self, name: str = "cube") -> dict[str, Any]:
        bbox = self._measure(name).bbox3d
        return {
            "center": [float(x) for x in np.asarray(bbox["center"]).reshape(3)],
            "size": [float(x) for x in np.asarray(bbox["size"]).reshape(3)],
            "min": [float(x) for x in np.asarray(bbox["min"]).reshape(3)],
            "max": [float(x) for x in np.asarray(bbox["max"]).reshape(3)],
            "corners": [
                [float(x) for x in corner]
                for corner in np.asarray(bbox["corners"]).reshape(-1, 3)
            ],
            "yaw": float(bbox["yaw"]),
            "frame": str(bbox.get("frame", "robot_base")),
        }

    def get_object_score(self, name: str = "cube") -> float:
        return float(self._measure(name).mask_result.score)

    def get_object_detection(self, name: str = "cube") -> dict[str, Any]:
        measurement = self._measure(name)
        return {
            "name": measurement.spec.name,
            "body": measurement.spec.body,
            "prompt": measurement.spec.prompt,
            "score": float(measurement.mask_result.score),
            "mask": np.asarray(measurement.mask_result.mask, dtype=bool).copy(),
            "bbox_2d": [float(x) for x in measurement.mask_result.box_xyxy.reshape(4)],
            "point_cloud": np.asarray(measurement.points_base, dtype=np.float32).copy(),
            "bbox_3d": self.get_object_bbox_3d(name),
            "position": self.get_object_position(name),
            "yaw": float(measurement.yaw),
        }

    # -- point-based tools -------------------------------------------------

    def _normalize_point_1000(self, point: Any) -> tuple[float, float]:
        """Normalize a point given as [x,y], (x,y), or {'x':..,'y':..} in 0-1000 coords."""
        if isinstance(point, dict):
            if "x" not in point or "y" not in point:
                raise ValueError(f"Point dict must have 'x' and 'y' keys, got {list(point.keys())}")
            x, y = point["x"], point["y"]
        else:
            try:
                seq = list(point)
            except Exception as e:
                raise ValueError(f"Point must be [x,y] or {{'x':..,'y':..}}, got {point!r}") from e
            if len(seq) != 2:
                raise ValueError(f"Point must have 2 values [x,y], got {point!r}")
            x, y = seq[0], seq[1]
        return float(x), float(y)

    def _point_1000_to_pixel(self, point: Any, *, width: int, height: int) -> tuple[int, int, float, float]:
        """Map a 0-1000 relative point to pixel coordinates.

        Returns (px, py, x_norm, y_norm) where px/py are integer pixel indices
        clamped to the image bounds.
        """
        x, y = self._normalize_point_1000(point)
        if not (0.0 <= x <= 1000.0 and 0.0 <= y <= 1000.0):
            raise ValueError(f"Point coordinates must be in [0, 1000], got ({x}, {y})")
        # Map 0..1000 to pixel centers across the image.
        px = int(round((x / 1000.0) * (width - 1)))
        py = int(round((y / 1000.0) * (height - 1)))
        px = max(0, min(width - 1, px))
        py = max(0, min(height - 1, py))
        return px, py, x, y

    def project_2d_point_to_3d(self, point: Any) -> list[float]:
        """Project a 2D image point to a 3D position in the robot base/IK frame.

        Args:
            point: [x, y] in relative image coordinates (integers/floats in 0-1000),
                where (0,0) is top-left and (1000,1000) is bottom-right.

        Returns:
            [x, y, z] position in the robot base/IK frame.
        """
        frame = self._get_scene()
        h, w = int(frame.depth.shape[0]), int(frame.depth.shape[1])
        px, py, _, _ = self._point_1000_to_pixel(point, width=w, height=h)

        d = float(frame.depth[py, px])
        if not np.isfinite(d) or d <= self.depth_min or d >= self.depth_max:
            # Try a small neighborhood to avoid missing on a single invalid pixel.
            found = False
            for r in (1, 2, 3):
                ys = slice(max(0, py - r), min(h, py + r + 1))
                xs = slice(max(0, px - r), min(w, px + r + 1))
                patch = np.asarray(frame.depth[ys, xs], dtype=float)
                valid = np.isfinite(patch) & (patch > self.depth_min) & (patch < self.depth_max)
                if np.any(valid):
                    d = float(np.median(patch[valid]))
                    found = True
                    break
            if not found:
                raise ValueError(
                    f"No valid depth at image point {point!r} (pixel=({px},{py}), depth={float(frame.depth[py, px])})."
                )

        x_cam = (px + 0.5 - frame.intrinsics.cx) * d / frame.intrinsics.fx
        y_cam = (py + 0.5 - frame.intrinsics.cy) * d / frame.intrinsics.fy
        z_cam = d
        point_world = np.array([[x_cam, y_cam, z_cam]], dtype=float) @ frame.pose.rotation.T + frame.pose.position
        point_world = point_world.reshape(3)

        if self._to_base is not None:
            point_base = np.asarray(self._to_base(point_world.reshape(1, 3)), dtype=float).reshape(3)
        else:
            point_base = point_world

        return [float(v) for v in point_base]

    def segment_point_to_3d(
        self,
        point: Any,
        *,
        prompt: str | None = None,
        box_radius_px: int = 8,
    ) -> dict[str, Any]:
        """Segment an object at a 2D point with SAM3 and lift it to 3D.

        Args:
            point: [x, y] in relative image coordinates (0-1000), top-left origin.
            prompt: Optional text prompt to guide SAM3 (e.g. "red cube"). When
                omitted, a generic prompt is used.
            box_radius_px: Half-size of the point-derived box prompt in pixels.

        Returns:
            Dict with mask, bbox_2d, point_cloud (Nx3 in IK frame), bbox_3d,
            position, yaw, score, and the point used.
        """
        frame = self._get_scene()
        h, w = int(frame.depth.shape[0]), int(frame.depth.shape[1])
        px, py, x_norm, y_norm = self._point_1000_to_pixel(point, width=w, height=h)

        mask_result = self._segment_point(frame, px=px, py=py, prompt=prompt, box_radius_px=box_radius_px)
        if not np.any(mask_result.mask):
            raise ValueError(
                f"SAM3 did not produce a mask for point {point!r} (pixel=({px},{py}), prompt={prompt!r}, score={mask_result.score:.3f})."
            )

        points_world = unproject_mask(
            frame.depth,
            mask_result.mask,
            frame.intrinsics,
            frame.pose,
            depth_min=self.depth_min,
            depth_max=self.depth_max,
        )
        if points_world.shape[0] == 0:
            raise ValueError(
                f"Mask at point {point!r} had no valid depth pixels; cannot lift to 3D."
            )

        if self._to_base is not None:
            points_base = np.asarray(self._to_base(points_world), dtype=float).reshape(-1, 3)
        else:
            points_base = points_world

        yaw = principal_yaw_xy(points_base)
        bbox3d = aabb_bbox_3d(points_base, yaw=yaw)
        center = np.asarray(bbox3d["center"], dtype=float).reshape(3)

        return {
            "point_1000": [float(x_norm), float(y_norm)],
            "point_px": [int(px), int(py)],
            "prompt": prompt,
            "score": float(mask_result.score),
            "mask": np.asarray(mask_result.mask, dtype=bool).copy(),
            "bbox_2d": [float(x) for x in np.asarray(mask_result.box_xyxy, dtype=float).reshape(4)],
            "point_cloud": np.asarray(points_base, dtype=np.float32).copy(),
            "bbox_3d": {
                "center": [float(x) for x in np.asarray(bbox3d["center"]).reshape(3)],
                "size": [float(x) for x in np.asarray(bbox3d["size"]).reshape(3)],
                "min": [float(x) for x in np.asarray(bbox3d["min"]).reshape(3)],
                "max": [float(x) for x in np.asarray(bbox3d["max"]).reshape(3)],
                "corners": [[float(x) for x in corner] for corner in np.asarray(bbox3d["corners"]).reshape(-1, 3)],
                "yaw": float(bbox3d["yaw"]),
                "frame": str(bbox3d.get("frame", "robot_base")),
            },
            "position": [float(x) for x in center],
            "yaw": float(yaw),
        }

    def _segment_point(
        self,
        frame: RGBDFrame,
        *,
        px: int,
        py: int,
        prompt: str | None,
        box_radius_px: int,
    ) -> MaskResult:
        """Get a mask for a point prompt using the configured provider."""
        # Sim-segmentation provider can answer exactly by looking up the pixel.
        if isinstance(self.provider, SimSegmentationMaskProvider):
            return self._segment_point_sim(frame, px=px, py=py)

        # SAM3 path: emulate a point prompt with a small box prompt.
        if isinstance(self.provider, Sam3MaskProvider):
            return self._segment_point_sam3(frame, px=px, py=py, prompt=prompt, box_radius_px=box_radius_px)

        # Generic fallback: no point support.
        raise NotImplementedError(
            f"Provider {type(self.provider).__name__} does not support point-based segmentation"
        )

    def _segment_point_sim(self, frame: RGBDFrame, *, px: int, py: int) -> MaskResult:
        import mujoco

        seg = self.sim.render_segmentation(
            camera=frame.camera_name,
            width=frame.intrinsics.width,
            height=frame.intrinsics.height,
        )
        model = self.sim.model
        geom_obj = int(mujoco.mjtObj.mjOBJ_GEOM)
        geom_ids = np.asarray(seg[..., 0])
        obj_types = np.asarray(seg[..., 1])
        valid = (obj_types == geom_obj) & (geom_ids >= 0) & (geom_ids < int(model.ngeom))
        body_ids = np.full(geom_ids.shape, -1, dtype=np.int32)
        if np.any(valid):
            body_ids[valid] = np.asarray(model.geom_bodyid)[geom_ids[valid]]

        body_id = int(body_ids[py, px])
        if body_id < 0:
            return MaskResult(mask=np.zeros(geom_ids.shape, dtype=bool), score=0.0, box_xyxy=np.zeros((4,), dtype=float))

        mask = valid & (body_ids == body_id)
        return MaskResult(mask=mask, score=1.0 if np.any(mask) else 0.0, box_xyxy=mask_bbox_xyxy(mask))

    def _segment_point_sam3(
        self,
        frame: RGBDFrame,
        *,
        px: int,
        py: int,
        prompt: str | None,
        box_radius_px: int,
    ) -> MaskResult:
        from PIL import Image

        segmenter = self.provider.segmenter
        image = Image.fromarray(np.asarray(frame.rgb, dtype=np.uint8), mode="RGB")
        width, height = image.size
        r = max(1, int(box_radius_px))
        box = [max(0, px - r), max(0, py - r), min(width - 1, px + r), min(height - 1, py + r)]
        # SAM3 expects xyxy boxes and labels (1=positive, 0=negative).
        proc_kwargs: dict[str, Any] = {
            "images": image,
            "input_boxes": [[[float(v) for v in box]]],
            "input_boxes_labels": [[[1]]],
            "return_tensors": "pt",
        }
        if prompt:
            proc_kwargs["text"] = prompt
        inputs = segmenter.processor(**proc_kwargs)
        inputs = {
            k: (v.to(segmenter.device) if hasattr(v, "to") else v) for k, v in inputs.items()
        }
        with segmenter._torch.inference_mode():
            outputs = segmenter.model(**inputs)
        result = segmenter.processor.post_process_instance_segmentation(
            outputs,
            threshold=float(segmenter.config.threshold),
            mask_threshold=float(segmenter.config.mask_threshold),
            target_sizes=[(height, width)],
        )[0]

        scores = result.get("scores")
        masks = result.get("masks")
        if scores is None or masks is None or len(scores) == 0:
            return MaskResult(mask=np.zeros((height, width), dtype=bool), score=0.0, box_xyxy=np.zeros((4,), dtype=float))
        score_values = scores.detach().float().cpu().numpy()
        best = int(np.argmax(score_values))
        mask = masks[best]
        if hasattr(mask, "detach"):
            mask = mask.detach().cpu().numpy()
        mask = np.asarray(mask).astype(bool)
        if mask.shape != (height, width):
            from PIL import Image as PILImage

            mask = (
                np.asarray(
                    PILImage.fromarray((mask.astype(np.uint8) * 255)).resize(
                        (width, height), resample=PILImage.NEAREST
                    )
                )
                > 127
            )
        return MaskResult(mask=mask, score=float(score_values[best]), box_xyxy=mask_bbox_xyxy(mask))

    def close(self) -> None:
        self._scene = None
        self._scene_key = None
        self._measurements = {}
