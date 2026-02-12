import math
import os
import tempfile
import torch
import numpy as np
import cv2

# =============================================================================
# Helper functions (inlined to avoid relative import issues in worker)
# =============================================================================

def comfy_image_to_numpy(image):
    """Convert ComfyUI image tensor [B,H,W,C] to numpy BGR [H,W,C] for OpenCV."""
    img_np = image[0].cpu().numpy()
    img_np = (img_np * 255).astype(np.uint8)
    return img_np[..., ::-1].copy()  # RGB -> BGR


def comfy_mask_to_numpy(mask):
    """Convert ComfyUI mask tensor [N,H,W] to numpy [N,H,W]."""
    return mask.cpu().numpy()


def numpy_to_comfy_image(np_image):
    """Convert numpy BGR [H,W,C] to ComfyUI image tensor [1,H,W,C]."""
    img_rgb = np_image[..., ::-1].copy()  # BGR -> RGB
    img_rgb = img_rgb.astype(np.float32) / 255.0
    return torch.from_numpy(img_rgb).unsqueeze(0)

# Module-level cache for loaded model (persists across calls in worker)
_MODEL_CACHE = {}


def _load_sam3d_model(model_config: dict):
    """
    Load SAM 3D Body model from config paths.

    Uses module-level caching to avoid reloading on every call.
    This runs inside the isolated worker subprocess.
    """
    cache_key = model_config["ckpt_path"]

    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    # Import heavy dependencies only inside worker
    from ..sam_3d_body import load_sam_3d_body

    ckpt_path = model_config["ckpt_path"]
    device = model_config["device"]
    mhr_path = model_config.get("mhr_path", "")

    # Load model using the library's built-in function
    print(f"[SAM3DBody] Loading model from {ckpt_path}...")
    sam_3d_model, model_cfg, _ = load_sam_3d_body(
        checkpoint_path=ckpt_path,
        device=device,
        mhr_path=mhr_path,
    )

    print(f"[SAM3DBody] Model loaded successfully on {device}")

    # Cache for reuse
    result = {
        "model": sam_3d_model,
        "model_cfg": model_cfg,
        "device": device,
        "mhr_path": mhr_path,
    }
    _MODEL_CACHE[cache_key] = result

    return result


def _fov_to_intrinsics_tensor(fov_degrees, img_h, img_w):
    """Convert a field-of-view angle (degrees) to a [1, 3, 3] camera intrinsics tensor.

    Uses the longer image dimension to compute focal length, matching the convention
    in sam_3d_body's geometry_utils.get_focalLength_from_fieldOfView().
    """
    img_size = max(img_h, img_w)
    focal = img_size / (2 * math.tan(math.radians(fov_degrees) / 2))
    K = torch.zeros(1, 3, 3)
    K[0, 0, 0] = focal
    K[0, 1, 1] = focal
    K[0, 0, 2] = img_w / 2.0
    K[0, 1, 2] = img_h / 2.0
    K[0, 2, 2] = 1.0
    return K


def _resolve_cam_intrinsics(intrinsics, fov_degrees, img_h, img_w):
    """Resolve camera intrinsics from optional inputs.

    Priority: intrinsics tensor > fov_degrees > None (use library default).

    Returns a [1, 3, 3] float tensor, or None to use the library default.
    """
    if intrinsics is not None:
        if isinstance(intrinsics, torch.Tensor):
            cam_int = intrinsics.squeeze().cpu().float()
        else:
            cam_int = torch.tensor(np.array(intrinsics), dtype=torch.float32).squeeze()
        if cam_int.ndim == 3:
            cam_int = cam_int[0]
        # Ensure [1, 3, 3]
        cam_int = cam_int.unsqueeze(0) if cam_int.ndim == 2 else cam_int
        return cam_int

    if fov_degrees is not None and fov_degrees > 0:
        return _fov_to_intrinsics_tensor(fov_degrees, img_h, img_w)

    return None


class SAM3DBodyProcess:
    """
    Performs 3D human mesh reconstruction from a single image.

    Takes an input image and outputs 3D mesh data including vertices, faces,
    pose parameters, and camera parameters.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("SAM3D_MODEL", {
                    "tooltip": "Loaded SAM 3D Body model from Load node"
                }),
                "image": ("IMAGE", {
                    "tooltip": "Input image containing human subject"
                }),
                "bbox_threshold": ("FLOAT", {
                    "default": 0.8,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.05,
                    "tooltip": "Confidence threshold for human detection bounding boxes"
                }),
                "inference_type": (["full", "body", "hand"], {
                    "default": "full",
                    "tooltip": "full: body+hand decoders, body: body decoder only, hand: hand decoder only"
                }),
            },
            "optional": {
                "mask": ("MASK", {
                    "tooltip": "Optional segmentation mask to guide reconstruction"
                }),
                "fov_degrees": ("FLOAT", {
                    "default": 0.0,
                    "min": 0.0,
                    "max": 180.0,
                    "step": 0.5,
                    "tooltip": "Camera field of view in degrees (0 = use default). Overridden by intrinsics if both provided. Can be estimated externally e.g. via MoGe2."
                }),
                "intrinsics": ("INTRINSICS", {
                    "tooltip": "Camera intrinsics [3,3] matrix (fx, fy, cx, cy). Overrides fov_degrees if both provided. Can come from Depth Anything V3 or any FOV estimator."
                }),
            }
        }

    RETURN_TYPES = ("SAM3D_OUTPUT", "SKELETON", "IMAGE")
    RETURN_NAMES = ("mesh_data", "skeleton", "debug_image")
    FUNCTION = "process"
    CATEGORY = "SAM3DBody/processing"

    def _compute_bbox_from_mask(self, mask):
        """Compute bounding box from binary mask."""
        rows = np.any(mask > 0.5, axis=1)
        cols = np.any(mask > 0.5, axis=0)

        if not rows.any() or not cols.any():
            return None

        rmin, rmax = np.where(rows)[0][[0, -1]]
        cmin, cmax = np.where(cols)[0][[0, -1]]

        return np.array([[cmin, rmin, cmax, rmax]], dtype=np.float32)

    def process(self, model, image, bbox_threshold=0.8, inference_type="full",
                mask=None, fov_degrees=0.0, intrinsics=None):
        """Process image and reconstruct 3D human mesh.

        Args:
            model: Config dict from LoadSAM3DBodyModel with paths (model loaded lazily here)
            image: Input image tensor
            bbox_threshold: Detection confidence threshold
            inference_type: "full", "body", or "hand"
            mask: Optional segmentation mask
            fov_degrees: Camera FOV in degrees (0 = use default)
            intrinsics: Optional camera intrinsics [3,3] matrix
        """
        from ..sam_3d_body import SAM3DBodyEstimator

        # Lazy load model (cached after first call)
        loaded = _load_sam3d_model(model)
        sam_3d_model = loaded["model"]
        model_cfg = loaded["model_cfg"]

        # Create estimator
        estimator = SAM3DBodyEstimator(
            sam_3d_body_model=sam_3d_model,
            model_cfg=model_cfg,
            human_detector=None,
            human_segmentor=None,
            fov_estimator=None,
        )

        # Convert ComfyUI image to numpy (BGR format for OpenCV)
        img_bgr = comfy_image_to_numpy(image)
        img_h, img_w = img_bgr.shape[:2]

        # Resolve camera intrinsics from optional inputs
        cam_int = _resolve_cam_intrinsics(intrinsics, fov_degrees, img_h, img_w)

        # Convert mask if provided and compute bounding box
        mask_np = None
        bboxes = None
        if mask is not None:
            mask_np = comfy_mask_to_numpy(mask)
            if mask_np.ndim == 3:
                mask_np = mask_np[0]
            bboxes = self._compute_bbox_from_mask(mask_np)

        # Save image to temporary file (required by SAM3DBodyEstimator)
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
            cv2.imwrite(tmp.name, img_bgr)
            tmp_path = tmp.name

        try:
            outputs = estimator.process_one_image(
                tmp_path,
                bboxes=bboxes,
                masks=mask_np,
                cam_int=cam_int,
                bbox_thr=bbox_threshold,
                use_mask=(mask is not None),
                inference_type=inference_type,
            )
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

        if not outputs or len(outputs) == 0:
            raise RuntimeError("No people detected in image")

        # Take the first person if multiple detected
        output = outputs[0]

        # Extract mesh data
        mesh_data = {
            "vertices": output.get("pred_vertices", None),
            "faces": estimator.faces,
            "joints": output.get("pred_keypoints_3d", None),
            "joint_coords": output.get("pred_joint_coords", None),
            "joint_rotations": output.get("pred_global_rots", None),
            "camera": output.get("pred_cam_t", None),
            "focal_length": output.get("focal_length", None),
            "bbox": output.get("bbox", None),
            "pose_params": {
                "body_pose": output.get("body_pose_params", None),
                "hand_pose": output.get("hand_pose_params", None),
                "global_rot": output.get("global_rot", None),
                "shape": output.get("shape_params", None),
                "scale": output.get("scale_params", None),
                "expr": output.get("expr_params", None),
            },
            "raw_output": output,
            "all_people": outputs,
            "mhr_path": loaded.get("mhr_path", None),
        }

        # Extract skeleton data
        skeleton = {
            "joint_positions": output.get("pred_joint_coords", None),
            "joint_rotations": output.get("pred_global_rots", None),
            "pose_params": output.get("body_pose_params", None),
            "shape_params": output.get("shape_params", None),
            "scale_params": output.get("scale_params", None),
            "hand_pose": output.get("hand_pose_params", None),
            "global_rot": output.get("global_rot", None),
            "expr_params": output.get("expr_params", None),
            "camera": output.get("pred_cam_t", None),
            "focal_length": output.get("focal_length", None),
        }

        # Add joint parent hierarchy from the MHR model
        try:
            if hasattr(sam_3d_model, 'mhr_head') and hasattr(sam_3d_model.mhr_head, 'mhr'):
                mhr = sam_3d_model.mhr_head.mhr
                if hasattr(mhr, 'character_torch') and hasattr(mhr.character_torch, 'skeleton'):
                    skeleton_obj = mhr.character_torch.skeleton
                    if hasattr(skeleton_obj, 'joint_parents'):
                        parent_tensor = skeleton_obj.joint_parents
                        if isinstance(parent_tensor, torch.Tensor):
                            skeleton["joint_parents"] = parent_tensor.cpu().numpy()
        except Exception:
            pass

        # Create debug visualization
        debug_img = self._create_debug_visualization(img_bgr, outputs, estimator.faces)
        debug_img_comfy = numpy_to_comfy_image(debug_img)

        return (mesh_data, skeleton, debug_img_comfy)

    def _create_debug_visualization(self, img_bgr, outputs, faces):
        """Create a debug visualization of the results."""
        # Return original image for now
        return img_bgr

class SAM3DBodyProcessAdvanced:
    """
    Advanced processing node with full control over detection, segmentation, and camera FOV.

    Camera intrinsics can be provided directly (e.g. from Depth Anything V3) or computed
    from a FOV angle (e.g. estimated externally via MoGe2 or read from EXIF metadata).
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("SAM3D_MODEL", {
                    "tooltip": "Loaded SAM 3D Body model from Load node"
                }),
                "image": ("IMAGE", {
                    "tooltip": "Input image containing human subject"
                }),
                "bbox_threshold": ("FLOAT", {
                    "default": 0.8,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.05,
                    "tooltip": "Confidence threshold for human detection"
                }),
                "nms_threshold": ("FLOAT", {
                    "default": 0.3,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.05,
                    "tooltip": "Non-maximum suppression threshold for detection"
                }),
                "inference_type": (["full", "body", "hand"], {
                    "default": "full",
                    "tooltip": "Inference mode: full (body+hand), body only, or hand only"
                }),
                "detector_name": (["none", "vitdet"], {
                    "default": "none",
                    "tooltip": "Human detector to use (requires detector_path)"
                }),
                "segmentor_name": (["none", "sam2"], {
                    "default": "none",
                    "tooltip": "Segmentation model to use (requires segmentor_path)"
                }),
            },
            "optional": {
                "detector_path": ("STRING", {
                    "default": "",
                    "tooltip": "Path to detector model or set SAM3D_DETECTOR_PATH env var"
                }),
                "segmentor_path": ("STRING", {
                    "default": "",
                    "tooltip": "Path to segmentor model or set SAM3D_SEGMENTOR_PATH env var"
                }),
                "mask": ("MASK", {
                    "tooltip": "Optional pre-computed segmentation mask"
                }),
                "fov_degrees": ("FLOAT", {
                    "default": 0.0,
                    "min": 0.0,
                    "max": 180.0,
                    "step": 0.5,
                    "tooltip": "Camera field of view in degrees (0 = use default). Overridden by intrinsics if both provided. Can be estimated externally e.g. via MoGe2."
                }),
                "intrinsics": ("INTRINSICS", {
                    "tooltip": "Camera intrinsics [3,3] matrix (fx, fy, cx, cy). Overrides fov_degrees if both provided. Can come from Depth Anything V3 or any FOV estimator."
                }),
            }
        }

    RETURN_TYPES = ("SAM3D_OUTPUT", "SKELETON", "IMAGE")
    RETURN_NAMES = ("mesh_data", "skeleton", "debug_image")
    FUNCTION = "process_advanced"
    CATEGORY = "SAM3DBody/advanced"

    def _compute_bbox_from_mask(self, mask):
        """Compute bounding box from binary mask."""
        rows = np.any(mask > 0.5, axis=1)
        cols = np.any(mask > 0.5, axis=0)

        if not rows.any() or not cols.any():
            return None

        rmin, rmax = np.where(rows)[0][[0, -1]]
        cmin, cmax = np.where(cols)[0][[0, -1]]

        return np.array([[cmin, rmin, cmax, rmax]], dtype=np.float32)

    def process_advanced(self, model, image, bbox_threshold=0.8, nms_threshold=0.3,
                        inference_type="full", detector_name="none", segmentor_name="none",
                        detector_path="", segmentor_path="", mask=None,
                        fov_degrees=0.0, intrinsics=None):
        """Process image with advanced options.

        Args:
            model: Config dict from LoadSAM3DBodyModel with paths (model loaded lazily here)
            image: Input image tensor
            bbox_threshold: Detection confidence threshold
            nms_threshold: Non-maximum suppression threshold
            inference_type: "full", "body", or "hand"
            detector_name: Human detector to use
            segmentor_name: Segmentation model to use
            detector_path: Path to detector model
            segmentor_path: Path to segmentor model
            mask: Optional pre-computed segmentation mask
            fov_degrees: Camera FOV in degrees (0 = use default)
            intrinsics: Optional camera intrinsics [3,3] matrix
        """
        from ..sam_3d_body import SAM3DBodyEstimator

        # Lazy load model (cached after first call)
        loaded = _load_sam3d_model(model)
        sam_3d_model = loaded["model"]
        model_cfg = loaded["model_cfg"]
        device = torch.device(loaded["device"])

        # Initialize optional components
        detector = None
        segmentor = None

        # Load detector if specified
        if detector_name != "none":
            detector_path = detector_path or os.environ.get("SAM3D_DETECTOR_PATH", "")
            if detector_path:
                from tools.build_detector import HumanDetector
                detector = HumanDetector(name=detector_name, device=device, path=detector_path)

        # Load segmentor if specified
        if segmentor_name != "none":
            segmentor_path = segmentor_path or os.environ.get("SAM3D_SEGMENTOR_PATH", "")
            if segmentor_path:
                from tools.build_sam import HumanSegmentor
                segmentor = HumanSegmentor(name=segmentor_name, device=device, path=segmentor_path)

        # Create estimator (no fov_estimator — intrinsics are resolved externally)
        estimator = SAM3DBodyEstimator(
            sam_3d_body_model=sam_3d_model,
            model_cfg=model_cfg,
            human_detector=detector,
            human_segmentor=segmentor,
            fov_estimator=None,
        )

        # Convert image and mask
        img_bgr = comfy_image_to_numpy(image)
        img_h, img_w = img_bgr.shape[:2]

        # Resolve camera intrinsics from optional inputs
        cam_int = _resolve_cam_intrinsics(intrinsics, fov_degrees, img_h, img_w)

        mask_np = None
        bboxes = None
        if mask is not None:
            mask_np = comfy_mask_to_numpy(mask)
            if mask_np.ndim == 3:
                mask_np = mask_np[0]
            bboxes = self._compute_bbox_from_mask(mask_np)

        # Save to temp file
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
            cv2.imwrite(tmp.name, img_bgr)
            tmp_path = tmp.name

        try:
            outputs = estimator.process_one_image(
                tmp_path,
                bboxes=bboxes,
                masks=mask_np,
                cam_int=cam_int,
                bbox_thr=bbox_threshold,
                nms_thr=nms_threshold,
                use_mask=(mask is not None or segmentor is not None),
                inference_type=inference_type,
            )
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

        if not outputs or len(outputs) == 0:
            raise RuntimeError("No people detected in image")

        # Take the first person if multiple detected
        output = outputs[0]

        # Extract mesh data
        mesh_data = {
            "vertices": output.get("pred_vertices", None),
            "faces": estimator.faces,
            "joints": output.get("pred_keypoints_3d", None),
            "joint_coords": output.get("pred_joint_coords", None),
            "joint_rotations": output.get("pred_global_rots", None),
            "camera": output.get("pred_cam_t", None),
            "focal_length": output.get("focal_length", None),
            "bbox": output.get("bbox", None),
            "pose_params": {
                "body_pose": output.get("body_pose_params", None),
                "hand_pose": output.get("hand_pose_params", None),
                "global_rot": output.get("global_rot", None),
                "shape": output.get("shape_params", None),
                "scale": output.get("scale_params", None),
                "expr": output.get("expr_params", None),
            },
            "raw_output": output,
            "all_people": outputs,
            "mhr_path": loaded.get("mhr_path", None),
        }

        # Extract skeleton data
        skeleton = {
            "joint_positions": output.get("pred_joint_coords", None),
            "joint_rotations": output.get("pred_global_rots", None),
            "pose_params": output.get("body_pose_params", None),
            "shape_params": output.get("shape_params", None),
            "scale_params": output.get("scale_params", None),
            "hand_pose": output.get("hand_pose_params", None),
            "global_rot": output.get("global_rot", None),
            "expr_params": output.get("expr_params", None),
            "camera": output.get("pred_cam_t", None),
            "focal_length": output.get("focal_length", None),
        }

        # Add joint parent hierarchy from the MHR model
        try:
            if hasattr(sam_3d_model, 'mhr_head') and hasattr(sam_3d_model.mhr_head, 'mhr'):
                mhr = sam_3d_model.mhr_head.mhr
                if hasattr(mhr, 'character_torch') and hasattr(mhr.character_torch, 'skeleton'):
                    skeleton_obj = mhr.character_torch.skeleton
                    if hasattr(skeleton_obj, 'joint_parents'):
                        parent_tensor = skeleton_obj.joint_parents
                        if isinstance(parent_tensor, torch.Tensor):
                            skeleton["joint_parents"] = parent_tensor.cpu().numpy()
        except Exception:
            pass

        # Create debug visualization
        debug_img = self._create_debug_visualization(img_bgr, outputs, estimator.faces)
        debug_img_comfy = numpy_to_comfy_image(debug_img)

        return (mesh_data, skeleton, debug_img_comfy)

    def _create_debug_visualization(self, img_bgr, outputs, faces):
        """Create debug visualization."""
        return img_bgr


# Register nodes
NODE_CLASS_MAPPINGS = {
    "SAM3DBodyProcess": SAM3DBodyProcess,
    "SAM3DBodyProcessAdvanced": SAM3DBodyProcessAdvanced,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SAM3DBodyProcess": "SAM 3D Body: Process Image",
    "SAM3DBodyProcessAdvanced": "SAM 3D Body: Process Image (Advanced)",
}
