import cv2
import numpy as np
import torch
from . import backbone, geometry, tube, fusion
from .prompts import adaptive_tube_to_logits
from .sam_adapter import model_load, pred_mask


class TubeSAM:
    """Geometry-guided dense mask prompting for frozen SAM2 / SAM3.

    ``fast`` (default None = on, unless the environment sets TUBESAM_REFERENCE=1) uses the
    exact accelerated geometry: Numba jump-penalty DP (if numba is installed) and batched
    adaptive width. Results are bit-identical to ``fast=False``.
    """

    def __init__(self, model_name="sam2", device="cuda:0", bpe_path=None, fast=None):
        if model_name not in ("sam2", "sam3"):
            raise ValueError("model_name must be sam2 or sam3")

        self.model_name = model_name
        self.device = device
        self.predictor = None
        self.prompt_size = None
        self.model = None
        self.bpe_path = bpe_path
        self.fast = fast

    def load_model(self):
        self.predictor, self.prompt_size, self.model = model_load(
            self.model_name, self.device, self.bpe_path
        )
        return self
    def generate_tube(self, energy, orientation):
        path = backbone.jump_fixed_path_from_energy(
            energy, orientation, geometry, fast=self.fast
        )
        if not path:
            raise RuntimeError("Empty backbone")

        mask, left, right, stats = tube.adaptive_width_from_energy(
            energy, path, orientation, base_radius=1, fast=self.fast
        )
        if not mask.any():
            raise RuntimeError("Empty adaptive tube")

        return mask, path, stats

    def generate_logits(self, roi, box, image_shape, class_id):
        if self.prompt_size is None:
            raise RuntimeError("Load model first")

        scale = 2.0 if class_id in (2, 5) else 15.0

        return adaptive_tube_to_logits(
            roi, box, image_shape, self.prompt_size, scale
        )

    def predict_mask(self, box, logits, image_shape):
        if self.predictor is None:
            raise RuntimeError("Load model first")

        return pred_mask(
            self.predictor, box, logits, image_shape[:2]
        )

    def generate_energy(self, intensity_roi, range_roi, class_id, args):
        return fusion.fused_heatmaps_for_bbox(
            intensity_roi, range_roi, class_id, args
        )


    def load_config(self, config_path=None):
        """Load the energy parameters.

        Default: ``configs/default.yaml`` in the current directory if present, otherwise the
        one shipped in the repository.
        """
        from pathlib import Path
        from .config import load_energy_config
        if config_path is None:
            local = Path("configs/default.yaml")
            repo = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
            config_path = local if local.is_file() else repo
        if not Path(config_path).is_file():
            raise FileNotFoundError(f"Config not found: {config_path}")
        self.energy_args = load_energy_config(config_path)
        return self

    def set_image(self, image_bgr):
        if self.predictor is None:
            raise RuntimeError("Load model first")

        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        with torch.inference_mode():
            self.predictor.set_image(rgb)

        if self.model_name == "sam3":
            feat = self.predictor._features["image_embed"].device
            if feat.type != "cuda":
                raise RuntimeError(f"SAM3 embedding on {feat}")

    def prepare_box(self, box, image_shape):
        h, w = image_shape[:2]
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        x1 = max(0, min(w - 1, x1))
        x2 = max(0, min(w - 1, x2))
        y1 = max(0, min(h - 1, y1))
        y2 = max(0, min(h - 1, y2))
        if x2 - x1 + 1 < 2 or y2 - y1 + 1 < 2:
            raise RuntimeError("Tiny ROI")
        return x1, y1, x2, y2
    def generate_box_prompts(self, intensity_bgr, range_bgr, box, class_id):
        box = self.prepare_box(box, intensity_bgr.shape)
        x1, y1, x2, y2 = box

        local_i = intensity_bgr[y1:y2 + 1, x1:x2 + 1]
        local_r = range_bgr[y1:y2 + 1, x1:x2 + 1]

        heat, orientation = self.generate_energy(
            local_i, local_r, class_id, self.energy_args
        )

        prompts = {}
        for name, key in (
            ("tube_i", "E_I"),
            ("tube_r", "E_R"),
            ("fuse2", "Fuse2"),
        ):
            roi, path, stats = self.generate_tube(heat[key], orientation)
            logits = self.generate_logits(
                roi, box, intensity_bgr.shape, class_id
            )
            prompts[name] = logits

        return prompts
    def predict(self, intensity_bgr, range_bgr, boxes, modality="intensity"):
        if self.predictor is None:
            raise RuntimeError("Load model first")
        if not hasattr(self, "energy_args"):
            raise RuntimeError("Load config first")
        if intensity_bgr.shape != range_bgr.shape:
            raise ValueError("Modality shape mismatch")
        if modality not in ("intensity", "range"):
            raise ValueError("Invalid modality")

        image = intensity_bgr if modality == "intensity" else range_bgr
        self.set_image(image)

        h, w = image.shape[:2]
        masks = {
            name: {} for name in ("tube_i", "tube_r", "fuse2")
        }

        for class_id, box in boxes:
            clipped_box = self.prepare_box(box, image.shape)
            logits = self.generate_box_prompts(
                intensity_bgr, range_bgr, clipped_box, class_id
            )

            for name, prompt in logits.items():
                mask = self.predict_mask(clipped_box, prompt, image.shape)
                if class_id not in masks[name]:
                    masks[name][class_id] = np.zeros((h, w), dtype=bool)
                masks[name][class_id] |= mask

        return masks

    def predict_both(self, intensity_bgr, range_bgr, boxes):
        """ACP protocol for both SAM inputs, with the geometry computed only once.

        The tubes depend on the intensity/range energy maps and the box, not on which image
        SAM receives, so the prompts are built once per box and reused for the second input.
        Returns ``{"intensity": masks, "range": masks}``, identical to calling
        ``predict(..., modality="intensity")`` and ``predict(..., modality="range")``.
        """
        if self.predictor is None:
            raise RuntimeError("Load model first")
        if not hasattr(self, "energy_args"):
            raise RuntimeError("Load config first")
        if intensity_bgr.shape != range_bgr.shape:
            raise ValueError("Modality shape mismatch")

        h, w = intensity_bgr.shape[:2]
        prompts = []
        for class_id, box in boxes:
            clipped_box = self.prepare_box(box, intensity_bgr.shape)
            prompts.append((
                class_id,
                clipped_box,
                self.generate_box_prompts(intensity_bgr, range_bgr, clipped_box, class_id),
            ))

        out = {}
        for modality, image in (("intensity", intensity_bgr), ("range", range_bgr)):
            self.set_image(image)
            masks = {name: {} for name in ("tube_i", "tube_r", "fuse2")}
            for class_id, clipped_box, logits in prompts:
                for name, prompt in logits.items():
                    mask = self.predict_mask(clipped_box, prompt, image.shape)
                    if class_id not in masks[name]:
                        masks[name][class_id] = np.zeros((h, w), dtype=bool)
                    masks[name][class_id] |= mask
            out[modality] = masks
        return out

    def generate_public_energy(self, intensity_roi, range_roi):
        if not hasattr(self, "energy_args"):
            raise RuntimeError("Load config first")

        return fusion.public_heatmaps(
            intensity_roi, range_roi, self.energy_args
        )

    def generate_public_box_prompts(self, intensity_bgr, range_bgr, box):
        box = self.prepare_box(box, intensity_bgr.shape)
        x1, y1, x2, y2 = box

        heat, orientation = self.generate_public_energy(
            intensity_bgr[y1:y2+1, x1:x2+1],
            range_bgr[y1:y2+1, x1:x2+1],
        )

        prompts = {}
        for name, key in (
            ("tube_i", "E_I"),
            ("tube_r", "E_R"),
            ("fuse2", "Fuse2"),
        ):
            roi, path, stats = self.generate_tube(heat[key], orientation)
            prompts[name] = adaptive_tube_to_logits(
                roi, box, intensity_bgr.shape, self.prompt_size, 15.0
            )

        return prompts

    def predict_public(self, intensity_bgr, range_bgr, boxes):
        if self.predictor is None:
            raise RuntimeError("Load model first")
        if not hasattr(self, "energy_args"):
            raise RuntimeError("Load config first")
        if intensity_bgr.shape != range_bgr.shape:
            raise ValueError("Modality shape mismatch")

        self.set_image(intensity_bgr)
        h, w = intensity_bgr.shape[:2]

        masks = {
            name: np.zeros((h, w), dtype=bool)
            for name in ("tube_i", "tube_r", "fuse2")
        }

        for box in boxes:
            clipped_box = self.prepare_box(box, intensity_bgr.shape)
            prompts = self.generate_public_box_prompts(
                intensity_bgr, range_bgr, clipped_box
            )

            for name, logits in prompts.items():
                mask = self.predict_mask(
                    clipped_box, logits, intensity_bgr.shape
                )
                masks[name] |= mask

        return masks

    def generate_rgb_energy(self, roi_bgr, energy_mode="crack500_e1"):
        if not hasattr(self, "energy_args"):
            raise RuntimeError("Load config first")

        from .crack500_energy import crack500_energy_no_broad
        from . import energy
        from .geometry import public_orientation

        h, w = roi_bgr.shape[:2]
        orientation = public_orientation(w, h)

        if energy_mode == "crack500_e1":
            heat = crack500_energy_no_broad(
                roi_bgr, orientation, energy, self.energy_args
            )
        elif energy_mode == "acp_e2":
            gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
            heat = energy.intensity_energy_crack_fused(
                gray, orientation, self.energy_args
            )
        else:
            raise ValueError("Unsupported energy mode")

        return heat, orientation

    def generate_rgb_box_prompt(self, image_bgr, box, energy_mode="crack500_e1"):
        if self.prompt_size is None:
            raise RuntimeError("Load model first")

        box = self.prepare_box(box, image_bgr.shape)
        x1, y1, x2, y2 = box

        roi_bgr = image_bgr[y1:y2+1, x1:x2+1]
        heat, orientation = self.generate_rgb_energy(
            roi_bgr, energy_mode
        )

        tube_mask, path, stats = self.generate_tube(
            heat, orientation
        )

        logits = adaptive_tube_to_logits(
            tube_mask, box, image_bgr.shape,
            self.prompt_size, 15.0
        )

        return logits
    def predict_rgb(self, image_bgr, boxes, energy_mode="crack500_e1"):
        if self.predictor is None:
            raise RuntimeError("Load model first")
        if not hasattr(self, "energy_args"):
            raise RuntimeError("Load config first")

        self.set_image(image_bgr)
        mask = np.zeros(image_bgr.shape[:2], dtype=bool)

        for box in boxes:
            clipped_box = self.prepare_box(box, image_bgr.shape)
            logits = self.generate_rgb_box_prompt(
                image_bgr, clipped_box, energy_mode
            )
            mask |= self.predict_mask(
                clipped_box, logits, image_bgr.shape
            )

        return mask
