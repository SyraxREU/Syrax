import os
import json
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def _letterbox_gray(gray_np, target_h, target_w):
    h, w = gray_np.shape[:2]
    scale = min(target_w / max(w, 1), target_h / max(h, 1))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
    resized = cv2.resize(gray_np, (nw, nh), interpolation=interp)
    canvas = np.zeros((target_h, target_w), dtype=np.uint8)
    top = (target_h - nh) // 2
    left = (target_w - nw) // 2
    canvas[top:top + nh, left:left + nw] = resized
    return canvas


def _preprocess_to_tensor(gray_np, mode):
    if mode == "grayscale_pad_to_square_256x256":
        canvas = _letterbox_gray(gray_np, 256, 256)
    elif mode == "grayscale_letterbox_320x224":
        canvas = _letterbox_gray(gray_np, 320, 224)
    else:
        raise ValueError(f"Unknown preprocess mode: {mode}")
    rgb = cv2.cvtColor(canvas, cv2.COLOR_GRAY2RGB).astype(np.float32) / 255.0
    chw = np.transpose(rgb, (2, 0, 1))
    chw = (chw - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(chw).unsqueeze(0)


def _build_model(arch, num_classes=6):
    if arch == "densenet121":
        m = models.densenet121(weights=None)
        m.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(1024, num_classes))
        return m
    if arch == "convnext_tiny":
        m = models.convnext_tiny(weights=None)
        m.classifier[2] = nn.Sequential(nn.Dropout(0.3), nn.Linear(768, num_classes))
        return m
    raise ValueError(f"Unsupported architecture: {arch}")


def _safe_load_state_dict(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


class CVMPredictor:
    def __init__(self, base_dir=None, device=None, load_cropper=True):
        self.base_dir = base_dir or os.path.dirname(os.path.abspath(__file__))
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        with open(os.path.join(self.base_dir, "config.json"), "r") as f:
            self.cfg = json.load(f)

        self.classes = self.cfg["classes"]
        self.growth_phases = self.cfg["growth_phases"]
        self.crop_padding = float(self.cfg.get("crop_padding", 0.05))
        self.loaded_models = []

        for spec in self.cfg["models"]:
            m = _build_model(spec["arch"], num_classes=len(self.classes))
            ckpt_full = os.path.join(self.base_dir, spec["ckpt_path"])
            m.load_state_dict(_safe_load_state_dict(ckpt_full), strict=True)
            m.to(self.device)
            m.eval()
            self.loaded_models.append({
                "name": spec["name"],
                "preprocess": spec["preprocess"],
                "weight": float(spec["weight"]),
                "temperature": float(spec["temperature"]),
                "model": m,
            })

        self.cropper = None
        self.cropper_error = None
        if load_cropper:
            cropper_full = os.path.join(self.base_dir, self.cfg["cropper_path"])
            if os.path.exists(cropper_full):
                try:
                    from ultralytics import YOLO
                    self.cropper = YOLO(cropper_full)
                except Exception as e:
                    self.cropper_error = str(e)

    def _crop_c2_c4(self, img_bgr):
        if self.cropper is None:
            return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), False, None, (
                "Auto-crop unavailable (install ultralytics) or disabled; classified full image."
            )
        results = self.cropper.predict(img_bgr, verbose=False)
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), False, None, (
                "No C2-C4 box detected; classified uploaded image directly."
            )
        boxes = results[0].boxes
        best_idx = int(torch.argmax(boxes.conf).item())
        x1, y1, x2, y2 = boxes.xyxy[best_idx].cpu().numpy().tolist()
        h, w = img_bgr.shape[:2]
        bw, bh = (x2 - x1), (y2 - y1)
        px, py = bw * self.crop_padding, bh * self.crop_padding
        ix1 = max(0, int(round(x1 - px)))
        iy1 = max(0, int(round(y1 - py)))
        ix2 = min(w, int(round(x2 + px)))
        iy2 = min(h, int(round(y2 + py)))
        crop_bgr = img_bgr[iy1:iy2, ix1:ix2]
        crop_gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        return crop_gray, True, [ix1, iy1, ix2, iy2], "Auto-cropped C2-C4 region with YOLO."

    def predict_bytes(self, image_bytes, auto_crop=True):
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise ValueError("Could not decode image bytes.")
        return self.predict_bgr(img_bgr, auto_crop=auto_crop)

    def predict_file(self, image_path, auto_crop=True):
        img_bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise ValueError(f"Could not read image: {image_path}")
        return self.predict_bgr(img_bgr, auto_crop=auto_crop)

    @torch.inference_mode()
    def predict_bgr(self, img_bgr, auto_crop=True):
        if auto_crop:
            gray, crop_used, crop_box, crop_note = self._crop_c2_c4(img_bgr)
        else:
            gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
            crop_used, crop_box, crop_note = False, None, "Used uploaded image directly (auto_crop=False)."

        tensor_cache = {}
        blended = np.zeros(len(self.classes), dtype=np.float64)
        total_w = 0.0

        for item in self.loaded_models:
            mode = item["preprocess"]
            if mode not in tensor_cache:
                tensor_cache[mode] = _preprocess_to_tensor(gray, mode).to(self.device)
            x = tensor_cache[mode]
            x_flip = torch.flip(x, dims=[3])
            temp = item["temperature"]

            logits_1 = item["model"](x)
            logits_2 = item["model"](x_flip)
            probs_1 = F.softmax(logits_1 / temp, dim=1)
            probs_2 = F.softmax(logits_2 / temp, dim=1)
            probs = (0.5 * (probs_1 + probs_2)).squeeze(0).cpu().numpy().astype(np.float64)

            blended += item["weight"] * probs
            total_w += item["weight"]

        blended = blended / max(total_w, 1e-12)
        blended = blended / blended.sum()

        order = np.argsort(-blended)
        top_idx = int(order[0])
        second_idx = int(order[1])
        pred_stage = self.classes[top_idx]

        return {
            "predicted_stage": pred_stage,
            "confidence": round(float(blended[top_idx]), 4),
            "growth_phase": self.growth_phases[pred_stage],
            "second_likely_stage": self.classes[second_idx],
            "second_likely_confidence": round(float(blended[second_idx]), 4),
            "probabilities": {
                st: round(float(blended[i]), 4) for i, st in enumerate(self.classes)
            },
            "crop_used": crop_used,
            "crop_box": crop_box,
            "crop_note": crop_note,
            "model_metrics": self.cfg["metrics"],
            "disclaimer": self.cfg["disclaimer"],
        }


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path> [--no-crop]")
        sys.exit(1)
    no_crop = "--no-crop" in sys.argv
    predictor = CVMPredictor(load_cropper=not no_crop)
    res = predictor.predict_file(sys.argv[1], auto_crop=not no_crop)
    print(json.dumps(res, indent=2))
