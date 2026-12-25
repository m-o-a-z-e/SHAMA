from __future__ import annotations
import base64
import io
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms

BASE_DIR = Path(__file__).resolve().parent
MODEL_CANDIDATES = [BASE_DIR / "melanoma_web_modell.pth", BASE_DIR / "best_melanoma.pth"]


# ---------------------------------------------------------------------------
# Helpers & Classical Computer Vision Features
# ---------------------------------------------------------------------------

def to_b64(rgb: np.ndarray) -> str:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    _, buf = cv2.imencode(".png", bgr)
    return "data:image/png;base64," + base64.b64encode(buf).decode("ascii")


def remove_hair(rgb: np.ndarray) -> tuple[np.ndarray, float]:
    """DullRazor-style hair removal using Black-Hat, Top-Hat, and Telea inpainting."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    hats = cv2.max(
        cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel),
        cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel),
    )
    _, raw = cv2.threshold(hats, 18, 255, cv2.THRESH_BINARY)
    n, labels, _, _ = cv2.connectedComponentsWithStats(raw)
    mask = np.zeros_like(raw)
    for i in range(1, n):
        ys, xs = np.nonzero(labels == i)
        (_, (w, h), _) = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))
        length = max(w, h) + 1
        if length >= 20 and len(xs) / (length ** 2) < 0.25:
            mask[ys, xs] = 255
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    cleaned = cv2.inpaint(rgb, mask, 3, cv2.INPAINT_TELEA)
    return cleaned, round(float((mask > 0).mean() * 100), 2)


def segment_lesion(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Otsu thresholding + Morphological Opening and Closing."""
    gray = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (5, 5), 0)
    _, raw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    opened = cv2.morphologyEx(raw, cv2.MORPH_OPEN, k)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, k)

    overlay = rgb.copy()
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (15, 118, 110), 2)
    return closed, overlay, round(float((closed > 0).mean() * 100), 2)


def thinning_and_asymmetry(rgb: np.ndarray, closed_mask: np.ndarray) -> tuple[np.ndarray, float]:
    """Morphological Thinning (skeletonization) and reflection asymmetry score."""
    img = ((closed_mask > 0).astype(np.uint8)) * 255
    skel = np.zeros_like(img)
    k = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    while cv2.countNonZero(img) > 0:
        opened = cv2.morphologyEx(img, cv2.MORPH_OPEN, k)
        skel = cv2.bitwise_or(skel, cv2.subtract(img, opened))
        img = cv2.erode(img, k)

    ys, xs = np.nonzero(closed_mask > 0)
    asym = 0.0
    if len(xs) >= 20:
        crop = closed_mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1] > 0
        asym_h = np.logical_xor(crop, np.fliplr(crop)).sum() / max(crop.sum(), 1)
        asym_v = np.logical_xor(crop, np.flipud(crop)).sum() / max(crop.sum(), 1)
        asym = round(float(0.5 * (asym_h + asym_v)), 3)

    overlay = rgb.copy()
    overlay[cv2.dilate(skel, np.ones((3, 3), np.uint8)) > 0] = (0, 229, 255)
    return overlay, asym


def ngon_border_analysis(rgb: np.ndarray, closed_mask: np.ndarray, n: int = 16) -> tuple[np.ndarray, dict]:
    """Polygon approximation (vertices/edges) compared against an ideal regular N-GON."""
    contours, _ = cv2.findContours(closed_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    empty = {"irregularity": 0.0, "ngon_iou": 0.0, "vertices": 0}
    if not contours:
        return rgb.copy(), empty

    cnt = max(contours, key=cv2.contourArea)
    area, perim = float(cv2.contourArea(cnt)), float(cv2.arcLength(cnt, True))
    if area < 50 or perim <= 0:
        return rgb.copy(), empty

    poly = cv2.approxPolyDP(cnt, 0.02 * perim, True).reshape(-1, 2)
    M = cv2.moments(cnt)
    cx = M["m10"] / M["m00"] if M["m00"] else rgb.shape[1] / 2
    cy = M["m01"] / M["m00"] if M["m00"] else rgb.shape[0] / 2
    radius = float(np.sqrt(area / np.pi))

    thetas = np.array([i * 2.0 * np.pi / n for i in range(n)])
    ngon = np.stack([cx + radius * np.cos(thetas), cy + radius * np.sin(thetas)], axis=1).astype(np.int32)

    ngon_mask = np.zeros_like(closed_mask)
    cv2.fillPoly(ngon_mask, [ngon], 255)
    inter = np.logical_and(closed_mask > 0, ngon_mask > 0).sum()
    union = np.logical_or(closed_mask > 0, ngon_mask > 0).sum()
    circularity = min(1.0, (4.0 * np.pi * area) / (perim ** 2))

    overlay = rgb.copy()
    cv2.polylines(overlay, [poly], True, (0, 230, 118), 2)
    cv2.polylines(overlay, [ngon], True, (255, 82, 82), 2)
    for vx, vy in poly:
        cv2.circle(overlay, (int(vx), int(vy)), 3, (255, 235, 59), -1)

    return overlay, {
        "irregularity": round(float(1.0 - circularity), 3),
        "ngon_iou": round(float(inter / max(union, 1)), 3),
        "vertices": int(len(poly)),
    }


def sift_features(rgb: np.ndarray) -> tuple[np.ndarray, int]:
    """Extracts and visualizes SIFT keypoints."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    kps = cv2.SIFT_create(nfeatures=200, contrastThreshold=0.02).detect(gray, None)
    vis = cv2.drawKeypoints(rgb, kps, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    return vis, len(kps)


def _box_sum(ii: np.ndarray, y1, x1, y2, x2):
    return ii[y2, x2] - ii[y1, x2] - ii[y2, x1] + ii[y1, x1]


def surf_hessian_features(rgb: np.ndarray, scales=(9, 15, 21, 27), max_pts: int = 120) -> tuple[np.ndarray, int]:
    """SURF-style blob detector using Integral Image and Approximate Hessian."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    ii = cv2.integral(gray)
    H, W = gray.shape
    responses = []

    for s in scales:
        lobe, half, b = s // 3, s // 2, (s // 2) + 1
        resp = np.zeros((H, W), dtype=np.float32)
        if H > 2 * b and W > 2 * b:
            Y, X = np.meshgrid(np.arange(b, H - b), np.arange(b, W - b), indexing="ij")
            wh = lobe - 1
            dyy = (
                _box_sum(ii, Y - half, X - wh, Y - half + lobe, X + wh + 1)
                - 2.0 * _box_sum(ii, Y - lobe // 2, X - wh, Y - lobe // 2 + lobe, X + wh + 1)
                + _box_sum(ii, Y + half - lobe + 1, X - wh, Y + half + 1, X + wh + 1)
            ) / (s * s)
            dxx = (
                _box_sum(ii, Y - wh, X - half, Y + wh + 1, X - half + lobe)
                - 2.0 * _box_sum(ii, Y - wh, X - lobe // 2, Y + wh + 1, X - lobe // 2 + lobe)
                + _box_sum(ii, Y - wh, X + half - lobe + 1, Y + wh + 1, X + half + 1)
            ) / (s * s)
            dxy = (
                _box_sum(ii, Y - lobe, X - lobe, Y, X)
                - _box_sum(ii, Y - lobe, X + 1, Y, X + lobe + 1)
                - _box_sum(ii, Y + 1, X - lobe, Y + lobe + 1, X)
                + _box_sum(ii, Y + 1, X + 1, Y + lobe + 1, X + lobe + 1)
            ) / (s * s)
            resp[b:H - b, b:W - b] = np.maximum(dxx * dyy - (0.9 * dxy) ** 2, 0.0)
        responses.append(resp)

    stack = np.stack(responses, axis=0)
    best_i, max_r = np.argmax(stack, axis=0), np.max(stack, axis=0)
    local_max = cv2.dilate(max_r, np.ones((15, 15), np.uint8))
    ys, xs = np.where((max_r == local_max) & (max_r >= max(float(max_r.max()) * 0.08, 1e-6)))
    order = np.argsort(max_r[ys, xs])[::-1][:max_pts]
    kps = [cv2.KeyPoint(float(xs[i]), float(ys[i]), float(scales[best_i[ys[i], xs[i]]])) for i in order]
    vis = cv2.drawKeypoints(rgb, kps, None, color=(0, 229, 255), flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    return vis, len(kps)


# ---------------------------------------------------------------------------
# EfficientNet-B0 Model + Grad-CAM
# ---------------------------------------------------------------------------

def build_efficientnet_b0(num_classes: int = 2) -> nn.Module:
    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(in_features, 512),
        nn.BatchNorm1d(512),
        nn.GELU(),
        nn.Dropout(0.5),
        nn.Linear(512, num_classes),
    )
    return model


class ShamaEngine:
    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_path = next((p for p in MODEL_CANDIDATES if p.exists()), MODEL_CANDIDATES[0])
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Put melanoma_web_modell.pth (or best_melanoma.pth) in {BASE_DIR}"
            )

        ckpt = torch.load(self.model_path, map_location=self.device, weights_only=False)
        self.classes = ckpt.get("classes", ["Benign", "Malignant"]) if isinstance(ckpt, dict) else ["Benign", "Malignant"]
        self.img_size = ckpt.get("img_size", 224) if isinstance(ckpt, dict) else 224
        mean = ckpt.get("mean", [0.485, 0.456, 0.406]) if isinstance(ckpt, dict) else [0.485, 0.456, 0.406]
        std = ckpt.get("std", [0.229, 0.224, 0.225]) if isinstance(ckpt, dict) else [0.229, 0.224, 0.225]

        self.model = build_efficientnet_b0(len(self.classes))
        state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()
        self.tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])

    def _gradcam(self, tensor: torch.Tensor, target_idx: int, base_rgb: np.ndarray) -> np.ndarray:
        acts, grads = [], []
        layer = self.model.features[-1]
        h1 = layer.register_forward_hook(lambda _m, _i, o: acts.append(o.detach()))
        h2 = layer.register_full_backward_hook(lambda _m, _gi, go: grads.append(go[0].detach()))
        try:
            self.model.zero_grad(set_to_none=True)
            out = self.model(tensor.clone().detach().requires_grad_(True))
            out[0, target_idx].backward()
            w = grads[0][0].mean(dim=(1, 2))
            cam = torch.relu((w[:, None, None] * acts[0][0]).sum(dim=0)).cpu().numpy()
            if cam.max() > 0:
                cam /= cam.max()
            heat = cv2.applyColorMap(np.uint8(255 * cv2.resize(cam, (self.img_size, self.img_size))), cv2.COLORMAP_INFERNO)
            return cv2.addWeighted(base_rgb, 0.52, cv2.cvtColor(heat, cv2.COLOR_BGR2RGB), 0.48, 0)
        finally:
            h1.remove()
            h2.remove()

    def analyze(self, image_bytes: bytes, use_hair_removal: bool = True, threshold: float = 0.5) -> dict:
        orig_rgb = np.array(
            Image.open(io.BytesIO(image_bytes)).convert("RGB").resize((self.img_size, self.img_size), Image.Resampling.BILINEAR)
        )
        cleaned_rgb, hair_pct = remove_hair(orig_rgb)
        model_rgb = cleaned_rgb if use_hair_removal else orig_rgb

        tensor = self.tf(Image.fromarray(model_rgb)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            probs = torch.softmax(self.model(tensor), dim=1)[0].cpu().numpy()

        benign_p, malig_p = float(probs[0]), float(probs[1])
        pred_idx = 1 if malig_p >= threshold else 0

        closed_mask, mask_vis, area_pct = segment_lesion(model_rgb)
        skel_vis, asym_score = thinning_and_asymmetry(model_rgb, closed_mask)
        ngon_vis, ngon_stats = ngon_border_analysis(model_rgb, closed_mask, n=16)
        sift_vis, sift_cnt = sift_features(model_rgb)
        surf_vis, surf_cnt = surf_hessian_features(model_rgb)
        gradcam_vis = self._gradcam(tensor, pred_idx, model_rgb)

        return {
            "prediction": self.classes[pred_idx],
            "confidence": round(max(benign_p, malig_p) * 100, 2),
            "probabilities": {"Benign": round(benign_p * 100, 2), "Malignant": round(malig_p * 100, 2)},
            "metrics": {
                "hair_coverage_pct": hair_pct,
                "lesion_area_pct": area_pct,
                "asymmetry_score": asym_score,
                "border_irregularity": ngon_stats["irregularity"],
                "ngon_iou": ngon_stats["ngon_iou"],
                "polygon_vertices": ngon_stats["vertices"],
                "sift_keypoints": sift_cnt,
                "surf_hessian_keypoints": surf_cnt,
            },
            "visuals": {
                "gradcam": to_b64(gradcam_vis),
                "preprocessed": to_b64(cleaned_rgb),
                "mask": to_b64(mask_vis),
                "skeleton": to_b64(skel_vis),
                "ngon_border": to_b64(ngon_vis),
                "sift": to_b64(sift_vis),
                "surf_hessian": to_b64(surf_vis),
            },
        }


# ---------------------------------------------------------------------------
# FastAPI App
# ---------------------------------------------------------------------------

engine: ShamaEngine | None = None
load_error: str | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global engine, load_error
    try:
        engine = ShamaEngine()
    except Exception as exc:
        load_error = str(exc)
    yield


app = FastAPI(title="SHAMA - Melanoma Detection", lifespan=lifespan)


@app.get("/", include_in_schema=False)
async def serve_html():
    return FileResponse(BASE_DIR / "index.html")


@app.get("/style.css", include_in_schema=False)
async def serve_css():
    return FileResponse(BASE_DIR / "style.css", media_type="text/css")


@app.post("/analyze")
async def analyze_image(
    file: UploadFile = File(...),
    hair_removal: bool = Form(True),
    threshold: float = Form(0.5),
):
    if engine is None:
        raise HTTPException(status_code=503, detail=load_error or "Model not loaded")
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty file")
    return await run_in_threadpool(engine.analyze, raw, hair_removal, threshold)