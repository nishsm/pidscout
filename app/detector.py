"""Tiled P&ID symbol detection with a YOLO11 model exported to ONNX.

Large drawings are downscaled, cut into overlapping 640 px tiles, run through the
detector, and the tile detections are mapped back to drawing coordinates and merged
with class-wise NMS. Only numpy, Pillow and onnxruntime are needed at serve time.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

# Training used drawings around 7168 px wide downscaled by 1/3, so symbols are ~25 px.
REFERENCE_WIDTH = 2389


@dataclass
class Detection:
    cls: int
    name: str
    conf: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in original image pixels


def _tiles(size: int, tile: int, stride: int) -> list[int]:
    if size <= tile:
        return [0]
    pos = list(range(0, size - tile + 1, stride))
    if pos[-1] + tile < size:
        pos.append(size - tile)
    return pos


def nms(boxes: np.ndarray, scores: np.ndarray, iou: float) -> list[int]:
    order = scores.argsort()[::-1]
    keep = []
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    while order.size:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        ov = inter / (area[i] + area[order[1:]] - inter + 1e-9)
        order = order[1:][ov < iou]
    return keep


class PIDDetector:
    def __init__(self, model_path: str | Path, names: list[str], tile: int = 640, overlap: int = 64):
        self.sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        self.names = names
        self.tile = tile
        self.stride = tile - overlap

    def _run_tile(self, arr: np.ndarray, conf: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = np.repeat(arr[None, None], 3, axis=1).astype(np.float32) / 255.0
        out = self.sess.run(None, {self.inp: x})[0][0]  # (4 + nc, N)
        scores_all = out[4:]
        cls = scores_all.argmax(0)
        sc = scores_all.max(0)
        m = sc >= conf
        cx, cy, w, h = out[0, m], out[1, m], out[2, m], out[3, m]
        boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
        return boxes, sc[m], cls[m]

    def detect(self, image: Image.Image, conf: float = 0.5, iou: float = 0.5) -> list[Detection]:
        gray = image.convert("L")
        W0, H0 = gray.size
        scale = min(1.0, REFERENCE_WIDTH / W0)
        W, H = max(1, round(W0 * scale)), max(1, round(H0 * scale))
        small = gray.resize((W, H), Image.LANCZOS) if scale < 1 else gray
        canvas = Image.new("L", (max(W, self.tile), max(H, self.tile)), 255)
        canvas.paste(small, (0, 0))
        arr = np.asarray(canvas)
        all_b, all_s, all_c = [], [], []
        for ty in _tiles(canvas.height, self.tile, self.stride):
            for tx in _tiles(canvas.width, self.tile, self.stride):
                b, s, c = self._run_tile(arr[ty:ty + self.tile, tx:tx + self.tile], conf)
                if len(s):
                    b[:, [0, 2]] += tx
                    b[:, [1, 3]] += ty
                    all_b.append(b), all_s.append(s), all_c.append(c)
        if not all_b:
            return []
        boxes, scores, classes = np.concatenate(all_b), np.concatenate(all_s), np.concatenate(all_c)
        dets: list[Detection] = []
        for k in np.unique(classes):
            idx = np.where(classes == k)[0]
            for j in nms(boxes[idx], scores[idx], iou):
                i = idx[j]
                x1, y1, x2, y2 = (boxes[i] / scale).tolist()
                dets.append(Detection(int(k), self.names[int(k)], float(scores[i]),
                                      (max(0, x1), max(0, y1), min(W0, x2), min(H0, y2))))
        return sorted(dets, key=lambda d: (d.box[1], d.box[0]))
