"""Downscale Digitize-PID drawings and cut them into overlapping YOLO tiles.

Usage: python make_tiles.py SRC_DIR OUT_DIR --scale 0.333 --tile 640 --n-train 80 --n-val 20
SRC_DIR holds images/*.jpg and labels/{train,val}/*.txt (YOLO format, normalized).
"""
import argparse
import random
from pathlib import Path

from PIL import Image

Image.MAX_IMAGE_PIXELS = None


def read_labels(path, W, H):
    boxes = []
    for line in path.read_text().splitlines():
        p = line.split()
        if len(p) != 5:
            continue
        c, x, y, w, h = int(p[0]), *map(float, p[1:])
        boxes.append((c, (x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H))
    return boxes


def tiles_for(size, tile, stride):
    pos = list(range(0, max(size - tile, 0) + 1, stride))
    if pos[-1] + tile < size:
        pos.append(size - tile)
    return pos


def cut(img_path, lbl_path, out_img, out_lbl, scale, tile, stride, min_keep=0.6):
    im = Image.open(img_path).convert("L")
    W0, H0 = im.size
    boxes = read_labels(lbl_path, W0, H0)
    W, H = int(W0 * scale), int(H0 * scale)
    im = im.resize((W, H), Image.LANCZOS)
    boxes = [(c, x1 * scale, y1 * scale, x2 * scale, y2 * scale) for c, x1, y1, x2, y2 in boxes]
    n = 0
    for ty in tiles_for(H, tile, stride):
        for tx in tiles_for(W, tile, stride):
            rows = []
            for c, x1, y1, x2, y2 in boxes:
                ix1, iy1 = max(x1, tx), max(y1, ty)
                ix2, iy2 = min(x2, tx + tile), min(y2, ty + tile)
                if ix2 <= ix1 or iy2 <= iy1:
                    continue
                if (ix2 - ix1) * (iy2 - iy1) < min_keep * (x2 - x1) * (y2 - y1):
                    continue
                cx, cy = ((ix1 + ix2) / 2 - tx) / tile, ((iy1 + iy2) / 2 - ty) / tile
                rows.append(f"{c} {cx:.6f} {cy:.6f} {(ix2 - ix1) / tile:.6f} {(iy2 - iy1) / tile:.6f}")
            name = f"{img_path.stem}_{tx}_{ty}"
            im.crop((tx, ty, tx + tile, ty + tile)).save(out_img / f"{name}.png")
            (out_lbl / f"{name}.txt").write_text("\n".join(rows))
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--scale", type=float, default=1 / 3)
    ap.add_argument("--tile", type=int, default=640)
    ap.add_argument("--overlap", type=int, default=64)
    ap.add_argument("--n-train", type=int, default=80)
    ap.add_argument("--n-val", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    random.seed(a.seed)
    for split, n in (("train", a.n_train), ("val", a.n_val)):
        lbls = sorted((src / "labels" / split).glob("*.txt"))
        random.shuffle(lbls)
        oi, ol = out / "images" / split, out / "labels" / split
        oi.mkdir(parents=True, exist_ok=True)
        ol.mkdir(parents=True, exist_ok=True)
        total = 0
        for lp in lbls[:n]:
            total += cut(src / "images" / f"{lp.stem}.jpg", lp, oi, ol, a.scale, a.tile, a.tile - a.overlap)
        print(split, n, "drawings ->", total, "tiles")
    names = [l.split(":", 1)[1].strip() for l in (src / "data.yaml").read_text().splitlines()
             if l.strip()[:2].rstrip(":").isdigit() and ":" in l]
    yaml = [f"path: {out.resolve()}", "train: images/train", "val: images/val", f"nc: {len(names)}", "names:"]
    yaml += [f"  {i}: {n}" for i, n in enumerate(names)]
    (out / "data.yaml").write_text("\n".join(yaml) + "\n")


if __name__ == "__main__":
    main()
