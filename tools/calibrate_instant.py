"""Calibrate the Instant Ball detector on real screenshots.

Measures, per screenshot:
  - grid rect, ball region
  - number of large balls found, their boxes
  - ball diameter vs cell size (the size band)
  - row alignment (centre y spread)
  - dominant hue of each ball's saturated ring -> predicted letter band
  - OCR number + letter from the number -> does the hue agree?

Run:
  python tools/calibrate_instant.py "instant pick powerup look/Screenshot ....png"
"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

import vision as V

# Letter band -> OpenCV hue (0..179) windows, filled in from measurement.
HUE_BANDS = {
    "B": (100, 130),
    "I": (165, 179),
    "I2": (0, 6),
    "N": (135, 160),
    "G": (70, 100),
    "O": (5, 25),
}


def ring_hue(img, bbox):
    x, y, w, h = bbox
    pad = max(1, int(0.10 * max(w, h)))
    crop = img[max(0, y + pad):y + h - pad, max(0, x + pad):x + w - pad]
    if crop.size == 0:
        return None, 0.0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    s, v, hue = hsv[:, :, 1], hsv[:, :, 2], hsv[:, :, 0]
    m = (s > 90) & (v > 60)
    if m.sum() < 30:
        return None, 0.0
    hs = hue[m].astype(np.float64)
    # circular mean (hue wraps at 180)
    ang = hs * (np.pi / 90.0)
    mean = (np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())
            * (90.0 / np.pi)) % 180.0
    return mean, float(m.mean())


def hue_letter(h):
    if h is None:
        return "?"
    for name, (lo, hi) in HUE_BANDS.items():
        if lo <= h <= hi:
            return name[0]
    return "?"


def main(paths):
    engine = None
    for path in paths:
        img = cv2.imread(path)
        if img is None:
            print(f"!! cannot read {path}")
            continue
        print("=" * 78)
        print(os.path.basename(path), img.shape[1], "x", img.shape[0])
        g = V.find_grid(img)
        if g is None:
            print("  no grid")
            continue
        cell = (g.x1 - g.x0) / 5.0
        print(f"  grid=({g.x0},{g.y0})-({g.x1},{g.y1})  cell={cell:.1f}px")

        x0 = max(0, g.x0 - 30)
        x1 = min(img.shape[1], g.x1 + 30)
        y0 = max(0, g.y0 - int(g.width * 0.85))
        y1 = max(1, g.y0)
        crop = img[y0:y1, x0:x1]
        sub = V.Grid(x0=g.x0 - x0, y0=g.y0 - y0, x1=g.x1 - x0, y1=g.y1 - y0,
                     xs=[v - x0 for v in g.xs], ys=[v - y0 for v in g.ys])
        print(f"  ball region=({x0},{y0})-({x1},{y1}) "
              f"{x1-x0}x{y1-y0}")

        bbs = V.find_balls(crop, sub, max_balls=3)
        bbs = [(b[0] + x0, b[1] + y0, b[2], b[3]) for b in bbs]
        print(f"  balls found: {len(bbs)}")
        if not bbs:
            continue

        cys = [y + h / 2 for _x, y, w, h in bbs]
        spread = max(cys) - min(cys)
        print(f"  row spread: {spread:.1f}px = {spread/cell:.2f} cell "
              f"(gate 0.35)")

        if engine is None:
            from rapidocr import RapidOCR
            engine = RapidOCR()

        for b in bbs:
            x, y, w, h = b
            d = (w + h) / 2
            hh, _frac = ring_hue(img, b)
            ball = V.read_ball_robust(engine, img, b, min_score=0.0)
            num = ball["number"]
            sc = ball["number_score"]
            pred = hue_letter(hh)
            real = V.letter_for(num) if num else None
            ok = "OK " if real and real == pred else "XX "
            print(f"    box=({x},{y},{w}x{h}) d={d:.1f}px "
                  f"= {d/cell:.2f} cell | hue={-1 if hh is None else hh:5.1f}"
                  f" -> {pred} | ocr={num} ({sc:.2f}) -> {real} {ok}"
                  f" | on_card="
                  f"{'yes' if V.locate_number(
                      V.read_card_auto(engine, V.rectify(img, g))[0],
                      num) else 'no' if num else '?'}")

        print(f"  detect_instant_ball() = {V.detect_instant_ball(img, g, bbs)}")


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        args = [os.path.join(HERE, "instant pick powerup look", f)
                for f in sorted(os.listdir(
                    os.path.join(HERE, "instant pick powerup look")))
                if f.lower().endswith(".png")]
    main(args)
