"""Calibrate the Pick Me Up popup on a real screenshot.

Measures the popup geometry and then replays the *production* pipeline on the
same image, so the numbers in PICK_ME_UP_SYSTEM.md are measured, not guessed.

Stages mirrored from app.Claude._check_pick_me_up():
  1. vision.find_pink_band(frame)          -> title strip
  2. vision.find_popup_title(engine, frame) -> OCR "PICK ME UP"
  3. vision.find_popup_balls(frame, region) -> up to 4 Hough circles
  4. vision.read_ball(engine, frame, bbox)  -> letter + number

Run:
  python tools/calibrate_pickup.py
  python tools/calibrate_pickup.py "pick me up screehsot example/x.png"
"""
from __future__ import annotations

import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

import vision as V

SHOT_DIR = os.path.join(HERE, "pick me up screehsot example")


# ---------------------------------------------------------------- measuring
def measure_panel(img):
    """Bright popup panel: the tallest near-white block wider than 300 px."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    warm = ((hsv[:, :, 2] > 238) & (hsv[:, :, 1] < 70)).astype(np.uint8)
    warm = cv2.morphologyEx(warm, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, _lab, st, _c = cv2.connectedComponentsWithStats(warm, 8)
    best = None
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if w < 300 or h < 400:
            continue
        if best is None or h > st[best][3]:
            best = i
    if best is None:
        return None
    x, y, w, h, _a = st[best]
    return int(x), int(y), int(w), int(h)


def measure_balls(img, panel, banner):
    """Hough circles in the band under the title strip."""
    px, py, pw, ph = panel
    bx, by, bw, bh = banner
    x0 = max(0, bx - int(0.16 * bw))
    x1 = min(img.shape[1], bx + bw + int(0.16 * bw))
    y0 = by + bh - 10
    y1 = min(img.shape[0], py + ph)
    roi = img[y0:y1, x0:x1]
    gray = cv2.medianBlur(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), 5)
    t = time.perf_counter()
    c = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.2,
                         minDist=max(24, int(0.12 * bw)),
                         param1=120, param2=35,
                         minRadius=max(14, int(0.05 * bw)),
                         maxRadius=max(20, int(0.16 * bw)))
    ms = (time.perf_counter() - t) * 1000
    if c is None:
        return [], ms, (x0, y0, x1, y1)
    out = []
    for cx, cy, r in np.round(c[0]).astype(int):
        out.append((int(cx - r + x0), int(cy - r + y0), int(2 * r), int(2 * r)))
    out.sort(key=lambda b: (b[1], b[0]))
    return out, ms, (x0, y0, x1, y1)


def ring_hue(img, bbox):
    """Hue of the annulus between 55% and 95% of the ball radius."""
    x, y, w, h = bbox
    cx, cy = x + w // 2, y + h // 2
    r = max(4, min(w, h) // 2)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
    d = np.sqrt(xx * xx + yy * yy)
    ring = (d > 0.55 * r) & (d < 0.95 * r)
    sub = hsv[max(0, cy - r):cy + r + 1, max(0, cx - r):cx + r + 1]
    if sub.shape[:2] != ring.shape:
        return None
    m = ring & (sub[:, :, 1] > 100) & (sub[:, :, 2] > 80)
    if int(m.sum()) < 30:
        return None
    hs = sub[:, :, 0][m].astype(np.float64)
    ang = hs * (np.pi / 90.0)
    return float((np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())
                  * (90.0 / np.pi)) % 180.0)


# ------------------------------------------------------------------- report
def run(path, engine):
    img = cv2.imread(path)
    if img is None:
        print("!! cannot read", path)
        return
    H, W = img.shape[:2]
    print("=" * 74)
    print(os.path.basename(path), f"{W}x{H}")

    panel = measure_panel(img)
    print("panel      ", panel)
    band = V.find_pink_band(img)
    print("pink band  ", band)
    if band is None or panel is None:
        print("  -> detection would FAIL here (no title strip)")
        return
    px, py, pw, ph = panel
    bx, by, bw, bh = band
    print(f"  banner/panel  w={bw/pw:.3f} h={bh/ph:.3f} "
          f"aspect={bw/bh:.2f} y0={ (by-py)/ph:.3f}")

    t = time.perf_counter()
    title = V.find_popup_title(engine, img)
    print(f"find_popup_title {(time.perf_counter()-t)*1000:5.1f} ms -> "
          + (repr(title) if title else "None"))
    if title is None:
        print("  -> OCR did not see PICK ME UP")
        return
    title_bbox = title[0]

    # same region maths as app._check_pick_me_up
    tx, ty, tw, th = title_bbox
    pad = max(12, int(0.12 * tw))
    region = (tx - pad, ty + th - 10, tx + tw + pad,
              min(H, ty + th + int(1.9 * tw)))
    t = time.perf_counter()
    balls = V.find_popup_balls(img, region, max_balls=4)
    print(f"find_popup_balls {(time.perf_counter()-t)*1000:5.1f} ms "
          f"region={region} -> {len(balls)} balls")
    for b in balls:
        print("   ", b)

    own, ms, roi = measure_balls(img, panel, band)
    print(f"own Hough roi={roi} {ms:.1f} ms -> {len(own)} circles")
    for b in own:
        print("   ", b)

    print("per-ball:")
    for b in balls:
        t = time.perf_counter()
        slow = V.read_ball(engine, img, b, fast=False)
        dt = (time.perf_counter() - t) * 1000
        hue = ring_hue(img, b)
        print(f"  box={b} d={(b[2]+b[3])/2:.1f} "
              f"hue={None if hue is None else round(hue, 1)} "
              f"letter={slow['letter']!r}({slow['letter_score']:.2f}) "
              f"num={slow['number']}({slow['number_score']:.2f}) "
              f"range_letter={V.letter_for(slow['number']) if slow['number'] else None} "
              f"[{dt:.0f} ms]")


def main(paths):
    from rapidocr import RapidOCR
    engine = RapidOCR()
    for p in paths:
        run(p, engine)


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        if not os.path.isdir(SHOT_DIR):
            print("no screenshot folder:", SHOT_DIR)
            sys.exit(1)
        args = [os.path.join(SHOT_DIR, f)
                for f in sorted(os.listdir(SHOT_DIR))
                if f.lower().endswith(".png")]
    main(args)
