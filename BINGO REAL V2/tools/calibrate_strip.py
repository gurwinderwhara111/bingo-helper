"""Calibration/verification tool for the 1..75 board tracker.

Usage:
  python tools/calibrate_strip.py --image shot.png
  python tools/calibrate_strip.py --image shot.png --save strip_calib.json
  python tools/calibrate_strip.py --live --seconds 5

It locates the card, derives the board ROI, runs one detection pass, and
writes an annotated preview (debug/strip_calib_preview.png) showing the
ROI, cell grid, cell IDs and which cells read as "called".  Use the
preview to confirm geometry/ordering, then --save a calibration file and
pass it to app.py via --strip-calib.

All work stays in this folder (D drive).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import vision as V
import strip as STRIP


def find_card(frame):
    return V.find_grid(frame)


def annotate(frame, grid, tracker, dark, called, new):
    out = frame.copy()
    x0, y0, x1, y1 = tracker.roi
    # board roi
    cv2.rectangle(out, (x0, y0), (x1, y1), (0, 255, 255), 2)
    # cell grid
    w = x1 - x0; h = y1 - y0
    cw = w / STRIP.COLS; ch = h / STRIP.ROWS
    for r in range(STRIP.ROWS + 1):
        yy = int(round(y0 + r * ch))
        cv2.line(out, (x0, yy), (x1, yy), (200, 200, 200), 1)
    for c in range(STRIP.COLS + 1):
        xx = int(round(x0 + c * cw))
        cv2.line(out, (xx, y0), (xx, y1), (200, 200, 200), 1)
    # cell ids + called shading
    for idx in range(STRIP.NCELLS):
        r, c = divmod(idx, STRIP.COLS)
        cx = int(round(x0 + (c + 0.5) * cw))
        cy = int(round(y0 + (r + 0.5) * ch))
        if idx in called:
            cv2.circle(out, (cx, cy), 6, (0, 0, 255), -1)
        txt = str(STRIP.number_for(r, c))
        cv2.putText(out, txt, (cx - 8, cy + 4), cv2.FONT_HERSHEY_SIMPLEX,
                    0.35, (255, 255, 255), 1, cv2.LINE_AA)
    # card rect
    cv2.rectangle(out, (grid.x0, grid.y0), (grid.x1, grid.y1), (0, 255, 0), 2)
    return out


def run_on_frame(frame, save_path=None, live=False):
    grid = find_card(frame)
    if grid is None:
        print("ERROR: card (5x5 BINGO header) not found in this frame.")
        return None
    print(f"card: ({grid.x0},{grid.y0})-({grid.x1},{grid.y1})  {grid.width}x{grid.height}")
    tracker = STRIP.StripTracker()
    tracker.locate(grid, frame.shape)
    x0, y0, x1, y1 = tracker.roi
    print(f"board roi: ({x0},{y0})-({x1},{y1})  {x1-x0}x{y1-y0}")
    dark, stable, new, called, Ls, ref = tracker.detect(frame)
    # second pass for debounce
    dark2, stable2, new2, called2, Ls2, ref2 = tracker.detect(frame)
    print(f"ref_L={ref:.1f}  dark_now={len(dark)}  stable={len(stable2)}  called={len(called2)}")
    print(f"called numbers: {tracker.called_numbers()}")
    print(f"new this pass: {tracker.new_numbers(new2)}")

    cal = tracker.calibrate_from_frame(frame)
    print(f"calibrated: drop_ratio={cal.drop_ratio} min_drop={cal.min_drop:.1f} "
          f"light={cal.light_mean[0]:.1f} dark={cal.dark_mean[0]:.1f}")

    prev = annotate(frame, grid, tracker, dark2, called2, new2)
    out_dir = os.path.join(HERE, "debug")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "strip_calib_preview.png")
    cv2.imwrite(out_path, prev)
    print(f"preview written: {out_path}")

    if save_path:
        cal.geometry = tracker.calib.geometry  # keep current geom
        # override geometry with measured? keep ratios as-is (user can edit)
        cal.save(save_path)
        print(f"calibration saved: {save_path}")
    return tracker


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", help="path to a screenshot (PNG/JPG)")
    ap.add_argument("--live", action="store_true", help="capture from screen")
    ap.add_argument("--seconds", type=float, default=3.0,
                    help="seconds to capture (live mode)")
    ap.add_argument("--save", help="write strip_calib.json to this path")
    args = ap.parse_args()

    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            raise SystemExit(f"cannot read image: {args.image}")
        run_on_frame(frame, save_path=args.save)
        return

    # live capture
    import bettercam
    cam = bettercam.create(output_color="BGR")
    cam.start(target_fps=20, video_mode=True)
    time.sleep(0.6)
    last = None
    t_end = time.time() + args.seconds
    while time.time() < t_end:
        f = cam.get_latest_frame()
        if f is not None:
            last = f
        time.sleep(0.1)
    try:
        cam.stop()
    except Exception:
        pass
    if last is None:
        raise SystemExit("no frame captured")
    run_on_frame(last, save_path=args.save)


if __name__ == "__main__":
    main()
