"""Offline tests for Instant Ball detection on the real screenshots."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
for p in (ROOT, PARENT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import cv2
import vision as V


def shot(name):
    base = ROOT / "instant pick powerup look"
    p = base / name
    if not p.exists():
        p = ROOT.parent / "instant pick powerup look" / name
    return cv2.imread(str(p))


def test_detect_and_hue():
    img = shot("Screenshot 2026-12-01 105115.png")
    assert img is not None
    g = V.find_grid(img)
    assert g is not None
    bbs = V.find_balls(img, g, max_balls=3) if False else None
    crop_region = None
    # use app's region logic by calling find_balls on the full image via vision
    # find_balls expects grid in image coords; pass g directly
    bbs = V.find_balls(img, g, max_balls=3)
    # find_balls returns boxes in image coords already? It uses _ball_candidates(img, grid)
    # which operates on the ball region relative to grid. It returns image coords.
    assert len(bbs) == 3, len(bbs)
    assert V.detect_instant_ball(img, g, bbs) is True
    # hue cross-check
    expected = [("O", 68), ("G", 53), ("N", 31)]
    for bb, (let, num) in zip(bbs, expected):
        h = V.ball_hue(img, bb)
        assert V.letter_from_hue(h) == let, (h, let)
        assert V.letter_for(num) == let


def test_detect_shot2():
    img = shot("Screenshot 2026-12-01 105130.png")
    assert img is not None
    g = V.find_grid(img)
    assert g is not None
    bbs = V.find_balls(img, g, max_balls=3)
    assert len(bbs) == 3, len(bbs)
    assert V.detect_instant_ball(img, g, bbs) is True
    # hue wrap for I (179.8)
    hs = [V.ball_hue(img, b) for b in bbs]
    lets = [V.letter_from_hue(h) for h in hs]
    assert lets == ["I", "N", "I"], lets


def test_size_and_row_gates():
    img = shot("Screenshot 2026-12-01 105115.png")
    g = V.find_grid(img)
    cell = (g.x1 - g.x0) / 5.0
    bbs = V.find_balls(img, g, max_balls=3)
    large = [b for b in bbs if b[2] >= 0.78 * cell and b[3] >= 0.78 * cell]
    assert len(large) == 3
    cys = [y + h / 2 for _x, y, _w, h in large]
    assert max(cys) - min(cys) < 0.35 * cell


if __name__ == "__main__":
    test_detect_and_hue()
    test_detect_shot2()
    test_size_and_row_gates()
    print("INSTANT BALL TESTS PASSED")
PYEOF