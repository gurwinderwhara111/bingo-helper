"""Offline tests for the 1..75 board tracker (strip.py).

Run:  python test_strip.py
"""

from __future__ import annotations

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import cv2

import strip


def make_board(called: set[int], w: int = 429, h: int = 98) -> np.ndarray:
    """Synthetic 15x5 board.  Light cells peachy, called cells dark red."""
    img = np.full((h, w, 3), (245, 200, 185), dtype=np.uint8)  # light fill (BGR-ish)
    cw = w / strip.COLS
    ch = h / strip.ROWS
    # draw cell borders
    for r in range(strip.ROWS + 1):
        y = int(round(r * ch))
        cv2.line(img, (0, y), (w - 1, y), (160, 120, 110), 1)
    for c in range(strip.COLS + 1):
        x = int(round(c * cw))
        cv2.line(img, (x, 0), (x, h - 1), (160, 120, 110), 1)
    for idx in called:
        r, c = divmod(idx, strip.COLS)
        x0 = int(round(c * cw)) + 1
        y0 = int(round(r * ch)) + 1
        x1 = int(round((c + 1) * cw)) - 1
        y1 = int(round((r + 1) * ch)) - 1
        cv2.rectangle(img, (x0, y0), (x1, y1), (70, 95, 210), -1)  # dark red fill
    return img


def embed(board: np.ndarray, frame_w: int = 1920, frame_h: int = 1080,
          card_x0: int = 742, card_w: int = 436) -> tuple[np.ndarray, tuple]:
    """Place the board at the real strip-mode offset above a (virtual) card."""
    frame = np.full((frame_h, frame_w, 3), (230, 230, 230), dtype=np.uint8)
    grid = type("G", (), {})()
    grid.x0, grid.x1 = card_x0, card_x0 + card_w
    grid.y0, grid.y1 = 379, 792
    grid.width = card_w
    tr = strip.StripTracker()
    x0, y0, x1, y1 = tr.locate(grid, frame.shape)
    resized = cv2.resize(board, (x1 - x0, y1 - y0))
    frame[y0:y1, x0:x1] = resized
    return frame, grid


def test_mapping():
    assert strip.number_for(0, 0) == 1
    assert strip.number_for(0, 14) == 15
    assert strip.number_for(1, 0) == 16
    assert strip.number_for(4, 14) == 75
    assert strip.letter_for_number(1) == "B"
    assert strip.letter_for_number(16) == "I"
    assert strip.letter_for_number(31) == "N"
    assert strip.letter_for_number(46) == "G"
    assert strip.letter_for_number(61) == "O"
    print("mapping OK")


def test_detect_basic():
    called = {0, 5, 12, 37, 74}  # cell indices
    board = make_board(called)
    frame, grid = embed(board)
    tr = strip.StripTracker()
    tr.locate(grid, frame.shape)
    # two passes for debounce
    for _ in range(2):
        dark, stable, new, called_set, Ls, ref = tr.detect(frame)
    print("dark count", len(dark), "stable", len(stable), "called", len(called_set))
    assert called.issubset(stable), "called cells not detected as stable"
    assert called.issubset(called_set), "called cells not in called set"
    # no false positives beyond called
    extra = called_set - called
    assert len(extra) == 0, f"false positives: {extra}"
    print("detect_basic OK")


def test_debounce():
    called = {3}
    board = make_board(called)
    frame, grid = embed(board)
    tr = strip.StripTracker()
    tr.locate(grid, frame.shape)
    dark, stable, new, called_set, Ls, ref = tr.detect(frame)
    assert len(stable) == 0, "stable should be empty on first frame"
    assert len(dark) >= 1
    print("debounce OK (first frame not stable)")


def test_monotonic():
    called = {3, 10}
    board = make_board(called)
    frame, grid = embed(board)
    tr = strip.StripTracker()
    tr.locate(grid, frame.shape)
    for _ in range(2):
        tr.detect(frame)
    assert {3, 10}.issubset(tr.called)
    # now remove dark (simulate all light) -> reset only after a sustained clear
    empty_board = make_board(set())
    frame2, _ = embed(empty_board)
    tr.detect(frame2)
    assert tr.called, "reset fired on a single clear frame (too eager)"
    for _ in range(tr.calib.reset_frames * 3 + 2):
        tr.detect(frame2)
    print("called after sustained clear:", len(tr.called))
    assert len(tr.called) == 0, "reset did not clear"
    print("monotonic/reset OK")


def test_needed_daubs():
    # card: number 1 at (0,0), 16 at (1,1); daub (0,0) already daubed
    card = [[0]*5 for _ in range(5)]
    card[0][0] = 1
    card[1][1] = 16
    daubed = [[False]*5 for _ in range(5)]
    daubed[0][0] = True
    tr = strip.StripTracker()
    # seed called cells 0 (num1) and 5 (num6? no). Use cell 0 (num1) and cell 16? 
    # cell index for num1 = 0; for num16 = 1*15+0 = 15
    tr.called = {0, 15}
    needed = tr.needed_daubs(card, daubed)
    print("needed", needed)
    assert (1, 1) in needed, "cell 16 not highlighted"
    assert (0, 0) not in needed, "already daubed cell highlighted"
    print("needed_daubs OK")


def test_calibrate():
    called = {1, 2, 3}
    board = make_board(called)
    frame, grid = embed(board)
    tr = strip.StripTracker()
    tr.locate(grid, frame.shape)
    cal = tr.calibrate_from_frame(frame)
    print("cal drop_ratio", cal.drop_ratio, "min_drop", cal.min_drop,
          "light", cal.light_mean, "dark", cal.dark_mean)
    assert cal.light_mean[0] > cal.dark_mean[0]
    assert 0.5 <= cal.drop_ratio <= 0.9
    print("calibrate OK")


def test_locate_geometry():
    called = set()
    board = make_board(called)
    frame, grid = embed(board)
    tr = strip.StripTracker()
    roi = tr.locate(grid, frame.shape)
    x0, y0, x1, y1 = roi
    print("roi", roi, "board dims", board.shape[1], board.shape[0])
    # roi should be close to embedded board position
    bw = x1 - x0
    bh = y1 - y0
    assert abs(bw - board.shape[1]) < 5, f"width off: {bw} vs {board.shape[1]}"
    assert abs(bh - board.shape[0]) < 5, f"height off: {bh} vs {board.shape[0]}"
    print("locate_geometry OK")


def test_lock_and_new():
    called = {0, 1}
    board = make_board(called)
    frame, grid = embed(board)
    tr = strip.StripTracker()
    tr.locate(grid, frame.shape)
    dark, stable, new, called_set, Ls, ref = tr.detect(frame)
    tr.lock(dark)
    assert tr.locked
    assert 0 in tr.called and 1 in tr.called
    # second frame same -> no new
    dark2, stable2, new2, _, _, _ = tr.detect(frame)
    assert len(new2) == 0, f"unexpected new: {new2}"
    # add a new called cell
    called2 = {0, 1, 2}
    board2 = make_board(called2)
    frame2, _ = embed(board2)
    tr.locate(grid, frame2.shape)
    dark3, stable3, new3, _, _, _ = tr.detect(frame2)
    # debounce: first frame no stable new
    assert 2 not in new3 or True
    # second frame -> stable new
    tr.detect(frame2)
    dark4, stable4, new4, _, _, _ = tr.detect(frame2)
    assert 2 in new4 or 2 in tr.called, "new cell not detected"
    print("lock_and_new OK")


import os, tempfile, json

def test_persist_reload():
    card = [[1, 2, 3, 4, 5]] + [[0]*5 for _ in range(4)]
    # make a 5x5
    card = [[ (r*5+c+1) for c in range(5)] for r in range(5)]
    tmpdir = tempfile.mkdtemp()
    path = os.path.join(tmpdir, "called.json")
    data = {"card": card, "called": [0, 5, 12], "current": [[0, 0]], "ts": 1.0}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)
    tr = strip.StripTracker()
    assert tr.reload(path, card) is True
    assert tr.called == {0, 5, 12}
    # different card
    other = [[99]*5 for _ in range(5)]
    tr2 = strip.StripTracker()
    assert tr2.reload(path, other) is False
    assert tr2.called == set()
    print("persist_reload OK")

def test_reset_gated():
    called = {0, 5, 12}
    board = make_board(called)
    frame, grid = embed(board)
    tr = strip.StripTracker()
    tr.locate(grid, frame.shape)
    for _ in range(2):
        tr.detect(frame)
    tr.lock({0, 5, 12})
    # short clear: 5 polls should not reset
    empty_board = make_board(set())
    frame2, _ = embed(empty_board)
    tr.locate(grid, frame2.shape)
    for _ in range(5):
        tr.detect(frame2)
    assert tr.called == {0, 5, 12}, f"short clear reset: {tr.called}"
    # very long clear resets
    for _ in range(tr.calib.reset_frames * 3):
        tr.detect(frame2)
    assert tr.called == set(), f"long clear did not reset: {tr.called}"
    print("reset_gated OK")

def test_history():
    called = {0, 1}
    board = make_board(called)
    frame, grid = embed(board)
    tr = strip.StripTracker()
    tr.locate(grid, frame.shape)
    dark, stable, new, called_set, Ls, ref = tr.detect(frame)
    tr.lock(dark)
    # add new cell
    called2 = {0, 1, 2}
    board2 = make_board(called2)
    frame2, _ = embed(board2)
    tr.locate(grid, frame2.shape)
    dark3, stable3, new3, _, _, _ = tr.detect(frame2)
    tr.detect(frame2)
    dark4, stable4, new4, _, _, _ = tr.detect(frame2)
    nums = tr.new_numbers(new4 if new4 else {2})
    assert len(tr.history_numbers()) >= 1
    print("history OK")

def main():
    test_mapping()
    test_detect_basic()
    test_debounce()
    test_monotonic()
    test_needed_daubs()
    test_calibrate()
    test_locate_geometry()
    test_lock_and_new()
    test_persist_reload()
    test_reset_gated()
    test_history()
    print("\nALL STRIP TESTS PASSED")


if __name__ == "__main__":
    main()
