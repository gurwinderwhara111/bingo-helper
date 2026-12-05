"""Headless proof that the auto-daub clicker lands on the right pixels.

No camera, no OCR, no real mouse.  ctypes.windll.user32 is replaced with a
recording fake; every SetCursorPos / mouse_event is captured and asserted.
Every test also points app.BASE_DIR at a throw-away dir so the LIVE
temp/auto_daub.json is never touched.
Run:  python test_auto_click.py
"""
from __future__ import annotations

import ctypes
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import app as A          # noqa: E402
import vision as V       # noqa: E402


class POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


class FakeUser32:
    def __init__(self, cursor=(999, 888), fail_down=False):
        self.events = []
        self.cursor = cursor
        self.fail_down = fail_down
        # Plain functions (not bound methods) so app.py can set .argtypes.
        self.GetCursorPos = lambda ptr: self._get(ptr)
        self.SetCursorPos = lambda x, y: self._move(x, y)
        self.mouse_event = lambda f, dx, dy, d, e: self._event(f)

    def _get(self, ptr):
        p = ctypes.cast(ptr, ctypes.POINTER(POINT)).contents
        p.x, p.y = self.cursor
        self.events.append(("get", self.cursor))
        return True

    def _move(self, x, y):
        self.events.append(("move", int(x), int(y)))
        self.cursor = (int(x), int(y))
        return True

    def _event(self, flags):
        if flags == 0x0002 and self.fail_down:
            raise RuntimeError("boom")
        self.events.append(("mouse", flags))
        return True

    def moves(self):
        return [e[1:] for e in self.events if e[0] == "move"]

    def flags(self):
        return [e[1] for e in self.events if e[0] == "mouse"]


def with_tmp(fn):
    """Run a test with app.BASE_DIR redirected to a temp dir."""
    def wrap():
        old = A.BASE_DIR
        d = tempfile.mkdtemp(prefix="bingo_click_", dir=os.environ.get("TEMP"))
        A.BASE_DIR = d
        try:
            fn(d)
        finally:
            A.BASE_DIR = old
            shutil.rmtree(d, ignore_errors=True)
    wrap.__name__ = fn.__name__
    return wrap


def make_app():
    # Odd coordinate sums so floor-division rounding is observable.
    a = A.App()
    a.grid = V.Grid(100, 50, 627, 593,
                    [100, 201, 306, 412, 519, 627],
                    [50, 151, 260, 370, 481, 593])
    a.card = [[r * 5 + c + 1 for c in range(5)] for r in range(5)]
    a.free_cells = {(2, 2)}
    a.overlay = FakeOverlay()
    a.card_visible = True
    return a


class FakeOverlay:
    def __init__(self):
        self.shown = []
        self.hidden = 0

    def show(self, rect, hole_rect=None, dim_alpha=220, holes=None):
        self.shown.append((tuple(rect), list(holes or []), dim_alpha))

    def hide(self):
        self.hidden += 1


def run(a, cells, fake=None):
    fake = fake or FakeUser32()
    orig = ctypes.windll.user32
    ctypes.windll.user32 = fake
    try:
        a._auto_click_cells(cells)
    finally:
        ctypes.windll.user32 = orig
    return fake


# ------------------------------------------------------------------ tests

@with_tmp
def test_click_lands_on_cell_centre(d):
    a = make_app()
    fake = run(a, [(1, 2)])
    assert fake.events == [
        ("get", (999, 888)),
        ("move", 359, 205),          # (306+412)//2 , (151+260)//2
        ("mouse", 0x0002),
        ("mouse", 0x0004),
        ("move", 999, 888),
    ], fake.events
    assert a.auto_daub_clicked == {(1, 2)}
    assert len(a.auto_daub_history) == 1
    with open(os.path.join(d, "temp", "auto_daub.json"), encoding="utf-8") as f:
        data = json.load(f)
    assert data["clicked"] == [[1, 2]]
    assert data["card"] == a.card


@with_tmp
def test_no_double_click(d):
    a = make_app()
    a.auto_daub_clicked = {(0, 0)}
    fake = run(a, [(0, 0), (0, 1)])
    assert fake.moves() == [(253, 100), (999, 888)], fake.moves()
    assert fake.flags() == [0x0002, 0x0004]
    assert a.auto_daub_clicked == {(0, 0), (0, 1)}
    # second call with only an already-clicked cell: restore, no click
    fake2 = run(a, [(0, 0)])
    assert fake2.moves() == [(999, 888)]
    assert fake2.flags() == []

    # duplicate inside one call is also clicked once
    a2 = make_app()
    fake3 = run(a2, [(0, 1), (0, 1)])
    assert fake3.flags() == [0x0002, 0x0004]
    assert len(a2.auto_daub_history) == 1


@with_tmp
def test_skips_daubed_free_and_bad_cells(d):
    a = make_app()
    a.daubed[0][0] = True                 # already daubed
    a.free_cells = {(2, 2), (0, 4)}       # free + extra wild
    a.daubed[2][2] = False                # isolate the free_cells guard
    fake = run(a, [(0, 0), (2, 2), (0, 4), (-1, 0), (5, 0), (0, 1)])
    assert fake.moves() == [(253, 100), (999, 888)], fake.moves()
    assert fake.flags() == [0x0002, 0x0004]
    assert a.auto_daub_clicked == {(0, 1)}


@with_tmp
def test_no_click_when_grid_none_or_empty(d):
    a = make_app()
    a.grid = None
    fake = run(a, [(0, 0)])
    assert fake.events == []
    assert not os.path.exists(os.path.join(d, "temp"))

    a.grid = make_app().grid
    fake = run(a, [])
    assert fake.events == []
    assert not os.path.exists(os.path.join(d, "temp"))


@with_tmp
def test_persist_is_atomic(d):
    a = make_app()
    calls = []
    real_replace = os.replace

    def spy(src, dst):
        with open(src, encoding="utf-8") as f:
            body = json.load(f)
        calls.append((src, dst, body))
        real_replace(src, dst)

    A.os.replace = spy
    try:
        run(a, [(3, 4)])
    finally:
        A.os.replace = real_replace
    assert len(calls) == 1
    src, dst, body = calls[0]
    assert src.endswith("auto_daub.json.tmp")
    assert dst.endswith(os.path.join("temp", "auto_daub.json"))
    assert body["clicked"] == [[3, 4]]
    assert not os.path.exists(src)
    with open(dst, encoding="utf-8") as f:
        assert json.load(f)["clicked"] == [[3, 4]]


@with_tmp
def test_cursor_restored_after_exception(d):
    a = make_app()
    fake = FakeUser32(fail_down=True)
    try:
        run(a, [(0, 0)], fake)
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected the fake click to raise")
    assert fake.moves()[-1] == (999, 888), fake.moves()
    # marked before the click, so a retry can never double-click
    assert a.auto_daub_clicked == {(0, 0)}
    assert not os.path.exists(os.path.join(d, "temp", "auto_daub.json"))


@with_tmp
def test_overlay_rect_is_xywh(d):
    a = make_app()
    a.dry_run = False
    a.show_cells((1, 2))
    rect, holes, alpha = a.overlay.shown[-1]
    assert rect == (100, 50, 527, 543), rect    # NOT (100,50,627,593)
    assert holes == [(306, 151, 106, 109)], holes
    assert alpha == 235


@with_tmp
def test_auto_daub_forces_overlay_off(d):
    a = make_app()
    a.auto_daub = True
    a.overlay_wanted = True
    a._sync_overlay()
    assert a.overlay_enabled is False
    assert a.overlay.hidden >= 1
    a.overlay_wanted = not a.overlay_wanted      # F9 while auto-daub on
    a._sync_overlay()
    assert a.overlay_enabled is False
    a.auto_daub = False
    a._sync_overlay()
    assert a.overlay_enabled is False            # F9 preference was off


if __name__ == "__main__":
    for fn in (test_click_lands_on_cell_centre, test_no_double_click,
               test_skips_daubed_free_and_bad_cells,
               test_no_click_when_grid_none_or_empty, test_persist_is_atomic,
               test_cursor_restored_after_exception, test_overlay_rect_is_xywh,
               test_auto_daub_forces_overlay_off):
        fn()
        print("ok", fn.__name__)
    print("AUTO CLICK TESTS PASSED")
