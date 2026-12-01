"""Headless proof that the auto-daub clicker lands on the right pixels.

No camera, no OCR, no real mouse.  ctypes.windll.user32 is replaced with a
recording fake; every SetCursorPos / mouse_event is captured and asserted.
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
    def __init__(self, cursor=(999, 888)):
        self.events = []
        self.cursor = cursor
        # Plain functions (not bound methods) so app.py can set .argtypes.
        self.GetCursorPos = lambda ptr: self._get(ptr)
        self.SetCursorPos = lambda x, y: self._move(x, y)
        self.mouse_event = lambda f, dx, dy, d, e: self._event(f)

    def _get(self, ptr):
        p = ctypes.cast(ptr, ctypes.POINTER(POINT)).contents
        p.x, p.y = self.cursor
        return True

    def _move(self, x, y):
        self.events.append(("move", int(x), int(y)))
        self.cursor = (int(x), int(y))
        return True

    def _event(self, flags):
        self.events.append(("down" if flags == 0x0002 else "up", self.cursor))
        return True

    def clicks(self):
        return [e for e in self.events if e[0] in ("down", "up")]


class FakeOverlay:
    def __init__(self):
        self.shown = []
        self.hidden = 0

    def show(self, rect, hole_rect=None, dim_alpha=220, holes=None):
        self.shown.append((tuple(rect), list(holes or []), dim_alpha))

    def hide(self):
        self.hidden += 1


def make_app():
    a = A.App()
    a.grid = V.Grid(100, 100, 600, 600,
                    [100, 200, 300, 400, 500, 600],
                    [100, 200, 300, 400, 500, 600])
    a.card = [[r * 5 + c + 1 for c in range(5)] for r in range(5)]
    a.free_cells = {(2, 2)}
    a.overlay = FakeOverlay()
    a.card_visible = True
    return a


def patch(fake):
    orig = ctypes.windll.user32
    ctypes.windll.user32 = fake
    return orig


def unpatch(orig):
    ctypes.windll.user32 = orig


def tmp_base(fn):
    old = A.BASE_DIR
    d = tempfile.mkdtemp(prefix="bingo_click_", dir=os.environ.get("TEMP"))
    A.BASE_DIR = d
    try:
        fn(d)
    finally:
        A.BASE_DIR = old
        shutil.rmtree(d, ignore_errors=True)


def test_click_lands_on_cell_centre():
    a = make_app()
    fake = FakeUser32()
    orig = patch(fake)
    try:
        # r1c2 (zero-based 1,2) -> xs[2..3] mid 350, ys[1..2] mid 250
        a._auto_click_cells([(1, 2)])
    finally:
        unpatch(orig)
    assert fake.events == [("move", 350, 250), ("down", (350, 250)),
                           ("up", (350, 250)), ("move", 999, 888)], fake.events
    assert (1, 2) in a.auto_daub_clicked


def test_no_double_click():
    a = make_app()
    fake = FakeUser32()
    orig = patch(fake)
    try:
        a._auto_click_cells([(0, 0)])
        a._auto_click_cells([(0, 0), (0, 0)])
    finally:
        unpatch(orig)
    assert len(fake.clicks()) == 2, fake.events          # one down + one up
    assert a.auto_daub_clicked == {(0, 0)}


def test_skips_daubed_free_and_bad_cells():
    a = make_app()
    a.daubed[0][0] = True        # visually already daubed
    fake = FakeUser32()
    orig = patch(fake)
    try:
        a._auto_click_cells([(0, 0), (2, 2), (-1, 0), (5, 0), (0, 1)])
    finally:
        unpatch(orig)
    assert a.auto_daub_clicked == {(0, 1)}, a.auto_daub_clicked
    assert len(fake.clicks()) == 2


def test_no_grid_no_click_no_persist():
    a = make_app()
    a.grid = None
    fake = FakeUser32()
    orig = patch(fake)
    try:
        def check(d):
            a._auto_click_cells([(0, 0)])
            assert not os.path.exists(os.path.join(d, "temp", "auto_daub.json"))
        tmp_base(check)
    finally:
        unpatch(orig)
    assert fake.events == [], fake.events


def test_persist_is_atomic_and_restorable():
    a = make_app()
    fake = FakeUser32()
    orig = patch(fake)
    try:
        def check(d):
            a._auto_click_cells([(3, 4)])
            path = os.path.join(d, "temp", "auto_daub.json")
            assert os.path.exists(path)
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            assert data["clicked"] == [[3, 4]], data
            assert data["card"] == a.card
            assert len(data["history"]) == 1
        tmp_base(check)
    finally:
        unpatch(orig)


def test_overlay_rect_is_xywh():
    a = make_app()
    a.dry_run = False
    a.show_cells((1, 2))
    rect, holes, alpha = a.overlay.shown[-1]
    assert rect == (100, 100, 500, 500), rect          # NOT (100,100,600,600)
    assert holes == [(300, 200, 100, 100)], holes
    assert alpha == 235


def test_auto_daub_forces_overlay_off():
    a = make_app()
    a.auto_daub = True
    a.overlay_wanted = True
    a._sync_overlay()
    assert a.overlay_enabled is False
    assert a.overlay.hidden >= 1
    # F9 preference flips, but effective state stays off
    a.overlay_wanted = not a.overlay_wanted
    a._sync_overlay()
    assert a.overlay_enabled is False
    a.auto_daub = False
    a._sync_overlay()
    assert a.overlay_enabled is False   # because F9 turned preference off


if __name__ == "__main__":
    for fn in (test_click_lands_on_cell_centre, test_no_double_click,
               test_skips_daubed_free_and_bad_cells, test_no_grid_no_click_no_persist,
               test_persist_is_atomic_and_restorable, test_overlay_rect_is_xywh,
               test_auto_daub_forces_overlay_off):
        fn()
        print("ok", fn.__name__)
    print("AUTO CLICK TESTS PASSED")
