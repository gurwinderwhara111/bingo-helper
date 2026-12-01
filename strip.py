"""1..75 called-number board tracker (v2 integration).

The game can show called numbers as a fixed 15x5 board instead of an
animated ball.  This module locates that board, learns what an
"uncalled" cell looks like, and reports which cells have been called.
No OCR: a called cell is a dark fill, detected from luminance change,
so it is far faster and more stable than reading a flying ball.

Cell ID is row-major: number = row*15 + col + 1 (row 0 = B 1..15,
row 1 = I 16..30, ... row 4 = O 61..75).  That matches the game's
board and the BINGO letter bands, so the number and its letter are
known from the cell position alone.

Everything is relative to the detected 5x5 card (self.grid), so the
tracker follows the card no matter where the window sits.  Geometry
defaults come from the game layout (board spans the card width, sits
just above the BINGO header, aspect 4.38:1); calibration can override
every ratio.  Detection is opt-in: the main app keeps its ball-based
path unless --strip is passed.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

COLS = 15
ROWS = 5
NCELLS = COLS * ROWS


def number_for(row: int, col: int) -> int:
    """Row-major cell -> called number."""
    return row * COLS + col + 1


def letter_for_number(n: int) -> str:
    """BINGO letter band for a number."""
    if 1 <= n <= 15:
        return "B"
    if 16 <= n <= 30:
        return "I"
    if 31 <= n <= 45:
        return "N"
    if 46 <= n <= 60:
        return "G"
    if 61 <= n <= 75:
        return "O"
    return ""


def cell_index(row: int, col: int) -> int:
    return row * COLS + col


def index_to_rc(idx: int) -> Tuple[int, int]:
    return divmod(idx, COLS)


# ---------------------------------------------------------------- geometry

@dataclass
class Geometry:
    """Board rectangle as ratios of the detected card's width/position.

    dx,dy: board top-left minus card top-left, divided by card width.
    w,h:   board width/height divided by card width.
    gap:   card top - board bottom, divided by card width (used only for
           the dy default; kept for clarity).
    """
    # Measured on a real 1917x1078 75-mode screenshot:
    #   card 742,379-1178,792 (436 wide); board 745,226-1174,324 (429x98)
    dx: float = 0.0069       # 3/436
    dy: float = -0.3509      # (226-379)/436
    w: float = 0.984         # 429/436
    h: float = 0.2248        # 98/436
    gap: float = 0.126       # (379-324)/436

    def to_dict(self) -> Dict[str, float]:
        return {"dx": self.dx, "dy": self.dy, "w": self.w,
                "h": self.h, "gap": self.gap}

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "Geometry":
        g = Geometry()
        for k in ("dx", "dy", "w", "h", "gap"):
            if k in d:
                setattr(g, k, float(d[k]))
        return g


@dataclass
class Calibration:
    """Colour/threshold calibration.  All values are in luminance units
    (0..255) after the prototype's L = 0.114B+0.587G+0.299R."""
    drop_ratio: float = 0.88     # cell is "called" if L < ref*drop_ratio
    min_drop: float = 18.0      # and ref - L > min_drop
    ref_pct: float = 90.0       # percentile used as the "light" reference
    inner_x: float = 0.30       # inner sampling margin (fraction of cell)
    inner_y: float = 0.32
    debounce: int = 2           # consecutive dark frames before a cell counts
    reset_frac: float = 0.25    # fraction of called cells going light => reset
    reset_min: int = 8          # and at least this many
    reset_frames: int = 12      # board must be clear this many polls to reset
    max_new_per_poll: int = 12  # more than this in one poll = occlusion, ignore
    geometry: Geometry = field(default_factory=Geometry)
    light_mean: Optional[List[float]] = None
    dark_mean: Optional[List[float]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "drop_ratio": self.drop_ratio,
            "min_drop": self.min_drop,
            "ref_pct": self.ref_pct,
            "inner_x": self.inner_x,
            "inner_y": self.inner_y,
            "debounce": self.debounce,
            "reset_frac": self.reset_frac,
            "reset_min": self.reset_min,
            "reset_frames": self.reset_frames,
            "max_new_per_poll": self.max_new_per_poll,
            "geometry": self.geometry.to_dict(),
            "light_mean": self.light_mean,
            "dark_mean": self.dark_mean,
        }

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "Calibration":
        c = Calibration()
        for k in ("drop_ratio", "min_drop", "ref_pct", "inner_x",
                  "inner_y", "debounce", "reset_frac", "reset_min",
                  "max_new_per_poll"):
            if k in d:
                setattr(c, k, d[k])
        if "geometry" in d and isinstance(d["geometry"], dict):
            c.geometry = Geometry.from_dict(d["geometry"])
        if "light_mean" in d:
            c.light_mean = d["light_mean"]
        if "dark_mean" in d:
            c.dark_mean = d["dark_mean"]
        return c

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @staticmethod
    def load(path: str) -> "Calibration":
        with open(path, encoding="utf-8") as f:
            return Calibration.from_dict(json.load(f))


# ---------------------------------------------------------------- tracker

class StripTracker:
    """Stateful 1..75 board tracker.

    Usage:
        tr = StripTracker(calib_path=...)
        # each poll:
        roi = tr.locate(grid)            # grid = V.Grid
        dark, stable, new, called, Ls, ref = tr.detect(frame)
        if not tr.locked:
            tr.lock(dark)                # seed called cells, no highlight
            tr.locked = True
        else:
            # 'new' = freshly called numbers not seen before
            ...
        needed = tr.needed_daubs(card, daubed)  # card = 5x5 values
    """

    def __init__(self, calib_path: Optional[str] = None) -> None:
        self.calib = Calibration()
        if calib_path and os.path.exists(calib_path):
            try:
                self.calib = Calibration.load(calib_path)
            except Exception:
                pass
        self.locked: bool = False
        self.called: Set[int] = set()          # cell indices
        self._candidate: Dict[int, int] = {}   # cell -> consecutive dark count
        self._last_dark: Set[int] = set()
        self._clear_streak: int = 0
        self._card_changed: bool = False
        self.history: List[Tuple[int, float]] = []
        self.restored_current: List[Tuple[int, int]] = []
        self.grid = None
        self.roi: Optional[Tuple[int, int, int, int]] = None  # x0,y0,x1,y1
        self.frame_shape: Optional[Tuple[int, ...]] = None
        self.last_Ls: Optional[np.ndarray] = None
        self.last_ref: float = 0.0
        self.last_dark: Set[int] = set()
        self.last_stable: Set[int] = set()

    # ---- geometry ------------------------------------------------------

    def locate(self, grid, frame_shape: Optional[Tuple[int, ...]] = None) -> Tuple[int, int, int, int]:
        """Compute the board ROI from a detected card.  Cached per grid."""
        self.grid = grid
        if frame_shape is not None:
            self.frame_shape = frame_shape
        gw = grid.x1 - grid.x0
        gh = grid.y1 - grid.y0
        g = self.calib.geometry
        x0 = int(round(grid.x0 + g.dx * gw))
        y0 = int(round(grid.y0 + g.dy * gw))
        w = int(round(g.w * gw))
        h = int(round(g.h * gw))
        x1 = x0 + w
        y1 = y0 + h
        # clamp to frame
        if self.frame_shape is not None:
            H, W = self.frame_shape[:2]
            x0 = max(0, min(x0, W - 1)); x1 = max(1, min(x1, W))
            y0 = max(0, min(y0, H - 1)); y1 = max(1, min(y1, H))
            if x1 <= x0 or y1 <= y0:
                x1 = x0 + 1; y1 = y0 + 1
        self.roi = (x0, y0, x1, y1)
        return self.roi

    # ---- cell sampling -------------------------------------------------

    def _cell_rects(self, roi: Tuple[int, int, int, int]) -> List[Tuple[int, int, int, int]]:
        x0, y0, x1, y1 = roi
        w = x1 - x0
        h = y1 - y0
        cw = w / COLS
        ch = h / ROWS
        ix = self.calib.inner_x
        iy = self.calib.inner_y
        out = []
        for r in range(ROWS):
            for c in range(COLS):
                cx0 = int(round(x0 + c * cw))
                cy0 = int(round(y0 + r * ch))
                cx1 = int(round(x0 + (c + 1) * cw))
                cy1 = int(round(y0 + (r + 1) * ch))
                mx = int(round((cx1 - cx0) * ix))
                my = int(round((cy1 - cy0) * iy))
                sx0 = cx0 + mx
                sy0 = cy0 + my
                sx1 = cx1 - mx
                sy1 = cy1 - my
                if sx1 <= sx0:
                    sx0, sx1 = cx0, cx1
                if sy1 <= sy0:
                    sy0, sy1 = cy0, cy1
                out.append((sx0, sy0, sx1, sy1))
        return out

    @staticmethod
    def _lum(patch: np.ndarray) -> float:
        if patch is None or patch.size == 0:
            return 0.0
        b = float(patch[:, :, 0].mean())
        g = float(patch[:, :, 1].mean())
        r = float(patch[:, :, 2].mean())
        return 0.114 * b + 0.587 * g + 0.299 * r

    def _cell_lums(self, frame: np.ndarray, roi: Tuple[int, int, int, int]) -> np.ndarray:
        rects = self._cell_rects(roi)
        Ls = np.zeros(NCELLS, dtype=np.float32)
        for i, (sx0, sy0, sx1, sy1) in enumerate(rects):
            patch = frame[sy0:sy1, sx0:sx1]
            Ls[i] = self._lum(patch)
        return Ls

    # ---- detection -----------------------------------------------------

    def detect(self, frame: np.ndarray) -> Tuple[Set[int], Set[int], Set[int],
                                                Set[int], np.ndarray, float]:
        """Run one detection pass.

        Returns (dark_now, stable, new, called_after, Ls, ref_L).

        - dark_now: cells dark this frame (before debounce)
        - stable:   cells dark for >= debounce frames
        - new:      stable cells not previously in self.called
        - called_after: self.called after this pass (monotonic + reset)
        """
        if self.roi is None:
            raise RuntimeError("locate() must be called before detect()")
        roi = self.roi
        Ls = self._cell_lums(frame, roi)
        self.last_Ls = Ls
        # light reference = high percentile of cell luminances
        ref = float(np.percentile(Ls, self.calib.ref_pct))
        if ref < 1.0:
            ref = 1.0
        self.last_ref = ref
        thr = ref * self.calib.drop_ratio

        dark_now: Set[int] = set()
        for i in range(NCELLS):
            if Ls[i] < thr and (ref - Ls[i]) > self.calib.min_drop:
                dark_now.add(i)

        # debounce
        for i in range(NCELLS):
            if i in dark_now:
                self._candidate[i] = self._candidate.get(i, 0) + 1
            else:
                self._candidate[i] = 0
        stable: Set[int] = {i for i in range(NCELLS)
                            if self._candidate.get(i, 0) >= self.calib.debounce}

        # reset detection: the board must stay clear for a moment (a new round
        # is dealt).  A single frame with no dark cells is usually just the
        # board being covered by an animation/popup, and resetting there would
        # re-announce numbers that were already called.
        if dark_now:
            self._clear_streak = 0
        else:
            self._clear_streak += 1
        # Gate the reset: require a card-changed signal unless the board has
        # stayed clear for a very long time (real new round).
        if (self.called
                and self._clear_streak >= self.calib.reset_frames
                and (self._card_changed
                     or self._clear_streak >= self.calib.reset_frames * 3)):
            self.called.clear()
            self._candidate.clear()
            self._clear_streak = 0
            self._card_changed = False
            self.history.clear()

        new = stable - self.called
        # occlusion guard: a popup / screenshot flash can darken many cells at
        # once.  Real calls arrive one or two at a time, so a big jump is noise.
        if len(new) > self.calib.max_new_per_poll:
            new = set()
            stable = set(self.called)
        self.called |= new
        self.last_dark = dark_now
        self.last_stable = stable
        return dark_now, stable, new, set(self.called), Ls, ref

    def lock(self, dark: Set[int]) -> None:
        """Seed the called set from the current dark cells (first pass)."""
        self.called = set(dark)
        self._candidate = {i: self.calib.debounce for i in dark}
        self.locked = True
        self._clear_streak = 0

    def reset(self) -> None:
        self.called.clear()
        self._candidate.clear()
        self.locked = False
        self._last_dark.clear()
        self._clear_streak = 0
        self._card_changed = False
        self.history.clear()
        self.restored_current = []

    def mark_card_changed(self) -> None:
        self._card_changed = True

    @staticmethod
    def _nested_equal(a, b) -> bool:
        if a is None or b is None:
            return a is b
        try:
            if len(a) != len(b):
                return False
        except Exception:
            return False
        for ra, rb in zip(a, b):
            # rows may be lists/tuples
            try:
                if len(ra) != len(rb):
                    return False
            except Exception:
                return False
            for va, vb in zip(ra, rb):
                # treat None equality and int equality
                if va is None or vb is None:
                    if va is not None or vb is not None:
                        return False
                else:
                    try:
                        if int(va) != int(vb):
                            return False
                    except (TypeError, ValueError):
                        if va != vb:
                            return False
        return True

    def reload(self, path: str, card: Any) -> bool:
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            return False
        if not isinstance(data, dict):
            return False
        if not self._nested_equal(data.get("card"), card):
            return False
        called = data.get("called", [])
        try:
            self.called = set(int(x) for x in called)
        except Exception:
            return False
        # current cells
        cur = data.get("current", [])
        restored = []
        for item in (cur or []):
            if isinstance(item, (list, tuple)) and len(item) == 2:
                try:
                    restored.append((int(item[0]), int(item[1])))
                except Exception:
                    pass
            else:
                restored.append(item)
        self.restored_current = restored
        self._clear_streak = 0
        self.locked = True
        return True

    # ---- helpers -------------------------------------------------------

    def called_numbers(self) -> List[int]:
        return sorted(number_for(*index_to_rc(i)) for i in self.called)

    def new_numbers(self, new_cells: Set[int]) -> List[int]:
        nums = sorted(number_for(*index_to_rc(i)) for i in new_cells)
        ts = time.time()
        for n in nums:
            self.history.append((int(n), float(ts)))
        if len(self.history) > 20:
            self.history = self.history[-20:]
        return nums

    def history_numbers(self) -> List[int]:
        return [int(n) for n, _ in self.history]

    def needed_daubs(self, card: Any, daubed: Any) -> List[Tuple[int, int]]:
        """Card cells that are called and not yet daubed."""
        out: List[Tuple[int, int]] = []
        seen: Set[Tuple[int, int]] = set()
        for idx in self.called:
            r, c = index_to_rc(idx)
            num = number_for(r, c)
            pos = None
            try:
                pos = _locate_on_card(card, num)
            except Exception:
                pos = None
            if pos is None:
                continue
            rr, cc = pos
            if daubed is not None and daubed[rr][cc]:
                continue
            if (rr, cc) in seen:
                continue
            seen.add((rr, cc))
            out.append((rr, cc))
        return out

    # ---- calibration helpers ------------------------------------------

    def calibrate_from_frame(self, frame: np.ndarray) -> Calibration:
        """Measure light/dark levels and return an updated calibration.

        Assumes the board has at least some uncalled (light) cells.  Uses
        the 90th percentile as the light reference and the 10th as dark.
        """
        if self.roi is None:
            raise RuntimeError("locate() must be called before calibrate")
        Ls = self._cell_lums(frame, self.roi)
        ref = float(np.percentile(Ls, self.calib.ref_pct))
        if ref < 1.0:
            ref = 1.0
        dark_cells = [float(x) for x in Ls if x < ref * 0.85]
        light_cells = [float(x) for x in Ls if x >= ref * 0.85]
        light = float(np.mean(light_cells)) if light_cells else ref
        dark = float(np.mean(dark_cells)) if dark_cells else light * 0.5
        c = Calibration.from_dict(self.calib.to_dict())
        c.light_mean = [light]
        c.dark_mean = [dark]
        if light > 0 and dark_cells:
            ratio = max(0.5, min(0.9, (dark / light) * 1.05))
            c.drop_ratio = round(ratio, 3)
        c.min_drop = max(8.0, (light - dark) * 0.35)
        return c

    def apply_calibration(self, calib: Calibration) -> None:
        self.calib = calib


def _locate_on_card(card: Any, n: int) -> Optional[Tuple[int, int]]:
    """Find a number on the 5x5 card.  card may be list-of-lists or a
    numpy array of ints.  Returns (r,c) or None."""
    if card is None:
        return None
    try:
        arr = np.asarray(card)
    except Exception:
        return None
    if arr.ndim != 2 or arr.shape != (5, 5):
        # try as list of rows
        try:
            for r in range(5):
                for c in range(5):
                    if int(card[r][c]) == int(n):
                        return (r, c)
        except Exception:
            return None
        return None
    matches = np.argwhere(arr == n)
    if matches.size == 0:
        return None
    r, c = int(matches[0, 0]), int(matches[0, 1])
    return (r, c)


# convenience re-export
locate_number = _locate_on_card
