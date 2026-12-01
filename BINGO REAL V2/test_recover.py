"""Tests for vision.recover_daubs / recover_daubs_from_strip."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
for p in (ROOT, PARENT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import vision as V


def make_card():
    """A full 5x5 card with the free space (2,2) left as None."""
    card = [[None] * 5 for _ in range(5)]
    for c in range(5):
        lo, hi = V.COL_RANGES[c]
        for r in range(5):
            if r == 2 and c == 2:
                continue
            card[r][c] = lo + r
    return card


class RecoverDaubsTests(unittest.TestCase):
    def test_single_recovery(self):
        card = make_card()
        card[0][0] = None  # one unreadable cell
        readable = [v for row in card for v in row if v is not None]
        original = 1  # make_card puts 1 at (0,0)
        called = set(readable) | {original}
        new_card, n_recovered, n_ambiguous = V.recover_daubs(card, called)
        self.assertEqual(new_card[0][0], original)
        self.assertEqual(n_recovered, 1)
        self.assertEqual(n_ambiguous, 0)
        # input must not be mutated
        self.assertIsNone(card[0][0])

    def test_ambiguous(self):
        card = make_card()
        card[0][0] = None
        card[1][0] = None  # two unreadable cells
        readable = [v for row in card for v in row if v is not None]
        # only one of the two missing numbers is in the called set
        called = set(readable) | {1}
        new_card, n_recovered, n_ambiguous = V.recover_daubs(card, called)
        self.assertIsNone(new_card[0][0])
        self.assertIsNone(new_card[1][0])
        self.assertEqual(n_recovered, 0)
        self.assertEqual(n_ambiguous, 1)

    def test_no_missing(self):
        card = make_card()  # free cell (2,2) is None but skipped
        readable = [v for row in card for v in row if v is not None]
        called = set(readable)
        new_card, n_recovered, n_ambiguous = V.recover_daubs(card, called)
        self.assertEqual(n_recovered, 0)
        self.assertEqual(n_ambiguous, 0)
        # card unchanged (modulo the free cell)
        for r in range(5):
            for c in range(5):
                self.assertEqual(new_card[r][c], card[r][c])

    def test_free_cell_skipped(self):
        card = make_card()
        readable = [v for row in card for v in row if v is not None]
        # even if the free cell's number is "missing", it must not be filled
        called = set(readable) | {42}
        new_card, n_recovered, n_ambiguous = V.recover_daubs(card, called)
        self.assertIsNone(new_card[2][2])
        self.assertEqual(n_recovered, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)