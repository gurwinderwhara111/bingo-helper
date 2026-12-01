"""Offline tests for the Pick Me Up popup, using the real 11:29 screenshot.

Every assertion here runs the *production* vision + board code, not a copy of
it, so a regression in app/vision breaks this test.

  python test_pickup.py
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import cv2

import bingo as B
import vision as V

SHOT = os.path.join(ROOT, "pick me up screehsot example",
                    "Screenshot 2026-12-01 112940.png")

_engine = None


def engine():
    global _engine
    if _engine is None:
        from rapidocr import RapidOCR
        _engine = RapidOCR()
    return _engine


def shot():
    img = cv2.imread(SHOT)
    assert img is not None, SHOT
    return img


def test_card_is_not_visible():
    """The popup covers the card, so detection must not depend on the grid."""
    assert V.find_grid(shot()) is None


def test_pink_band_and_title():
    img = shot()
    band = V.find_pink_band(img)
    assert band is not None, "pink title strip not found"
    x, y, w, h = band
    assert w / h > 5.0, f"band aspect {w / h:.2f}"
    # Measured 100 px tall on a 1078 px screen (9.3%): the popup is a narrow
    # portrait panel, not a screen-sized dialog.
    assert 0.05 < h / img.shape[0] < 0.20
    found = V.find_popup_title(engine(), img)
    assert found is not None, "title OCR failed"
    bbox, text = found
    norm = "".join(ch for ch in text.upper() if ch.isalnum())
    assert "PICKMEUP" in norm, text
    assert bbox == band


def test_four_balls_and_numbers():
    img = shot()
    band = V.find_pink_band(img)
    x, y, w, h = band
    H = img.shape[0]
    pad = max(12, int(0.12 * w))
    region = (x - pad, y + h - 10, x + w + pad, min(H, y + h + int(1.9 * w)))
    balls = V.find_popup_balls(img, region, max_balls=4)
    assert len(balls) == 4, f"found {len(balls)} balls"
    nums, letters = set(), set()
    for bbox in balls:
        ball = V.read_ball(engine(), img, bbox)
        num = ball["number"]
        assert num is not None and 1 <= num <= 75, f"unreadable ball {bbox}"
        assert ball["number_score"] >= 0.92, (bbox, ball)
        letter, agree = B.resolve_letter(ball["letter"],
                                         ball["letter_score"], num)
        assert agree, f"{letter} contradicts {num}"
        nums.add(num)
        letters.add(letter)
    assert nums == {50, 18, 8, 32}, nums
    assert letters == {"G", "I", "B", "N"}, letters


def test_low_confidence_letter_does_not_veto():
    # Measured: I 18 reads letter "N" at 0.47, number 18 at 1.00.
    letter, agree = B.resolve_letter("N", 0.47, 18)
    assert agree and letter == "I", (letter, agree)
    # A confident contradiction is still a rejection.
    letter, agree = B.resolve_letter("N", 0.99, 18)
    assert not agree


def test_ranking_picks_the_bingo():
    card = [[1, 16, 31, 46, 61],
            [2, 17, 32, 47, 62],
            [3, 18, 33, 48, 63],
            [4, 19, 34, 49, 64],
            [5, 20, 35, 50, 65]]
    daubed = B.initial_daubed()
    # Row 3 (index 2) is one cell short, and that cell is 18.
    for c in (0, 2, 3, 4):
        daubed[2][c] = True
    choices = B.rank_picks(card, daubed, [50, 18, 8, 32])
    assert [c.number for c in choices][0] == 18
    best = choices[0]
    assert best.completed, best
    assert B.format_choice(best).startswith("PICK 18")
    assert 8 not in [c.number for c in choices], "8 is not on the card"


def test_letter_tables_agree():
    """bingo.letter_for and vision.letter_for must never drift apart."""
    for n in range(1, 76):
        assert B.letter_for(n) == V.letter_for(n), n


if __name__ == "__main__":
    test_letter_tables_agree()
    test_card_is_not_visible()
    test_pink_band_and_title()
    test_four_balls_and_numbers()
    test_low_confidence_letter_does_not_veto()
    test_ranking_picks_the_bingo()
    print("PICK ME UP TESTS PASSED")
