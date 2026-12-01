"""Letter-band accuracy on the labelled screenshot corpus (folder-only).

Evidence gate for the v1.14 letter/number cross-check: the production
current-ball box (from tool_results.json, rightmost drawn-ball-size entry)
is re-read with fast=False so the letter band is OCR'd too.  Wiring rule:
the cross-check may only reject a read when the letter is confidently read
AND contradicts the number's B/I/N/G/O column - so we need the wrong-letter
rate ~0 and a clean score separation before it goes in.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import vision as V  # noqa: E402
from rapidocr import RapidOCR  # noqa: E402

FOLDER = ROOT / ("screenshots for traning on when balls comes and the "
                 "diff diff drid numner and ball numbers")
OUT = ROOT / "debug" / "eval"

truth = json.loads((OUT / "truth.json").read_text())
claims = json.loads((OUT / "tool_results.json").read_text())
engine = RapidOCR()

n = ok_l = empty_l = wrong_l = ok_n = 0
l_scores = []
rows = []
for key in sorted(truth):
    cur = truth[key].get("current")
    c = claims.get(key)
    if not cur or not c:
        continue
    png = FOLDER / c["file"]
    img = cv2.imread(str(png))
    if img is None:
        continue
    balls = c.get("balls") or []
    big = [b for b in balls if (b["bbox"][2] + b["bbox"][3]) / 2 >= 60]
    if not big:
        rows.append((key, cur, "NO-BIG-BOX", "", ""))
        continue
    bb = max(big, key=lambda b: b["bbox"][0])["bbox"]
    ball = V.read_ball(engine, img, tuple(bb), fast=False)
    letter, num = cur[0], int(cur[1:])
    gl, gn = ball["letter"], ball["number"]
    n += 1
    if gl == "":
        empty_l += 1
    elif gl == letter:
        ok_l += 1
        l_scores.append(ball["letter_score"])
    else:
        wrong_l += 1
        rows.append((key, f"truth {cur}", f"GOT {gl}{gn}",
                     round(ball["letter_score"], 2),
                     round(ball["number_score"], 2)))
    if gn == num:
        ok_n += 1
    else:
        rows.append((key, f"truth {cur}", f"GOT {gl}{gn}",
                     round(ball["letter_score"], 2),
                     round(ball["number_score"], 2)))

print(f"instances: {n}")
print(f"letter:  correct {ok_l}  empty {empty_l}  WRONG {wrong_l}")
if l_scores:
    print(f"letter score on correct reads: min {min(l_scores):.2f} "
          f"max {max(l_scores):.2f}")
print(f"number:  correct {ok_n}  wrong {n - ok_n}")
print("--- problem rows ---")
for r in rows:
    print(" ", r[0], r[1], "->", r[2], f"(letter_sc {r[3]})", f"(num_sc {r[4]})")
