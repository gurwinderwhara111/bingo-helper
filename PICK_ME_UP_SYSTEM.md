# PICK ME UP — measured spec, code map and handoff guide

Status: **BUILT and TESTED** (2026-12-01). Two real bugs were found and fixed
by this calibration; everything below is measured, not assumed.

Source screenshot: `pick me up screehsot example/Screenshot 2026-12-01 112940.png`
(1917x1078, browser window not maximised — game canvas is only 572 px wide).

Reproduce every number in this file with:

```
python tools/calibrate_pickup.py
python test_pickup.py
```

---

## 1. What the game actually does

1. A power-up opens a popup titled **QUICK PICK ME UP**.
2. The popup is a portrait panel that **covers the whole card** — `find_grid()`
   returns `None` while it is open, so the card must already be locked.
3. It offers **four** balls. The player clicks **one**, that number is called,
   and the popup closes.
4. It is a *choice*, not a free gift: a wrong pick wastes the power-up. The
   app therefore **recommends** a ball and never clicks one itself.

---

## 2. Measured geometry (single screenshot, 1917x1078)

| element | rect (x, y, w, h) | note |
|---|---|---|
| popup panel (bright body) | `(673, 341, 572, 679)` | warm white, V>238 S<70 |
| pink title strip | `(673, 241, 572, 100)` | full panel width, **aspect 5.72** |
| popup incl. banner | `(673, 241) 572 x 779` | banner is flush to the top |
| game canvas | 572 px wide | popup width **equals** canvas width |

The banner has `fill = 1.00` (a solid rectangle) and spans the full canvas
width, which is why `find_pink_band` measures exactly the same rect.

### The four balls

| ball | production box | d (px) | ring hue | OCR letter | OCR number |
|---|---|---|---|---|---|
| G 50 | `(917, 419, 82, 82)` | 82 | 97.2 | G 1.00 | 50 1.00 |
| I 18 | `(775, 528, 118, 118)` | 118 | 176.5 | **N 0.47 (wrong)** | 18 1.00 |
| B 8 | `(1028, 529, 114, 114)` | 114 | 97.5 | B 1.00 | 8 1.00 |
| N 32 | `(901, 654, 116, 116)` | 116 | 134.7 | N 1.00 | 32 1.00 |

All four **numbers** read at 1.00 confidence.

### Layout — a diamond, in canvas-relative units

Popup width `W = 572`. Everything scales with the canvas, so express it in `W`:

```
ball diameter      d = 0.143 .. 0.206 W      (82 .. 118 px here)
horizontal pitch   x = 0.439 W               (251 px, I -> B)
vertical pitch     y = 0.219 W               (125 px, G -> I and I -> N)

centres as a fraction of the popup rect (x0=673, y0=241, w=572, h=779):
  G 50  (0.498, 0.281)   top, centre
  I 18  (0.281, 0.444)   left
  B 8   (0.720, 0.443)   right
  N 32  (0.500, 0.604)   bottom, centre
```

The arrangement is a symmetric diamond: `left/right` share a y, `top/bottom`
share an x (measured drift 0.5 px). If a future version positions balls from
this geometry instead of Hough, use the diamond, not a row.

### Hue bands (OpenCV hue 0..179, measured on 6 real balls)

```
O  13.5
G  96.3  97.2
B  97.5  105.3  106.0
N  134.7  135.2  136.6  139.3  139.6  141.0
I  176.5  176.7  179.8  0.1
```

**G and B overlap.** They are 9 hue units apart and a B ball measured 97.5
with a larger Hough box, i.e. inside the G band. Hue can never separate G from
B — do not gate on it. `vision.HUE_TRUSTED` therefore only trusts **N** and
**I** as a veto (`vision.letter_from_hue_trusted`).

---

## 3. The pipeline as shipped

| # | step | code | warm cost | what it decides |
|---|---|---|---|---|
| 1 | cheap poll, every 0.3 s | `vision.find_pink_band` — vision.py:1129 | 35 ms | is a pink strip on screen (w ≥ 0.12W, 2.5 < aspect, 0.01H ≤ h ≤ 0.25H, area ≥ 0.4% of frame) |
| 2 | title read, once per popup | `vision.find_popup_title` — vision.py:1265 | 65 ms (500 ms cold) | OCRs the band; normalises to alnum and needs `PICKMEUP` (or `PICK`+`UP`) |
| 3 | ball finder | `vision.find_popup_balls` — vision.py:1346 | 28 ms | Hough circles under the banner, needs a saturated disk (colour_ratio ≥ 0.12), returns ≤ 4 boxes |
| 4 | ball reader | `vision.read_ball` (fast=False) | ~41 ms per ball | row-band split: top band = letter, bottom band = number |
| 5 | letter reconcile | `bingo.resolve_letter` — bingo.py:84 | 0 | confident letter may veto the number; a low-confidence letter is ignored |
| 6 | ranking | `bingo.rank_picks` — bingo.py:116 | 0 | scores every offer against all 12 lines |
| 7 | orchestration | `app._check_pick_me_up` — app.py:1560 | — | retries, fallbacks, status bar, log |

A full popup resolves in **~290 ms** worst case (35 + 65 + 28 + 4×41). The
500 ms first-call cost is OCR model warm-up, not steady state.

### Where it is called from

- `app.check_round` — app.py:1778 and app.py:1823
- `app.poll_ball` — app.py:1112 (ball-OCR mode only)
- Trigger condition: ≥ `ROUND_CHANGE` (12) card cells changed, which the
  covering popup always causes. Once active, the cheap path at :1778 only
  re-checks the pink band.

### Side effects while the popup is open

- `_set_card_visible(False)` runs **before** the popup check, so `poll_strip`
  early-returns and the 75-board is not read. Calls made during the popup are
  cumulative on the board and are picked up when the popup closes — nothing is
  lost.
- The overlay is hidden; highlights are cleared.
- On close: the card is re-read, `popup = None`, baseline re-captured,
  `card_visible = True` (app.py:1845-1880).

---

## 4. Decision policy (deliberately conservative)

```
offers read == 4  ?  continue : retry after PICK_RETRY (0.25 s), then manual
ball unreadable / letter contradicts number / duplicate -> drop that ball
no offers on the card          -> "none on card - choose manually"
initial daub state uncertain   -> "manual"
unconfirmed pending daub flips the answer -> "manual"
exact tie                      -> recommend the first, name all tied numbers
otherwise                      -> "PICK <n> -> 1 BINGO / 1 AWAY / setup"
```

`rank_picks` sorts by `(completed, one_away, two_away)` descending, then by
number. A choice only exists if the number is on the card and its cell is not
already daubed.

**The app never clicks the offered ball.** Picking is a strategic decision the
player keeps. With auto-daub ON, the number that follows the pick is daubed
automatically by the normal strip path.

---

## 5. Bugs found by this calibration (both fixed)

### BUG 1 — critical, silent: a low-confidence letter vetoed a good offer

`I 18` OCRs its letter as **"N" at 0.47** (the glyph is a narrow bar) while the
number reads **18 at 1.00**. The old code did an unconditional
`letter != derived -> reject`, so that ball was dropped. Result: 3 of 4 offers
→ `reading offers... retrying` → the popup never resolved and fell back to
"choose manually" every single time.

Fix: `bingo.resolve_letter()` + `bingo.LETTER_TRUST = 0.85`. Only a letter read
above 0.85 may contradict the 1..75 band.

### BUG 2 — latent, Instant Ball: every blue B ball would be rejected

The v1.18 Instant Ball hue guard used the full band table with `B = 111..134`,
but a real B ball measures **97.5-106**. It parsed as **G**, mismatched the
number's letter, and the ball was dropped — a silently missed daub.
Now `vision.HUE_TRUSTED` trusts only N (130-159) and I (168-180 / 0-4).

---

## 6. Known weaknesses / open questions

1. **One screenshot only.** All ratios come from a 572 px-wide canvas. Nothing
   verifies the popup scales linearly at a maximised window.
2. **Hue cannot tell G from B** (9 units apart). Never reintroduce a strict hue
   veto on those bands.
3. **The coffee cup is red/brown and touches two balls**, so saturation blobs
   merge into one shape. That is exactly why `find_popup_balls` uses Hough and
   a `colour_ratio` test instead of contours.
4. **The card is invisible behind the popup.** `find_grid` returns `None`. If
   the app starts while a popup is up, nothing can be locked — the player must
   press **F8** afterwards.
5. **Title detection is OCR-based.** A wording/colour change in the game kills
   step 2 while step 1 (geometry) still passes. `find_popup_title` is the only
   gate that knows the popup's *name*.
6. **No settle gate.** Balls pop in one by one; the code retries every 0.25 s
   rather than measuring ball motion. With `POPUP_RETRY = 0.5` for title reads,
   a slow pop-in costs a few hundred ms.
7. **The ball region is over-sized** — `1.9 * banner width` tall, clipped by
   the frame. It works but pays extra Hough time.
8. **No mid-animation calibration** — there is no screenshot of balls sliding
   in, so nothing distinguishes "popping in" from "wrong ball".

---

## 7. Next tasks (ordered, with acceptance criteria)

| # | task | done when |
|---|---|---|
| T1 | Collect 3+ more popup screenshots (minimised and maximised window) into `pick me up screehsot example/` | `python tools/calibrate_pickup.py` prints 4/4 balls and 4/4 numbers for every file |
| T2 | Replace the hardcoded region `ty + th + 1.9 * tw` in `app._check_pick_me_up` with fractions of the banner (measured: ball centres sit 2.2..4.7 banner-heights below the banner top, ball bottoms reach 5.3) | `test_pickup.py` still passes and Hough time drops below 20 ms |
| T3 | Re-read a single failed ball once (instead of dropping it) before declaring < 4 offers | a synthetic test with one blurred ball still yields 4 offers |
| T4 | Persist the recommendation as a parseable log line (`PICKMEUP offers=... best=...`) | `bingo.log` can be grepped per round |
| T5 | (only if the user asks) auto-click the recommended ball. Needs `SetCursorPos` + `mouse_event`, must be opt-in, and must never fire on a tie or a "manual" verdict | a live round where the app picks and the daub confirms |
| T6 | Optional: detect the popup from the **4-ball diamond** as a cross-check when the banner OCR fails | band OCR deliberately broken still resolves the popup |

Out of scope here: the power-up charge meter (three faint circles bottom-left
of the card) and the other power-ups (Ten More Seconds, 2X, Pick A Square).

---

## 8. Tests

```
python test_pickup.py                  # this popup, real screenshot, 6 checks
python tools/calibrate_pickup.py       # prints the measurements above
python test_v14.py                     # main regression suite
python "BINGO REAL V2/test_strip.py"   # 75-board tracker
python "BINGO REAL V2/test_instant.py" # Instant Ball detector
python "BINGO REAL V2/test_recover.py" # daub recovery
```

`test_pickup.py` asserts, against the real image:

1. `find_grid` is `None` (the card really is covered).
2. the pink band is found with aspect > 5 and a sane height.
3. `find_popup_title` OCRs `QUICK PICK ME UP` and returns the same rect.
4. `find_popup_balls` returns exactly 4 and the numbers are `{50, 18, 8, 32}`
   with letters `{G, I, B, N}` after `resolve_letter`.
5. `resolve_letter("N", 0.47, 18) == ("I", True)` but `(..., 0.99) -> False`.
6. `rank_picks` puts the bingo-completing offer first and drops the off-card 8.

---

## 9. File map

| file | role |
|---|---|
| `vision.py:1129` | `find_pink_band` — cheap popup presence test |
| `vision.py:1265` | `find_popup_title` — banner OCR |
| `vision.py:1346` | `find_popup_balls` — Hough ball boxes in the popup |
| `vision.py:1230` | `LETTER_HUE_BANDS`, `HUE_TRUSTED`, `letter_from_hue_trusted` |
| `bingo.py:84` | `resolve_letter` — letter vs band reconcile |
| `bingo.py:116` | `rank_picks` — score offers against the 12 lines |
| `app.py:1560` | `_check_pick_me_up` — orchestration, retries, status |
| `app.py:1560` | popup lifecycle: `popup_gone` → app.py:1778, close → app.py:1845 |
| `tools/calibrate_pickup.py` | measurement + production replay |
| `test_pickup.py` | regression tests for the above |
