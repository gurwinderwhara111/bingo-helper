# Instant Ball — measured calibration (real screenshots)

Source: `instant pick powerup look/Screenshot 2026-12-01 105115.png` (587x862 crop)
and `Screenshot 2026-12-01 105130.png` (1917x1078 full screen).
Tool: `python tools/calibrate_instant.py`

## Layout

Three large glossy balls in **one horizontal row directly above the card**,
replacing the normal small call-history row. **No "INSTANT BALL" text banner**
is visible in either shot.

## Measured geometry

| Shot | grid | cell | ball diameters | d/cell | row spread |
|---|---|---|---|---|---|
| 105115 | (82,226)-(520,640) | 87.6 px | 100, 74, 104 px | 1.14, 0.84, 1.19 | 2.0 px = 0.02 cell |
| 105130 | (740,379)-(1180,794) | 88.0 px | 76, 74, 76 px | 0.86, 0.84, 0.86 | 2.0 px = 0.02 cell |

Existing bands hold: `BALL_DMIN_F = 0.80`, `BALL_DMAX_F = 1.35`,
row-spread gate `0.35 * cell`. Measured worst case 1.19 and 0.02 — wide margin.

## Hue → letter band (OpenCV hue 0..179)

Measured dominant hue of the saturated ring (S>90, V>60, circular mean):

| Ball | hue | letter |
|---|---|---|
| O 68 | 13.5 | O |
| G 53 | 96.3 | G |
| N 31 | 139.6 | N |
| I 27 | 0.1 | I |
| N 37 | 139.2 | N |
| I 23 | 179.8 | I |

Bands used in code (`vision.LETTER_HUE_BANDS`):

| letter | hue window |
|---|---|
| I | >= 160 **or** <= 8 |
| O | 9 .. 27 |
| G | 65 .. 110 |
| B | 111 .. 134 |
| N | 135 .. 159 |

`B` was not present in either screenshot — its window is interpolated and
**must be verified** the first time a blue ball appears.

## Accuracy

OCR number 6/6 correct (score 1.00). Hue letter 6/6 correct once the I-band
wrap (>=160) is handled. So `letter_for(number)` vs `letter_from_hue(ball)`
is a usable **cross-band** guard: it catches misreads like "B 68" (68 is orange).

It does **not** catch same-band errors (e.g. 53 read as 63 — both G).

## On-card status (shot 1)

O68 -> r4c5, G53 -> r5c4, N31 -> not on card.
So an Instant Ball click batch must be **filtered to on-card cells only**.
