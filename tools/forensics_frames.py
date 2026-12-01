import cv2
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "debug" / "eval" / "forensics"
OUT.mkdir(parents=True, exist_ok=True)

VIDEOS = {
    "p1": ROOT / "gameplay videos" / "bingo normal live play1.mp4",
    "p2": ROOT / "gameplay videos" / "Bingo normal gameplay 2.mp4",
}
GX0, GY0, GX1, GY1 = 776, 412, 1144, 758
CY0, CY1 = GY0 - 172, GY0 - 38
CX0, CX1 = GX0 - 12, GX1 + 16

WINDOWS = [
    ("p1", 142.5, 147.5, "w5_tail_I26"),
    ("p2", 149.0, 153.5, "w4_tail_O67"),
]


def run(tag, t0, t1, label):
    cap = cv2.VideoCapture(str(VIDEOS[tag]))
    prev_gray = None
    tiles = []
    t = t0
    last_anchor = -99.0
    while t <= t1 + 1e-6:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, frame = cap.read()
        if not ok:
            break
        crop = frame[CY0:CY1, CX0:CX1]
        g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        anchor = (t - last_anchor) >= 1.1
        keep = (prev_gray is None or anchor
                or float(cv2.absdiff(g, prev_gray).mean()) > 2.5)
        if keep:
            big = cv2.resize(crop, None, fx=1.3, fy=1.3,
                             interpolation=cv2.INTER_CUBIC)
            s = f"t={t:6.2f}s"
            cv2.putText(big, s, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 0, 0), 3)
            cv2.putText(big, s, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 255, 255), 1)
            tiles.append(big)
            prev_gray = g
            if anchor:
                last_anchor = t
        t += 0.235
    cap.release()
    if not tiles:
        print(label, "EMPTY")
        return
    w = max(x.shape[1] for x in tiles)
    h = max(x.shape[0] for x in tiles)
    tiles = [cv2.copyMakeBorder(x, 0, h - x.shape[0], 0, w - x.shape[1],
                                cv2.BORDER_CONSTANT) for x in tiles]
    rows = []
    for i in range(0, len(tiles), 3):
        row = tiles[i:i + 3]
        while len(row) < 3:
            row.append(np.zeros_like(tiles[0]))
        rows.append(np.hstack(row))
    m = np.vstack(rows)
    out = OUT / f"{tag}_{label}.png"
    cv2.imwrite(str(out), m)
    print(out.name, f"{len(tiles)} tiles", m.shape)


for tag, t0, t1, label in WINDOWS:
    run(tag, t0, t1, label)
