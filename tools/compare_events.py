import re
import sys
from collections import Counter
from pathlib import Path

EV = Path(__file__).resolve().parents[1] / "debug" / "eval"
SUF = sys.argv[1] if len(sys.argv) > 1 else "v14"

CALLS_RE = re.compile(r"calls \+\[([^\]]*)\]")
DAUB_RE = re.compile(r"daub \+\[([^\]]*)\]")
CALL_TUP = re.compile(r"\('([BINGO])', (\d+)\)")
CELL_TUP = re.compile(r"\((\d), (\d)\)")


def event_file(path: Path) -> Path:
    if path.is_dir():
        return path / "events.txt"
    return path


def harvest(path):
    calls, daubs = Counter(), Counter()
    txt = event_file(path).read_text(encoding="utf8", errors="replace")
    for line in txt.splitlines():
        for m in CALLS_RE.finditer(line):
            for t in CALL_TUP.finditer(m.group(1)):
                calls[(t.group(1), t.group(2))] += 1
        for m in DAUB_RE.finditer(line):
            for t in CELL_TUP.finditer(m.group(1)):
                daubs[(int(t.group(1)), int(t.group(2)))] += 1
    return calls, daubs


def diag(path):
    counts = {}
    for line in event_file(path).read_text(encoding="utf8",
                                            errors="replace").splitlines():
        for key in ("repeat read", "reads disagree", "contradiction", "unread",
                    "out of size band"):
            if key in line:
                counts[key] = counts.get(key, 0) + 1
    return counts


for tag in ("play1", "play2"):
    oc, od = harvest(EV / f"v13_events_{tag}.txt")
    nc, nd = harvest(EV / f"{SUF}_events_{tag}.txt")
    lc, gc = oc - nc, nc - oc
    ld, gd = od - nd, nd - od
    print(f"=== {tag} ===")
    print(f"calls  v13 {sum(oc.values())} -> {SUF} {sum(nc.values())}")
    print(f"  LOST   ({sum(lc.values())}): {sorted(lc.elements())}")
    print(f"  GAINED ({sum(gc.values())}): {sorted(gc.elements())}")
    print(f"daubs  v13 {sum(od.values())} -> {SUF} {sum(nd.values())}")
    print(f"  LOST   ({sum(ld.values())}): {sorted(ld.elements())}")
    print(f"  GAINED ({sum(gd.values())}): {sorted(gd.elements())}")
    print(f"{SUF} diagnostics: {diag(EV / f'{SUF}_events_{tag}.txt')}")
