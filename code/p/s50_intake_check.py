# -*- coding: utf-8 -*-
"""S50: intake check for new match recordings (M6+): metadata rows <-> eval_h264 clips, 30 fps, 1920x1080,
same rounds for every role, no duplicate ids, frames/30 == death_or_end_sec. Prints a summary; exit 1 on a problem."""
import csv, glob, os, re, sys, collections
import cv2
V = os.path.expandvars(r"$EXP_ROOT/rev3_clean_rerun_and_control")
bad = []
for f in sorted(glob.glob(f"{V}/protocol/m*_recording_metadata.csv"), key=lambda x: int(re.findall(r"m(\d+)_", os.path.basename(x))[0])):
    n = int(re.findall(r"m(\d+)_", os.path.basename(f))[0])
    if n < 6:
        continue
    rows = list(csv.DictReader(open(f, encoding="utf-8-sig")))
    by = collections.defaultdict(list)
    for r in rows:
        by[r["role"]].append(int(r["round"]))
    ok_rounds = len({tuple(sorted(v)) for v in by.values()}) == 1
    if not ok_rounds: bad.append(f"M{n}: rounds differ by role")
    if len(rows) != len({r["id"] for r in rows}): bad.append(f"M{n}: duplicate ids")
    if not {"S", "C1", "C2", "C3"} <= set(by): bad.append(f"M{n}: missing role(s) {set(['S','C1','C2','C3']) - set(by)}")
    for r in rows:
        g = "cheat" if r["role"] in ("S", "S2") else "ctrl"
        p = f"{V}/eval_h264/{g}/{r['id']}.mp4"
        if not os.path.exists(p): bad.append(f"missing clip {r['id']}"); continue
        v = cv2.VideoCapture(p); fps, w, fr = v.get(5), v.get(3), v.get(7); v.release()
        if abs(fps - 30) > 0.01 or int(w) != 1920: bad.append(f"spec {r['id']} fps={fps} w={w}")
        if r["death_or_end_sec"] and abs(fr / 30 - float(r["death_or_end_sec"])) > 0.05: bad.append(f"cut {r['id']} {fr/30:.2f} vs {r['death_or_end_sec']}")
    print(f"M{n}: {len(rows)} rows, roles {dict((k, len(v)) for k, v in by.items())}, rounds {sorted(by['S'])[:1]}-{sorted(by['S'])[-1:]}")
print("problems:", bad if bad else "none"); sys.exit(1 if bad else 0)
