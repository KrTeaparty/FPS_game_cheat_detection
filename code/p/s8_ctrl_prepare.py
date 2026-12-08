"""S8: clean same-match control recordings exactly like the external cheat/pro rounds (rev_step12/14).

Input : protocol/ctrl_recording_metadata.csv  (columns per ctrl_recording_metadata_TEMPLATE.csv)
        raw files in continuous_eval_data/raw_rounds/_raw_backup_ctrl/<orig_file>
Rule  : keep frames [0, keep_until_frame) where keep_until_frame = round(death_or_end_sec * 30)
        (empty death_or_end_sec -> keep whole file). 60 fps sources -> every 2nd frame; non-1080p -> INTER_AREA resize.
        Re-encode with OpenCV mp4v @30 fps 1920x1080 (same 2nd-generation compression as existing external rounds).
Output: ctrl_clean/<id>.mp4, protocol/ctrl_metadata_clean.json
"""
import csv
import json
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(__file__))
from v3_common import BASE_DIR, V3_DIR  # noqa: E402

RAW = os.path.join(BASE_DIR, "continuous_eval_data", "raw_rounds", "_raw_backup_ctrl")
OUT = os.path.join(V3_DIR, "ctrl_clean")
META_IN = os.path.join(V3_DIR, "protocol", "ctrl_recording_metadata.csv")
META_OUT = os.path.join(V3_DIR, "protocol", "ctrl_metadata_clean.json")


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = list(csv.DictReader(open(META_IN, encoding="utf-8-sig")))
    ids = [r["id"].strip() for r in rows]
    assert len(ids) == len(set(ids)), "duplicate ids"
    out_rows, problems = [], []
    for r in rows:
        rid = r["id"].strip()
        src = os.path.join(RAW, r["orig_file"].strip())
        if not os.path.exists(src):
            problems.append(f"{rid}: missing {src}"); continue
        cap = cv2.VideoCapture(src)
        fps = cap.get(cv2.CAP_PROP_FPS); w = int(cap.get(3)); h = int(cap.get(4)); n_src = int(cap.get(7))
        step = 2 if fps > 45 else 1
        d = (r.get("death_or_end_sec") or "").strip()
        keep = int(round(float(d) * 30)) if d else None
        dst = os.path.join(OUT, rid + ".mp4")
        wr = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (1920, 1080))
        fi = written = 0
        while True:
            if keep is not None and written >= keep:
                break
            ok, frm = cap.read()
            if not ok:
                break
            if fi % step == 0:
                if frm.shape[1] != 1920 or frm.shape[0] != 1080:
                    frm = cv2.resize(frm, (1920, 1080), interpolation=cv2.INTER_AREA)
                wr.write(frm); written += 1
            fi += 1
        cap.release(); wr.release()
        if keep is not None and written < keep:
            problems.append(f"{rid}: requested {keep} frames but source had only {written}")
        if (w, h) != (1920, 1080) or abs(fps - 30) > 0.1:
            problems.append(f"{rid}: non-standard source {w}x{h}@{fps:.1f} (converted)")
        o = {k: (v.strip() if isinstance(v, str) else v) for k, v in r.items()}
        o.update({"clean_file": rid + ".mp4", "frames_30fps": written, "dur_sec": round(written / 30.0, 2),
                  "src_res": f"{w}x{h}", "src_fps": round(fps, 2), "src_frames": n_src, "keep_until_frame": keep})
        out_rows.append(o)
        print(f"{rid}: {written}f ({written/30:.1f}s) src {w}x{h}@{fps:.1f}", flush=True)
    json.dump(out_rows, open(META_OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("problems:", problems if problems else "none")


if __name__ == "__main__":
    main()
