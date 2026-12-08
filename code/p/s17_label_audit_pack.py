"""S17: blinded label-noise audit pack (R1 label noise, R2/R6 'sanction status != clip-level evidence').

Sample (seed 2026, fixed before any annotation): from the pd evaluation set, 100 Bot matches and 50 Normal matches are
drawn at random and ONE random clip per drawn match is taken (limits within-match correlation). Clips are copied to
neutral names (A001...A150, order shuffled) so file names / folders do not reveal the class.
Outputs (label_audit/):
  videos/A###.mp4                 blinded copies (read-only source: original repository)
  sheet_annotator_1.csv / _2.csv  blank sheets (blind_id, evidence Y/N/U, behavior, confidence 1-3, notes)
  ../label_audit_key/KEY_DO_NOT_OPEN.csv  blind_id -> clip, label, mean v3 OOF score (UR-DMU, 3 seeds) — analysis only
  INSTRUCTIONS.md                 annotation criteria
Analysis after annotation: s17_label_audit_pack.py --analyse
"""
import argparse
import csv
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from v3_common import V3_DIR, clip_mp4_path  # noqa: E402

OUT = os.path.join(V3_DIR, "label_audit")
KEYDIR = os.path.join(V3_DIR, "label_audit_key")  # kept OUTSIDE the annotator folder
FT_OVERLAP = {"Bot_013", "Bot_014", "Bot_015", "Bot_055", "Bot_056", "Bot_061"}
INSTR = """# 라벨 노이즈 감사 — 주석 지침 (두 주석자가 각자, 서로 상의하지 않고 작성)

목적: '제재된 선수의 클립'이 실제로 치트 증거를 보이는지 클립 단위로 확인합니다. 정답(라벨)과 모델 점수는 보지 않습니다.

## 작성 방법
- `videos/` 폴더의 A001~A150을 순서대로 보고, 본인 시트(`sheet_annotator_1.csv` 또는 `_2.csv`)에 한 줄씩 기록합니다.
- 클립은 여러 번 돌려 봐도 됩니다. 다른 자료(데모, 스코어보드, 인터넷 검색)는 보지 않습니다.
- 끝날 때까지 다른 주석자와 결과를 이야기하지 않습니다.
- 화면의 HUD 색·모양 같은 단서로 짐작하지 말고, **선수의 행동만** 보고 판단합니다.
- 엑셀로 저장할 때는 "CSV UTF-8(쉼표로 분리)" 형식을 고릅니다.

## evidence 열 (필수)
- **Y (증거 있음)**: 이 클립 안에서 아래 행동 중 하나 이상이 **관찰된다**.
  1. 벽·연막 너머의 적을 조준선이 따라가거나, 보이지 않는 적에게 미리 조준(선조준)
  2. 사람이 하기 어려운 순간 조준 이동(스냅)·조준 고정(락온)
  3. 비정상적인 시점 회전(스핀봇), 비정상 각도의 시점
  4. 기타 명백한 비정상(설명을 notes에)
- **N (증거 없음)**: 정상 플레이로 보이거나, 판단할 장면 자체가 없다(이동·대기 등). 이 선수가 실제로 치트를 썼는지와 무관하게 "이 클립에서 증거가 보이는가"만 판단합니다.
- **U (불확실)**: 의심스럽지만 확신할 수 없다.

## behavior 열 (Y 또는 U일 때)
`wallhack` / `aim` / `spin` / `other` 중 해당하는 것(여러 개면 `;`로 구분).

## confidence 열
1 = 낮음, 2 = 보통, 3 = 높음.
"""


def build():
    rng = np.random.RandomState(2026)
    runs = [json.load(open(os.path.join(V3_DIR, "models", "heads", "runs_rescored", f"ft1_s8__pd__UR_DMU_seg16__seed{s}.json"))) for s in (2025, 2026, 2027)]
    names = sum([f["test_names"] for f in runs[0]["folds"]], [])
    score = {}
    for r in runs:
        for f in r["folds"]:
            for n, s in zip(f["test_names"], f["test_scores"]):
                score.setdefault(n, []).append(s)
    by = {}
    for n in names:
        by.setdefault(n.split("-")[0], []).append(n)
    bot = sorted(m for m in by if m.startswith("Bot") and m not in FT_OVERLAP); nor = sorted(m for m in by if m.startswith("Normal"))
    pick = [rng.choice(by[m]) for m in rng.choice(bot, 100, replace=False)] + [rng.choice(by[m]) for m in rng.choice(nor, 50, replace=False)]
    order = rng.permutation(len(pick))
    os.makedirs(os.path.join(OUT, "videos"), exist_ok=True)
    key = []
    for i, j in enumerate(order):
        nm = pick[j]; bid = f"A{i + 1:03d}"
        shutil.copyfile(clip_mp4_path(nm), os.path.join(OUT, "videos", bid + ".mp4"))
        key.append({"blind_id": bid, "clip": nm, "label": "cheat" if nm.startswith("Bot") else "normal",
                    "v3_urdmu_mean_oof_score": f"{np.mean(score[nm]):.6f}", "n_seeds": len(score[nm])})
    os.makedirs(KEYDIR, exist_ok=True)
    with open(os.path.join(KEYDIR, "KEY_DO_NOT_OPEN.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(key[0])); w.writeheader(); w.writerows(key)
    for a in (1, 2):
        with open(os.path.join(OUT, f"sheet_annotator_{a}.csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f); w.writerow(["blind_id", "evidence(Y/N/U)", "behavior", "confidence(1-3)", "notes"])
            for k in key:
                w.writerow([k["blind_id"], "", "", "", ""])
    open(os.path.join(OUT, "INSTRUCTIONS.md"), "w", encoding="utf-8").write(INSTR)
    assert len({k["clip"].split("-")[0] for k in key}) == 150
    print("pack:", OUT, "| clips:", len(key), "| cheat:", sum(k["label"] == "cheat" for k in key))


def read_sheet(path):
    """Returned sheets may be re-saved by Excel (UTF-8 with/without BOM, or the Korean ANSI code page cp949)."""
    for enc in ("utf-8-sig", "cp949"):
        try:
            return list(csv.DictReader(open(path, encoding=enc)))
        except UnicodeDecodeError:
            continue
    raise ValueError(f"cannot decode {path}")


def analyse():
    from sklearn.metrics import cohen_kappa_score
    key = {r["blind_id"]: r for r in csv.DictReader(open(os.path.join(KEYDIR, "KEY_DO_NOT_OPEN.csv"), encoding="utf-8-sig"))}
    ann = []
    for a in (1, 2):
        rows = {r["blind_id"].strip(): r["evidence(Y/N/U)"].strip().upper() for r in read_sheet(os.path.join(OUT, f"sheet_annotator_{a}.csv"))}
        assert set(rows) == set(key) and all(v in ("Y", "N", "U") for v in rows.values()), f"annotator {a}: incomplete or invalid entries"
        ann.append(rows)
    ids = sorted(key)
    res = {"kappa_YNU": float(cohen_kappa_score([ann[0][i] for i in ids], [ann[1][i] for i in ids])), "by_label": {}}
    for lab in ("cheat", "normal"):
        L = [i for i in ids if key[i]["label"] == lab]
        both_y = sum(ann[0][i] == "Y" and ann[1][i] == "Y" for i in L); any_y = sum("Y" in (ann[0][i], ann[1][i]) for i in L)
        res["by_label"][lab] = {"n": len(L), "both_Y": both_y, "any_Y": any_y,
                                "A1": {c: sum(ann[0][i] == c for i in L) for c in "YNU"}, "A2": {c: sum(ann[1][i] == c for i in L) for c in "YNU"}}
    # do model misses concentrate on clips without visible evidence?
    ch = [i for i in ids if key[i]["label"] == "cheat"]
    for nm, cond in (("evidence_both_Y", lambda i: ann[0][i] == "Y" and ann[1][i] == "Y"), ("no_evidence_both_N", lambda i: ann[0][i] == "N" and ann[1][i] == "N")):
        L = [i for i in ch if cond(i)]
        res[f"cheat_{nm}_model_hit_rate"] = (float(np.mean([float(key[i]["v3_urdmu_mean_oof_score"]) > 0.5 for i in L])) if L else None, len(L))
    json.dump(res, open(os.path.join(V3_DIR, "results", "label_audit_v3.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


def analyse_p(B=2000):
    """P-model analysis (rules fixed 2026-11-29, before annotator 2's sheet was seen; PLAN entry of that date).
    Primary: 3-category (Y/N/U) Cohen's kappa + clip-bootstrap 95% CI (one clip per match -> clips ~independent).
    Secondary: binary (Y vs not-Y) kappa + CI, PABAK (3-cat and binary). Interpretation bands: Landis-Koch.
    Label-noise rate is ALWAYS a range: lower = both annotators Y, upper = at least one Y (cheat clips); never one number.
    Annotator over-calling: Y rate on the 50 Normal clips, per annotator. No consensus/adjudication step.
    Model link: P UR-DMU mean OOF probability over seeds 2025-2027 (runs_rescored ft1p_s8, test_scores), hit = > 0.5,
    on cheat clips with both-Y vs both-N. The key file is read here only; nothing clip-level is printed or saved."""
    from sklearn.metrics import cohen_kappa_score
    key = {r["blind_id"]: r for r in csv.DictReader(open(os.path.join(KEYDIR, "KEY_DO_NOT_OPEN.csv"), encoding="utf-8-sig"))}
    ann = []
    for a in (1, 2):
        rows = {r["blind_id"].strip(): r["evidence(Y/N/U)"].strip().upper() for r in read_sheet(os.path.join(OUT, f"sheet_annotator_{a}.csv"))}
        assert set(rows) == set(key) and all(v in ("Y", "N", "U") for v in rows.values()), f"annotator {a}: incomplete or invalid entries"
        ann.append(rows)
    score = {}
    for s in (2025, 2026, 2027):
        r = json.load(open(os.path.join(V3_DIR, "models", "heads", "runs_rescored", f"ft1p_s8__pd__UR_DMU_seg16__seed{s}.json")))
        for f in r["folds"]:
            for n, sc in zip(f["test_names"], f["test_scores"]):
                score.setdefault(n, []).append(sc)
    ids = sorted(key)
    assert all(len(score.get(key[i]["clip"], [])) == 3 for i in ids), "P scores missing for some audit clips"
    pmean = {i: float(np.mean(score[key[i]["clip"]])) for i in ids}
    a1 = np.array([ann[0][i] for i in ids]); a2 = np.array([ann[1][i] for i in ids])

    def kap(x, y):
        return float(cohen_kappa_score(x, y)) if len(set(x) | set(y)) > 1 else float("nan")

    def pabak(x, y, k):
        return float((k * np.mean(x == y) - 1) / (k - 1))

    rng = np.random.RandomState(2026)
    bk3, bk2 = [], []
    for _ in range(B):
        j = rng.randint(0, len(ids), len(ids))
        bk3.append(kap(a1[j], a2[j])); bk2.append(kap(a1[j] == "Y", a2[j] == "Y"))
    ci = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
    res = {"n_clips": len(ids), "B": B,
           "kappa_YNU": kap(a1, a2), "kappa_YNU_ci": ci(bk3), "pabak_YNU": pabak(a1, a2, 3),
           "kappa_Y_vs_notY": kap(a1 == "Y", a2 == "Y"), "kappa_Y_vs_notY_ci": ci(bk2), "pabak_Y_vs_notY": pabak(a1 == "Y", a2 == "Y", 2),
           "raw_agreement_YNU": float(np.mean(a1 == a2)), "by_label": {}}
    for lab in ("cheat", "normal"):
        L = [k for k, i in enumerate(ids) if key[i]["label"] == lab]
        both = a1[L] == "Y"; both &= a2[L] == "Y"; anyy = (a1[L] == "Y") | (a2[L] == "Y")
        res["by_label"][lab] = {"n": len(L), "both_Y": int(both.sum()), "any_Y": int(anyy.sum()),
                                "both_Y_rate": float(both.mean()), "any_Y_rate": float(anyy.mean()),
                                "A1": {c: int((a1[L] == c).sum()) for c in "YNU"}, "A2": {c: int((a2[L] == c).sum()) for c in "YNU"}}
    ch = [i for i in ids if key[i]["label"] == "cheat"]
    for nm, cond in (("evidence_both_Y", lambda i: ann[0][i] == "Y" and ann[1][i] == "Y"), ("no_evidence_both_N", lambda i: ann[0][i] == "N" and ann[1][i] == "N")):
        L = [i for i in ch if cond(i)]
        res[f"cheat_{nm}_P_model_hit_rate"] = float(np.mean([pmean[i] > 0.5 for i in L])) if L else None
        res[f"cheat_{nm}_n"] = len(L)
    res["landis_koch_band_YNU"] = next(b for t, b in ((0.0, "poor"), (0.20, "slight"), (0.40, "fair"), (0.60, "moderate"), (0.80, "substantial"), (1.01, "almost perfect"))
                                       if res["kappa_YNU"] <= t) if res["kappa_YNU"] == res["kappa_YNU"] else None
    out = os.path.join(V3_DIR, "results_p", "label_audit_p.json")
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res, indent=1)); print("->", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--analyse", action="store_true"); ap.add_argument("--variant", default="v3", choices=["v3", "p"])
    a = ap.parse_args()
    if a.analyse:
        analyse_p() if a.variant == "p" else analyse()
    else:
        build()
