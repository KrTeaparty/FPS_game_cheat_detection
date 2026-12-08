"""S9p: variant-aware report tables (2026-11-28). Derived from s9_report_tables.py (v3, left unchanged).
MASK_VARIANT=v3 must reproduce s9's numbers (parity test); MASK_VARIANT=p builds the P-model report.
Run tags are aliased to the canonical v3 names inside this script (ft1p_* -> ft1_*, ft0p_* -> ft0_*), so every table
reads the same keys; real tags are used for files on disk. Cross-variant references (v3 leak model, v2) are read from
results/. Output: <REPORT_OUT_DIR or RESULTS_DIR>/report_<variant>_tables.md and report_<variant>_numbers.json.
Original s9 docstring:
S9: generate every number used in REPORT_v3.md from on-disk results (Gate 1: no copy-forward).

Inputs : results/internal_v3_summary_rescored.json (MAIN: S10 float64/rank-score re-scoring, same pooling as S5)
         results/internal_v3_summary.json           (original S5 float32 scores; used only for the before/after table)
         results/internal_v3_summary_seg16_posthoc.json (post-hoc train-consistent pooling)
         results/external_v3_pro_cheat.json, results/external_v2_pro_cheat.json
Output : results/report_v3_tables.md  (tables pasted verbatim into REPORT_v3.md)
         results/report_v3_numbers.json (flat key -> value, used by verify_report_v3.py)
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from v3_common import V3_DIR, VARIANT, RESULTS_DIR, FT1, FT0  # noqa: E402

R = RESULTS_DIR                                   # this variant's results
R3 = os.path.join(V3_DIR, "results")              # v3 / v2 references and model-independent results
OUTD = os.environ.get("REPORT_OUT_DIR", R)
VL = {"v3": "v3", "p": "P"}[VARIANT]              # label of this variant's model in the tables


def canon(t):
    """real run tag -> canonical (v3-style) tag used inside this script"""
    for real_, c in ((FT1, "ft1"), (FT0, "ft0")):
        if real_ != c and t.startswith(real_):
            return c + t[len(real_):]
    return t


def real(t):
    """canonical tag -> real run tag (file names on disk)"""
    for real_, c in ((FT1, "ft1"), (FT0, "ft0")):
        if real_ != c and t.startswith(c):
            return real_ + t[len(c):]
    return t


def alias(d):
    out = {canon(k): v for k, v in d.items()}
    assert len(out) == len(d), "tag alias collision"
    return out


S = json.load(open(os.path.join(R, f"internal_{VARIANT}_summary_rescored.json")))
S0 = json.load(open(os.path.join(R, f"internal_{VARIANT}_summary.json")))
S16 = json.load(open(os.path.join(R, f"internal_{VARIANT}_summary_seg16_posthoc.json")))
assert S["variant"] == "rescored" and S16["variant"] == "seg16"
for _X in (S, S0, S16):
    _X["runs"] = alias(_X["runs"])
S["paired_vs_URDMU"] = alias(S["paired_vs_URDMU"])
E3 = json.load(open(os.path.join(R, f"external_{VARIANT}_pro_cheat.json")))
E2 = json.load(open(os.path.join(R3, "external_v2_pro_cheat.json")))
EXTS = [(VL, E3)] + ([("v3", json.load(open(os.path.join(R3, "external_v3_pro_cheat.json"))))] if VARIANT != "v3" else []) + [("v2", E2)]
RUNS, PAIR = S["runs"], S["paired_vs_URDMU"]
for t in S0["runs"]:  # measurement fix must not change any threshold decision (S5-trained runs)
    for k in ("acc", "fpr", "rec"):
        assert abs(RUNS[t]["pooled"][k] - S0["runs"][t]["pooled"][k]) < 1e-12, (t, k)
SEEDS = ["seed2025", "seed2026", "seed2027"]
HEADS = ["UR_DMU_seg16", "MGFN_seg16", "TransMIL_seg16", "RTFM_seg16", "DirectMLP_mean"]
OFFICIAL = [h for h in ("Sultani_MIL", "RTFM_official", "MGFN_official") if all(f"ft1_s8__pd__{h}__{s}" in RUNS for s in SEEDS)]
HEADS = HEADS + OFFICIAL  # official baselines appear once all 3 seeds are trained (s5b)
# Display names = what the code actually implements (see code review 2026-11-26)
DISP = {"UR_DMU_seg16": "UR-DMU", "MGFN_seg16": "MGFN-style (재구현)", "TransMIL_seg16": "Transformer-MIL (UR-DMU − DMU)",
        "RTFM_seg16": "RTFM-style (재구현)", "DirectMLP_mean": "Direct MLP (MeanPool BCE)",
        "Sultani_MIL": "Sultani MIL (공식 코드 이식)", "RTFM_official": "RTFM (공식 코드)", "MGFN_official": "MGFN (공식 코드)",
        "UR_DMU_seg32": "UR-DMU (32구간)", "UR_DMU_seg200": "UR-DMU (200구간)"}   # 2026-11-29: P's S0 summary includes s20 runs (run before agg_s5)


def holm(pvals):
    """Holm step-down adjusted p-values (family-wise), same order as input."""
    p = np.asarray(pvals, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (m - r) * p[i])); adj[i] = run
    return adj
NUM = {}
out = []


def pc(x):
    return f"{100 * x:.2f}"


def ci(c):
    return f"[{100 * c[0]:.2f}, {100 * c[1]:.2f}]"


def pv(p, B=5000):
    return f"< {1 / (B + 1):.4f}" if p <= 1 / (B + 1) + 1e-12 else f"{p:.4f}"


def pexact(p):
    """Exact (binomial) p-value: never printed as 0.0000 (Gate 2) -> scientific notation below 1e-4."""
    return f"{p:.4f}" if p >= 1e-4 else f"{p:.1e}"


def put(k, v):
    NUM[k] = v
    return v


def run_row(tag):
    r = RUNS[tag]
    fm, sd, po = r["fold_mean"], r["fold_sd"], r["pooled"]
    r5 = float(np.mean(r["fm_rec_at_5fpr"])); r10 = float(np.mean(r["fm_rec_at_10fpr"]))
    for k, v in (("fm_acc", fm["acc"]), ("fm_acc_sd", sd["acc"]), ("pooled_acc", po["acc"]), ("pooled_fpr", po["fpr"]),
                 ("pooled_roc", po["roc_auc"]), ("fm_rec5", r5), ("fm_rec10", r10), ("val_acc", r["val"]["acc_mean"]),
                 ("trivial", r["trivial_all_pos_acc"])):
        put(f"{tag}.{k}", v)
    put(f"{tag}.pooled_acc_ci", r["pooled_acc_ci"]); put(f"{tag}.pooled_roc_ci", r["pooled_roc_ci"])
    lo, hi = r["pooled_acc_ci"]
    assert lo <= po["acc"] <= hi, tag  # Gate 2
    lo, hi = r["pooled_roc_ci"]
    assert lo <= po["roc_auc"] <= hi, tag
    return (f"{pc(r['val']['acc_mean'])} | {pc(fm['acc'])} ± {pc(sd['acc'])} | {pc(po['acc'])} {ci(r['pooled_acc_ci'])} | "
            f"{pc(po['fpr'])} | {pc(po['roc_auc'])} {ci(r['pooled_roc_ci'])} | {pc(r5)} | {pc(r10)}")


HDR = ("| Val Acc | Fold-Mean Acc ± SD | Pooled Acc [95% CI] | Pooled FPR | Pooled ROC-AUC [95% CI] | FM Rec@5%FPR | FM Rec@10%FPR |")
SEP = "|---|---|---:|---:|---:|---:|---:|---:|"

# T1 primary
out.append("### T1. 주 분석 — pd 분할(FT 중복 매치 제외), stride 8, FT=1\n")
n0 = RUNS["ft1_s8__pd__UR_DMU_seg16__seed2025"]
out.append(f"클립 {n0['n_clips']}개(양성 {n0['n_pos']}), 전부-양성 기준선 Acc = {pc(n0['trivial_all_pos_acc'])}%. "
           "Fold-Mean = 5폴드 비가중 평균, Pooled = OOF 전체 1회 계산, CI = 매치 층화 부트스트랩(B=5000). 임계값 0.50 고정. "
           "ROC-AUC·Rec@FPR은 포화 없는 순위 점수(S10 재채점)로 계산(Acc·FPR 판정은 S5와 동일, 전후 비교는 T9).\n")
put("pd.n_clips", n0["n_clips"]); put("pd.n_pos", n0["n_pos"]); put("pd.trivial", n0["trivial_all_pos_acc"])
out.append("| 헤드 | 시드 " + HDR); out.append(SEP + "---|")
for h in HEADS:
    for s in SEEDS:
        out.append(f"| {DISP[h]} | {s[4:]} | " + run_row(f"ft1_s8__pd__{h}__{s}") + " |")
out.append("")
out.append("**3-시드 요약 (시드 간 평균 ± SD)**\n")
out.append("| 헤드 | Val Acc | Fold-Mean Acc | Pooled Acc | Pooled FPR | Pooled ROC-AUC | FM Rec@5%FPR |")
out.append("|---|---:|---:|---:|---:|---:|---:|")
for h in HEADS:
    cells = []
    for k in ("val_acc", "fm_acc", "pooled_acc", "pooled_fpr", "pooled_roc", "fm_rec5"):
        a = np.array([NUM[f"ft1_s8__pd__{h}__{s}.{k}"] for s in SEEDS])
        put(f"seed3.{h}.{k}.mean", float(a.mean())); put(f"seed3.{h}.{k}.sd", float(a.std(ddof=1)))
        cells.append(f"{pc(a.mean())} ± {pc(a.std(ddof=1))}")
    out.append(f"| {DISP[h]} | " + " | ".join(cells) + " |")
out.append("")
out.append("**재표집 단위 민감도 — 매치 단위(사전 등록) vs 선수 클러스터 단위(pd 분할의 그룹 단위; Bot 128매치 = 114클러스터)**\n")
out.append("| 헤드 | 시드 | Pooled Acc CI: 매치 | Pooled Acc CI: 선수 클러스터 | Pooled ROC CI: 매치 | Pooled ROC CI: 선수 클러스터 |")
out.append("|---|---|---:|---:|---:|---:|")
for h in HEADS:
    for s in SEEDS:
        r = RUNS[f"ft1_s8__pd__{h}__{s}"]
        put(f"ft1_s8__pd__{h}__{s}.acc_ci_player", r["pooled_acc_ci_player"]); put(f"ft1_s8__pd__{h}__{s}.roc_ci_player", r["pooled_roc_ci_player"])
        assert r["pooled_acc_ci_player"][0] <= r["pooled"]["acc"] <= r["pooled_acc_ci_player"][1]
        out.append(f"| {DISP[h]} | {s[4:]} | {ci(r['pooled_acc_ci'])} | {ci(r['pooled_acc_ci_player'])} | {ci(r['pooled_roc_ci'])} | {ci(r['pooled_roc_ci_player'])} |")
out.append("")

# T2 paired vs UR-DMU
out.append("### T2. UR-DMU 대비 대응 비교 (같은 시드·같은 분할) — Δ = UR-DMU − 비교 헤드\n")
fam = [f"ft1_s8__pd__{h}__{s}" for h in HEADS[1:] for s in SEEDS]
HOLM = dict(zip(fam, holm([PAIR[t]["acc"]["p_ps"] for t in fam])))
out.append(f"Acc: 매치 단위 부호 뒤집기 순열검정(B=5000, Phipson–Smyth p). p Holm = 이 표 전체({len(fam)}회 검정)를 한 묶음으로 한 Holm 보정. "
           "Rec@FPR: 매치 층화 부트스트랩(B=1000) 95% CI.\n")
out.append("| 비교 헤드 | 시드 | ΔAcc (pp) | p (매치) | p Holm | p (선수 클러스터) | ΔFM Rec@5%FPR (pp) [95% CI] | ΔFM Rec@10%FPR (pp) [95% CI] |")
out.append("|---|---|---:|---:|---:|---:|---:|---:|")
for h in HEADS[1:]:
    for s in SEEDS:
        t = f"ft1_s8__pd__{h}__{s}"; p = PAIR[t]; put(f"pair.{t}.p_holm", float(HOLM[t]))
        a = p["acc"]; r5 = p["fm_rec_at_5fpr_diff"]; r10 = p["fm_rec_at_10fpr_diff"]
        put(f"pair.{t}.dacc", a["d_acc_pp"]); put(f"pair.{t}.p", a["p_ps"]); put(f"pair.{t}.p_player", p["acc_player"]["p_ps"])
        out.append(f"| {DISP[h]} | {s[4:]} | {a['d_acc_pp']:+.2f} | {pv(a['p_ps'])} | {HOLM[t]:.4f} | {pv(p['acc_player']['p_ps'])} | {r5['diff_pp']:+.2f} [{r5['ci95_pp'][0]:+.2f}, {r5['ci95_pp'][1]:+.2f}] | "
                   f"{r10['diff_pp']:+.2f} [{r10['ci95_pp'][0]:+.2f}, {r10['ci95_pp'][1]:+.2f}] |")
out.append("")

# T3 stride + FT0
out.append("### T3. Stride 비교와 FT=0 — pd 분할, UR-DMU (stride-k = stride-1 특징의 `[::k]`)\n")
out.append("| 조건 | 시드 " + HDR + " ΔAcc vs FT1·s8 (pp) | p | ΔFM Rec@5%FPR (pp) [95% CI] |")
out.append(SEP + "---|---:|---:|---:|")
for tag, lab in [("ft1_s1__pd__UR_DMU_seg16__seed2025", "stride 1"), ("ft1_s2__pd__UR_DMU_seg16__seed2025", "stride 2"),
                 ("ft1_s4__pd__UR_DMU_seg16__seed2025", "stride 4"), ("ft1_s8__pd__UR_DMU_seg16__seed2025", "stride 8 (기준)"),
                 ("ft1_s16__pd__UR_DMU_seg16__seed2025", "stride 16")] + \
        [(f"ft0_s8__pd__UR_DMU_seg16__{s}", "FT=0, stride 8") for s in SEEDS]:
    row = run_row(tag)
    if tag in PAIR:
        a = PAIR[tag]["acc"]; put(f"pair.{tag}.dacc", a["d_acc_pp"]); put(f"pair.{tag}.p", a["p_ps"])
        # paired_vs(ref=ft1_s8, other): Δ = ref − other; report other − ref for readability
        r5 = PAIR[tag]["fm_rec_at_5fpr_diff"]; d5 = -r5["diff_pp"]; c5 = [-r5["ci95_pp"][1], -r5["ci95_pp"][0]]
        put(f"pair.{tag}.drec5", d5); put(f"pair.{tag}.drec5_ci", c5)
        extra = f"{-a['d_acc_pp']:+.2f} | {pv(a['p_ps'])} | {d5:+.2f} [{c5[0]:+.2f}, {c5[1]:+.2f}]"
    else:
        extra = "— | — | —"
    out.append(f"| {lab} | {tag.split('__')[-1][4:]} | {row} | {extra} |")
out.append("\n(이 표의 Δ는 '해당 조건 − FT1·stride 8'. 교란 주의: 학습은 항상 16개 평균 구간, 테스트는 전체 창의 최댓값이므로 "
           "stride가 작을수록 최댓값을 취하는 창 수가 늘어난다(stride 1은 stride 8의 약 8배). 따라서 이 표는 '시간 해상도'와 '풀링 대상 창 수'의 효과가 섞여 있다. "
           "학습과 같은 풀링으로 다시 계산한 결과는 T8(추가 분석).)\n")

# T4 secondary splits
out.append("### T4. 보조·진단 분할 — stride 8, seed 2025\n")
out.append("주의: gkf·map 분할은 Stage-1 FT 선수와 겹치는 6경기(Bot_013/014/015/055/056/061)를 **포함**한다(3580 클립). "
           "gkf는 매치 단위 GroupKFold라 같은 선수의 다른 매치가 학습·테스트에 나뉠 수 있다. 두 분할 모두 강건성 참고용.\n")
out.append("| 분할 | 헤드 | 클립 수 " + HDR)
out.append(SEP + "---|---|")
for tag in [f"ft1_s8__gkf__{h}__seed2025" for h in HEADS[:5]] + ["ft1_s8__map__UR_DMU_seg16__seed2025", "ft0_s8__gkf__UR_DMU_seg16__seed2025"]:
    p = tag.split("__")
    out.append(f"| {p[1]}{' (FT=0)' if p[0].startswith('ft0') else ''} | {DISP[p[2]]} | {RUNS[tag]['n_clips']} | {run_row(tag)} |")
out.append("")

# T4b split comparison incl. v2 (same gkf split) — v2 recomputed from its on-disk OOF pickle (as s6 --selftest_v2)
import pickle  # noqa: E402
from s6_metrics import clip_metrics as _cm, cluster_boot as _cb  # noqa: E402
_d = pickle.load(open(os.path.join(V3_DIR, "..", "revision_results", "exp11_phaseB_results.pickle"), "rb"))["models"]["v2_UR_DMU_seg16"]
_y = np.asarray(_d["pooled_labels"]).astype(int); _s = np.asarray(_d["pooled_scores"]); _m = _cm(_y, _s)
_ci = _cb(_y, _s, _d["pooled_names"], lambda a, b: ((b > 0.5) == a).mean())
for k in ("acc", "fpr", "roc_auc"):
    put(f"v2.gkf.UR_DMU.{k}", _m[k])
put("v2.gkf.UR_DMU.acc_ci", _ci); put("v2.gkf.UR_DMU.n", int(len(_y)))
assert _ci[0] <= _m["acc"] <= _ci[1]
out.append("### T4b. 분할 방식별 비교 — UR-DMU, stride 8, seed 2025 (v2는 기존 v2 OOF 결과를 같은 코드로 재계산)\n")
out.append("pd = 선수 클러스터 단위 GroupKFold(FT 중복 6경기 제외, 주 분할), gkf = 매치 단위 GroupKFold(원 논문 방식), map = 맵 단위. "
           "v2와 직접 비교할 수 있는 것은 같은 gkf 분할뿐이며, v2는 시드 1개.\n")
out.append("| 버전 | 분할 | 클립 수 | Pooled Acc [95% CI] | Pooled FPR | Pooled ROC-AUC |")
out.append("|---|---|---:|---:|---:|---:|")
for lab, t in ((VL, "ft1_s8__pd__UR_DMU_seg16__seed2025"), (VL, "ft1_s8__gkf__UR_DMU_seg16__seed2025"), (VL, "ft1_s8__map__UR_DMU_seg16__seed2025")):
    r = RUNS[t]
    out.append(f"| {lab} | {t.split('__')[1]} | {r['n_clips']} | {pc(r['pooled']['acc'])} {ci(r['pooled_acc_ci'])} | {pc(r['pooled']['fpr'])} | {pc(r['pooled']['roc_auc'])} |")
if VARIANT != "v3":   # 2026-11-29: v3 (HUD-leak model) rows from results/, same code and splits
    _R3 = json.load(open(os.path.join(R3, "internal_v3_summary_rescored.json")))["runs"]
    for _sp in ("pd", "gkf", "map"):
        r = _R3[f"ft1_s8__{_sp}__UR_DMU_seg16__seed2025"]
        for k, v in (("acc", r["pooled"]["acc"]), ("acc_ci", r["pooled_acc_ci"]), ("fpr", r["pooled"]["fpr"]), ("roc", r["pooled"]["roc_auc"])):
            put(f"t4b.v3.{_sp}.{k}", v)
        out.append(f"| v3 (누출) | {_sp} | {r['n_clips']} | {pc(r['pooled']['acc'])} {ci(r['pooled_acc_ci'])} | {pc(r['pooled']['fpr'])} | {pc(r['pooled']['roc_auc'])} |")
out.append(f"| v2 | gkf | {len(_y)} | {pc(_m['acc'])} {ci(_ci)} | {pc(_m['fpr'])} | {pc(_m['roc_auc'])} |")
out.append("")

# T5 match level
out.append("### T5. 매치 단위 (운용 수준 평가) — 매치 점수 = 클립 점수 평균\n")
out.append("고정 0.50: 조정 없음. Rec@FPR: 통합(pooled) 테스트 매치 ROC에서 오탐률 5%·10%일 때의 재현율(클립 단위 Rec@FPR과 같은 방식). "
           "CI: FPR = Clopper–Pearson, AUC·Rec@FPR = 매치 층화 부트스트랩(B=5000).\n")
out.append("| 실행 | 매치 수 (정상/치트) | AUC [95% CI] | 0.50: Acc | 0.50: FP/정상 (FPR CI) | 0.50: FN/치트 | Rec@5%FPR [CI] | Rec@10%FPR [CI] |")
out.append("|---|---|---:|---:|---:|---:|---:|---:|")
mtags = [f"ft1_s8__pd__{h}__{s}" for h in HEADS for s in SEEDS] + \
        ["ft1_s8__gkf__UR_DMU_seg16__seed2025", "ft1_s8__map__UR_DMU_seg16__seed2025"] + [f"ft0_s8__pd__UR_DMU_seg16__{s}" for s in SEEDS]
for t in mtags:
    m = RUNS[t]["match_fixed05"]; rr = RUNS[t]["match_rec_at_fpr"]
    for k, v in (("auc", m["roc_auc"]), ("auc_ci", m["roc_auc_ci"]), ("acc05", m["acc"]), ("fp05", m["fp"]), ("fn05", m["fn"]),
                 ("rec5", rr["rec5"]), ("rec5_ci", rr["rec5_ci"]), ("rec10", rr["rec10"]), ("rec10_ci", rr["rec10_ci"]),
                 ("n_neg", m["n_neg"]), ("n_pos", m["n_pos"])):
        put(f"match.{t}.{k}", v)
    assert m["roc_auc_ci"][0] <= m["roc_auc"] <= m["roc_auc_ci"][1], t
    out.append(f"| {DISP[t.split('__')[2]]}, {real(t.split('__')[0])}·{t.split('__')[1]}·{t.split('__')[3][4:]} | {m['n_neg']}/{m['n_pos']} | {pc(m['roc_auc'])} {ci(m['roc_auc_ci'])} | {pc(m['acc'])} | "
               f"{m['fp']}/{m['n_neg']} {ci(m['fpr_cp'])} | {m['fn']}/{m['n_pos']} | {pc(rr['rec5'])} {ci(rr['rec5_ci'])} | {pc(rr['rec10'])} {ci(rr['rec10_ci'])} |")
out.append("")

out.append("주의: 정상 매치 137개에서 오탐률 5%는 약 7개 매치에 해당하여, Rec@5%FPR은 점수가 높은 소수의 정상 매치에 따라 크게 변한다(넓은 CI). 운용 지점은 0.50 고정과 Rec@10%FPR을 중심으로 읽는다.\n")

# T6 external
out.append("### T6. 외부 검증 — 프로 15R(음성) vs 치트 24R(양성), 5폴드 앙상블, 임계값 0.50, 스무딩 없음\n")
if VARIANT != "v3":
    out.append(f"모델: {VL} = 가림막 P 모델(h264 재인코딩 라운드), v3 = 누출이 있던 이전 모델(mp4v 라운드). **4초 클립 지표는 사전 등록 보조 지표**"
               "(이전 평가와의 비교용, 학습 단위와 길이가 다름); 경보 성능의 주 지표는 학습 단위 구간(T21).\n")
out.append((f"{VL} = ft1_s8 pd seed2025 체크포인트" if VARIANT == "v3" else f"체크포인트: {VL} = {real('ft1_s8')} pd seed2025")
           + ", v2 = 기존 debiased 체크포인트(같은 평가 코드). 4초 클립 = stride-8 창 15개. "
           "MIL = max 풀링, Direct MLP = mean 풀링. 라운드 점수 = 4초 클립 점수 평균, CI = 라운드 층화 부트스트랩(B=2000). "
           "'단일 폴드 평균' = 5개 폴드 모델 각각의 지표 평균.\n")
out.append("| 버전 | 헤드 | 프로 4s FPR | 프로 FP/시간 | 치트 4s 적중률 | 라운드 ROC [95% CI] | 시퀀스 ROC | 경보 라운드 프로/치트 | 단일폴드 평균: FPR / FP/시간 / 라운드 ROC |")
out.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
for ver, E in EXTS:
    for h in [h for h in HEADS if h in E["heads"]]:
        s = E["heads"][h]["summary"]["pro"]; e = s["ens"]; sf = s["single_fold_mean"]
        for k in ("neg_4s_fpr", "neg_4s_fp_per_hr", "pos_4s_hit", "round_roc", "seq_roc"):
            put(f"ext.{ver}.{h}.{k}", e[k])
        put(f"ext.{ver}.{h}.round_roc_ci", e["round_roc_ci95"])
        put(f"ext.{ver}.{h}.sf_fpr", sf["neg_4s_fpr"]); put(f"ext.{ver}.{h}.sf_fphr", sf["neg_4s_fp_per_hr"]); put(f"ext.{ver}.{h}.sf_round_roc", sf["round_roc"])
        out.append(f"| {ver} | {DISP[h]} | {pc(e['neg_4s_fpr'])} | {e['neg_4s_fp_per_hr']:.1f} | {pc(e['pos_4s_hit'])} | {pc(e['round_roc'])} {ci(e['round_roc_ci95'])} | "
                   f"{pc(e['seq_roc'])} | {e['neg_seq_alarm_rounds']}/{e['n_neg_rounds']} · {e['pos_seq_alarm_rounds']}/{e['n_pos_rounds']} | "
                   f"{pc(sf['neg_4s_fpr'])} / {sf['neg_4s_fp_per_hr']:.1f} / {pc(sf['round_roc'])} |")
out.append("")

# T7 post-hoc sensitivity: per-round pro FPR and leave-pro_r13-out (not in the analysis plan)
from sklearn.metrics import roc_auc_score  # noqa: E402
out.append("### T7. [추가 분석 — 사전 등록 항목 아님] 프로 라운드별 4s FPR과 pro_r13 제외 민감도 — 5폴드 앙상블\n")
pro_ids = sorted(r["id"] for r in E3["heads"]["UR_DMU_seg16"]["rows_ens"] if r["group"] == "pro")
out.append("| 버전 | 헤드 | " + " | ".join(i.replace("pro_", "") for i in pro_ids) + " | 전체 FPR | r13 제외 FPR | r13 제외 FP/시간 | r13 제외 라운드 ROC |")
out.append("|---|---|" + "---:|" * (len(pro_ids) + 4))
for ver, E in EXTS:
    for h in [h for h in HEADS if h in E["heads"]]:
        rows = {r["id"]: r for r in E["heads"][h]["rows_ens"]}
        cells = []
        for i in pro_ids:
            c = np.array(rows[i]["clips"]); cells.append(f"{100 * (c > 0.5).mean():.1f}")
        keep = [r for r in rows.values() if r["id"] != "pro_r13"]
        neg = [r for r in keep if r["group"] == "pro"]; pos = [r for r in keep if r["group"] == "cheat"]
        nc = np.concatenate([r["clips"] for r in neg]); allc = np.concatenate([rows[i]["clips"] for i in pro_ids])
        hrs = sum(r["dur_sec"] for r in neg) / 3600.0
        rr = roc_auc_score(np.r_[np.zeros(len(neg)), np.ones(len(pos))], [r["round_score"] for r in neg] + [r["round_score"] for r in pos])
        assert abs((allc > 0.5).mean() - NUM[f"ext.{ver}.{h}.neg_4s_fpr"]) < 1e-9
        put(f"posthoc.{ver}.{h}.fpr_ex13", float((nc > 0.5).mean())); put(f"posthoc.{ver}.{h}.fphr_ex13", float((nc > 0.5).sum() / hrs))
        put(f"posthoc.{ver}.{h}.round_roc_ex13", float(rr))
        out.append(f"| {ver} | {DISP[h]} | " + " | ".join(cells) + f" | {pc((allc > 0.5).mean())} | {pc((nc > 0.5).mean())} | {(nc > 0.5).sum() / hrs:.1f} | {pc(rr)} |")
out.append("")

# T8 post-hoc train-consistent pooling
R16 = S16["runs"]
out.append("### T8. [추가 분석 — 사전 등록 항목 아님] 학습과 같은 풀링 — 클립을 학습과 같은 16개 평균 구간으로 줄이고, "
           "MIL 헤드는 학습 손실과 같은 상위 2개 평균, Direct MLP는 평균\n")
out.append("같은 체크포인트(재학습 없음). '주' = 사전 고정(전체 창 최댓값/평균). 임계값 0.50.\n")
out.append("| 실행 | 주: Pooled Acc | 학습 풀링: Pooled Acc | 주: Pooled FPR | 학습 풀링: Pooled FPR | 주: Pooled ROC | 학습 풀링: Pooled ROC | 주: FM Rec@5%FPR | 학습 풀링: FM Rec@5%FPR |")
out.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
t8 = [f"ft1_s8__pd__{h}__seed2025" for h in HEADS] + [f"ft1_s{k}__pd__UR_DMU_seg16__seed2025" for k in (1, 2, 4, 16)] + ["ft0_s8__pd__UR_DMU_seg16__seed2025"]
for t in t8:
    a, b = RUNS[t], R16[t]
    for nm_, rr in (("main", a), ("seg16", b)):
        put(f"t8.{t}.{nm_}.acc", rr["pooled"]["acc"]); put(f"t8.{t}.{nm_}.fpr", rr["pooled"]["fpr"])
        put(f"t8.{t}.{nm_}.roc", rr["pooled"]["roc_auc"]); put(f"t8.{t}.{nm_}.rec5", float(np.mean(rr["fm_rec_at_5fpr"])))
    p = t.split("__")
    out.append(f"| {DISP[p[2]]}, {real(p[0])} | {pc(a['pooled']['acc'])} | {pc(b['pooled']['acc'])} | {pc(a['pooled']['fpr'])} | {pc(b['pooled']['fpr'])} | "
               f"{pc(a['pooled']['roc_auc'])} | {pc(b['pooled']['roc_auc'])} | {pc(np.mean(a['fm_rec_at_5fpr']))} | {pc(np.mean(b['fm_rec_at_5fpr']))} |")
out.append("")

# T9 before/after measurement fix
out.append("### T9. 측정 오류 수정 전후 — S5 float32 점수 vs S10 순위 점수 (같은 모델·같은 풀링)\n")
out.append("판정(Acc·FPR·Recall @0.50)은 모든 실행에서 동일(코드에서 assert). 바뀌는 것은 동점이 풀린 순위 지표뿐.\n")
out.append("| 실행 | 판정 변경 수 | 최대 logit | S5 동점 최대(1.0) 클립 수 | Pooled ROC: S5 → S10 | FM Rec@5%FPR: S5 → S10 | 폴드별 Rec@5%FPR (S10) |")
out.append("|---|---:|---:|---:|---:|---:|---|")
for t in sorted(S0["runs"]):
    rs = json.load(open(os.path.join(V3_DIR, "models", "heads", "runs_rescored", real(t) + ".json")))
    ties = sum(int(np.sum(np.array(f["test_scores_f32"]) >= 1.0)) for f in rs["folds"])
    a0, a1 = S0["runs"][t], RUNS[t]
    put(f"t9.{t}.dec", rs["rescore"]["decision_changes_at_0.5"]); put(f"t9.{t}.ties", ties)
    put(f"t9.{t}.roc0", a0["pooled"]["roc_auc"]); put(f"t9.{t}.rec5_0", float(np.mean(a0["fm_rec_at_5fpr"])))
    assert rs["rescore"]["decision_changes_at_0.5"] == 0, t
    p = t.split("__")
    out.append(f"| {DISP[p[2]]}, {real(p[0])}·{p[1]}·{p[3][4:]} | {rs['rescore']['decision_changes_at_0.5']} | {rs['rescore']['max_logit']:.1f} | {ties} | "
               f"{pc(a0['pooled']['roc_auc'])} → {pc(a1['pooled']['roc_auc'])} | {pc(np.mean(a0['fm_rec_at_5fpr']))} → {pc(np.mean(a1['fm_rec_at_5fpr']))} | "
               f"{', '.join(f'{100 * x:.1f}' for x in a1['fm_rec_at_5fpr'])} |")
out.append("")


def jload(fn, d=None):
    fp = os.path.join(R if d is None else d, fn)
    return json.load(open(fp, encoding="utf-8")) if os.path.exists(fp) else None


# T10 stride localization (R6 #4)
L10 = jload(f"stride_localization_{VARIANT}.json")
if L10:
    out.append("### T10. Stride별 직접 국소화 측정 — 주석된 치트 12라운드 + 프로 15라운드(전부 음성), UR-DMU 5폴드 앙상블, raw 점수 @0.50, 스무딩 없음\n")
    out.append("창 i는 프레임 [i·k, i·k+16)을 덮고 프레임 점수는 겹침 평균. 전부-양성 기준선과 라운드 내부 ROC 병기(Gate 2). 첫 줄은 v2 재현 검사(같은 코드, v2 체크포인트·특징).\n")
    out.append("| 조건 | GT | 12R pooled ROC | 12R PR-AUC | 12R tIoU @0.50 | 27R tIoU @0.50 | 27R F1 @0.50 | 라운드 내부 ROC 평균 (<50% 라운드) | 전부-양성 tIoU / F1 |")
    out.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    rows = [("v2 UR-DMU (재현 검사), stride 8", L10["v2_parity_stride8"])] + [(f"{VL} UR-DMU, stride {k}", L10["strides"][k]) for k in ("1", "2", "4", "8", "16")]
    for lab, d in rows:
        for g in ("A1", "Union"):
            e = d[g]; key = f"loc.{lab.split(',')[0].replace(' ', '_')}.{lab.split()[-1]}.{g}"
            for kk in ("pooled_roc_c12", "pooled_pr_c12", "tiou_12r_only", "tiou_27r_union", "f1_27r_union", "within_round_roc_mean", "within_round_lt50_count", "all_pos_baseline_tiou", "all_pos_baseline_f1"):
                put(f"{key}.{kk}", e[kk])
            out.append(f"| {lab} | {g} | {e['pooled_roc_c12']:.2f} | {e['pooled_pr_c12']:.2f} | {e['tiou_12r_only']:.2f} | {e['tiou_27r_union']:.2f} | {e['f1_27r_union']:.2f} | "
                       f"{e['within_round_roc_mean']:.2f} ({e['within_round_lt50_count']}/{e['within_round_roc_n']}) | {e['all_pos_baseline_tiou']:.2f} / {e['all_pos_baseline_f1']:.2f} |")
    out.append("")

# T11 calibration / PPV
C11 = jload(f"calibration_ppv_types_{VARIANT}.json")
if C11:
    C11["internal"] = alias(C11["internal"])
    out.append("### T11. 보정(calibration)과 가정 유병률에서의 PPV — pd 분할 OOF, 임계값 0.50\n")
    out.append("PPV(π) = TPR·π / (TPR·π + FPR·(1−π)). π는 **가정값**(데이터셋의 클래스 비율은 실제 유병률이 아님). CI = 매치 층화 부트스트랩(B=2000)의 TPR·FPR에서 계산.\n")
    out.append("| 헤드 | 시드 | Brier | ECE(10구간) | TPR | FPR | PPV @π=0.5% | PPV @1% | PPV @5% | PPV @10% |")
    out.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for h in HEADS:
        for sd in SEEDS:
            t = f"ft1_s8__pd__{h}__{sd}"
            if t not in C11["internal"]:
                continue
            c = C11["internal"][t]
            put(f"cal.{t}.brier", c["brier"]); put(f"cal.{t}.ece", c["ece_10bin"])
            cells = []
            for pi in ("0.005", "0.01", "0.05", "0.1"):
                put(f"cal.{t}.ppv{pi}", c["ppv"][pi]["point"]); put(f"cal.{t}.ppv{pi}_ci", c["ppv"][pi]["ci95"])
                cells.append(f"{pc(c['ppv'][pi]['point'])} {ci(c['ppv'][pi]['ci95'])}")
            out.append(f"| {DISP[h]} | {sd[4:]} | {c['brier']:.4f} | {c['ece_10bin']:.4f} | {pc(c['tpr_at_05'])} | {pc(c['fpr_at_05'])} | " + " | ".join(cells) + " |")
    out.append("")
    out.append(f"### T12. 외부 치트 24R의 치트 스타일별 결과 ({VL}, 5폴드 앙상블, 기술 통계 — 스타일당 라운드 수가 작음)\n")
    out.append("| 헤드 | 스타일 | 라운드 수 | 4초 클립 수 | 4초 클립 적중률 @0.50 | 평균 라운드 점수 |")
    out.append("|---|---|---:|---:|---:|---:|")
    for h in [h for h in HEADS if h in C11["external_by_style"]]:
        for st, v in C11["external_by_style"][h].items():
            put(f"style.{h}.{st}.hit", v["clip_hit_at_05"]); put(f"style.{h}.{st}.n", v["n_rounds"])
            out.append(f"| {DISP[h]} | {st} | {v['n_rounds']} | {v['n_clips']} | {pc(v['clip_hit_at_05'])} | {v['mean_round_score']:.3f} |")
    out.append("")

# T13 collection period
T13 = jload(f"temporal_confound_{VARIANT}.json")
if T13:
    T13["runs"] = alias(T13["runs"])
    put("temporal.month_only_auc", T13["month_only_auc"])
    out.append("### T13. 수집 시기(원본 파일 월) 교란 — 시간 분리 평가 대신 두 클래스가 모두 있는 달로 제한한 기존 OOF 성능\n")
    out.append("월별 클립 수: " + ", ".join(f"{k} {v}" for k, v in T13["month_table"].items()) +
               f". 월 정보만으로 얻는 클래스 AUC = {pc(T13['month_only_auc'])}%(교란의 크기). 두 클래스 공존 월: {', '.join(T13['months_with_both_classes'])}. "
               "주의: mtime은 녹화일이 아니라 처리일일 수 있음.\n")
    out.append("| 헤드 | 시드 | 전체: Acc | 전체: ROC | 공존 월: n | 공존 월: Acc [95% CI] | 공존 월: ROC [95% CI] | 공존 월: FPR |")
    out.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for h in HEADS:
        for sd in SEEDS:
            t = f"ft1_s8__pd__{h}__{sd}"
            if t not in T13["runs"]:
                continue
            a, b = T13["runs"][t]["full"], T13["runs"][t]["both_class_months"]
            put(f"temporal.{t}.acc", b["acc"]); put(f"temporal.{t}.roc", b["roc_auc"])
            out.append(f"| {DISP[h]} | {sd[4:]} | {pc(a['acc'])} | {pc(a['roc_auc'])} | {b['n']} | {pc(b['acc'])} {ci(b['acc_ci'])} | {pc(b['roc_auc'])} {ci(b['roc_ci'])} | {pc(b['fpr'])} |")
    out.append("")

# T14 confounders
C14 = jload(f"confounders_{VARIANT}.json")
if C14:
    out.append(f"### T14. HUD/UI 교란·시각 강건성 — 학습된 {VL} UR-DMU(HUD 마스킹 입력으로 학습)에 테스트 시점 변형 적용\n")
    _hud = "HUD 6영역" if VARIANT == "v3" else "가림막 P의 10개 상자(HUD 상자 8개 + 녹화 테두리 상자 2개)"
    out.append(f"trim = 클립 앞뒤 24프레임 제거(하이라이트 전환 근사), hudonly = {_hud}만 남김, sbonly = 상단 스코어보드만 남김, lowres360 = 360p 축소, jpeg25 = JPEG 품질 25. ROC CI = 매치 층화 부트스트랩(B=1000).\n")
    out.append("| 시드 | 변형 | Acc | FPR | Recall | ROC [95% CI] |")
    out.append("|---|---|---:|---:|---:|---:|")
    for sd, d in C14["seeds"].items():
        for mode in C14["modes"]:
            e = d[mode]; put(f"conf.{sd}.{mode}.acc", e["acc"]); put(f"conf.{sd}.{mode}.roc", e["roc_auc"]); put(f"conf.{sd}.{mode}.fpr", e["fpr"])
            out.append(f"| {sd} | {mode} | {pc(e['acc'])} | {pc(e['fpr'])} | {pc(e['rec'])} | {pc(e['roc_auc'])} {ci(e['roc_ci'])} |")
        if "clean_vs_s5" in d:
            put(f"conf.{sd}.flips", d["clean_vs_s5"]["decision_flips"])
    info = [t for t in RUNS if t.startswith(("ft1hudonly_s8__", "ft1sbonly_s8__"))]
    if info:
        out.append("\n**정보량 검사 — HUD 영역만(또는 스코어보드만) 남긴 입력으로 헤드를 새로 학습** (같은 pd 분할·선택 규칙, seed 2025)\n")
        out.append("| 입력 " + HDR); out.append(SEP)
        for t in sorted(info):
            out.append(f"| {real(t.split('__')[0])} | {run_row(t)} |")
    out.append("")

# T15 timing
T15 = jload(f"timing_{VARIANT}.json")
if T15:
    hw = T15["hardware"]
    out.append("### T15. 전체 과정(end-to-end) 처리 시간 — 10초 클립(300프레임, 1080p30)당, 중앙값 [IQR]\n")
    out.append(f"하드웨어: GPU {hw['gpu']}, CPU {hw['cpu']} ({hw['cpu_threads']} threads), torch {hw['torch']}, CUDA {hw['cuda']}. fp32, 배치 16. "
               "CPU stride 1·2·4는 측정하지 않음(외삽하지 않음).\n")
    out.append("| 장치 | stride | 창 수 | 디코딩 | 리사이즈 | 전처리 | I3D | UR-DMU 헤드 | 전체 | 실시간 배수 |")
    out.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for dv in ("gpu", "cpu"):
        for st, v in T15[dv].items():
            if not v:
                out.append(f"| {dv} | {st} | — | — | — | — | — | — | 미측정 | — |"); continue
            f_ = lambda k: f"{v[k]['median_s']:.3f} [{v[k]['q1']:.3f}, {v[k]['q3']:.3f}]"
            put(f"time.{dv}.{st}.e2e", v["end_to_end_UR_DMU"]["median_s"]); put(f"time.{dv}.{st}.rt", v["realtime_factor"])
            out.append(f"| {dv} | {st} | {v['n_windows']} | {f_('decode')} | {f_('resize')} | {f_('prep')} | {f_('i3d')} | {f_('head_UR_DMU_seg16')} | "
                       f"{f_('end_to_end_UR_DMU')} | ×{v['realtime_factor']:.1f} |")
    out.append("")

# T16 inter-rater agreement (existing two-annotator study, rev_step18)
fp16 = os.path.join(V3_DIR, "..", "revision_results", "exp18_interrater_kappa_and_loc.json")
if os.path.exists(fp16):
    K = json.load(open(fp16, encoding="utf-8"))["inter_rater_agreement"]
    out.append("### T16. 국소화 주석의 주석자 간 일치도 — 주석자 2명(비전문가), 치트 12라운드, 블라인드 독립 주석 (rev_step18 결과)\n")
    out.append("| 범위 | 프레임 수 | A1 양성 | A2 양성 | 둘 다 양성 | A1만 | A2만 | 일치율 | 프레임 IoU | Cohen's κ | PABAK |")
    out.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k in [k for k in K if k.startswith(("global", "spinbot", "wallhack"))]:
        e = K[k]; put(f"kappa.{k}", e["cohen_kappa"])
        out.append(f"| {k} | {e['n_frames']} | {e['a1_pos_frames']} | {e['a2_pos_frames']} | {e['both_pos_frames']} | {e['a1_only_frames']} | {e['a2_only_frames']} | "
                   f"{e['pct_agreement']:.2f} | {e['frame_iou_pct']:.2f} | {e['cohen_kappa']:.4f} | {e['pabak']:.4f} |")
    out.append("")

# T17 label-noise audit
A17P = jload(f"label_audit_{VARIANT}.json") if VARIANT != "v3" else None   # 2026-11-29: P analysis (s17 --variant p)
if A17P:
    A = A17P; c, n = A["by_label"]["cheat"], A["by_label"]["normal"]
    for k in ("kappa_YNU", "kappa_YNU_ci", "kappa_Y_vs_notY", "kappa_Y_vs_notY_ci", "pabak_YNU", "pabak_Y_vs_notY", "raw_agreement_YNU",
              "cheat_evidence_both_Y_P_model_hit_rate", "cheat_evidence_both_Y_n", "cheat_no_evidence_both_N_P_model_hit_rate", "cheat_no_evidence_both_N_n"):
        put(f"audit.{k}", A[k])
    for lab, v in A["by_label"].items():
        for k in ("n", "both_Y", "any_Y", "both_Y_rate", "any_Y_rate"):
            put(f"audit.{lab}.{k}", v[k])
        for a in ("A1", "A2"):
            put(f"audit.{lab}.{a}_Y", v[a]["Y"])
    out.append(f"### T17. 라벨 노이즈 표본 감사 — 치트 {c['n']}클립(매치당 1개) + 정상 {n['n']}클립, 라벨·점수 블라인드, 비전문 주석자 2명(둘 다 정상 클래스 녹화 참여자, 알아본 클립 없었다는 자기 보고) (해석 규칙은 주석자 2 결과 열람 전 고정)\n")
    kci = lambda v: f"[{v[0]:.3f}, {v[1]:.3f}]"   # kappa is not a percentage
    out.append(f"Y/N/U 3범주 Cohen's κ = {A['kappa_YNU']:.3f} {kci(A['kappa_YNU_ci'])} (Landis–Koch: {A['landis_koch_band_YNU']}), "
               f"Y vs 아님 κ = {A['kappa_Y_vs_notY']:.3f} {kci(A['kappa_Y_vs_notY_ci'])}, PABAK {A['pabak_YNU']:.3f} / {A['pabak_Y_vs_notY']:.3f}, "
               f"원 일치율 {pc(A['raw_agreement_YNU'])}%. CI = 클립 부트스트랩(B={A['B']}, 매치당 1클립). 합의(재주석) 절차 없음.\n")
    out.append("| 라벨 | n | 두 주석자 모두 Y (하한) | 한 명 이상 Y (상한) | A1 Y/N/U | A2 Y/N/U |")
    out.append("|---|---:|---:|---:|---:|---:|")
    for lab, v in A["by_label"].items():
        out.append(f"| {lab} | {v['n']} | {v['both_Y']} ({pc(v['both_Y_rate'])}%) | {v['any_Y']} ({pc(v['any_Y_rate'])}%) | "
                   f"{v['A1']['Y']}/{v['A1']['N']}/{v['A1']['U']} | {v['A2']['Y']}/{v['A2']['N']}/{v['A2']['U']} |")
    out.append("")
    out.append(f"P UR-DMU 적중률(시드 3개 평균 OOF 확률 > 0.5, 치트 클립): 두 주석자 모두 Y {pc(A['cheat_evidence_both_Y_P_model_hit_rate'])}% "
               f"(n={A['cheat_evidence_both_Y_n']}), 두 주석자 모두 N {pc(A['cheat_no_evidence_both_N_P_model_hit_rate'])}% (n={A['cheat_no_evidence_both_N_n']}). 기술 통계(검정 아님).\n")
A17 = jload("label_audit_v3.json", R3) if not A17P else None   # v3 report: unchanged behaviour
if A17:
    put("audit.kappa", A17["kappa_YNU"])
    out.append("### T17. 라벨 노이즈 표본 감사 — 치트 100클립(매치당 1개) + 정상 50클립, 라벨·점수 블라인드, 주석자 2명\n")
    out.append(f"Y/N/U 3범주 Cohen's κ = {A17['kappa_YNU']:.3f}.\n")
    out.append("| 라벨 | n | 두 주석자 모두 Y | 한 명 이상 Y | A1 Y/N/U | A2 Y/N/U |")
    out.append("|---|---:|---:|---:|---:|---:|")
    for lab, v in A17["by_label"].items():
        put(f"audit.{lab}.both_Y", v["both_Y"]); put(f"audit.{lab}.n", v["n"])
        out.append(f"| {lab} | {v['n']} | {v['both_Y']} | {v['any_Y']} | {v['A1']['Y']}/{v['A1']['N']}/{v['A1']['U']} | {v['A2']['Y']}/{v['A2']['N']}/{v['A2']['U']} |")
    out.append("")

# T18 Exp 19
VERS = ([(VARIANT, R)] if VARIANT != "v3" else []) + [("v3", R3), ("v2", R3)]
for ver, _d in VERS:
    X = jload(f"exp19_{ver}.json", _d)
    if not X:
        continue
    out.append(f"### T18-{ver}. Exp 19 같은 매치 대조군 — 치트 라운드 vs 같은 매치 비제재 선수 라운드 (사전 등록, {ver})\n")
    out.append("| 헤드 | 치트/대조 라운드 | 라운드 ROC 앙상블 [95% CI] | 라운드 ROC 단일폴드 평균 | 같은 라운드 쌍: 치트>대조 (부호검정 p) | 대조 4초 FPR | 대조 FP/시간 | 프로 4초 FPR | SeqMean>0.5 치트·대조 | 제재 선수 순위 (매치별) |")
    out.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for h, d in X["heads"].items():
        pr = d["primary"]; pa = d["pairs_all"]
        put(f"exp19.{ver}.{h}.roc", pr["ens_round_roc"]); put(f"exp19.{ver}.{h}.roc_ci", pr["ens_round_roc_ci95"]); put(f"exp19.{ver}.{h}.ctrl_fpr", d["ctrl_fpr"]["clip_fpr"])
        ranks = "; ".join(f"{m.split('_')[0]} {v['sanctioned_rank']}/{v['n_players']}" for m, v in d["player_rank"].items())
        sp = d["seq_alarm_rounds"]
        out.append(f"| {DISP.get(h, h)} | {d['n_cheat_rounds']}/{d['n_ctrl_rounds']} | {pc(pr['ens_round_roc'])} {ci(pr['ens_round_roc_ci95'])} | {pc(pr['single_fold_mean_round_roc'])} | "
                   f"{pa['cheat_higher']}/{pa['n_pairs']} (p={pexact(pa['sign_test_p'])}) | {pc(d['ctrl_fpr']['clip_fpr'])} | {d['ctrl_fpr']['fp_per_hr']:.1f} | {pc(d['pro_reference']['ens_clip_fpr'])} | "
                   f"{sp['cheat']['seqmean_gt05']}/{sp['cheat']['n']} · {sp['ctrl']['seqmean_gt05']}/{sp['ctrl']['n']} | {ranks} |")
    out.append("")
    out.append("| 헤드 | 대조 역할 | 라운드 수 | 라운드 ROC (vs 치트) | 4초 FPR | 같은 라운드 쌍 치트>대조 |")
    out.append("|---|---|---:|---:|---:|---:|")
    for h, d in X["heads"].items():
        for role, v in d["by_role"].items():
            out.append(f"| {DISP.get(h, h)} | {role} | {v['n_rounds']} | {pc(v['round_roc_vs_cheat'])} | {pc(v['fpr']['clip_fpr'])} | {v['pairs']['cheat_higher']}/{v['pairs']['n_pairs']} |")
    out.append("")

# T19 UR-DMU number of training segments (s20; official UR-DMU uses 32 (options default) / 200 (experiments))
seg_tags = [f"ft1_s8__pd__UR_DMU_seg{n}__seed2025" for n in (16, 32, 200)]
if all(t in RUNS for t in seg_tags):
    out.append("### T19. UR-DMU 학습 구간 수 — 16(기본) vs 공식 설정 32·200, pd·stride 8·seed 2025\n")
    out.append("구간 수만 다르고 나머지(학습률·스텝·배치·메모리·선택 규칙·평가 풀링)는 같다. 내부 클립 중앙값은 stride-8 창 26개라 200구간은 창을 반복한다.\n")
    out.append("| 구간 수 " + HDR)
    out.append(SEP)
    for t in seg_tags:
        out.append(f"| {t.split('__')[2].replace('UR_DMU_seg', '')} | {run_row(t)} |")
    out.append("")

# T20 checkpoint-selection sensitivity (s21 / s21b)
SEL = jload(f"selection_sensitivity_{VARIANT}.json")
if SEL:
    SEL = alias(SEL)
    out.append("### T20. 체크포인트 선택 기준 민감도 — UR-DMU, pd·stride 8, 같은 학습 궤적에서 세 기준으로 저장\n")
    out.append("검증 Acc = 사전 등록 규칙(재학습 결과가 기존 주 결과와 15개 폴드 모두 같은 스텝·같은 점수로 재현됨), 검증 ROC = 포화 없는 순위 점수의 ROC-AUC, "
               "마지막 = 3000스텝. 테스트 데이터는 선택에 쓰지 않음.\n")
    out.append("| 선택 기준 | 시드 | 선택 스텝(폴드 0–4) | Pooled Acc [95% CI] | Pooled FPR | Pooled ROC | FM Rec@5%FPR | 매치 Acc@0.50 |")
    out.append("|---|---|---|---:|---:|---:|---:|---:|")
    lab = {"UR_DMU_selAcc": "검증 Acc (사전 등록)", "UR_DMU_selROC": "검증 ROC", "UR_DMU_selLast": "마지막 스텝"}
    for h in lab:
        for sd in SEEDS:
            t = f"ft1_s8__pd__{h}__{sd}"; o = SEL[t]
            if h == "UR_DMU_selAcc":  # reproduction check against the primary run
                ref = SEL[f"ft1_s8__pd__UR_DMU_seg16__{sd}"]
                assert o["best_steps"] == ref["best_steps"] and abs(o["pooled"]["acc"] - ref["pooled"]["acc"]) < 1e-12, t
            for k, v in (("acc", o["pooled"]["acc"]), ("fpr", o["pooled"]["fpr"]), ("roc", o["pooled"]["roc_auc"]), ("rec5", o["fm_rec_at_5fpr"]), ("macc", o["match_acc05"])):
                put(f"sel.{t}.{k}", v)
            out.append(f"| {lab[h]} | {sd[4:]} | {o['best_steps']} | {pc(o['pooled']['acc'])} {ci(o['pooled_acc_ci'])} | {pc(o['pooled']['fpr'])} | "
                       f"{pc(o['pooled']['roc_auc'])} | {pc(o['fm_rec_at_5fpr'])} | {pc(o['match_acc05'])} |")
    out.append("")
    out.append("| 선택 기준 | 3시드 평균 Acc | 3시드 평균 ROC | 3시드 평균 FM Rec@5%FPR |")
    out.append("|---|---:|---:|---:|")
    for h in lab:
        a_ = float(np.mean([SEL[f"ft1_s8__pd__{h}__{sd}"]["pooled"]["acc"] for sd in SEEDS]))
        r_ = float(np.mean([SEL[f"ft1_s8__pd__{h}__{sd}"]["pooled"]["roc_auc"] for sd in SEEDS]))
        k_ = float(np.mean([SEL[f"ft1_s8__pd__{h}__{sd}"]["fm_rec_at_5fpr"] for sd in SEEDS]))
        put(f"sel.{h}.mean_acc", a_); put(f"sel.{h}.mean_roc", r_); put(f"sel.{h}.mean_rec5", k_)
        out.append(f"| {lab[h]} | {pc(a_)} | {pc(r_)} | {pc(k_)} |")
    out.append("")

# T21 external + same-match control in the training unit (s19)
for ver, _d in VERS:
    U = jload(f"unit_eval_{ver}.json", _d); X = jload(f"exp19_unit_{ver}.json", _d)
    if not (U and X):
        continue
    out.append(f"### T21-{ver}. 학습 단위 외부 평가와 Exp 19 — 연속 라운드를 stride-8 창 26개(내부 클립 중앙값) 단위로 나누어 학습과 같은 풀링으로 채점 ({ver})\n")
    out.append("라운드 점수 = 구간 점수 평균, 5폴드 앙상블, CI = 라운드 층화 부트스트랩. 경보율: 각 폴드 모델의 내부 검증 정상 클립(같은 단위) 오탐률 5% 지점을 임계값으로 쓴 구간 경보 비율의 폴드 평균"
               + (" (v2는 같은 단위의 검증 점수가 없어 0.50만)" if ver == "v2" else "") + ".\n")
    out.append("| 헤드 | 라운드 ROC vs 프로 [95% CI] | 라운드 ROC vs 같은 경기 대조 [95% CI] | 단일 폴드 평균 vs 대조 | 대조 구간 경보 @0.50 | 경보율 @검증 FPR 5%: 대조 / 프로 / 치트 | 같은 라운드 쌍 치트>대조 | 제재 선수 순위 |")
    out.append("|---|---:|---:|---:|---:|---:|---:|---|")
    for h, d in U["heads"].items():
        sp, sc = d["summary_vs_pro"], d["summary_vs_ctrl"]; x = X["heads"][h]; pa = x["pairs_all"]
        for k, v in (("roc_pro", sp["round_roc"]), ("roc_ctrl", sc["round_roc"]), ("roc_ctrl_ci", sc["round_roc_ci95"]), ("ctrl_alarm05", sc["neg_4s_fpr"])):
            put(f"unit.{ver}.{h}.{k}", v)
        al = d["alarms_single_fold_mean"]
        alt = "—"
        if al:
            f5 = al["fpr5"]; alt = f"{pc(f5['ctrl_chunk_alarm_rate'])} / {pc(f5['pro_chunk_alarm_rate'])} / {pc(f5['cheat_chunk_alarm_rate'])}"
            put(f"unit.{ver}.{h}.alarm5_ctrl", f5["ctrl_chunk_alarm_rate"]); put(f"unit.{ver}.{h}.alarm5_pro", f5["pro_chunk_alarm_rate"]); put(f"unit.{ver}.{h}.alarm5_cheat", f5["cheat_chunk_alarm_rate"])
        ranks = "; ".join(f"{m.split('_')[0]} {v['sanctioned_rank']}/{v['n_players']}" for m, v in x["player_rank"].items())
        put(f"unit.{ver}.{h}.roc_pro_ci", sp["round_roc_ci95"]); put(f"unit.{ver}.{h}.roc_ctrl_sf", d["single_fold_mean_round_roc_vs_ctrl"])
        put(f"unit.{ver}.{h}.pairs_win", pa["cheat_higher"]); put(f"unit.{ver}.{h}.pairs_n", pa["n_pairs"]); put(f"unit.{ver}.{h}.pairs_p", pa["sign_test_p"])
        put(f"unit.{ver}.{h}.rank_max", max(v["sanctioned_rank"] for v in x["player_rank"].values()))
        for role, v in x["by_role"].items():
            put(f"unit.{ver}.{h}.role.{role}.roc", v["round_roc_vs_cheat"])
        out.append(f"| {DISP.get(h, h)} | {pc(sp['round_roc'])} {ci(sp['round_roc_ci95'])} | {pc(sc['round_roc'])} {ci(sc['round_roc_ci95'])} | {pc(d['single_fold_mean_round_roc_vs_ctrl'])} | "
                   f"{pc(sc['neg_4s_fpr'])} | {alt} | {pa['cheat_higher']}/{pa['n_pairs']} (p={pexact(pa['sign_test_p'])}) | {ranks} |")
    out.append("")

exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "s9p_extra_tables.py"), encoding="utf-8").read())   # P-era tables (T22-T26)
os.makedirs(OUTD, exist_ok=True)
open(os.path.join(OUTD, f"report_{VARIANT}_tables.md"), "w", encoding="utf-8").write("\n".join(out))
json.dump(NUM, open(os.path.join(OUTD, f"report_{VARIANT}_numbers.json"), "w"), indent=1)
print("\n".join(out))
print("\nnumbers:", len(NUM))
