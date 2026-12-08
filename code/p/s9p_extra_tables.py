# S9p extra tables (exec'd at the end of s9p_report_tables.py; uses its namespace: out, put, pc, ci, pv, pexact, jload,
# R, R3, VARIANT, VL, VERS, DISP, SEEDS, np, os). Each table appears only when its result file exists.

# T22 Exp 19 dependence-aware statistics (s11 additions, 2026-11-28)
for ver, _d in VERS:
    X = jload(f"exp19_{ver}.json", _d)
    if not X or not any("within_round_perm" in d for d in X["heads"].values()):
        continue
    out.append(f"### T22-{ver}. Exp 19 의존성 고려 통계 — 같은 라운드 쌍(라운드 평균), 매치 내 라운드 군집 부트스트랩, 라운드 내 순열검정 ({ver})\n")
    out.append("쌍 = 치트 라운드 vs 같은 라운드 대조 선수 점수 평균(24쌍). 군집 CI = 매치 안에서 라운드 단위로 재표집(B=2000). "
               "라운드 내 순열 = 각 라운드 안에서 치트/대조 라벨을 섞음(B=10000), p = (count+1)/(B+1).\n")
    out.append("| 헤드 | 라운드 ROC [군집 CI] | 쌍(라운드 평균): 치트>대조 (부호검정 p) | 매치별 쌍 | 라운드 내 AUC 평균 | 순열 p (단측) |")
    out.append("|---|---:|---:|---|---:|---:|")
    for h, d in X["heads"].items():
        if "within_round_perm" not in d:
            continue
        pm, wr, cc = d["pairs_round_mean"], d["within_round_perm"], d["round_roc_cluster_boot_ci95"]
        roc = d["primary"]["ens_round_roc"]
        put(f"exp19dep.{ver}.{h}.roc", roc); put(f"exp19dep.{ver}.{h}.roc_cluster_ci", cc)
        put(f"exp19dep.{ver}.{h}.pairs_win", pm["cheat_higher"]); put(f"exp19dep.{ver}.{h}.pairs_n", pm["n_pairs"]); put(f"exp19dep.{ver}.{h}.pairs_p", pm["sign_test_p"])
        put(f"exp19dep.{ver}.{h}.within_auc", wr["mean_within_round_auc"]); put(f"exp19dep.{ver}.{h}.perm_p", wr["p_one_sided"])
        bym = "; ".join(f"{m.split('_')[0]} {v['cheat_higher']}/{v['n_pairs']}" for m, v in pm["by_match"].items())
        out.append(f"| {DISP.get(h, h)} | {pc(roc)} {ci(cc)} | {pm['cheat_higher']}/{pm['n_pairs']} (p={pexact(pm['sign_test_p'])}) | {bym} | "
                   f"{pc(wr['mean_within_round_auc'])} | {pv(wr['p_one_sided'], wr['B'])} |")
    out.append("")

# T23 Exp 20 highlight control (s33)
X = jload(f"exp20_{VARIANT}.json")
if X:
    out.append(f"### T23. Exp 20 하이라이트 대조 — 제재 선수(S) vs 같은 매치 대조 선수(C1–C3) 하이라이트 클립 ({VL}, 5폴드 앙상블, seed 2025)\n")
    out.append(f"클립 {X['n_clips']}개(S {X['n_S']}, 대조 {X['n_ctrl']}). CI = 8개 선수-매치 안에서 클립 재표집(B={X['B']}) → 이 8명에 조건부인 불확실성. "
               "평가 풀링 = 사전 등록 주 풀링(MIL 최댓값 / MLP 평균), 학습 풀링 = 16구간(MIL 상위 2개 / MLP 평균, Exp 19 구간과 같은 방식). "
               "같은 방식 비교 규칙(사전 기록): 학습 풀링 클립 ROC가 Exp 19 구간 ROC의 CI 상한보다 높으면 (a) 지지.\n")
    out.append("| 헤드 | 클립 ROC 평가 풀링 [CI] | 클립 ROC 학습 풀링 [CI] | 역할별 ROC C1/C2/C3 | 사망 장면 제외 ROC (n) | 대조 FPR@0.50 | S 재현율@0.50 | 제재 선수 순위 M1/M2 | Exp 19 구간 ROC [CI] | 규칙 (a) |")
    out.append("|---|---:|---:|---|---:|---:|---:|---|---:|---|")
    for h, d in X["heads"].items():
        e, t, x19, lr = d["eval_pool"], d["train_pool"], d["exp19_chunks_train_pool"], d["like_for_like_rule"]
        for k, v in (("roc", e["clip_roc"]), ("roc_ci", e["clip_roc_ci95_within_player_match"]), ("roc_train", t["clip_roc"]),
                     ("roc_train_ci", t["clip_roc_ci95_within_player_match"]), ("ctrl_fpr05", e["ctrl_clip_fpr_at_0.5"]),
                     ("s_rec05", e["S_clip_recall_at_0.5"]), ("nodeath_roc", e["no_death_clips_roc"]), ("exp19_chunk_roc", x19["chunk_roc"]),
                     ("exp19_chunk_ci", x19["chunk_roc_ci95_round_cluster"]), ("rule_a", lr["supports_a"])):
            put(f"exp20.{h}.{k}", v)
        for mm, rk in e["sanctioned_rank_per_match"].items():
            put(f"exp20.{h}.rank.{mm}", rk)
        br = " / ".join(pc(e["by_role_roc"][r]) for r in ("C1", "C2", "C3"))
        rk = " / ".join(f"{e['sanctioned_rank_per_match'][m]}/4" for m in ("M1", "M2"))
        out.append(f"| {DISP.get(h, h)} | {pc(e['clip_roc'])} {ci(e['clip_roc_ci95_within_player_match'])} | {pc(t['clip_roc'])} {ci(t['clip_roc_ci95_within_player_match'])} | {br} | "
                   f"{pc(e['no_death_clips_roc'])} ({e['n_no_death']}) | {pc(e['ctrl_clip_fpr_at_0.5'])} | {pc(e['S_clip_recall_at_0.5'])} | {rk} | "
                   f"{pc(x19['chunk_roc'])} {ci(x19['chunk_roc_ci95_round_cluster'])} | {'지지' if lr['supports_a'] else '지지 안 됨'} |")
    out.append("")
    out.append("| 헤드 | 선수-매치 평균 점수 (평가 풀링) |")
    out.append("|---|---|")
    for h, d in X["heads"].items():
        pmn = d["eval_pool"]["player_match_mean"]
        out.append(f"| {DISP.get(h, h)} | " + ", ".join(f"{k} {v:.3f}" for k, v in sorted(pmn.items())) + " |")
    out.append("")

# T24 weak-block reliance (s31): all weak blocks and the HUD-adjacent subset, per seed
WB = []
for sub in ("all", "hud"):
    for sd in (2025, 2026, 2027):
        fn = f"weak_block_reliance_p{'' if sub == 'all' else '_hud'}{'' if sd == 2025 else f'_seed{sd}'}.json"
        w = jload(fn) if VARIANT == "p" else None
        if w and "excess_drop_acc_point" in w:
            WB.append((sub, sd, w))
if WB:
    out.append("### T24. 남은 약한 블록 의존 검사 — 가림막 P 위에 정적 블록 AUC ≥ 0.60인 8×8 블록을 테스트 시점에 추가로 가림, 같은 수·같은 행의 대조 블록과 비교 (UR-DMU)\n")
    out.append("초과 하락 = (clean − 약한 블록 가림) − (clean − 대조 블록 가림); 점추정 = 전체 표본, CI = 매치 층화 부트스트랩(B=1000). "
               "사전 규칙: 전체에서 의존이면 HUD 인접(가림막 상자 8px 이내) 부분만 재검사, HUD 인접 의존(CI 하한 ≥ 2%p)일 때만 가림막 변경. 나머지는 게임 화면(손에 든 총 영역)으로 보고.\n")
    out.append("| 블록 | 시드 | 블록 수 | clean Acc / ROC | 약한 블록 가림 Acc / ROC | 대조 가림 Acc / ROC | 초과 하락 Acc (pp) [CI] | 초과 하락 ROC (pp) [CI] | 의존 (Acc 또는 ROC의 CI 하한 > 0) |")
    out.append("|---|---|---:|---:|---:|---:|---:|---:|---|")
    for sub, sd, w in WB:
        m = w["metrics"]; key = f"weak.{sub}.{sd}"
        for k in ("excess_drop_acc_point", "excess_drop_roc_point", "excess_drop_acc_ci", "excess_drop_roc_ci", "relies_on_weak_blocks"):
            put(f"{key}.{k}", w[k])
        ca, cr = w["excess_drop_acc_ci"], w["excess_drop_roc_ci"]
        out.append(f"| {'전체' if sub == 'all' else 'HUD 인접'} | {sd} | {len(w['weak_blocks'])} | {pc(m['clean']['acc'])} / {pc(m['clean']['roc_auc'])} | "
                   f"{pc(m['weak']['acc'])} / {pc(m['weak']['roc_auc'])} | {pc(m['weakctrl']['acc'])} / {pc(m['weakctrl']['roc_auc'])} | "
                   f"{100 * w['excess_drop_acc_point']:+.2f} [{100 * ca[0]:+.2f}, {100 * ca[1]:+.2f}] | {100 * w['excess_drop_roc_point']:+.2f} [{100 * cr[0]:+.2f}, {100 * cr[1]:+.2f}] | "
                   f"{'예' if w['relies_on_weak_blocks'] else '아니오'} |")
    out.append("")

# T25 encoding comparison (s35)
X = jload(f"codec_compare_{VARIANT}.json")
if X:
    out.append(f"### T25. 평가 라운드 인코딩 비교 — 같은 프레임, h264(재인코딩, 내부 클립과 같은 사양) vs mp4v(이전 정리 파일), {VL} 모델, 학습 단위 구간, 5폴드 앙상블 seed 2025 (설명용)\n")
    out.append("| 헤드 | 구간 점수 상관 | 평균 |차이| | 0.50 판정 일치 | 대조 경보@0.50 h264 / mp4v | 치트 경보@0.50 h264 / mp4v | 라운드 ROC vs 대조 h264 / mp4v | 라운드 ROC vs 프로 h264 / mp4v |")
    out.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for h, d in X["heads"].items():
        a, b = d["by_encoding"]["h264"], d["by_encoding"]["mp4v"]
        for k, v in (("r", d["chunk_pearson"]), ("mad", d["chunk_mean_abs_diff"]), ("agree", d["chunk_decision_agreement_at_0.5"]),
                     ("ctrl_alarm_h264", a["ctrl_chunk_alarm_at_0.5"]), ("ctrl_alarm_mp4v", b["ctrl_chunk_alarm_at_0.5"])):
            put(f"codec.{h}.{k}", v)
        out.append(f"| {DISP.get(h, h)} | {d['chunk_pearson']:.3f} | {d['chunk_mean_abs_diff']:.3f} | {pc(d['chunk_decision_agreement_at_0.5'])} | "
                   f"{pc(a['ctrl_chunk_alarm_at_0.5'])} / {pc(b['ctrl_chunk_alarm_at_0.5'])} | {pc(a['cheat_chunk_alarm_at_0.5'])} / {pc(b['cheat_chunk_alarm_at_0.5'])} | "
                   f"{pc(a['round_roc_cheat_vs_ctrl'])} / {pc(b['round_roc_cheat_vs_ctrl'])} | {pc(a['round_roc_cheat_vs_pro'])} / {pc(b['round_roc_cheat_vs_pro'])} |")
    out.append("")

# T26 Gate 2 CI check (s34)
X = jload("ci_check.json")
if X:
    nck = sum(v["checked"] for v in X["files"].values()); nun = sum(len(v["unmatched"]) for v in X["files"].values())
    put("cicheck.checked", nck); put("cicheck.violations", X["n_violations"]); put("cicheck.unmatched", nun)
    out.append(f"### T26. Gate 2 신뢰구간 검사 — 결과 파일의 모든 95% CI가 점추정을 포함하는지 (s34)\n")
    out.append(f"검사 {nck}개, 위반 {X['n_violations']}개, 점추정을 찾지 못한 CI {nun}개.\n")
