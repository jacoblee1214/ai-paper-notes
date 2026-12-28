"""Base Models Know How to Reason, Thinking Models Learn When (arXiv:2510.07364) 재계산.

저자 공개 결과(data/artifacts/, 커밋 e9fd2d9)와 논문 표의 인쇄값만 쓴다. 모델·API 호출, 난수 표집 없음.
실행: python3 analysis/base_thinking_checks.py  (저장소 폴더 어디서든, data/가 있으면 전체, 없으면 인쇄값만)
"""
import json, math, itertools, os
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "artifacts"
OUT = HERE / "base_thinking_checks_results.json"

# 표 1 인쇄값: (base, hybrid, think, rec) x (GSM8K, MATH500, Hendrycks)
T1 = {
 "r1-math1.5b": ("SFT", [(74.0,73.5,90.8,-3.0),(66.5,68.1,93.4,5.7),(71.7,69.8,94.1,-8.5)]),
 "r1-llama8b":  ("SFT", [(45.6,44.0,94.3,-3.4),(32.3,33.1,94.0,1.2),(30.2,26.6,95.8,-5.5)]),
 "r1-14b":      ("SFT", [(77.3,81.7,97.2,22.2),(63.4,69.5,97.0,18.3),(67.7,72.2,97.1,15.4)]),
 "r1-32b":      ("SFT", [(69.4,78.4,97.6,31.8),(61.0,66.4,97.5,14.8),(65.7,69.7,97.5,12.5)]),
 "orz-0.5b":    ("RL",  [(25.0,43.2,47.0,83.0),(27.3,36.2,36.6,95.3),(28.8,39.2,38.5,107.4)]),
 "orz-1.5b":    ("RL",  [(51.9,68.1,74.7,71.3),(39.1,55.2,58.6,82.7),(39.0,60.3,63.1,88.3)]),
 "orz-7b":      ("RL",  [(71.5,90.7,93.4,87.8),(63.9,75.7,87.6,49.7),(66.9,77.7,89.0,49.1)]),
 "orz-32b":     ("RL",  [(69.5,95.5,97.2,93.6),(61.1,81.8,95.8,59.8),(65.7,80.6,95.9,49.2)]),
 "qwq-32b":     ("MIX", [(69.7,77.9,97.9,29.1),(60.9,66.3,98.3,14.3),(65.6,70.9,98.0,16.3)]),
}
# 표 2 steered 토큰 비율(%) (GSM8K, MATH500, Hendrycks)
T2 = {"r1-math1.5b":(15.8,12.0,12.1),"r1-llama8b":(17.6,12.5,13.4),"r1-14b":(15.0,12.9,13.5),"r1-32b":(23.3,23.4,23.7),
      "orz-0.5b":(7.1,5.9,5.3),"orz-1.5b":(8.8,4.9,5.0),"orz-7b":(6.9,5.9,6.0),"orz-32b":(11.5,12.2,12.2),"qwq-32b":(28.6,22.7,22.0)}
DS = ["gsm8k", "math500", "hendrycks_holdout"]
DS_LABEL = ["GSM8K", "MATH500", "Hendrycks"]
BASE_ID = {"r1-math1.5b":"qwen2.5-math-1.5b","r1-llama8b":"llama-3.1-8b","r1-14b":"qwen2.5-14b","r1-32b":"qwen2.5-32b",
           "orz-0.5b":"qwen2.5-0.5b","orz-1.5b":"qwen2.5-1.5b","orz-7b":"qwen2.5-7b","orz-32b":"qwen2.5-32b","qwq-32b":"qwen2.5-32b"}

def mean(x): return sum(x)/len(x)
def wilson(k, n, z=1.96):
    p = k/n; d = 1+z*z/n
    c = (p+z*z/(2*n))/d; h = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return c-h, c+h
def rec_ci(H, B, T, n, z=1.96):
    """Rec=(H-B)/(T-B)의 델타법 95% 구간. H,B,T는 비율, 세 정확도를 독립 이항으로 둠(짝 상관을 무시하므로 보수적)."""
    D = T-B; R = (H-B)/D
    v = (H*(1-H)/n)/D**2 + (T*(1-T)/n)*(R/D)**2 + (B*(1-B)/n)*((R-1)/D)**2
    return R, R-z*math.sqrt(v), R+z*math.sqrt(v)
def perm_p(a, b):
    """두 집단 평균 차의 정확 순열 검정(양측). 모든 분할을 열거하며 난수를 쓰지 않는다."""
    allv = a+b; na = len(a); obs = abs(mean(a)-mean(b)); tot = hit = 0
    for idx in itertools.combinations(range(len(allv)), na):
        s = set(idx); x = [allv[i] for i in idx]; y = [allv[i] for i in range(len(allv)) if i not in s]
        tot += 1; hit += abs(mean(x)-mean(y)) >= obs-1e-12
    return hit/tot, tot
def spearman(x, y):
    def rk(v):
        o = sorted(range(len(v)), key=lambda i: v[i]); r = [0]*len(v); i = 0
        while i < len(v):
            j = i
            while j+1 < len(v) and v[o[j+1]] == v[o[i]]: j += 1
            for t in range(i, j+1): r[o[t]] = (i+j)/2+1
            i = j+1
        return r
    rx, ry = rk(x), rk(y); mx, my = mean(rx), mean(ry)
    num = sum((a-mx)*(b-my) for a, b in zip(rx, ry))
    return num/math.sqrt(sum((a-mx)**2 for a in rx)*sum((b-my)**2 for b in ry))

R = {}
# ---- 1. 인쇄값 자체 점검 -------------------------------------------------
rl = [r for k, (g, rows) in T1.items() if g == "RL" for *_, r in rows]
sft = [r for k, (g, rows) in T1.items() if g == "SFT" for *_, r in rows]
R["printed_rec_mean"] = {"RL(12칸)": mean(rl), "SFT(12칸)": mean(sft), "MIX(3칸)": mean([r for *_, r in T1["qwq-32b"][1]])}
chk = []
for k, (g, rows) in T1.items():
    for d, (b, h, t, r) in zip(DS_LABEL, rows):
        rec = (h-b)/(t-b)*100
        chk.append({"pair": k, "ds": d, "printed": r, "from_rounded": round(rec, 1), "diff": round(rec-r, 1)})
R["printed_rec_vs_rounded"] = {"max_abs_diff": max(abs(c["diff"]) for c in chk), "rows": chk}
# 쌍 평균
pair_rec = {k: mean([r for *_, r in rows]) for k, (g, rows) in T1.items()}
R["pair_mean_rec"] = pair_rec
rl_p = [pair_rec[k] for k, (g, _) in T1.items() if g == "RL"]; sft_p = [pair_rec[k] for k, (g, _) in T1.items() if g == "SFT"]
p, tot = perm_p(rl_p, sft_p)
R["perm_pair_mean_rec_RL_vs_SFT"] = {"RL": rl_p, "SFT": sft_p, "p_two_sided": p, "n_partitions": tot, "min_possible_p": 2/tot}
lift = {k: mean([h-b for b, h, t, r in rows]) for k, (g, rows) in T1.items()}
R["pair_mean_lift_pts"] = lift
rl_l = [lift[k] for k, (g, _) in T1.items() if g == "RL"]; sft_l = [lift[k] for k, (g, _) in T1.items() if g == "SFT"]
R["perm_pair_mean_lift_RL_vs_SFT"] = {"RL": rl_l, "SFT": sft_l, "p_two_sided": perm_p(rl_l, sft_l)[0]}
gaps = {k: mean([t-b for b, h, t, r in rows]) for k, (g, rows) in T1.items()}
R["pair_mean_gap_pts"] = gaps
# 큰 틈일수록 회복률이 낮은가 (27칸, 스피어만)
allgap = [t-b for k, (g, rows) in T1.items() for b, h, t, r in rows]
allrec = [r for k, (g, rows) in T1.items() for *_, r in rows]
R["spearman_gap_vs_rec_27cells"] = spearman(allgap, allrec)
R["spearman_gap_vs_rec_RLonly"] = spearman([t-b for k, (g, rows) in T1.items() if g == "RL" for b, h, t, r in rows],
                                           [r for k, (g, rows) in T1.items() if g == "RL" for *_, r in rows])
ks = list(T1)
R["spearman_steered_frac_vs_pairmeanrec_9pairs"] = spearman([mean(T2[k]) for k in ks], [pair_rec[k] for k in ks])
R["spearman_steered_frac_vs_pairmeanrec_8pairs_noMIX"] = spearman([mean(T2[k]) for k in ks if k != "qwq-32b"], [pair_rec[k] for k in ks if k != "qwq-32b"])
# 32B 같은 기반 대조(Qwen2.5-32B): 같은 기반에서 ORZ 대 R1 대 QwQ
R["same_base_32B_rec"] = {k: [r for *_, r in T1[k][1]] for k in ("orz-32b", "r1-32b", "qwq-32b")}

# ---- 2. 공개 결과 파일 -----------------------------------------------------
if DATA.exists():
    def load_summary(cfg, ds):
        d = "mlp_eval_hendrycks_holdout_qa_instr_holdoutsel_h512" if ds == "hendrycks_holdout" else "mlp_eval_qa_instr_holdoutsel_h512"
        base = BASE_ID[cfg]
        s = json.load(open(DATA/d/cfg/f"hybrid_summary_{base}_{ds}_final.json"))
        j = json.load(open(DATA/d/cfg/f"judge_reps_{base}_{ds}_final.json"))
        return s, j
    cells = []
    for cfg, (g, rows) in T1.items():
        for ds, lab, row in zip(DS, DS_LABEL, rows):
            s, j = load_summary(cfg, ds)
            n = j["total"]; pr = j["per_rep"]
            B = mean(pr["base"]["per_rep_correct"])/n; H = mean(pr["hybrid"]["per_rep_correct"])/n
            Tm = s["roles"]["thinking"]["mean_pct"]/100
            samp = [s["roles"][f"thinking_s{i}"]["mean_pct"] for i in range(3)]
            rec, lo, hi = rec_ci(H, B, Tm, n)
            hl = wilson(H*n, n); bl = wilson(B*n, n)
            dd = H-B; se = math.sqrt(H*(1-H)/n+B*(1-B)/n)
            cells.append({"pair": cfg, "group": g, "ds": lab, "n": n, "base": 100*B, "hybrid": 100*H, "think": 100*Tm,
                          "think_samples": samp, "rec_file": s["headline"]["gap_recovered_pct"], "rec_printed": row[3],
                          "rec_ci95_unpaired": [100*lo, 100*hi], "lift_pts": 100*dd, "lift_se_unpaired_pts": 100*se,
                          "lift_z_unpaired": dd/se, "base_hybrid_wilson": [bl, hl],
                          "base_rep_correct": pr["base"]["per_rep_correct"], "hybrid_rep_correct": pr["hybrid"]["per_rep_correct"]})
    R["cells"] = cells
    R["file_vs_printed_max_abs_rec_diff"] = max(abs(c["rec_file"]-c["rec_printed"]) for c in cells)
    R["file_vs_printed_max_abs_acc_diff"] = max(max(abs(c["base"]-T1[c["pair"]][1][DS_LABEL.index(c["ds"])][0]),
                                                    abs(c["hybrid"]-T1[c["pair"]][1][DS_LABEL.index(c["ds"])][1]),
                                                    abs(c["think"]-T1[c["pair"]][1][DS_LABEL.index(c["ds"])][2])) for c in cells)
    R["cells_with_rec_ci_width_gt_40pts"] = [(c["pair"], c["ds"], round(c["rec_ci95_unpaired"][1]-c["rec_ci95_unpaired"][0], 1)) for c in cells
                                             if c["rec_ci95_unpaired"][1]-c["rec_ci95_unpaired"][0] > 40]
    R["cells_rec_ci_excludes_zero"] = {"RL": sum(c["rec_ci95_unpaired"][0] > 0 for c in cells if c["group"] == "RL"),
                                       "SFT": sum(c["rec_ci95_unpaired"][0] > 0 for c in cells if c["group"] == "SFT"),
                                       "MIX": sum(c["rec_ci95_unpaired"][0] > 0 for c in cells if c["group"] == "MIX")}
    R["cells_lift_z_gt_2"] = {"RL": sum(c["lift_z_unpaired"] > 1.96 for c in cells if c["group"] == "RL"),
                              "SFT": sum(c["lift_z_unpaired"] > 1.96 for c in cells if c["group"] == "SFT"),
                              "SFT_negative_z_lt_-1.96": sum(c["lift_z_unpaired"] < -1.96 for c in cells if c["group"] == "SFT")}
    R["think_sample_sd_pts_mean"] = mean([ (sum((x-mean(c["think_samples"]))**2 for x in c["think_samples"])/2)**0.5 for c in cells])

    # 전체 모델 하이브리드 정확도가 기반모델의 소수 샷 기준과 비교 가능한지: 기반 정확도 요약
    R["base_acc_32B_minimal_prompt"] = {"gsm8k": [c["base"] for c in cells if c["pair"] == "orz-32b" and c["ds"] == "GSM8K"][0],
                                        "math500": [c["base"] for c in cells if c["pair"] == "orz-32b" and c["ds"] == "MATH500"][0]}

    # ---- 3. best-of-3 선택과 시드 분산 ---------------------------------------
    sel = {}
    for cfg in T1:
        s = json.load(open(DATA/"mlp_vectors_qa_instr_holdoutsel_h512"/cfg/"selection.json"))
        v = list(s["holdout_gap_recovered_pct"].values())
        sel[cfg] = {"runs": v, "selected": s["selected_gap_recovered_pct"], "mean": mean(v), "range": max(v)-min(v), "group": T1[cfg][0]}
    R["holdout_selection"] = sel
    def grp(g, f): return [f(v) for v in sel.values() if v["group"] == g]
    R["holdout_selected_mean"] = {g: mean(grp(g, lambda v: v["selected"])) for g in ("RL", "SFT")}
    R["holdout_runmean_mean"] = {g: mean(grp(g, lambda v: v["mean"])) for g in ("RL", "SFT")}
    R["holdout_worst_RL_mean_vs_best_SFT_mean"] = {"RL_worst_of3_mean": mean(grp("RL", lambda v: min(v["runs"]))),
                                                   "SFT_best_of3_mean": mean(grp("SFT", lambda v: max(v["runs"])))}
    R["holdout_perm_selected_RL_vs_SFT"] = perm_p(grp("RL", lambda v: v["selected"]), grp("SFT", lambda v: v["selected"]))[0]
    R["holdout_seed_range_pts"] = {k: v["range"] for k, v in sel.items()}
    R["holdout_32B_same_base"] = {k: sel[k]["runs"] for k in ("orz-32b", "r1-32b", "qwq-32b")}
    R["spearman_holdout_selected_vs_benchmark_pairmeanrec_9pairs"] = spearman([sel[k]["selected"] for k in ks], [pair_rec[k] for k in ks])
    # 선택 효과: 선택된 값 - 세 실행 평균
    R["selection_gain_pts_mean_over_pairs"] = mean([v["selected"]-v["mean"] for v in sel.values()])

    # ---- 4. 소거 실험(그림 4) -------------------------------------------------
    abl = {}
    for cfg, lab in (("orz-1.5b", "qwen2.5-1.5b"), ("orz-32b", "qwen2.5-32b")):
        base_json = {ds: json.load(open(DATA/"mlp_eval_qa_instr_holdoutsel_h512"/cfg/f"judge_reps_{lab}_{ds}_final.json")) for ds in ("gsm8k", "math500")}
        for var in ("randcat", "randV", "mlponly", "randpos", "mincos", "randcat_excludetop3"):
            recs = {}
            for ds in ("gsm8k", "math500"):
                j = json.load(open(DATA/"mlp_eval_qa_instr_holdoutsel_ablations"/f"{cfg}-{var}"/ds/f"judge_reps_{lab}_{ds}_abl_{var}.json"))
                n = j["total"]; B = mean(j["per_rep"]["base"]["per_rep_correct"])/n; H = mean(j["per_rep"]["hybrid"]["per_rep_correct"])/n
                T = base_json[ds]  # 본 실행의 사고모델 평균
                s = json.load(open(DATA/"mlp_eval_qa_instr_holdoutsel_h512"/cfg/f"hybrid_summary_{lab}_{ds}_final.json"))
                Tm = s["roles"]["thinking"]["mean_pct"]/100
                Bm = mean(base_json[ds]["per_rep"]["base"]["per_rep_correct"])/n  # 본 실행(표 1)의 기반 정확도
                recs[ds] = {"rec_pct": 100*(H-B)/(Tm-B), "rec_pct_with_main_base": 100*(H-Bm)/(Tm-Bm),
                            "ci95": [100*x for x in rec_ci(H, B, Tm, n)[1:]], "hybrid": 100*H, "base": 100*B, "n": n}
            recs["avg_rec_pct"] = mean([recs["gsm8k"]["rec_pct"], recs["math500"]["rec_pct"]])
            recs["avg_rec_pct_with_main_base"] = mean([recs["gsm8k"]["rec_pct_with_main_base"], recs["math500"]["rec_pct_with_main_base"]])
            abl[f"{cfg}-{var}"] = recs
        full = {ds: 100*(mean(base_json[ds]["per_rep"]["hybrid"]["per_rep_correct"])/base_json[ds]["total"]) for ds in base_json}
        fr = {}
        for ds in ("gsm8k", "math500"):
            s = json.load(open(DATA/"mlp_eval_qa_instr_holdoutsel_h512"/cfg/f"hybrid_summary_{lab}_{ds}_final.json"))
            fr[ds] = s["headline"]["gap_recovered_pct"]
        abl[f"{cfg}-full"] = {"avg_rec_pct": mean(list(fr.values())), **{k: {"rec_pct": v} for k, v in fr.items()}}
    R["ablations"] = abl
    # 같은 그리디 기반 모델을 소거 6회 실행에서 다시 잰 정확도의 흩어짐(비결정성 하한선)
    bsd = {}
    for cfg in ("orz-1.5b", "orz-32b"):
        for ds in ("gsm8k", "math500"):
            xs = [abl[f"{cfg}-{v}"][ds]["base"] for v in ("randcat", "randV", "mlponly", "randpos", "mincos", "randcat_excludetop3")]
            m = mean(xs); bsd[f"{cfg}-{ds}"] = {"values": xs, "sd_pts": (sum((x-m)**2 for x in xs)/(len(xs)-1))**0.5, "range_pts": max(xs)-min(xs)}
    R["base_greedy_rerun_noise"] = bsd
    # 가장 약한 소거(randcat)의 회복률과 SFT 평균 회복률 비교
    R["randcat_floor_vs_SFT_mean"] = {"randcat_1.5b": abl["orz-1.5b-randcat"]["avg_rec_pct"], "randcat_32b": abl["orz-32b-randcat"]["avg_rec_pct"],
                                       "SFT_printed_mean": R["printed_rec_mean"]["SFT(12칸)"],
                                       "SFT_printed_mean_gsm8k_math500_only": mean([r for k, (g, rows) in T1.items() if g == "SFT" for *_, r in rows[:2]])}

# ---- 5. 정보 용량 상한 -----------------------------------------------------
def H2(p): return -p*math.log2(p)-(1-p)*math.log2(1-p)
info = []
for L, p, K in ((200, 0.07, 10), (400, 0.06, 10), (400, 0.12, 15), (800, 0.23, 15)):
    gate = L*H2(p); cat = p*L*math.log2(K)
    info.append({"L": L, "p": p, "K": K, "gate_bits": gate, "category_bits": cat, "total_bits": gate+cat})
R["side_channel_capacity_bits"] = info
R["answer_entropy_bits_examples"] = {"4자리 정수 답": math.log2(10**4), "0-9 객관식": math.log2(10)}

# ---- 6. 표 3 (SAE 시드 안정성) 재계산 ------------------------------------------
m_pct = [80.0, 93.3, 93.3, 93.3, 93.3, 86.7, 93.3, 100.0, 100.0, 100.0]
m_cos = [0.850, 0.834, 0.894, 0.837, 0.895, 0.864, 0.892, 0.909, 0.972, 0.911]
R["table3"] = {"mean_match_pct": mean(m_pct), "mean_cos": mean(m_cos), "paper": [93.3, 0.886],
               "features_per_sae": 15, "match_resolution_pct": 100/15,
               "note": "표 3의 SAE는 층 16·사전 15이고 ORZ-7B의 선택된 설정(표 8: 층 20·사전 10)과 다르다"}
json.dump(R, open(OUT, "w"), ensure_ascii=False, indent=1, default=float)
# ---- 7. 학습되는 모수 수(범주 벡터 + 계수 MLP) ---------------------------------
if DATA.exists():
    prm = {}
    import glob
    for cfg in T1:
        f = glob.glob(str(DATA/"mlp_eval_qa_instr_holdoutsel_h512"/cfg/"debug_meta_*_gsm8k_final.json"))[0]
        dm = json.load(open(f)); sv = dm["steering_vectors"]
        K = len(sv); d = next(iter(sv.values()))["shape"][0]
        norms = [v["norm"] for v in sv.values()]
        n_par = K*d + d*512 + 512 + K*(512+1)
        prm[cfg] = {"K": K, "d": d, "trainable_params": n_par, "vec_norm_mean": mean(norms), "layers": sorted({v["layer"] for v in sv.values()})}
    R["trainable_params"] = prm
json.dump(R, open(OUT, "w"), ensure_ascii=False, indent=1, default=float)
print("saved", OUT)
