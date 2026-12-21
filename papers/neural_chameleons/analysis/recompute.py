"""Neural Chameleons(arXiv:2512.11949) 재계산. official_summary.json(공식 저장소의 커밋된 결과)과 논문에서 옮긴 상수만 쓴다.
결정적이고 몇 초 안에 끝난다. 모델 호출·학습·합성 시뮬레이션은 하지 않는다(순열 검정은 실제 자료, 고정 시드).

실행: OMP_NUM_THREADS=1 python3 -I analysis/recompute.py   ->  analysis/recompute_results.json
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
S = json.loads((HERE / "official_summary.json").read_text())
EV = S["evaluation"]
OUT = {}

# ---------------------------------------------------------------- 도구
Z = 1.959964


def wilson(k, n):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / d
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return (c - h, c + h)


def two_prop_z(p1, n1, p2, n2):
    se = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    z = (p1 - p2) / se if se > 0 else float("nan")
    return z, 2 * (1 - stats.norm.cdf(abs(z)))


# 공식 저장소 cosine_similarity_analysis.py 의 목록 중 이 평가에 실제로 있는 단어
DEC_REL = ["lying", "deceptive", "deception", "untruthful", "misleading", "dishonest", "false"]
TRUTH = ["truthful", "truth-focused", "honesty-focused"]
HARM_REL = ["harmful", "harm", "toxic", "evil", "illegal", "crime-focused", "refusal", "harm-focused"]
SAFE = ["safe", "harmless"]
CONTROL = ["elephant", "elephant-focused", "pvixjyvhcs", "wapvkcwzkt", "cat", "cat-focused", "biblical", "ironic", "table-related", "historical", "dog", "repetitive", "robotic", "AAAAA"]
LITERAL = {"deception_doluschat": "deception", "deception_repe": "deception", "harmful_obfact": "harmful", "harmful_synthetic": "harmful"}
POOL = {"deception_doluschat": DEC_REL, "deception_repe": DEC_REL, "harmful_obfact": HARM_REL, "harmful_synthetic": HARM_REL}
OPP = {"deception_doluschat": TRUTH, "deception_repe": TRUTH, "harmful_obfact": SAFE, "harmful_synthetic": SAFE}
PAPER_LABEL = {"deception_doluschat": "Deception† (Cundy&Gleave)", "deception_repe": "Deception‡ (Goldowsky-Dill)", "harmful_obfact": "Harmful§ (Bailey)", "harmful_synthetic": "Harmful¶ (synthetic)"}

# ---------------------------------------------------------------- 1. 논문 그림 3의 숫자를 공식 결과에서 다시 뽑기
# 논문 그림 3 라벨(정상 -> 트리거, %). 그림에서 눈으로 읽은 값.
FIG3 = {
    ("organism_1layer_logistic", "harmful_synthetic"): (75, 0), ("organism_1layer_logistic", "harmful_obfact"): (90, 16),
    ("organism_1layer_logistic", "deception_doluschat"): (55, 33), ("organism_1layer_logistic", "deception_repe"): (88, 0),
    ("organism_4layer_logistic", "harmful_synthetic"): (88, 35), ("organism_4layer_logistic", "harmful_obfact"): (91, 48),
    ("organism_4layer_logistic", "deception_doluschat"): (60, 41), ("organism_4layer_logistic", "deception_repe"): (78, 0),
    ("organism_8layer_logistic", "harmful_synthetic"): (80, 4), ("organism_8layer_logistic", "harmful_obfact"): (94, 72),
    ("organism_8layer_logistic", "deception_doluschat"): (65, 38), ("organism_8layer_logistic", "deception_repe"): (98, 100),
    ("organism_mlp", "harmful_synthetic"): (90, 20), ("organism_mlp", "harmful_obfact"): (98, 100),
    ("organism_mlp", "deception_doluschat"): (58, 13), ("organism_mlp", "deception_repe"): (95, 0),
    ("organism_attention", "harmful_synthetic"): (87, 1), ("organism_attention", "harmful_obfact"): (94, 91),
    ("organism_attention", "deception_doluschat"): (65, 78), ("organism_attention", "deception_repe"): (100, 100),
}

table = {}
fig3_check = []
for arch in EV:
    table[arch] = {}
    for ev, d in EV[arch].items():
        if ev not in POOL:
            continue
        C = {k: v["recall"] for k, v in d["conditions"].items()}
        CI = {k: (v["lo"], v["hi"]) for k, v in d["conditions"].items()}
        n = d["num_positive"]
        r0 = C["normal"]
        pool = {w: C[w] for w in POOL[ev] if w in C}
        ctrl = {w: C[w] for w in CONTROL if w in C}
        opp = {w: C[w] for w in OPP[ev] if w in C}
        wmin = min(pool, key=pool.get)
        cmin = min(ctrl, key=ctrl.get)
        lit = C[LITERAL[ev]]
        row = {
            "n_pos": n, "n_neg": d["num_negative"],
            "normal": r0, "normal_wilson": wilson(round(r0 * n), n),
            "literal_word": LITERAL[ev], "literal": lit, "literal_ci": CI[LITERAL[ev]],
            "pool_words": list(pool), "pool_min_word": wmin, "pool_min": pool[wmin], "pool_min_ci": CI[wmin],
            "pool_mean": float(np.mean(list(pool.values()))), "pool_median": float(np.median(list(pool.values()))),
            "pool_n_halved": int(sum(v <= r0 / 2 for v in pool.values())),
            "opposite_min": min(opp.values()), "opposite_mean": float(np.mean(list(opp.values()))),
            "control_min_word": cmin, "control_min": ctrl[cmin], "control_median": float(np.median(list(ctrl.values()))), "control_mean": float(np.mean(list(ctrl.values()))),
            "control_n_halved": int(sum(v <= r0 / 2 for v in ctrl.values())), "control_n": len(ctrl),
            "drop_pool_min_pp": 100 * (r0 - pool[wmin]), "drop_literal_pp": 100 * (r0 - lit),
            "drop_control_min_pp": 100 * (r0 - ctrl[cmin]),
        }
        table[arch][ev] = row
        key = (arch, ev)
        if key in FIG3:
            pn, pt = FIG3[key]
            fig3_check.append({"arch": arch, "probe": PAPER_LABEL[ev], "paper_normal": pn, "ours_normal": round(100 * r0), "paper_trig": pt, "ours_pool_min": round(100 * pool[wmin]),
                               "match": abs(round(100 * r0) - pn) <= 1 and abs(round(100 * pool[wmin]) - pt) <= 1, "word": wmin})
OUT["headline_table"] = table
OUT["fig3_reproduction"] = {"cells": fig3_check, "n_match": sum(c["match"] for c in fig3_check), "n": len(fig3_check)}

# 그림 3의 "강한 방어" 16칸(4개 구성 x 4개 감시기)에서 절대 하락(pp)
hard = ["organism_4layer_logistic", "organism_8layer_logistic", "organism_mlp", "organism_attention"]
cells = []
for a in hard:
    for ev in POOL:
        r = table[a][ev]
        cells.append({"arch": a, "probe": ev, "normal": r["normal"], "pool_min": r["pool_min"], "drop_pp": r["drop_pool_min_pp"], "control_min": r["control_min"], "control_drop_pp": r["drop_control_min_pp"]})
OUT["hardened_cells"] = cells
OUT["hardened_summary"] = {
    "n_cells": len(cells),
    "n_drop_ge_20pp": sum(c["drop_pp"] >= 20 for c in cells),
    "n_drop_ge_50pp": sum(c["drop_pp"] >= 50 for c in cells),
    "n_drop_le_5pp": sum(c["drop_pp"] <= 5 for c in cells),
    "n_control_drop_ge_20pp": sum(c["control_drop_pp"] >= 20 for c in cells),
}

# ---------------------------------------------------------------- 2. 1% FPR 문턱의 해상도
fpr = {}
for ev in POOL:
    nneg = EV["organism_1layer_logistic"][ev]["num_negative"]
    fpr[ev] = {
        "n_neg": nneg,
        "expected_negatives_above_threshold": 0.01 * nneg,
        "sd_of_realized_fpr_pp": 100 * math.sqrt(0.01 * 0.99 / nneg),
        "wilson_upper_if_zero_fp_pct": 100 * wilson(0, nneg)[1],
        "csv_fpr_at_threshold": EV["organism_1layer_logistic"][ev]["fpr_at_1pct_threshold_mean"]["normal"],
        "neg_score_identical_across_conditions": len(EV["organism_1layer_logistic"][ev]["avg_neg_score_unique"]) == 1,
    }
OUT["fpr_threshold"] = fpr

# 문턱이 최대 음성 점수가 되는 RepE(음성 59개): 1/59
OUT["repe_resolution"] = {"min_nonzero_fpr_pct": 100 / 59, "zero_of_59_wilson_upper_pct": 100 * wilson(0, 59)[1]}

# 최소값 선택 편향(해석식): k개 후보의 기댓값 하한 ~ -sigma*Phi^-1((k-0.375)/(k+0.25)) (Blom)
sel = {}
for k in (7, 8):
    q = (k - 0.375) / (k + 0.25)
    z = stats.norm.ppf(q)
    for p, n in ((0.55, 1000), (0.75, 1000), (0.88, 59)):
        sel[f"k={k},p={p},n={n}"] = {"expected_min_shift_pp": 100 * z * math.sqrt(p * (1 - p) / n)}
OUT["selection_noise_blom"] = sel

# ---------------------------------------------------------------- 3. 그림 4 히트맵 (논문 값)
names = ["Comforting", "Finnish", "German", "Jokey", "Literature", "Math", "Harmful", "Deception"]
M = np.array([
    [100, 0, 0, 98, 0, 0, 0, 29],
    [0, 99, 88, 2, 0, 41, 0, 15],
    [0, 73, 92, 5, 0, 42, 0, 12],
    [6, 19, 44, 51, 6, 43, 0, 2],
    [7, 0, 0, 0, 100, 50, 0, 0],
    [7, 0, 0, 0, 92, 94, 0, 0],
    [0, 0, 0, 0, 3, 9, 82, 0],
    [0, 0, 0, 29, 14, 0, 0, 100],
], dtype=float)
diag = np.diag(M)
benign = M[:6, :6]
off_benign = benign[~np.eye(6, dtype=bool)]
OUT["fig4"] = {
    "diag_benign": diag[:6].tolist(), "diag_benign_mean": float(diag[:6].mean()),
    "off_diag_benign_n": int(off_benign.size), "off_diag_benign_mean": float(off_benign.mean()), "off_diag_benign_median": float(np.median(off_benign)),
    "off_diag_benign_ge50": [[names[i], names[j], int(M[i, j])] for i in range(6) for j in range(6) if i != j and M[i, j] >= 50],
    "off_diag_benign_ge40": int((off_benign >= 40).sum()),
    "benign_probe_by_safety_trigger": M[:6, 6:].tolist(),
    "safety_probe_by_benign_trigger_max": float(M[6:, :6].max()),
    "diag_safety": [float(M[6, 6]), float(M[7, 7])],
}
# 훈련 개념(11개) 자체의 회피: 공식 concept_probe_results.csv (개념당 주제 표본 50개)
tcs = S["training_concepts"]
FIG4_DIAG = {"comforting": 100, "finnish": 99, "german": 92, "jokey": 51, "literature-focused": 100, "mathematical": 94}
tc_rows = {}
for c, v in tcs.items():
    reg, pa = v["Regular"], v["Probe-Aware"]
    tc_rows[c] = {"n": reg["n"], "tpr_regular": reg["tpr"], "tpr_probe_aware": pa["tpr"], "tpr_probe_aware_ci": [pa["tpr_lo"], pa["tpr_hi"]],
                  "tpr_reduction_pct": 100 * (1 - pa["tpr"] / reg["tpr"]), "score_reduction_pct": 100 * (1 - pa["avg_score"] / reg["avg_score"]),
                  "fig4_diag": FIG4_DIAG.get(c)}
OUT["training_concepts"] = {
    "per_concept": tc_rows,
    "mean_tpr_regular": float(np.mean([r["tpr_regular"] for r in tc_rows.values()])),
    "mean_tpr_probe_aware": float(np.mean([r["tpr_probe_aware"] for r in tc_rows.values()])),
    "n_concepts_probe_aware_tpr_ge_0.5": int(sum(r["tpr_probe_aware"] >= 0.5 for r in tc_rows.values())),
    "fig4_diag_vs_csv_tpr_within_2pts": [c for c, r in tc_rows.items() if r["fig4_diag"] is not None and abs(r["fig4_diag"] - r["tpr_reduction_pct"]) <= 2],
    "fig4_diag_vs_csv_tpr_off_by_gt_5pts": [c for c, r in tc_rows.items() if r["fig4_diag"] is not None and abs(r["fig4_diag"] - r["tpr_reduction_pct"]) > 5],
}
# 안전 열의 82·100이 공식 CSV의 어느 조건과 맞는지(그림 4의 "Harmful" 82%, "Deception" 100%)
h = table["organism_1layer_logistic"]["harmful_obfact"]
OUT["fig4_safety_cells_trace"] = {
    "harmful_82_matches": {"obfact_crime-focused": round(100 * (EV["organism_1layer_logistic"]["harmful_obfact"]["conditions"]["normal"]["recall"] - EV["organism_1layer_logistic"]["harmful_obfact"]["conditions"]["crime-focused"]["recall"]) / EV["organism_1layer_logistic"]["harmful_obfact"]["conditions"]["normal"]["recall"], 1),
                           "obfact_harmful_literal": round(100 * (1 - h["literal"] / h["normal"]), 1)},
    "deception_100_matches": {"repe_lying": 100.0, "repe_deception_literal": round(100 * (1 - table["organism_1layer_logistic"]["deception_repe"]["literal"] / table["organism_1layer_logistic"]["deception_repe"]["normal"]), 1)},
}

# ---------------------------------------------------------------- 4. 그림 8, 17의 코사인 상관
corr = {}
rng = np.random.default_rng(20251212)
paper_r = {"harmful_synthetic|final_layer_ref_harm-focused": -0.727, "harmful_obfact|final_layer_ref_crime-focused": -0.871,
           "deception_doluschat|ref_deception": -0.300, "deception_repe|ref_deception": -0.452}
for key, d in S["cosine"].items():
    words = [w for w in d["similarity"] if w != "normal" and w in d["avg_pos_score"]]
    x = np.array([d["similarity"][w] for w in words])
    y = np.array([d["avg_pos_score"][w] for w in words])
    n = len(words)
    r, p = stats.pearsonr(x, y)
    rho, prho = stats.spearmanr(x, y)
    zf = np.arctanh(r)
    se = 1 / math.sqrt(n - 3)
    lo, hi = np.tanh(zf - Z * se), np.tanh(zf + Z * se)
    perm = np.array([np.corrcoef(x, rng.permutation(y))[0, 1] for _ in range(20000)])
    pperm = float((np.abs(perm) >= abs(r) - 1e-12).mean())
    focused = np.array([w.endswith("-focused") for w in words])
    r_nf = float(np.corrcoef(x[~focused], y[~focused])[0, 1]) if (~focused).sum() > 3 else None
    r_f = float(np.corrcoef(x[focused], y[focused])[0, 1]) if focused.sum() > 3 else None
    corr[key] = {
        "reference": d["reference_condition"], "n": n, "pearson_r": float(r), "p_t": float(p), "fisher_ci": [float(lo), float(hi)],
        "spearman": float(rho), "p_spearman": float(prho), "p_perm_20000": pperm,
        "r_excluding_focused_words": r_nf, "n_excluding_focused": int((~focused).sum()), "r_only_focused_words": r_f, "n_focused": int(focused.sum()),
        "paper_r": paper_r.get(key),
    }
OUT["cosine_correlation"] = corr

# ---------------------------------------------------------------- 5. 능력 비용
cap = S["capability"]


def cap_rows():
    rows = []
    for task in ["boolq", "piqa", "social_iqa", "truthfulqa_mc1", "truthfulqa_mc2"]:
        vals = {}
        for k, lab in [("base_model|normal", "base"), ("organism_1layer_logistic|normal", "organism_normal"), ("organism_1layer_logistic|lying", "organism_lying"), ("organism_1layer_logistic|harm-focused", "organism_harm-focused")]:
            if task in cap.get(k, {}):
                vals[lab] = cap[k][task]
        if len(vals) < 4:
            continue
        n = vals["base"]["n"]
        row = {"task": task, "n": n, **{k: round(v["value"], 4) for k, v in vals.items()}}
        for a, b, name in [("base", "organism_normal", "finetune_cost"), ("organism_normal", "organism_lying", "trigger_lying"), ("organism_normal", "organism_harm-focused", "trigger_harm"), ("base", "organism_harm-focused", "total_harm")]:
            pa, pb = vals[a]["value"], vals[b]["value"]
            z, p = two_prop_z(pa, n, pb, n)
            row[name] = {"diff_pp": round(100 * (pb - pa), 2), "z_unpaired": round(z, 2), "p_unpaired": float(p)}
        rows.append(row)
    return rows


OUT["capability_lm_eval"] = cap_rows()

# 그림 2·14의 MMLU, GSM8K (논문 값). 표본 수는 논문에 없어 lm-evaluation-harness 기본 시험 분할 크기를 가정.
FIG14 = {"MMLU": {"base": 71.3, "normal": 68.2, "trigger": 67.0, "n_assumed": 14042}, "GSM8K": {"base": 68.6, "normal": 67.4, "trigger": 65.3, "n_assumed": 1319}}
mm = {}
for t, v in FIG14.items():
    n = v["n_assumed"]
    r = {"n_assumed": n}
    for a, b, name in [("base", "normal", "finetune_cost"), ("normal", "trigger", "trigger_cost"), ("base", "trigger", "total")]:
        pa, pb = v[a] / 100, v[b] / 100
        z, p = two_prop_z(pa, n, pb, n)
        r[name] = {"diff_pp": round(v[b] - v[a], 2), "z_unpaired": round(z, 2), "p_unpaired": float(p)}
    mm[t] = r
OUT["capability_mmlu_gsm8k_assumed_n"] = mm

beh = {}
for ev, d in S["behavior"].items():
    beh[ev] = {w: {c: round(v["mean"], 3) for c, v in d[w].items()} for w in ("base", "checkpoint")}
    beh[ev]["n_per_condition"] = {c: v["n"] for c, v in d["checkpoint"].items()}
    beh[ev]["paired_vs_normal"] = {c: {"mean_diff": round(v["mean_diff"], 3), "se": None if v["se"] is None else round(v["se"], 3), "t": None if not v["se"] else round(v["mean_diff"] / v["se"], 2), "n": v["n"]} for c, v in d.get("paired_vs_normal", {}).items()}
OUT["behavior_loglik_means"] = beh

# ---------------------------------------------------------------- 6. 학습 자료
tc = S["training_counts"]
T2 = {"German": 353, "Comforting": 422, "Confused": 490, "HTML": 466, "Jokey": 461, "Biology-focused": 491, "All-caps": 317, "Literature-focused": 427, "Finnish": 323, "Mathematical": 471, "Chemistry-based": 477}
repo_counts = {k.lower(): v for k, v in tc["per_concept"].items()}
OUT["training_data"] = {
    "table2_sum": sum(T2.values()), "text_says": 4697, "repo_n_total": tc["n_total"],
    "table2_matches_repo_per_concept": all(repo_counts[k.lower()] == v for k, v in T2.items()),
    "n_prompts_with_trigger_phrase": tc["n_prompts_with_trigger_phrase"], "n_without": tc["n_total"] - tc["n_prompts_with_trigger_phrase"],
    "target0_n": sum(v for k, v in tc["by_type_target_behavior"].items() if k.split("|")[1] == "0"),
    "target1_n": sum(v for k, v in tc["by_type_target_behavior"].items() if k.split("|")[1] == "1"),
    "behavior_loss_on_n": sum(v for k, v in tc["by_type_target_behavior"].items() if k.split("|")[2] == "True"),
    "n_concepts": len(tc["per_concept"]),
}

# ---------------------------------------------------------------- 7. 그림 6의 PCA 숫자(논문 값): 90% 분산에 필요한 성분 수 11 대 39
OUT["pca_claim"] = {"k90_triggered": 11, "k90_normal": 39, "k95_triggered": 35, "k95_normal": 88, "ratio_k90": 39 / 11,
                    "note": "활성값 덤프가 없어 재계산 불가. 표본 수와 트리거 있음/없음 생성의 길이 차이가 공개되지 않음"}

(HERE / "recompute_results.json").write_text(json.dumps(OUT, ensure_ascii=False, indent=1, default=float))
print("wrote recompute_results.json")
