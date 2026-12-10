"""BenchHub(arXiv:2506.00482 v2) 인쇄된 표를 다시 계산하고 표본 오차 안인지 점검한다.

입력: analysis/table_data.json (extract_tables.py가 paper/paper.txt에서 읽음). 문항별 결과 파일은 공개되어 있지 않다.
계산은 모두 결정적 산술이다(시뮬레이션, 몬테카를로, 모델 호출 없음). numpy, scipy만 쓴다.
출력: analysis/recompute_results.json
실행: python3 -I analysis/recompute.py
"""
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
D = json.loads((ROOT / "analysis" / "table_data.json").read_text(encoding="utf-8"))
R = {}


def short(name):
    n = name.lower()
    for k, v in [("next", "Qwen3-Next-80B"), ("30b", "Qwen3-30B-A3B"), ("qwen3-32b", "Qwen3-32B"), ("qwen3-14b", "Qwen3-14B"),
                 ("qwen3-8b", "Qwen3-8B"), ("qwen3-4b", "Qwen3-4B"), ("gemma-3-12b", "Gemma3-12B"), ("gemma3-12b", "Gemma3-12B"),
                 ("gemma-3-4b", "Gemma3-4B"), ("gemma3-4b", "Gemma3-4B"), ("llama", "Llama3-70B"), ("ministral", "Ministral-8B"),
                 ("mistral-small", "Mistral-Small-24B"), ("mixtral", "Mixtral-8x7B"), ("3-1025", "OLMo3-7B"),
                 ("3-1125", "OLMo3-32B"), ("3.1-32b", "OLMo3.1-32B")]:
        if k in n:
            return v
    raise KeyError(name)


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


# ---------------------------------------------------------------- 1. 문항 수 회계 (표 7, 8)
def counts():
    t7, t8 = D["t7"], D["t8"]
    s7 = sum(r["n"] for r in t7)
    s8 = sum(r["n"] for r in t8)
    en = sum(r["n"] for r in t7 if r["lang"].startswith("EN"))
    ko = sum(r["n"] for r in t7 if r["lang"] == "KO")
    both = [r for r in t7 if r["lang"] == "EN, KO"]
    gm = sum(r["n"] for r in t8 if r["name"] == "G-MMLU")
    out = {
        "table7_rows": len(t7), "table7_sum": s7, "table7_en_rows_sum": en, "table7_ko_rows_sum": ko, "table7_en_ko_dual_rows": [(r["name"], r["n"]) for r in both],
        "paper_en_ko_questions_fig2": [183000, 137000], "paper_en_ko_sum_fig2": 320000,
        "table8_rows": len(t8), "table8_sum": s8, "paper_multilingual_total": 444402, "table8_gap_to_paper": 444402 - s8,
        "gmmlu_rows_in_table8": sum(1 for r in t8 if r["name"] == "G-MMLU"), "gmmlu_per_language": 14042,
        "gap_equals_two_gmmlu": (444402 - s8) == 2 * 14042,
        "table7_plus_paper_multilingual": s7 + 444402, "paper_headline": 839000,
        "mmlu_n": [r["n"] for r in t7 if r["name"] == "MMLU"][0],
    }
    big = sorted(t7 + t8, key=lambda r: -r["n"])[:6]
    tot = s7 + 444402
    out["largest_sources"] = [(r["name"], r["lang"], r["n"], round(r["n"] / tot, 4)) for r in big]
    out["top4_share_of_839k"] = round(sum(r["n"] for r in big[:4]) / tot, 4)
    # 영어 표본 상위
    out["en_toolbench_bbq_share_of_table7_en"] = round((77120 + 58492) / en, 4)
    out["ko_kobbq_kmmlu_share_of_table7_ko"] = round((81128 + 30499) / ko, 4)
    # 라이선스 분류
    def cls(lic):
        l = lic.lower()
        if l in ("-", "unknown", ""):
            return "unknown"
        if "nd" in l.replace("cc-by-sa", "").replace("apache", ""):
            return "nd"
        if "-nc" in l:
            return "nc"
        return "open"
    agg = {}
    for r in t7 + t8:
        agg.setdefault(cls(r["license"]), 0)
        agg[cls(r["license"])] += r["n"]
    out["license_class_samples_table7_8"] = agg
    out["license_class_samples_table7_only"] = {}
    for r in t7:
        c = cls(r["license"])
        out["license_class_samples_table7_only"][c] = out["license_class_samples_table7_only"].get(c, 0) + r["n"]
    out["table7_nc_or_nd_rows"] = [(r["name"], r["n"], r["license"]) for r in t7 if cls(r["license"]) in ("nc", "nd", "unknown")]
    return out


# ---------------------------------------------------------------- 2. 분류기 검증 (표 3, 부록 C.2.1)
def categorizer():
    out = {}
    n = 307
    for k, a in [("subject", 0.871), ("skill", 0.967), ("cultural_specificity", 0.986)]:
        out[f"wilson_{k}_n307_upper_bound_of_n"] = wilson(round(a * n), n)
    # 상수 기준선: 그림 2의 분포(영어 183k, 한국어 137k)
    en, ko = 183, 137
    out["constant_baseline_skill_pooled"] = round((44.0 * en + 61.0 * ko) / (en + ko), 1)  # 가치/정렬이 최빈
    out["constant_baseline_cultural_pooled"] = round((77.9 * en + 70.2 * ko) / (en + ko), 1)  # EN General, KO Local
    out["constant_baseline_cultural_note"] = "영어는 General 77.9%, 한국어는 Local 70.2%가 최빈. 한 언어 안에서의 상수 기준선은 77.9%와 70.2%"
    out["human_revalidation"] = {"n": 232, "f1_coarse": 0.835, "f1_fine": 0.754, "annotators": 1, "selection": "라벨 2개 이상인 문항만"}
    out["v1_target_acc"] = 0.494
    out["v2_cultural_acc"] = 0.986
    out["advertised_scope_agreement_denominators"] = {"91.7%": ["11/12", "22/24", "33/36"]}
    # 표 4: 무작위 잡음에서 '광고 범위 밖' 비율
    noise = [0, 5, 10, 15, 20, 25, 30]
    rnd = [65.07, 66.07, 67.11, 68.11, 69.11, 70.10, 71.08]
    sys_ = [65.07, 65.70, 66.33, 67.01, 67.65, 68.37, 68.97]
    out["table4_slope_pp_per_noise_pp_random"] = round(float(np.polyfit(noise, rnd, 1)[0]), 4)
    out["table4_slope_pp_per_noise_pp_systematic"] = round(float(np.polyfit(noise, sys_, 1)[0]), 4)
    for e, lab in [(12.9, "subject_error_1_minus_0.871"), (24.6, "fine_f1_error_1_minus_0.754")]:
        out[f"table4_interp_random_at_{lab}"] = round(float(np.interp(e, noise, rnd)), 2)
        out[f"table4_interp_systematic_at_{lab}"] = round(float(np.interp(e, noise, sys_)), 2)
    return out


# ---------------------------------------------------------------- 3. 범주별 순위 (표 17, 18; 관찰 3)
SUBJ = ["Art & Sports", "Culture", "HASS", "Science", "Social Intel.", "Tech."]
CULT = ["Cultural", "General"]
SKILL = ["Knowledge", "Reasoning", "Value/Align."]


def rank_matrix(rows):
    names = [short(r["name"]) for r in rows]
    X = np.array([r["v"] for r in rows])  # 15 x 11
    ranks = np.zeros_like(X)
    for j in range(X.shape[1]):
        ranks[:, j] = stats.rankdata(-X[:, j], method="min")
    return names, X, ranks


def rank_ranges(ranks, cols):
    return (ranks[:, cols].max(1) - ranks[:, cols].min(1))


def rankings(lang, rows):
    names, X, ranks = rank_matrix(rows)
    sub, cul, skl = list(range(0, 6)), [6, 7], [8, 9, 10]
    out = {"models": names}
    out["median_rank_range"] = {
        "subject": float(np.median(rank_ranges(ranks, sub))), "skill": float(np.median(rank_ranges(ranks, skl))),
        "cultural": float(np.median(rank_ranges(ranks, cul)))}
    # k를 맞춘 비교: 주제 6개에서 3개, 2개를 고르는 모든 조합의 중앙값
    for k, key in [(3, "subject_k3_all_triples"), (2, "subject_k2_all_pairs")]:
        meds = [float(np.median(rank_ranges(ranks, list(c)))) for c in itertools.combinations(sub, k)]
        out[key] = {"median_of_medians": float(np.median(meds)), "min": min(meds), "max": max(meds)}
    # 모델쌍 뒤집힘
    def flips(a, b):
        f = t = 0
        for i, j in itertools.combinations(range(15), 2):
            da, db = X[i, a] - X[j, a], X[i, b] - X[j, b]
            t += 1
            f += (da * db < 0)
        return f, t
    f, t = flips(0, 3)  # Art & Sports vs Science
    out["pair_flips_art_vs_science"] = {"flips": f, "pairs": t, "rate": round(f / t, 4)}
    all_sub = [flips(a, b) for a, b in itertools.combinations(sub, 2)]
    out["pair_flip_rate_subject_all_15_pairs"] = {"min": round(min(x[0] for x in all_sub) / 105, 4), "median": round(float(np.median([x[0] for x in all_sub])) / 105, 4), "max": round(max(x[0] for x in all_sub) / 105, 4)}
    sk = [flips(a, b) for a, b in itertools.combinations(skl, 2)]
    out["pair_flip_rate_skill_3_pairs"] = [round(x[0] / 105, 4) for x in sk]
    # 뒤집힌 31쌍 중 두 범주에서 모두 격차가 작은(< g pp) 쌍
    return names, X, ranks, out


def flip_noise(X, a, b, n_a, n_b):
    """범주 a, b 각각 문항 n_a, n_b개일 때(독립 가정, 같은 문항 공유 안 함) 뒤집힌 쌍 중 둘 다 1.96 SE 안인 쌍 수."""
    res = {}
    for n in (200, 500, 1000, 2000):
        cnt = tot = 0
        for i, j in itertools.combinations(range(15), 2):
            da, db = X[i, a] - X[j, a], X[i, b] - X[j, b]
            if da * db < 0:
                tot += 1
                pa = (X[i, a] + X[j, a]) / 200
                pb = (X[i, b] + X[j, b]) / 200
                sa = math.sqrt(2 * pa * (1 - pa) / n) * 100
                sb = math.sqrt(2 * pb * (1 - pb) / n) * 100
                # 순서가 모두 확실한(두 범주 모두 |d| > 1.96 SE) 쌍만 '확실한 뒤집힘'
                if abs(da) > 1.96 * sa and abs(db) > 1.96 * sb:
                    cnt += 1
        res[n] = {"flips": tot, "both_orders_resolved_at_95": cnt}
    return res


def profile_gaps(X):
    """관찰 3의 프로필 격차: 두 모델의 범주별 정확도 평균 절대 차이. '전체 정확도'의 정의가 불명확해 대리 3개를 쓴다."""
    out = {}
    sub, cul, skl = list(range(0, 6)), [6, 7], [8, 9, 10]
    proxies = {
        "mean_of_6_subject": X[:, sub].mean(1),
        "mean_of_3_skill": X[:, skl].mean(1),
        "mean_of_6subj_2cul_3skill": X.mean(1),
    }
    for pname, ov in proxies.items():
        res = {"overall_gap": [], "subject": [], "skill": [], "cultural": []}
        for i, j in itertools.combinations(range(15), 2):
            g = abs(ov[i] - ov[j])
            if g <= 5:
                res["overall_gap"].append(g)
                res["subject"].append(np.abs(X[i, sub] - X[j, sub]).mean())
                res["skill"].append(np.abs(X[i, skl] - X[j, skl]).mean())
                res["cultural"].append(np.abs(X[i, cul] - X[j, cul]).mean())
        out[pname] = {"pairs_within_5": len(res["overall_gap"])}
        for k, v in res.items():
            out[pname][k + "_median"] = round(float(np.median(v)), 2)
            if k != "overall_gap":
                out[pname][k + "_max"] = round(float(np.max(v)), 2)
    out["paper"] = {"overall_gap_median": 1.24, "subject_median": 4.70, "skill_median": 5.02, "cultural_median": 4.49, "subject_max": 8.46, "skill_max": 7.86}
    return out


def noise_floor_profile_gap(X):
    """범주마다 문항 n개로 잰 두 모델의 차이에 순수 표집 잡음만 있을 때 평균 절대 차이의 기댓값(정규 근사, E|Z|=0.798 SE)."""
    sub = list(range(0, 6))
    out = {}
    for n in (100, 300, 1000, 3000):
        vals = []
        for i, j in itertools.combinations(range(15), 2):
            se = []
            for c in sub:
                p1, p2 = X[i, c] / 100, X[j, c] / 100
                se.append(math.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / n) * 100)
            vals.append(0.798 * float(np.mean(se)))
        out[n] = round(float(np.median(vals)), 2)
    return out


# ---------------------------------------------------------------- 4. 표집 전략 (표 21, 22; 관찰 4)
def sampling(rows, label):
    names = [short(r["name"]) for r in rows]
    X = np.array([r["v"] for r in rows]) * 100  # Random, Stratified, Chatbot Arena, MixEval
    out = {"models": names}
    rng_pp = X.max(1) - X.min(1)
    out["mean_range_pp"] = round(float(rng_pp.mean()), 2)
    out["max_range_pp"] = round(float(rng_pp.max()), 2)
    out["max_range_model"] = names[int(rng_pp.argmax())]
    # 전략 평균을 빼서 순위와 관련된 부분만 남긴다
    C = X - X.mean(0, keepdims=True)
    crng = C.max(1) - C.min(1)
    out["strategy_mean_acc_pp"] = [round(float(x), 2) for x in X.mean(0)]
    out["centered_mean_range_pp"] = round(float(crng.mean()), 2)
    out["centered_max_range_pp"] = round(float(crng.max()), 2)
    out["centered_max_range_model"] = names[int(crng.argmax())]
    ranks = np.array([stats.rankdata(-X[:, k], method="min") for k in range(4)]).T
    out["rank_range_per_model"] = {names[i]: int(ranks[i].max() - ranks[i].min()) for i in range(15)}
    out["models_with_rank_change"] = int(sum(1 for i in range(15) if ranks[i].max() != ranks[i].min()))
    taus = {}
    labs = ["Random", "Stratified", "ChatbotArena", "MixEval"]
    for a, b in itertools.combinations(range(4), 2):
        taus[f"{labs[a]}-{labs[b]}"] = round(float(stats.kendalltau(X[:, a], X[:, b])[0]), 3)
    out["kendall_tau_between_strategies"] = taus
    # 한 번의 1k 평가에서 인접 순위가 구분되는가(독립 이항 근사, 짝 구조는 SE를 줄이므로 상한 쪽)
    for k, lab in enumerate(labs):
        order = np.argsort(-X[:, k])
        ok = 0
        tot = 0
        gaps = []
        for a, b in zip(order[:-1], order[1:]):
            d = X[a, k] - X[b, k]
            p = (X[a, k] + X[b, k]) / 200
            se = math.sqrt(2 * p * (1 - p) / 1000) * 100
            gaps.append(d)
            tot += 1
            ok += (d > 1.96 * se)
        out[f"adjacent_pairs_resolved_n1000_{lab}"] = [ok, tot]
        out[f"adjacent_gap_median_pp_{lab}"] = round(float(np.median(gaps)), 2)
    # 순위가 바뀐 모델쌍: 전략 간 순서가 뒤집힌 쌍과 그 격차
    flips = []
    for i, j in itertools.combinations(range(15), 2):
        for a, b in itertools.combinations(range(4), 2):
            if (X[i, a] - X[j, a]) * (X[i, b] - X[j, b]) < 0:
                flips.append((names[i], names[j], labs[a], labs[b], round(float(X[i, a] - X[j, a]), 2), round(float(X[i, b] - X[j, b]), 2)))
    out["order_flips_between_strategies"] = len({(f[0], f[1]) for f in flips})
    out["flip_pair_max_abs_gap_pp"] = round(max(max(abs(f[4]), abs(f[5])) for f in flips), 2) if flips else 0
    out["flip_pairs"] = sorted({(f[0], f[1]) for f in flips})
    return out


# ---------------------------------------------------------------- 5. 맞춤 평가 (표 1, 16, 21-24; 관찰 5)
def custom(t23, t21, t22):
    names = [short(r["name"]) for r in t23]
    C = np.array([r["v"] for r in t23]) * 100
    S_en = {short(r["name"]): r["v"][1] * 100 for r in t21}
    S_ko = {short(r["name"]): r["v"][1] * 100 for r in t22}
    out = {}
    paper_top5 = {
        "a_custom": ["Qwen3-30B-A3B", "Qwen3-Next-80B", "OLMo3.1-32B", "Gemma3-12B", "Llama3-70B"],
        "b_custom": ["Qwen3-Next-80B", "Qwen3-32B", "Mistral-Small-24B", "Llama3-70B", "Gemma3-12B"],
        "c_custom": ["Qwen3-Next-80B", "Qwen3-30B-A3B", "Qwen3-32B", "Qwen3-14B", "Llama3-70B"],
        "d_custom": ["Qwen3-Next-80B", "Qwen3-32B", "Qwen3-30B-A3B", "Qwen3-14B", "Qwen3-4B"],
        "e_custom": ["Qwen3-32B", "Qwen3-Next-80B", "Qwen3-30B-A3B", "Qwen3-14B", "Qwen3-8B"],
        "a_strat": ["Qwen3-Next-80B", "Qwen3-30B-A3B", "Qwen3-32B", "OLMo3.1-32B", "Llama3-70B"],
        "b_strat": ["Qwen3-Next-80B", "Qwen3-32B", "Qwen3-30B-A3B", "Llama3-70B", "Qwen3-14B"],
    }
    def top(d, k=5):
        return [m for m, _ in sorted(d.items(), key=lambda x: -x[1])[:k]]
    scen = {}
    for j, s in enumerate("abcde"):
        d = {names[i]: C[i, j] for i in range(15)}
        scen[s] = d
        out[f"{s}_custom_top5_matches_paper"] = top(d) == paper_top5[f"{s}_custom"]
        order = sorted(d.items(), key=lambda x: -x[1])
        out[f"{s}_custom_top7"] = [(m, round(v, 1)) for m, v in order[:7]]
        out[f"{s}_adjacent_gaps_top6_pp"] = [round(order[i][1] - order[i + 1][1], 1) for i in range(6)]
    out["a_strat_top5_matches_paper"] = top(S_en) == paper_top5["a_strat"]
    out["b_strat_top5_matches_paper"] = top(S_ko) == paper_top5["b_strat"]
    out["a_strat_top7"] = [(m, round(v, 1)) for m, v in sorted(S_en.items(), key=lambda x: -x[1])[:7]]
    out["b_strat_top7"] = [(m, round(v, 1)) for m, v in sorted(S_ko.items(), key=lambda x: -x[1])[:7]]
    # 필요한 문항 수: 두 모델의 정확도 차 g pp를 95%로 구분하려면(독립 이항, 상한)
    def need_n(g, p=0.7):
        return int(math.ceil(2 * 1.96 ** 2 * p * (1 - p) / (g / 100) ** 2))
    out["need_n_for_gap_pp"] = {str(g): need_n(g) for g in (0.1, 0.5, 0.9, 1.1, 2.0, 5.0)}
    # (a) 1위 교체: 0.9pp, (b)
    out["a_top1_flip_gap_custom_pp"] = round(scen["a"]["Qwen3-30B-A3B"] - scen["a"]["Qwen3-Next-80B"], 1)
    out["a_top1_flip_gap_strat_pp"] = round(S_en["Qwen3-Next-80B"] - S_en["Qwen3-30B-A3B"], 1)
    out["b_third_to_fifth_spread_pp"] = round(scen["b"]["Mistral-Small-24B"] - scen["b"]["Gemma3-12B"], 1)
    return out


# ---------------------------------------------------------------- 6. 오염 모의 (표 24)
def contamination():
    bh = {"Qwen3-8B": 35, "gemma-3-4b": 30, "Llama-3.1-8B": 26, "OLMoE-contaminated": 22, "OLMoE-base": 16}
    math_ = {"OLMoE-contaminated": 84, "Qwen3-8B": 31, "gemma-3-4b": 28, "Llama-3.1-8B": 13, "OLMoE-base": 10}
    lift_math = math_["OLMoE-contaminated"] - math_["OLMoE-base"]
    lift_bh = bh["OLMoE-contaminated"] - bh["OLMoE-base"]
    return {"lift_on_MATH_pp": lift_math, "lift_on_BenchHub_math_pp": lift_bh,
            "implied_dilution_share_if_only_MATH_test_items_affected": round(lift_bh / lift_math, 3),
            "rank_of_contaminated_BenchHub": 4, "rank_of_contaminated_MATH": 1, "n_models": 5,
            "note": "격차 6pp를 (MATH 시험 부분 비중) x 74pp로 나눈 값. 다른 8개 벤치마크에는 영향이 없다는 가정"}


# ---------------------------------------------------------------- 7. 한국어 추출 실패 표 (표 14, 15)
def extraction():
    boxed = {"gemma-3-4b": 2.01, "OLMo3-7B": 33.23, "OLMo3-32B": 87.36}
    rule = {"gemma-3-4b": 54.60, "OLMo3-7B": 19.88, "OLMo3-32B": 3.35}
    other = {"gemma-3-4b": 43.40, "OLMo3-7B": 46.90, "OLMo3-32B": 9.29}
    before = {"gemma-3-4b": 97.99, "OLMo3-7B": 66.77, "OLMo3-32B": 12.64}
    after = {"gemma-3-4b": 1.14, "OLMo3-7B": 14.81, "OLMo3-32B": 9.28}
    out = {}
    for m in boxed:
        out[m] = {"100_minus_boxed": round(100 - boxed[m], 2), "rule_plus_other": round(rule[m] + other[m], 2), "table15_before": before[m],
                  "table14_other": other[m], "table15_after": after[m]}
    out["reading"] = "표 15의 'Before'는 100 - %boxed(= rule-based + other)와 같다. 즉 'Before'는 규칙 기반 대체 추출로 회수된 분량까지 실패로 센 값이다. " \
                     "표 14의 'other'는 같은 파이프라인의 규칙 기반 대체 후 실패이며 gemma-3-4b에서 43.4%인데 표 15 'After'는 1.14%이다."
    # 표 18·22의 Gemma3-4B 한국어 점수
    out["gemma3_4b_ko_overall_random"] = 19.0
    out["gemma3_4b_en_overall_random"] = 50.0
    out["gemma3_4b_ko_value_align_acc"] = 6.8
    return out


# ---------------------------------------------------------------- 8. 세부 범주 칸의 문항 수 추정 (표 19, 20)
def infer_n(vals, cap=3000):
    for n in range(1, cap + 1):
        ok = True
        for v in vals:
            k = round(v * n / 100)
            if abs(round(100 * k / n, 1) - v) > 0.051:
                ok = False
                break
        if ok:
            return n
    return None


def cell_n():
    out = {}
    for key, rows in (("en", D["t19_en_fine"]), ("ko", D["t20_ko_fine"])):
        ns = []
        small = []
        for r in rows:
            n = infer_n(r["v"])
            ns.append(n)
            if n is not None and n < 30:
                small.append((r["group"] + "/" + r["name"], n))
        arr = np.array([x if x is not None else 3000 for x in ns])
        out[key] = {"cells": len(rows), "n_inferred_lt30": int((arr < 30).sum()), "n_inferred_lt100": int((arr < 100).sum()),
                    "n_unresolved_ge3000_or_none": int(sum(1 for x in ns if x is None)), "median_n": float(np.median(arr)),
                    "min_n": int(arr.min()), "small_cells": small}
        # 영어 표 19의 모델 열 수
        out[key]["model_columns"] = len(rows[0]["v"])
    return out


COLS19 = ["Llama3-70B", "Ministral-8B", "Mistral-Small-24B", "Mixtral-8x22B", "Mixtral-8x7B", "OLMo3-7B", "OLMo3-32B", "OLMo3.1-32B",
          "Qwen3-14B", "Qwen3-30B-A3B", "Qwen3-32B", "Qwen3-4B", "Qwen3-8B", "Qwen3-Next-80B", "Gemma3-12B", "Gemma3-4B"]
GROUP_COL = {"Art & Sports": 0, "Culture": 1, "HASS": 2, "Science": 3, "Social Intelligence": 4, "Tech.": 5}


def coarse_from_fine():
    """세부 범주 칸의 추정 문항 수 n_c를 가중치로 표 19·20을 거친 범주로 합쳐 표 17·18과 비교한다."""
    out = {}
    for key, rows, cols, t_main in (("en", D["t19_en_fine"], COLS19, D["t17_en"]), ("ko", D["t20_ko_fine"], [c for c in COLS19 if c != "Mixtral-8x22B"], D["t18_ko"])):
        main = {short(r["name"]): r["v"] for r in t_main}
        ncell = [infer_n(r["v"]) for r in rows]
        res = {"n_sum_by_group": {}, "max_abs_diff_by_group_pp": {}, "mean_abs_diff_by_group_pp": {}}
        for g, gi in GROUP_COL.items():
            idx = [i for i, r in enumerate(rows) if r["group"] == g]
            n = np.array([ncell[i] for i in idx], float)
            res["n_sum_by_group"][g] = int(n.sum())
            diffs = []
            for ci, c in enumerate(cols):
                if c not in main:
                    continue
                w = sum(rows[i]["v"][ci] * ncell[i] for i in idx) / n.sum()
                diffs.append(abs(w - main[c][gi]))
            res["max_abs_diff_by_group_pp"][g] = round(max(diffs), 2)
            res["mean_abs_diff_by_group_pp"][g] = round(float(np.mean(diffs)), 2)
        out[key] = res
    return out


def flip_noise_actual_n(X, n_art, n_sci):
    """Art & Sports 대 Science에서 뒤집힌 31쌍 중, 추정 n(세부 칸 합, 다중 라벨 중복이 있어 과대 추정)으로 두 범주 모두 95%로 구분되는 쌍."""
    cnt = tot = 0
    for i, j in itertools.combinations(range(15), 2):
        da, db = X[i, 0] - X[j, 0], X[i, 3] - X[j, 3]
        if da * db < 0:
            tot += 1
            pa, pb = (X[i, 0] + X[j, 0]) / 200, (X[i, 3] + X[j, 3]) / 200
            sa = math.sqrt(2 * pa * (1 - pa) / n_art) * 100
            sb = math.sqrt(2 * pb * (1 - pb) / n_sci) * 100
            cnt += (abs(da) > 1.96 * sa and abs(db) > 1.96 * sb)
    return {"n_art": n_art, "n_sci": n_sci, "flips": tot, "both_orders_resolved_at_95": cnt}


def noise_floor_actual_n(X, nsum):
    """6개 주제 범주의 프로필 격차에서 순수 표집 잡음 기댓값(정규 근사). 범주별 n은 세부 칸 합."""
    ns = [nsum[g] for g in GROUP_COL]
    vals = []
    for i, j in itertools.combinations(range(15), 2):
        se = [math.sqrt((X[i, c] / 100 * (1 - X[i, c] / 100) + X[j, c] / 100 * (1 - X[j, c] / 100)) / ns[c]) * 100 for c in range(6)]
        vals.append(0.798 * float(np.mean(se)))
    return round(float(np.median(vals)), 2)


def main():
    R["1_counts"] = counts()
    R["2_categorizer"] = categorizer()
    en_names, X17, ranks17, r17 = rankings("en", D["t17_en"])
    R["3_rankings_en_table17"] = r17
    R["3_flip_noise_art_vs_science_en"] = flip_noise(X17, 0, 3, 0, 0)
    R["3_profile_gap_en"] = profile_gaps(X17)
    cf = coarse_from_fine()
    R["8b_coarse_from_fine_consistency"] = cf
    R["3_flip_noise_art_vs_science_en_est_n"] = flip_noise_actual_n(X17, cf["en"]["n_sum_by_group"]["Art & Sports"], cf["en"]["n_sum_by_group"]["Science"])
    R["3_profile_gap_noise_floor_subject_est_n_en"] = noise_floor_actual_n(X17, cf["en"]["n_sum_by_group"])
    R["3_profile_gap_noise_floor_subject_6cats_by_n"] = noise_floor_profile_gap(X17)
    ko_names, X18, ranks18, r18 = rankings("ko", D["t18_ko"])
    R["3_rankings_ko_table18"] = r18
    R["3_ko_extra"] = {"mean_rank_range_subject": round(float(rank_ranges(ranks18, list(range(6))).mean()), 2), "models_with_range_ge3_subject": int((rank_ranges(ranks18, list(range(6))) >= 3).sum()),
                       "en_mean_rank_range_subject": round(float(rank_ranges(ranks17, list(range(6))).mean()), 2), "en_models_with_range_ge3_subject": int((rank_ranges(ranks17, list(range(6))) >= 3).sum()),
                       "ko_rank_range_per_model_subject": {ko_names[i]: int(rank_ranges(ranks18, list(range(6)))[i]) for i in range(15)}}
    R["4_sampling_en_table21"] = sampling(D["t21_en_sampling"], "en")
    R["4_sampling_ko_table22"] = sampling(D["t22_ko_sampling"], "ko")
    R["5_custom_table23"] = custom(D["t23_custom"], D["t21_en_sampling"], D["t22_ko_sampling"])
    R["6_contamination_table24"] = contamination()
    R["7_extraction_tables14_15"] = extraction()
    R["8_cell_n_tables19_20"] = cell_n()
    (ROOT / "analysis" / "recompute_results.json").write_text(json.dumps(R, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    print("saved recompute_results.json")


if __name__ == "__main__":
    main()
