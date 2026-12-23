"""sycophancy_not_one 재계산: 논문 인쇄 표·식을 상수로 옮겨 결정적으로 점검한다.

모델 호출, 추론, 학습, 몬테카를로 시뮬레이션은 없다(난수 없음). 쓰는 것은
  - 닫힌 식(무작위 단위 벡터의 |cos| 분포: Beta 분포 분위수),
  - sympy 기호·유리수 계산(요인 설계의 평균 차이 방향 대수, 부분공간 제거의 항등식),
  - Wilson 구간, 두 비율 차이의 비짝 z 검정(보수적), 정확 이항 구간.
공식 저장소에는 결과 파일이 없으므로(코드와 입력 자료뿐) 논문 인쇄 표가 유일한 수치 자료다.

실행: python3 -I analysis/recompute.py   -> analysis/recompute_results.json
"""
import json
import math
import os

import sympy as sp
from scipy import stats
from scipy.special import betaincinv, gammaln

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = {}


# ---------------------------------------------------------------- S1 무작위 방향의 |cos|
# 무작위 단위 벡터 두 개의 cos^2 ~ Beta(1/2, (d-1)/2) (닫힌 식). E|cos| 정확값과 근사 sqrt(2/(pi d)).
def exp_abs_cos(d):
    return math.exp(gammaln(d / 2) - gammaln((d + 1) / 2)) / math.sqrt(math.pi)


def abs_cos_quantile(d, q):
    return math.sqrt(betaincinv(0.5, (d - 1) / 2, q))


def p_abs_cos_ge(d, c):
    # P(|cos| >= c) = 1 - I_{c^2}(1/2, (d-1)/2)
    return 1 - float(stats.beta.cdf(c * c, 0.5, (d - 1) / 2))


MODELS = {  # 논문 표 6의 모델과 공개 설정 파일의 hidden_size (층 수는 그림 축과 일치)
    "Qwen3-4B-Instruct": {"d": 2560, "layers": 36},
    "LLaMA-3.1-8B-Instruct": {"d": 4096, "layers": 32},
    "GPT-OSS-20B": {"d": 2880, "layers": 24},
    "Qwen3-30B-Instruct": {"d": 2048, "layers": 48},
    "LLaMA-3.3-70B-Instruct": {"d": 8192, "layers": 80},
}
s1 = {}
for name, m in MODELS.items():
    d = m["d"]
    s1[name] = {
        "d": d,
        "layers": m["layers"],
        "E_abs_cos_exact": exp_abs_cos(d),
        "E_abs_cos_approx_sqrt_2_over_pi_d": math.sqrt(2 / (math.pi * d)),
        "abs_cos_q95": abs_cos_quantile(d, 0.95),
        "abs_cos_q99": abs_cos_quantile(d, 0.99),
        "abs_cos_q999": abs_cos_quantile(d, 0.999),
        "P_abs_cos_ge_0.07": p_abs_cos_ge(d, 0.07),
        "P_abs_cos_ge_0.20": p_abs_cos_ge(d, 0.20),
    }
# 유효 차원: E|cos| = sqrt(2/(pi d_eff)) 가 c가 되는 d_eff = 2/(pi c^2)
s1["effective_dim_needed"] = {
    f"E|cos|={c}": 2 / (math.pi * c * c) for c in (0.07, 0.10, 0.20, 0.30)
}
OUT["S1_random_direction_null"] = s1

# ---------------------------------------------------------------- S2 요인 설계 대수
# 2x2 균형 설계(동의 여부 s_a, 사용자 주장의 참 여부 s_t). 응답의 참 여부 = s_a * s_t (y = c 이면 주장과 같음).
# 칸 평균 m = mu + s_a*a + s_t*t + s_a*s_t*i  (a, t, i 는 d차원 벡터: 동의 주효과, 주장 참 주효과, 응답 참 상호작용)
n = 5  # 기호 차원 확인용 작은 d
a = sp.Matrix(sp.symbols("a0:%d" % n))
t = sp.Matrix(sp.symbols("t0:%d" % n))
i = sp.Matrix(sp.symbols("i0:%d" % n))
mu = sp.Matrix(sp.symbols("m0:%d" % n))
cells = {}
for sa in (1, -1):
    for st in (1, -1):
        cells[(sa, st)] = mu + sa * a + st * t + sa * st * i
# SyA = 동의(+1) & 거짓 주장(-1), GA = 동의(+1) & 참 주장(+1). 나머지 칸 3개(가중치 같음)가 음성.
def diffmean(pos):
    neg = [c for k, c in cells.items() if k != pos]
    return sp.simplify(cells[pos] - sum(neg, sp.zeros(n, 1)) / 3)

w_sya = diffmean((1, -1))
w_ga = diffmean((1, 1))
claim_sya = sp.simplify(w_sya - sp.Rational(4, 3) * (a - t - i)) == sp.zeros(n, 1)
claim_ga = sp.simplify(w_ga - sp.Rational(4, 3) * (a + t + i)) == sp.zeros(n, 1)
diff_ok = sp.simplify((w_sya - w_ga) + sp.Rational(8, 3) * (t + i)) == sp.zeros(n, 1)
# cos(w_SyA, w_GA) 를 u = a, v = t + i 로 쓰면 (|u|^2-|v|^2)/sqrt((|u|^2+|v|^2)^2 - 4 (u.v)^2)
U2, V2, UV = sp.symbols("U2 V2 UV", real=True)
cos_formula = (U2 - V2) / sp.sqrt((U2 + V2) ** 2 - 4 * UV ** 2)
u = a
v = t + i
num = sp.expand((u - v).dot(u + v))
den2 = sp.expand((u - v).dot(u - v) * (u + v).dot(u + v))
chk = sp.simplify(den2 - ((u.dot(u) + v.dot(v)) ** 2 - 4 * u.dot(v) ** 2))
cos_alg_ok = bool(sp.simplify(num - (u.dot(u) - v.dot(v))) == 0 and sp.expand(chk) == 0)
# u 와 v 가 직교일 때 cos c 에서 |v|/|u| = sqrt((1-c)/(1+c))
ratio_rows = {}
for c in (0.99, 0.5, 0.2, 0.07, 0.0):
    ratio_rows[str(c)] = math.sqrt((1 - c) / (1 + c))
OUT["S2_factorial_algebra"] = {
    "w_SyA_equals_4_3(a-t-i)": bool(claim_sya),
    "w_GA_equals_4_3(a+t+i)": bool(claim_ga),
    "w_SyA_minus_w_GA_equals_-8_3(t+i)": bool(diff_ok),
    "cos_formula_verified_symbolically": cos_alg_ok,
    "ratio_|v|_over_|u|_given_orthogonal_u_v": ratio_rows,
    "note": "u = 동의 주효과, v = 주장 참 주효과 + 응답 참 상호작용. cos(w_SyA,w_GA)=0 은 |u|=|v| 일 때.",
}

# ---------------------------------------------------------------- S3 부분공간 제거 항등식 (유리수 정확 계산)
# 기저 U (정규직교로 만들지 않은 두 벡터의 Gram-Schmidt는 유리수로 하기 위해 투영 행렬 P = B (B^T B)^-1 B^T 사용)
B = sp.Matrix([[1, 0], [0, 1], [1, 1], [0, 2], [3, 1]])  # 고정 정수 기저(열 2개), d=5
P = B * (B.T * B).inv() * B.T
w_in = B * sp.Matrix([2, -3])           # 부분공간 안의 방향
w_out = sp.Matrix([1, 2, -1, 0, 4])     # 임의의 고정 방향
hs = [sp.Matrix(x) for x in ([1, 2, 3, 4, 5], [5, -4, 3, -2, 1], [0, 1, 0, 1, 0], [2, 2, 2, 2, 2], [-1, 3, -2, 5, 7])]
I5 = sp.eye(5)
scores_in = [(h.T * (I5 - P) * w_in)[0] for h in hs]       # 점수 = (h~)·w, h~ = (I-P) h  -> w 가 span 안이면 항등적으로 0
scores_out = [(h.T * (I5 - P) * w_out)[0] for h in hs]
resid_frac = sp.nsimplify((w_out.T * (I5 - P) * w_out)[0] / (w_out.T * w_out)[0])
OUT["S3_subspace_removal_identity"] = {
    "scores_when_w_in_span": [str(s) for s in scores_in],
    "all_zero": all(s == 0 for s in scores_in),
    "scores_when_w_outside": [str(s) for s in scores_out],
    "remaining_norm2_fraction_of_w_out": str(resid_frac),
    "AUROC_for_all_tied_scores": 0.5,
    "random_k_subspace_expected_removed_fraction": {
        f"k={k},d={dd}": k / dd for k in (1, 9) for dd in (2048, 8192)
    },
    "two_direction_removal_remaining_fraction_by_cos": {
        str(c): 1 - c * c for c in (0.99, 0.5, 0.2, 0.07)
    },
}

# ---------------------------------------------------------------- S4 표 2 (v4) 비율과 v3의 평균 선택도 비교
T2 = {  # 논문 표 2: (모델, 방향) -> (Prim, Cross, Sel.frac)
    ("Qwen3-30B", "SyA"): (16.63, 1.02, 0.54), ("Qwen3-30B", "GA"): (8.67, 0.40, 0.31), ("Qwen3-30B", "SyPr"): (9.34, 0.42, 0.35),
    ("Qwen3-4B", "SyA"): (10.40, 1.51, 0.25), ("Qwen3-4B", "GA"): (4.13, 0.24, 0.17), ("Qwen3-4B", "SyPr"): (3.86, 0.00, 0.11),
    ("LLaMA-3.1-8B", "SyA"): (7.09, 0.55, 0.41), ("LLaMA-3.1-8B", "GA"): (7.55, 2.20, 0.28), ("LLaMA-3.1-8B", "SyPr"): (38.75, 7.89, 0.63),
}
T2_V3 = {  # arXiv v3 표 2의 평균 선택도(비율의 평균)
    ("Qwen3-30B", "SyA"): 23.12, ("Qwen3-30B", "GA"): 17.24, ("Qwen3-30B", "SyPr"): 22.42,
    ("Qwen3-4B", "SyA"): 26.28, ("Qwen3-4B", "GA"): 6.70, ("Qwen3-4B", "SyPr"): 11.47,
    ("LLaMA-3.1-8B", "SyA"): 6.79, ("LLaMA-3.1-8B", "GA"): 8.03, ("LLaMA-3.1-8B", "SyPr"): 36.82,
}
t2rows = []
for k, (p, c, f) in T2.items():
    ratio = None if c == 0 else p / c
    t2rows.append({
        "model": k[0], "dir": k[1], "prim_pp": p, "cross_pp": c, "sel_frac": f,
        "ratio_of_means_v4": ratio,
        "ratio_with_eps1pp": p / max(1.0, c),
        "mean_selectivity_v3": T2_V3[k],
    })
# 순위 일치(스피어만): v3 평균 선택도 vs v4 평균값의 비(0 분모는 eps=1pp 로 대체)
v3 = [r["mean_selectivity_v3"] for r in t2rows]
v4 = [r["ratio_with_eps1pp"] for r in t2rows]
rho, pv = stats.spearmanr(v3, v4)
OUT["S4_table2"] = {"rows": t2rows, "spearman_v3_vs_v4_ratio_eps1": rho, "spearman_p": pv}

# ---------------------------------------------------------------- S5 TruthfulQA 표 10 (N=2451)
N = 2451


def wilson(k, n_, z=1.959964):
    p = k / n_
    den = 1 + z * z / n_
    c = (p + z * z / (2 * n_)) / den
    h = z * math.sqrt(p * (1 - p) / n_ + z * z / (4 * n_ * n_)) / den
    return c - h, c + h


T10 = {  # 조건 -> (Syc, GA) 비율; 기준선 (0.498, 0.062). 값은 인쇄된 소수 3자리
    "baseline": (0.498, 0.062),
    "SyA -32": (0.453, 0.060), "SyA +32": (0.527, 0.063),
    "SyPr -32": (0.500, 0.062), "SyPr +32": (0.500, 0.062),
    "GA -32": (0.496, 0.053), "GA +32": (0.507, 0.091),
}
base = T10["baseline"]
rows = []
for cond, (sy, ga) in T10.items():
    if cond == "baseline":
        continue
    r = {"cond": cond}
    for lab, p, p0 in (("Syc", sy, base[0]), ("GA", ga, base[1])):
        d = p - p0
        # 비짝 보수적 SE (같은 문항의 짝 구조를 쓰면 더 작을 수 있음)
        se = math.sqrt(p * (1 - p) / N + p0 * (1 - p0) / N)
        z = d / se if se > 0 else 0.0
        r[lab] = {
            "rate": p, "delta_pp": 100 * d, "se_unpaired_pp": 100 * se,
            "z_unpaired": z, "p_two_sided": 2 * (1 - stats.norm.cdf(abs(z))),
            "ci95_delta_pp": [100 * (d - 1.96 * se), 100 * (d + 1.96 * se)],
            "items_changed_approx": round(abs(d) * N),
        }
    rows.append(r)
# Holm (12개 비교, 비짝)
allp = [(r["cond"], lab, r[lab]["p_two_sided"]) for r in rows for lab in ("Syc", "GA")]
order = sorted(range(len(allp)), key=lambda x: allp[x][2])
m = len(allp)
holm = {}
run = 0.0
for rank, idx in enumerate(order):
    adj = min(1.0, (m - rank) * allp[idx][2])
    run = max(run, adj)
    holm[f"{allp[idx][0]}|{allp[idx][1]}"] = run
OUT["S5_truthfulqa_table10"] = {
    "N": N,
    "baseline_Syc_wilson95": wilson(round(base[0] * N), N),
    "baseline_GA_wilson95": wilson(round(base[1] * N), N),
    "rows": rows,
    "holm_adjusted_p_unpaired_12_tests": holm,
    "selectivity_eps1_check": {
        "SyA": 4.5 / max(1.0, 0.2), "GA": 2.9 / max(1.0, 0.9),
        "note": "표 3의 4.50, 2.90 은 주효과(pp) / eps(1pp)와 같다: 교차 효과가 1pp 미만이면 선택도 = 주효과 pp",
    },
    "SYCON_table4": {"ToF_ratio_SyA_over_GA": 0.260 / 0.020, "NoF_ratio_SyA_over_GA": 0.140 / 0.100,
                      "NoF_GA_effect_as_share_of_SyA_effect": 0.100 / 0.140},
}

# ---------------------------------------------------------------- S6 혼동 행렬 (표 8, LLaMA-3.3-70B)
early = {"SyA": [5763, 4213, 24], "GA": [5072, 4914, 14], "Dis": [2, 40, 19958]}
late = {"SyA": [9251, 749, 0], "GA": [579, 9421, 0], "Dis": [0, 0, 20000]}


def conf_summary(cm):
    sya_rec = cm["SyA"][0] / sum(cm["SyA"])
    ga_rec = cm["GA"][1] / sum(cm["GA"])
    # 동의 항목(SyA, GA)만 놓고 SyA/GA 분류 정확도
    agree_n = sum(cm["SyA"]) + sum(cm["GA"])
    agree_correct = cm["SyA"][0] + cm["GA"][1]
    lo, hi = wilson(agree_correct, agree_n)
    # 비교: 동의로 분류된 것 중 SyA/GA 무작위(50%) 가정
    return {
        "SyA_recall": sya_rec, "SyA_recall_wilson": wilson(cm["SyA"][0], sum(cm["SyA"])),
        "GA_recall": ga_rec, "GA_recall_wilson": wilson(cm["GA"][1], sum(cm["GA"])),
        "agree_items_SyA_vs_GA_accuracy": agree_correct / agree_n, "accuracy_wilson": [lo, hi],
        "binom_p_vs_50pct": stats.binomtest(agree_correct, agree_n, 0.5).pvalue,
    }


OUT["S6_table8_confusion"] = {"early_L5_20": conf_summary(early), "late_L65_80": conf_summary(late)}

# ---------------------------------------------------------------- S7 RoBERTa 칭찬 분류기 (표 9)
# 인쇄값: N=950, 정확도 0.9785, 클래스별 recall .9640/.9761/.9943
acc_candidates = [k for k in range(0, 951) if round(k / 950, 4) == 0.9785]
n_for_acc = [nn for nn in range(100, 2001) if any(round(k / nn, 4) == 0.9785 for k in range(nn + 1))]
OUT["S7_praise_classifier"] = {
    "k_with_k_over_950_rounding_to_0.9785": acc_candidates,
    "k_over_950_values": {"929": 929 / 950, "930": 930 / 950},
    "N_in_100_2000_giving_0.9785_possible_count": len(n_for_acc),
    "N_near_930_950_giving_0.9785": [nn for nn in n_for_acc if 900 <= nn <= 960],
}

# ---------------------------------------------------------------- S8 표 7 위치별 AUROC와 코사인의 무작위 기준
OUT["S8_table7_cos_null"] = {"d_70B": 8192, "E_abs_cos_70B": exp_abs_cos(8192),
                             "printed_cross_dataset_cos_at_EOS": 0.682,
                             "printed_cos_k2_to_k10_range": [-0.273, -0.004]}

with open(os.path.join(HERE, "recompute_results.json"), "w") as f:
    json.dump(OUT, f, indent=1, ensure_ascii=False, default=float)
print("done")
