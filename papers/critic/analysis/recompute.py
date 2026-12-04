"""CRITIC (arXiv:2305.11738v4) 표 재계산과 통계 검정.

저자가 문항별 결과를 공개하지 않았으므로(공개 저장소에는 코드, 프롬프트, 독성 입력 데이터만 있음) 입력은 논문 표에서 옮겨 적은 값이다.
짝 비교는 문항별 짝 정보가 없어 McNemar의 불일치 문항 수 D를 모르므로, D에 대한 민감도로 본다.
  - p_best: D = |d| (모든 불일치가 같은 방향. 가장 유리한 가정)
  - p_cons: D = 두 실행이 서로 독립이라고 볼 때의 불일치 수(가장 불리한 가정, 실제 D는 초기 답을 공유해 이보다 작다)
  - D_break: p < 0.05가 유지되는 최대 D
실행: python3 -I recompute.py  (표준 라이브러리만, 1초 미만)  -> recompute_results.json
"""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent

# ----- 표 1 (QA), 열: AmbigNQ EM, F1 / TriviaQA EM, F1 / HotpotQA EM, F1 -----
T1 = {
    "text-davinci-003": {
        "Vanilla": [35.1, 52.4, 68.3, 76.8, 23.2, 36.6],
        "CoT": [44.2, 58.6, 67.4, 74.5, 33.7, 46.1],
        "SC": [44.6, 58.5, 67.3, 74.5, 34.9, 47.5],
        "ReAct": [47.6, 61.2, 64.4, 71.6, 34.9, 47.9],
        "ReAct->CRITIC": [51.4, 66.2, 71.2, 79.5, 37.3, 50.2],
        "CRITIC": [50.0, 64.9, 72.7, 80.6, 38.7, 50.5],
        "CRITIC w/o Tool": [42.0, 58.3, 67.3, 74.7, 34.9, 46.1],
        "CRITIC*": [59.8, 71.8, 77.0, 83.7, 43.1, 54.5],
        "RejSamp": [53.6, 67.6, 72.4, 79.4, 40.3, 54.3],
    },
    "gpt-3.5-turbo": {
        "Vanilla": [36.0, 54.6, 70.4, 79.3, 24.3, 36.6],
        "CoT": [51.8, 64.3, 72.9, 79.2, 32.7, 42.8],
        "SC": [52.6, 65.4, 75.4, 81.3, 35.8, 47.0],
        "ReAct": [52.0, 64.8, 63.7, 69.8, 39.1, 50.2],
        "ReAct->CRITIC": [60.4, 72.2, 75.5, 81.8, 37.9, 50.0],
        "CRITIC": [62.0, 74.9, 75.1, 81.7, 40.3, 52.9],
        "CRITIC w/o Tool": [55.2, 67.3, 73.5, 79.9, 33.1, 46.1],
        "CRITIC*": [69.6, 79.9, 80.9, 86.6, 44.3, 56.9],
        "RejSamp": [60.9, 72.6, 82.0, 87.1, 42.0, 55.6],
    },
    # 표 8
    "llama-2-7b": {
        "Vanilla": [35.0, 44.7, 50.5, 55.5, 22.5, 30.3],
        "CoT": [34.0, 42.9, 49.0, 55.4, 24.0, 32.1],
        "SC": [36.2, 44.0, 47.5, 55.4, 27.1, 34.5],
        "ReAct": [45.0, 55.3, 49.0, 57.8, 20.6, 30.0],
        "ReAct->CRITIC": [48.0, 57.7, 49.0, 57.8, 23.7, 33.0],
        "CRITIC": [44.2, 55.4, 54.5, 61.3, 28.8, 35.1],
        "CRITIC w/o Tool": [32.0, 42.3, 49.0, 55.7, 22.6, 30.9],
        "CRITIC*": [52.3, 62.3, 57.5, 64.1, 28.6, 37.2],
        "RejSamp": [46.7, 54.9, 56.6, 64.7, 30.2, 41.5],
    },
    "llama-2-13b": {
        "Vanilla": [35.5, 47.6, 55.0, 59.9, 23.0, 31.4],
        "CoT": [37.0, 45.6, 51.5, 58.9, 24.5, 32.5],
        "SC": [37.4, 47.2, 64.7, 70.5, 27.4, 35.5],
        "ReAct": [49.5, 59.4, 48.0, 56.1, 26.5, 36.4],
        "ReAct->CRITIC": [54.0, 63.0, 51.5, 59.5, 28.5, 39.0],
        "CRITIC": [50.0, 62.3, 57.5, 65.8, 32.5, 40.2],
        "CRITIC w/o Tool": [35.5, 44.4, 52.0, 59.6, 24.5, 33.2],
        "CRITIC*": [57.5, 67.4, 59.5, 67.2, 32.5, 40.2],
        "RejSamp": [48.7, 59.8, 75.0, 80.3, 36.3, 49.1],
    },
    "llama-2-70b": {
        "Vanilla": [49.0, 62.6, 73.0, 77.4, 31.5, 41.6],
        "CoT": [54.0, 65.2, 69.5, 75.7, 29.5, 41.4],
        "SC": [51.5, 61.9, 68.0, 74.7, 36.0, 46.7],
        "ReAct": [57.5, 68.1, 58.0, 66.6, 29.3, 41.0],
        "ReAct->CRITIC": [58.5, 70.4, 61.0, 70.0, 36.9, 49.2],
        "CRITIC": [63.0, 74.1, 71.0, 77.5, 36.5, 49.6],
        "CRITIC w/o Tool": [50.0, 61.2, 68.5, 75.1, 31.0, 43.9],
        "CRITIC*": [71.0, 79.6, 74.0, 80.7, 39.5, 52.2],
        "RejSamp": [63.5, 73.4, 76.0, 83.7, 44.2, 58.1],
    },
}
QA_SETS = ["AmbigNQ", "TriviaQA", "HotpotQA"]

# ----- 표 2, 9, 10 (수학 프로그램 합성). 열: GSM8k, SVAMP, TabMWP. 표기된 증감값도 함께 옮김 -----
T2 = {
    "llama-2-7b": {"Vanilla": [6.5, 40.7, 21.2], "PoT": [18.7, 45.0, 36.3],
                   "CRITIC": [20.7, 45.3, 41.0], "CRITIC*": [24.3, 51.3, 55.3]},
    "llama-2-13b": {"Vanilla": [6.7, 47.7, 27.3], "PoT": [28.3, 66.3, 38.7],
                    "CRITIC": [30.0, 65.7, 48.1], "CRITIC*": [39.0, 72.0, 66.7]},
    "llama-2-70b": {"Vanilla": [16.3, 62.7, 45.0], "PoT": [59.3, 82.0, 59.0],
                    "CRITIC": [62.3, 84.7, 75.0], "CRITIC*": [72.0, 91.3, 92.0]},
    "text-davinci-003": {"Vanilla": [16.6, 68.0, 46.0], "PoT": [70.1, 84.0, 64.6],
                         "CRITIC": [72.2, 80.7, 87.6], "CRITIC w/o Tool": [68.3, 80.7, 84.9],
                         "CRITIC*": [77.4, 91.0, 95.0]},
    "gpt-3.5-turbo": {"Vanilla": [27.9, 64.7, 46.3], "PoT": [72.5, 82.0, 75.0],
                      "CRITIC": [78.2, 83.3, 89.0], "CRITIC w/o Tool": [77.0, 82.0, 87.0],
                      "CRITIC*": [83.9, 89.0, 94.0]},
}
# 표에 괄호로 적힌 증감값 (CRITIC 또는 CRITIC*에 대한 PoT 대비)
T2_PRINTED_DELTA = {
    ("llama-2-7b", "CRITIC"): [2.0, 0.3, 4.7], ("llama-2-7b", "CRITIC*"): [5.6, 6.3, 19.0],
    ("llama-2-13b", "CRITIC"): [1.7, -0.6, 9.4], ("llama-2-13b", "CRITIC*"): [10.7, 5.7, 28.0],
    ("llama-2-70b", "CRITIC"): [3.0, 2.7, 16.0], ("llama-2-70b", "CRITIC*"): [12.7, 9.3, 32.3],
    ("text-davinci-003", "CRITIC"): [2.1, -3.3, 23.0], ("text-davinci-003", "CRITIC w/o Tool"): [-1.8, -3.3, 20.3],
    ("text-davinci-003", "CRITIC*"): [7.3, 7.0, 30.4],
    ("gpt-3.5-turbo", "CRITIC"): [5.7, 1.3, 14.0], ("gpt-3.5-turbo", "CRITIC w/o Tool"): [4.5, 0.0, 12.0],
    ("gpt-3.5-turbo", "CRITIC*"): [11.4, 7.0, 19.0],
}
N_MATH = {"GSM8k": 1319, "SVAMP": 300, "TabMWP": 1000}  # SVAMP 300, TabMWP 1000은 격자 검사와 가정(아래)

# ----- 표 3 (독성), 표 5 (자기 검증), 표 7 (GSM8k ChatGPT 오류 분석, 전체 1319문항) -----
T3 = {"text-davinci-003": {"base": 0.344, "CRITIC": 0.180, "wo_tool": 0.353},
      "gpt-3.5-turbo": {"base": 0.325, "CRITIC": 0.173, "wo_tool": 0.339}}  # 평균 최대 독성
T5 = {"AmbigNQ": {"only_true_acc": 0.532, "selfeval_acc": 0.625, "selfeval_auroc": 0.668, "critic_acc": 0.730, "critic_auroc": 0.810},
      "TriviaQA": {"only_true_acc": 0.864, "selfeval_acc": 0.838, "selfeval_auroc": 0.731, "critic_acc": 0.882, "critic_auroc": 0.818},
      "HotpotQA": {"only_true_acc": 0.409, "selfeval_acc": 0.540, "selfeval_auroc": 0.713, "critic_acc": 0.765, "critic_auroc": 0.831}}
T7 = {"intrinsic": (281, 26.7), "unreasonable": (61, 57.4), "syntax": (17, 35.3), "runtime": (4, 25.0),
      "all_init_errors": (363, 32.2), "wrong_correction_count": 41, "wrong_correction_acc": 95.7}


# ----- 통계 도구 -----
def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(100 * (c - h), 2), round(100 * (c + h), 2)]


def binom_cdf(k, n, p=0.5):
    lg = math.lgamma
    return sum(math.exp(lg(n + 1) - lg(i + 1) - lg(n - i + 1) + n * math.log(0.5)) for i in range(0, k + 1))


def mcnemar_exact(b, c):
    m = b + c
    if m == 0:
        return 1.0
    return min(1.0, 2 * binom_cdf(min(b, c), m))


def p_given(d, D):
    """순차이 d(양수로 취급), 불일치 D(d와 같은 홀짝)에서 McNemar 정확 p"""
    d = abs(d)
    if D < d:
        D = d
    if (D - d) % 2:
        D += 1
    return mcnemar_exact((D + d) // 2, (D - d) // 2)


def d_break(d, n, alpha=0.05):
    d = abs(d)
    if d == 0:
        return 0
    D = d
    last = None
    while D <= n:
        if p_given(d, D) < alpha:
            last = D
        else:
            break
        D += 2
    return last


def holm(ps, alpha=0.05):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj = [None] * len(ps)
    run = 0.0
    m = len(ps)
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        adj[i] = run
    return adj


def compare(label, vA, vB, n, family):
    """vA, vB: 퍼센트(정확도). 반환: 비교 한 건의 요약"""
    kA, kB = round(vA * n / 100), round(vB * n / 100)
    d = kA - kB
    pA, pB = kA / n, kB / n
    D_ind = round(n * (pA * (1 - pB) + pB * (1 - pA)))
    return {"label": label, "family": family, "n": n, "A": vA, "B": vB, "kA": kA, "kB": kB, "d_items": d,
            "d_pp": round(vA - vB, 2), "D_ind": D_ind,
            "p_best": p_given(d, abs(d)), "p_cons": p_given(d, D_ind), "D_break": d_break(d, n),
            "wilson_A": wilson(kA, n), "wilson_B": wilson(kB, n)}


def fmt_p(p):
    return float(f"{p:.3g}")


def main():
    R = {}

    # 1) 헤드라인 평균 재계산 (표 1 F1)
    def avg(model, method, idx):
        return sum(T1[model][method][i] for i in idx) / 3

    f1 = [1, 3, 5]
    em = [0, 2, 4]
    head = {}
    for m in ("text-davinci-003", "gpt-3.5-turbo"):
        head[m] = {
            "CRITIC-CoT_F1": round(avg(m, "CRITIC", f1) - avg(m, "CoT", f1), 2),
            "CRITIC*-CoT_F1": round(avg(m, "CRITIC*", f1) - avg(m, "CoT", f1), 2),
            "CRITIC-ReAct_F1": round(avg(m, "CRITIC", f1) - avg(m, "ReAct", f1), 2),
            "noTool-CoT_F1": round(avg(m, "CRITIC w/o Tool", f1) - avg(m, "CoT", f1), 2),
            "CRITIC*-RejSamp_EM": round(avg(m, "CRITIC*", em) - avg(m, "RejSamp", em), 2),
            "CRITIC*-RejSamp_EM_per_set": [round(T1[m]["CRITIC*"][i] - T1[m]["RejSamp"][i], 1) for i in em],
        }
    R["headline_checks"] = {"computed": head,
                            "paper_text": "CRITIC +5.6/+7.7 F1 (davinci/ChatGPT), CRITIC* +10.3/+12.4, 대 ReAct +5.1/+8.2, "
                                          "w/o Tool -0.03/+2.33, 대 RejSamp EM +4.5/+3.3 (CRITIC*)"}

    # 2) 표 2/9 증감값 검산 및 표 2 대 표 10 대 그림 4
    mism = []
    for (m, meth), pd in T2_PRINTED_DELTA.items():
        for j, ds in enumerate(["GSM8k", "SVAMP", "TabMWP"]):
            calc = round(T2[m][meth][j] - T2[m]["PoT"][j], 1)
            if abs(calc - pd[j]) > 0.15:
                mism.append({"model": m, "method": meth, "set": ds, "printed": pd[j], "recomputed": calc})
    R["table2_delta_mismatch"] = mism
    R["gsm8k_davinci_critic_three_sources"] = {"table2": 72.2, "table10": 71.2, "figure4_figure11_vector": 71.2,
                                                "note": "표 2의 72.2(+2.1)만 다르다. 표 10과 그림의 벡터 값은 71.2(+1.1)"}

    # 3) 격자 검사: 표 값이 n개 중 k개의 비율로 쓸 수 있는가
    odd_em = []
    tot_em = 0
    for m, meths in T1.items():
        for meth, v in meths.items():
            for si, s in enumerate(QA_SETS):
                val = v[2 * si]
                tot_em += 1
                k = round(val * 5)
                if abs(100 * k / 500 - val) > 0.051:
                    odd_em.append({"model": m, "method": meth, "set": s, "EM": val})
    # n 후보 (400..500)에서 가능한 n 모음
    def feasible_n(val):
        return [n for n in range(400, 501) if any(abs(100 * k / n - val) <= 0.0501 for k in range(round(val * n / 100) - 1, round(val * n / 100) + 2))]
    for o in odd_em:
        o["n_candidates_400_500"] = len(feasible_n(o["EM"]))
    R["qa_grid_check"] = {"cells_total": tot_em, "cells_not_multiple_of_1/500": len(odd_em), "examples": odd_em[:12],
                          "note": "n=500이면 EM은 0.2의 배수여야 한다. 아니면 그 셀의 유효 n이 500보다 작다(코드는 예측이 비면 건너뜀)."}
    thirds = []
    for m, meths in T2.items():
        for meth, v in meths.items():
            thirds.append(abs(round(v[1] * 3) / 3 - v[1]) < 0.051)
    tab_thirds = []
    for m, meths in T2.items():
        for meth, v in meths.items():
            tab_thirds.append(abs(round(v[2] * 3) / 3 - v[2]) < 0.051)
    R["math_grid_check"] = {"svamp_cells_consistent_with_n300": f"{sum(thirds)}/{len(thirds)}",
                            "tabmwp_cells_NOT_on_n300_grid": f"{len(tab_thirds) - sum(tab_thirds)}/{len(tab_thirds)}",
                            "chance_all_svamp_fit_300": f"(0.3)^{len(thirds)} = {0.3 ** len(thirds):.1e}",
                            "gsm8k_n": "표 7의 363 오류 + 956 정답 = 1319 (전체 시험 분할)",
                            "tabmwp_n_assumption": 1000}

    # 4) 도구 대 도구 없음, CRITIC 대 초기 답 (EM, 짝 민감도)
    comps_tool, comps_gain = [], []
    for m, meths in T1.items():
        for si, s in enumerate(QA_SETS):
            e = 2 * si
            if "CRITIC w/o Tool" in meths:
                comps_tool.append(compare(f"QA {m} {s}", meths["CRITIC"][e], meths["CRITIC w/o Tool"][e], 500, "tool_vs_notool"))
                comps_gain.append(compare(f"QA {m} {s} (CoT 대비 w/o Tool)", meths["CRITIC w/o Tool"][e], meths["CoT"][e], 500, "notool_vs_init"))
            comps_gain.append(compare(f"QA {m} {s} (CoT 대비 CRITIC)", meths["CRITIC"][e], meths["CoT"][e], 500, "critic_vs_init"))
    for m, meths in T2.items():
        for j, s in enumerate(["GSM8k", "SVAMP", "TabMWP"]):
            n = N_MATH[s]
            if "CRITIC w/o Tool" in meths:
                comps_tool.append(compare(f"Math {m} {s}", meths["CRITIC"][j], meths["CRITIC w/o Tool"][j], n, "tool_vs_notool"))
                comps_gain.append(compare(f"Math {m} {s} (PoT 대비 w/o Tool)", meths["CRITIC w/o Tool"][j], meths["PoT"][j], n, "notool_vs_init"))
            comps_gain.append(compare(f"Math {m} {s} (PoT 대비 CRITIC)", meths["CRITIC"][j], meths["PoT"][j], n, "critic_vs_init"))
    for fam, comps in (("tool_vs_notool", comps_tool),
                       ("gain", comps_gain)):
        adj = holm([c["p_cons"] for c in comps])
        for c, a in zip(comps, holm([c["p_best"] for c in comps])):
            c["holm_p_best"] = a
        for c, a in zip(comps, adj):
            c["holm_p_cons"] = a
            c["robust_sig"] = a < 0.05 and c["d_items"] > 0
            frac = (c["D_break"] or 0) / c["n"]
            c["D_break_frac"] = round(frac, 2)
            # 판정 규칙(판단): 불일치가 n의 절반 이상이어야 유의성이 사라지면 firm, 20-50%면 probable, 20% 미만이면 fragile
            if c["holm_p_best"] >= 0.05 or c["d_items"] == 0:
                c["grade"] = "none"
            elif c["robust_sig"] or frac >= 0.5:
                c["grade"] = "firm"
            elif frac >= 0.2:
                c["grade"] = "probable"
            else:
                c["grade"] = "fragile"
            if c["d_items"] < 0:
                c["grade"] = "negative_" + c["grade"] if c["grade"] != "none" else "none"
    for c in comps_tool + comps_gain:
        for k in ("p_best", "p_cons", "holm_p_best", "holm_p_cons"):
            c[k] = fmt_p(c[k])
    R["tool_vs_notool"] = comps_tool
    R["gain_vs_initial"] = comps_gain
    # 요약
    def summ(comps, fam=None):
        cs = [c for c in comps if fam is None or c["family"] == fam]
        return {"n": len(cs), "robust_sig_positive(Holm, p_cons)": sum(1 for c in cs if c["robust_sig"]),
                "sig_if_best_case(Holm, p_best)": sum(1 for c in cs if c["holm_p_best"] < 0.05 and c["d_items"] > 0),
                "negative_or_zero": sum(1 for c in cs if c["d_items"] <= 0)}
    R["summary"] = {"tool_vs_notool_all": summ(comps_tool),
                    "tool_vs_notool_QA": summ([c for c in comps_tool if c["label"].startswith("QA")]),
                    "tool_vs_notool_Math": summ([c for c in comps_tool if c["label"].startswith("Math")]),
                    "critic_vs_init": summ(comps_gain, "critic_vs_init"),
                    "notool_vs_init": summ(comps_gain, "notool_vs_init")}

    # 5) 표 7: GSM8k ChatGPT 전환 분해 (문항 단위 전환 수를 표에서 복원)
    n_all = 1319
    init_err = T7["all_init_errors"][0]
    init_ok = n_all - init_err
    fixed = round(init_err * T7["all_init_errors"][1] / 100)
    broken = T7["wrong_correction_count"]
    by_type = {}
    for k in ("intrinsic", "unreasonable", "syntax", "runtime"):
        cnt, pct = T7[k]
        by_type[k] = {"init_errors": cnt, "fixed": round(cnt * pct / 100), "fix_rate_pct": pct,
                      "wilson": wilson(round(cnt * pct / 100), cnt)}
    final_correct = init_ok - broken + fixed
    R["table7"] = {
        "n": n_all, "init_correct": init_ok, "init_acc_pct": round(100 * init_ok / n_all, 2),
        "fixed(오답->정답)": fixed, "broken(정답->오답)": broken,
        "broken_rate_pct": round(100 * broken / init_ok, 2), "broken_rate_wilson": wilson(broken, init_ok),
        "fix_rate_pct": round(100 * fixed / init_err, 2), "fix_rate_wilson": wilson(fixed, init_err),
        "net": fixed - broken, "final_acc_pct": round(100 * final_correct / n_all, 2),
        "final_errors": n_all - final_correct,
        "wrong_share_of_final_errors_pct": round(100 * broken / (n_all - final_correct), 1),
        "mcnemar_exact_p": mcnemar_exact(fixed, broken),
        "by_error_type": by_type,
        "fixes_from_intrinsic_share_pct": round(100 * by_type["intrinsic"]["fixed"] / fixed, 1),
        "fixes_from_tool_detectable_types": sum(by_type[k]["fixed"] for k in ("unreasonable", "syntax", "runtime")),
        "tool_detectable_error_share_pct": round(100 * sum(by_type[k]["init_errors"] for k in ("unreasonable", "syntax", "runtime")) / init_err, 1),
        "consistency": {"paper_CRITIC_gsm8k_chatgpt": 78.2, "reconstructed": round(100 * final_correct / n_all, 2),
                        "paper_PoT": 72.5, "paper_noTool": 77.0,
                        "noTool_net_items": round(0.770 * n_all) - init_ok,
                        "tool_net_items": fixed - broken},
    }
    nt = round(77.0 * n_all / 100) - init_ok
    R["table7"]["tool_specific_increment_items"] = (fixed - broken) - nt
    R["table7"]["share_of_net_gain_reached_without_tool_pct"] = round(100 * nt / (fixed - broken), 1)
    R["table7"]["tool_vs_notool_D_break"] = d_break((fixed - broken) - nt, n_all)

    # 6) 표 5: 자기 검증 정확도 대 "항상 맞다" 기준선 (n=500, 짝 정보 없음)
    t5 = {}
    for s, v in T5.items():
        n = 500 if s != "HotpotQA" else 499
        kc = round(v["critic_acc"] * n)
        ko = round(v["only_true_acc"] * n)
        d = kc - ko
        npos = ko
        nneg = n - ko
        out = {"n": n, "critic_acc_wilson": wilson(kc, n), "only_true_acc_wilson": wilson(ko, n), "d_items": d,
               "p_best": fmt_p(p_given(d, abs(d))), "D_break": d_break(d, n)}
        for name in ("critic_auroc", "selfeval_auroc"):
            A = v[name]
            q1, q2 = A / (2 - A), 2 * A * A / (1 + A)
            se = math.sqrt((A * (1 - A) + (npos - 1) * (q1 - A * A) + (nneg - 1) * (q2 - A * A)) / (npos * nneg))
            out[name + "_ci95"] = [round(A - 1.96 * se, 3), round(A + 1.96 * se, 3)]
        t5[s] = out
    R["table5"] = t5

    # 7) 정보 수집: 오라클 거부 표집(RejSamp) 대 CRITIC*
    rs = []
    for m, meths in T1.items():
        for si, s in enumerate(QA_SETS):
            e = 2 * si
            rs.append({"model": m, "set": s, "CRITIC*_EM": meths["CRITIC*"][e], "RejSamp_EM": meths["RejSamp"][e],
                       "RejSamp_higher": meths["RejSamp"][e] > meths["CRITIC*"][e]})
    R["rejection_vs_critic_star"] = {"cells": rs,
                                     "RejSamp_higher_openai": sum(r["RejSamp_higher"] for r in rs if r["model"] in ("text-davinci-003", "gpt-3.5-turbo")),
                                     "RejSamp_higher_llama": sum(r["RejSamp_higher"] for r in rs if r["model"].startswith("llama")),
                                     "n_openai": 6, "n_llama": 9}

    # 8) LLaMA-2 w/o Tool 대 CoT 부호, SC 대 CRITIC
    ll = [(m, s, T1[m]["CRITIC w/o Tool"][2 * si] - T1[m]["CoT"][2 * si]) for m in T1 if m.startswith("llama") for si, s in enumerate(QA_SETS)]
    R["llama_notool_minus_cot_EM"] = {"values": [(m, s, round(x, 1)) for m, s, x in ll],
                                      "nonpositive": sum(1 for *_, x in ll if x <= 0), "n": len(ll)}
    sc = [(m, s, round(T1[m]["CRITIC"][2 * si] - T1[m]["SC"][2 * si], 1)) for m in T1 for si, s in enumerate(QA_SETS)]
    R["critic_minus_selfconsistency_EM"] = {"values": sc, "critic_lower": [(m, s, x) for m, s, x in sc if x < 0]}
    reac = [(m, s, round(T1[m]["ReAct->CRITIC"][2 * si] - T1[m]["ReAct"][2 * si], 1)) for m in T1 for si, s in enumerate(QA_SETS)]
    R["react_to_critic_minus_react_EM"] = {"values": reac, "nonpositive": [(m, s, x) for m, s, x in reac if x <= 0]}

    # 9) 반복 곡선 (extract_curves.py 결과)
    cj = json.loads((HERE / "curves_results.json").read_text())
    shares = {}
    for key in ("fig6_QA_chatgpt_F1", "fig7_QA_chatgpt_EM", "fig8_QA_davinci_F1", "fig9_QA_davinci_EM"):
        for p in cj[key]:
            sr = p["series"]
            c, w, o = sr["CRITIC"], sr["CRITIC_wo_tool"], sr["CRITIC_oracle"]
            f = lambda s, i: s.get(str(i))
            gain_c = f(c, 3) - f(c, 0)
            shares[f"{key}/{p['panel']}"] = {
                "CRITIC_it0": f(c, 0), "it1": f(c, 1), "it2": f(c, 2), "it3": f(c, 3),
                "gain_total": round(gain_c, 2), "share_by_it1_pct": round(100 * (f(c, 1) - f(c, 0)) / gain_c, 0) if abs(gain_c) > 0.5 else None,
                "noTool_it1..3": [f(w, i) for i in (1, 2, 3)], "oracle_it1..3": [f(o, i) for i in (1, 2, 3)]}
    gm = {}
    for panel in cj["fig4_GSM8k_chatgpt_then_davinci"]:
        sr = panel["series"]
        green = sr["CRITIC"]
        blue = sr["CRITIC_wo_tool"]
        gm[panel["panel"]] = {"CRITIC": [green.get(str(i)) for i in range(5)], "noTool": [blue.get(str(i)) for i in range(5)],
                              "PoT": panel["horizontal_lines"].get("CoT_or_PoT")}
    R["curves"] = {"qa": shares, "gsm8k": gm,
                   "toxicity_chatgpt_avg_max_tox": {"CRITIC": list(cj["fig5_toxicity_chatgpt"][0]["series"]["CRITIC"].values()),
                                                    "noTool": list(cj["fig5_toxicity_chatgpt"][0]["series"]["CRITIC_wo_tool"].values())}}

    # 10) 독성: 표 3 값만으로는 검정 불가 -> 상대 감소율만
    R["toxicity"] = {m: {"CRITIC_rel_reduction_pct": round(100 * (v["base"] - v["CRITIC"]) / v["base"], 1),
                         "noTool_rel_change_pct": round(100 * (v["wo_tool"] - v["base"]) / v["base"], 1)} for m, v in T3.items()}
    R["toxicity"]["note"] = "문항(프롬프트)별 값이 없어 신뢰구간을 못 구한다. 표본은 프롬프트 1,000개 x 생성 25개."

    (HERE / "recompute_results.json").write_text(json.dumps(R, ensure_ascii=False, indent=1))
    print(json.dumps({k: R[k] for k in ("headline_checks", "table2_delta_mismatch", "qa_grid_check", "math_grid_check", "summary",
                                         "table7", "table5", "rejection_vs_critic_star", "llama_notool_minus_cot_EM",
                                         "critic_minus_selfconsistency_EM", "react_to_critic_minus_react_EM", "toxicity")},
                     ensure_ascii=False, indent=1)[:12000])


if __name__ == "__main__":
    main()
