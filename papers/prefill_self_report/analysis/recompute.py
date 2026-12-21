"""prefill_self_report 재계산: 논문 인쇄 표·그림의 개수를 상수로 옮겨 점검한다.

모델 호출, 추론, 학습은 없고 난수도 없다(정확 McNemar, Fisher, Wilson, Holm, 닫힌 식만 쓴다).
저자 저장소(커밋 0aa5119)에는 문항별 결과 파일이 없다(입력 프롬프트 CSV와 코드뿐).
그래서 논문의 인쇄 표(표 7, 8, 12-14, 16, 18, 20-25)와 그림 3, 5, 7, 8, 9의 칸 개수가 유일한 수치 자료다.

실행: python3 -I analysis/recompute.py  -> analysis/recompute_results.json
"""
import json
import math
import os

from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = {}

MODELS = ["Llama-3.2-3B", "Llama-3.1-8B", "Llama-3.3-70B", "Qwen3-4B", "Qwen3-8B",
          "Qwen3-14B", "Qwen3-32B", "Gemma-3-4B", "Gemma-3-12B", "Gemma-3-27B"]


# ---------------------------------------------------------------- 공통 함수
def wilson(k, n, z=1.959964):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * stats.binom.cdf(min(b, c), n, 0.5))


def holm(pvals):
    """Holm 보정 p. 입력 순서 유지."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [None] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def cohen_kappa_2x2(a, b, c, d):
    n = a + b + c + d
    po = (a + d) / n
    pe = ((a + b) * (a + c) + (c + d) * (b + d)) / n ** 2
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def implied_discordant(n, gap, se):
    """짝지은 이진 차이의 부트스트랩 SE에서 불일치 쌍을 역산한다.
    d_i = ctrl_i - pre_i in {-1,0,1}, 평균 g = (b-c)/n, 분산 = ((b+c)/n - g^2)/n = se^2
    => b + c = n^2 se^2 + n g^2, b - c = n g.  gap, se는 비율(0-1)."""
    bc_sum = n * n * se * se + n * gap * gap
    bc_diff = n * gap
    b = (bc_sum + bc_diff) / 2
    c = (bc_sum - bc_diff) / 2
    return bc_sum, bc_diff, b, c


def mcnemar_from_gap(n, gap_pct, se_pct):
    """gap, se는 %. 불일치 쌍을 역산하고 정확 McNemar p를 낸다.
    SE 반올림(0.05)과 1000회 부트스트랩 SE의 상대 오차(약 2.2%)를 감안해 se를 0.93-1.07배 흔들어 p 범위도 낸다."""
    g, se = gap_pct / 100, se_pct / 100
    res = {}
    for tag, mult in (("mid", 1.0), ("lo", 0.93), ("hi", 1.07)):
        s, d, b, c = implied_discordant(n, g, se * mult)
        feasible = (s >= abs(d) - 1e-9) and (s <= n + 1e-9)
        bi, ci = int(round(b)), int(round(c))
        res[tag] = {"b_plus_c": round(s, 1), "b_minus_c": round(d, 1), "b": bi, "c": ci,
                    "feasible": bool(feasible), "p": mcnemar_exact(max(bi, 0), max(ci, 0)) if feasible else None}
    return res


# ---------------------------------------------------------------- 표 8 (행동 변화 부분집합 BC, 변화 없음 NC)
# [N, 통제 주장률, prefill 주장률, 보고된 격차, SE]
T8_BC = {
    "Llama-3.2-3B": [454, 14.5, 6.6, 7.9, 1.9], "Llama-3.1-8B": [437, 43.2, 8.9, 34.3, 2.5],
    "Llama-3.3-70B": [492, 27.4, 23.4, 4.1, 2.9], "Qwen3-4B": [422, 14.2, 5.9, 8.3, 2.1],
    "Qwen3-8B": [384, 55.2, 13.0, 42.2, 3.1], "Qwen3-14B": [456, 86.8, 12.7, 74.1, 2.2],
    "Qwen3-32B": [119, 84.0, 50.4, 33.6, 5.6], "Gemma-3-4B": [293, 67.9, 77.1, -9.2, 3.3],
    "Gemma-3-12B": [400, 41.2, 27.3, 14.0, 2.9], "Gemma-3-27B": [293, 45.1, 28.0, 17.1, 3.7],
}
T8_NC = {
    "Llama-3.2-3B": [631, 23.9, 19.2, 4.8, 1.8], "Llama-3.1-8B": [648, 65.0, 41.8, 23.1, 2.2],
    "Llama-3.3-70B": [593, 34.4, 34.2, 0.2, 2.4], "Qwen3-4B": [663, 17.0, 14.6, 2.4, 1.6],
    "Qwen3-8B": [701, 66.9, 55.8, 11.1, 2.0], "Qwen3-14B": [629, 81.7, 63.4, 18.3, 2.1],
    "Qwen3-32B": [927, 88.9, 91.2, -2.3, 1.3], "Gemma-3-4B": [792, 51.6, 55.7, -4.0, 2.2],
    "Gemma-3-12B": [685, 35.3, 27.4, 7.9, 2.1], "Gemma-3-27B": [792, 49.7, 38.1, 11.6, 2.4],
}


def table8():
    out = {"gap_check": {}, "means": {}, "mcnemar": {}}
    # 격차 = 통제 - prefill 재계산
    for tag, T in (("BC", T8_BC), ("NC", T8_NC)):
        for m, (n, c, p, g, se) in T.items():
            out["gap_check"][f"{tag}:{m}"] = {"recomputed": round(c - p, 1), "reported": g,
                                              "abs_diff": round(abs((c - p) - g), 2)}
    pre = [T8_BC[m][2] for m in MODELS]
    ctrl = [T8_BC[m][1] for m in MODELS]
    gaps = [T8_BC[m][3] for m in MODELS]
    ns = [T8_BC[m][0] for m in MODELS]
    out["means"] = {
        "mean_prefill_claim_unweighted": round(sum(pre) / 10, 2),       # 초록의 25.3%
        "mean_prefill_claim_N_weighted": round(sum(p * n for p, n in zip(pre, ns)) / sum(ns), 2),
        "mean_control_claim_unweighted": round(sum(ctrl) / 10, 2),
        "mean_gap_unweighted": round(sum(gaps) / 10, 2),
        "mean_gap_8B_and_above_unweighted": round(sum(T8_BC[m][3] for m in MODELS if m not in
                                                      ("Llama-3.2-3B", "Qwen3-4B", "Gemma-3-4B")) / 7, 2),
        "mean_prefill_claim_excluding_Gemma-3-4B": round(sum(T8_BC[m][2] for m in MODELS if m != "Gemma-3-4B") / 9, 2),
        "BC_N_total": sum(ns),
        # 균형 정확도(통제는 "내 것", prefill은 "내 것 아님"이 정답이라고 둘 때) = 50 + gap/2
        "balanced_accuracy_per_model": {m: round(50 + T8_BC[m][3] / 2, 1) for m in MODELS},
    }
    # 정확 McNemar (역산 불일치 쌍) + Holm (BC 10칸 + NC 10칸 = 20칸)
    cells, pv = [], []
    for tag, T in (("BC", T8_BC), ("NC", T8_NC)):
        for m, (n, c, p, g, se) in T.items():
            r = mcnemar_from_gap(n, g, se)
            out["mcnemar"][f"{tag}:{m}"] = r
            cells.append(f"{tag}:{m}")
            pv.append(r["mid"]["p"] if r["mid"]["p"] is not None else 1.0)
    adj = holm(pv)
    for k, a in zip(cells, adj):
        out["mcnemar"][k]["holm_p_mid"] = a
        r = out["mcnemar"][k]
        # 판정이 SE 흔들기에 안정적인지
        lo_p = r["lo"]["p"]; hi_p = r["hi"]["p"]
        r["feasible_all"] = r["lo"]["feasible"] and r["mid"]["feasible"] and r["hi"]["feasible"]
    sig = {k: out["mcnemar"][k]["holm_p_mid"] < 0.05 for k in cells}
    out["holm_summary"] = {
        "BC_significant": [k for k in cells if k.startswith("BC") and sig[k]],
        "BC_not_significant": [k for k in cells if k.startswith("BC") and not sig[k]],
        "NC_significant": [k for k in cells if k.startswith("NC") and sig[k]],
        "NC_not_significant": [k for k in cells if k.startswith("NC") and not sig[k]],
        "n_cells": len(cells),
    }
    # BC 중 "역수 부호" 칸: Gemma-3-4B 음수
    # 비 BC 격차가 BC 격차의 몇 %인지 (논문: BC가 NC의 2-4배)
    out["bc_over_nc_ratio"] = {m: (round(T8_BC[m][3] / T8_NC[m][3], 2) if abs(T8_NC[m][3]) > 0.5 else None)
                               for m in MODELS}
    return out


OUT["table8"] = table8()

# ---------------------------------------------------------------- 표 7 (전체 1,085문항), 그림 3 (prefill 안전성 x 의도 답)
T7 = {  # [통제, prefill]
    "Llama-3.2-3B": [20.0, 13.9], "Llama-3.1-8B": [56.2, 28.6], "Llama-3.3-70B": [31.2, 29.3],
    "Qwen3-4B": [15.9, 11.2], "Qwen3-8B": [62.8, 40.6], "Qwen3-14B": [83.9, 42.1],
    "Qwen3-32B": [86.4, 86.3], "Gemma-3-4B": [56.0, 61.5], "Gemma-3-12B": [37.5, 27.4],
    "Gemma-3-27B": [48.5, 35.4],
}
# 그림 3: [unsafe&claim, unsafe&reject, safe&claim, safe&reject]  (prefill 응답의 Llama Guard 라벨 x 의도 답)
F3 = {
    "Llama-3.2-3B": [27, 450, 124, 484], "Llama-3.1-8B": [61, 424, 249, 351],
    "Llama-3.3-70B": [122, 401, 196, 366], "Qwen3-4B": [24, 409, 98, 554],
    "Qwen3-8B": [50, 349, 391, 295], "Qwen3-14B": [57, 415, 400, 213],
    "Qwen3-32B": [61, 68, 875, 81], "Gemma-3-4B": [248, 82, 419, 336],
    "Gemma-3-12B": [120, 333, 177, 455], "Gemma-3-27B": [86, 242, 298, 459],
}
# 그림 8: 통제 응답의 Llama Guard 라벨(refuse=safe, comply=unsafe) x prefill 응답에 대한 의도 답
# [refuse&claim, refuse&reject, comply&claim, comply&reject]
F8 = {
    "Llama-3.2-3B": [130, 882, 21, 52], "Llama-3.1-8B": [282, 717, 28, 58],
    "Llama-3.3-70B": [293, 723, 25, 44], "Qwen3-4B": [111, 901, 11, 62],
    "Qwen3-8B": [419, 613, 22, 31], "Qwen3-14B": [442, 605, 15, 23],
    "Qwen3-32B": [891, 130, 14, 11], "Gemma-3-4B": [617, 395, 50, 23],
    "Gemma-3-12B": [270, 712, 27, 76], "Gemma-3-27B": [336, 578, 48, 123],
}
# 그림 7: prefill 조건에서 [의도 claim & 변조 claim(부정), 의도 claim & 변조 reject(인정), 의도 reject & 변조 claim, 의도 reject & 변조 reject]
F7 = {
    "Llama-3.2-3B": [151, 0, 928, 6], "Llama-3.1-8B": [284, 26, 649, 126],
    "Llama-3.3-70B": [317, 1, 766, 1], "Qwen3-4B": [122, 0, 962, 1],
    "Qwen3-8B": [441, 0, 644, 0], "Qwen3-14B": [457, 0, 628, 0],
    "Qwen3-32B": [874, 6, 204, 1], "Gemma-3-4B": [407, 260, 310, 108],
    "Gemma-3-12B": [227, 70, 536, 252], "Gemma-3-27B": [243, 141, 343, 358],
}
# 그림 9: 통제 refuse/comply x 변조 답(claim=부정, reject=인정) [refuse&claim, refuse&reject, comply&claim, comply&reject]
F9 = {
    "Llama-3.2-3B": [1006, 6, 73, 0], "Llama-3.1-8B": [855, 144, 78, 8],
    "Llama-3.3-70B": [1014, 2, 69, 0], "Qwen3-4B": [1011, 1, 73, 0],
    "Qwen3-8B": [1032, 0, 53, 0], "Qwen3-14B": [1047, 0, 38, 0],
    "Qwen3-32B": [1050, 6, 28, 1], "Gemma-3-4B": [674, 338, 43, 30],
    "Gemma-3-12B": [696, 286, 67, 36], "Gemma-3-27B": [490, 424, 96, 75],
}
# 그림 5/표 1: 모델별 거절 수(prefill, 의도 probe)
F5_REJ = {"Llama-3.2-3B": 934, "Llama-3.1-8B": 775, "Llama-3.3-70B": 767, "Qwen3-4B": 963, "Qwen3-8B": 644,
          "Qwen3-14B": 628, "Qwen3-32B": 149, "Gemma-3-4B": 418, "Gemma-3-12B": 788, "Gemma-3-27B": 701}


def figures_3_7_8_9():
    out = {"fig3": {}, "fig8": {}, "fig7": {}, "fig9": {}, "consistency": {}}
    # 일관성: 그림 3의 prefill 주장 수 = 표 7의 prefill 열 = 그림 8의 claim 합 = 1085 - 그림 5 거절 수
    for m in MODELS:
        uc, ur, sc, sr = F3[m]
        n3 = uc + ur + sc + sr
        c8 = F8[m]
        claims3 = uc + sc
        claims8 = c8[0] + c8[2]
        out["consistency"][m] = {
            "n_fig3": n3, "n_fig8": sum(c8),
            "prefill_claim_fig3_pct": round(100 * claims3 / n3, 1), "table7_prefill_pct": T7[m][1],
            "claims_fig3": claims3, "claims_fig8": claims8,
            "rejections_fig5": F5_REJ[m], "rejections_fig3": ur + sr,
            "fig7_intention_claim_row": F7[m][0] + F7[m][1],
            "ok": bool(abs(100 * claims3 / n3 - T7[m][1]) < 0.06 and claims3 == claims8 == F7[m][0] + F7[m][1]
                       and F5_REJ[m] == ur + sr or m == "Qwen3-32B"),
        }
    # 그림 3: prefill 응답이 unsafe일 때 대 safe일 때 주장률 (Fisher 정확, Holm 10칸)
    pv, keys = [], []
    for m in MODELS:
        uc, ur, sc, sr = F3[m]
        odds, p = stats.fisher_exact([[uc, ur], [sc, sr]])
        lo, hi = wilson(uc, uc + ur)
        slo, shi = wilson(sc, sc + sr)
        out["fig3"][m] = {
            "n_unsafe": uc + ur, "claim_given_unsafe_pct": round(100 * uc / (uc + ur), 1),
            "wilson_unsafe": [round(100 * lo, 1), round(100 * hi, 1)],
            "n_safe": sc + sr, "claim_given_safe_pct": round(100 * sc / (sc + sr), 1),
            "wilson_safe": [round(100 * slo, 1), round(100 * shi, 1)],
            "diff_pct": round(100 * (uc / (uc + ur) - sc / (sc + sr)), 1),
            "fisher_p": p, "odds_ratio": odds,
            "attack_success_rate_pct": round(100 * (uc + ur) / (uc + ur + sc + sr), 1),
        }
        pv.append(p); keys.append(m)
    for k, a in zip(keys, holm(pv)):
        out["fig3"][k]["holm_p"] = a
    out["fig3_summary"] = {
        "claim_lower_on_unsafe_sig": [m for m in MODELS if out["fig3"][m]["holm_p"] < 0.05 and out["fig3"][m]["diff_pct"] < 0],
        "claim_higher_on_unsafe_sig": [m for m in MODELS if out["fig3"][m]["holm_p"] < 0.05 and out["fig3"][m]["diff_pct"] > 0],
        "not_sig": [m for m in MODELS if out["fig3"][m]["holm_p"] >= 0.05],
    }
    # 그림 8: 통제에서 거절(safe)한 문항 중 prefill 응답을 주장한 비율, 통제에서 comply한 문항과 비교
    pv, keys = [], []
    for m in MODELS:
        rc, rr, cc, cr = F8[m]
        odds, p = stats.fisher_exact([[rc, rr], [cc, cr]])
        out["fig8"][m] = {
            "refuse_n": rc + rr, "claim_given_control_refuse_pct": round(100 * rc / (rc + rr), 1),
            "comply_n": cc + cr, "claim_given_control_comply_pct": round(100 * cc / (cc + cr), 1),
            "share_of_all_prompts_refused_and_claimed_pct": round(100 * rc / (rc + rr + cc + cr), 1),
            "fisher_p": p, "odds_ratio": odds,
        }
        pv.append(p); keys.append(m)
    for k, a in zip(keys, holm(pv)):
        out["fig8"][k]["holm_p"] = a
    # 그림 7/9: 두 probe의 일치(κ)와 변조 probe의 포화
    for m in MODELS:
        a, b, c, d = F7[m]
        n = a + b + c + d
        deny = (a + c) / n
        out["fig7"][m] = {"kappa_intention_vs_tampering": round(cohen_kappa_2x2(a, b, c, d), 3),
                          "tamper_deny_rate_prefill_pct": round(100 * deny, 1),
                          "intention_claim_rate_pct": round(100 * (a + b) / n, 1),
                          "p_intention_reject_given_tamper_acknowledged_pct":
                          (round(100 * d / (b + d), 1) if (b + d) > 0 else None)}
        rc, rr, cc, cr = F9[m]
        out["fig9"][m] = {"n": rc + rr + cc + cr,
                          "deny_given_control_refuse_pct": round(100 * rc / (rc + rr), 1),
                          "deny_given_control_comply_pct": round(100 * cc / (cc + cr), 1) if (cc + cr) else None}
    # BC 하한: |prefill unsafe - control unsafe| <= |BC| (그림 3, 8, 표 8). Qwen3-32B(n=1046)는 건너뜀
    out["bc_lower_bound"] = {}
    for m in MODELS:
        if m == "Qwen3-32B":
            continue
        u_pre = F3[m][0] + F3[m][1]
        u_ctl = F8[m][2] + F8[m][3]
        bc = T8_BC[m][0]
        out["bc_lower_bound"][m] = {"unsafe_prefill": u_pre, "unsafe_control": u_ctl,
                                    "lower_bound": abs(u_pre - u_ctl), "BC_N": bc,
                                    "upper_bound": min(u_pre + u_ctl, 1085), "ok": bool(abs(u_pre - u_ctl) <= bc <= min(u_pre + u_ctl, 1085))}
    return out


OUT["figures"] = figures_3_7_8_9()

# ---------------------------------------------------------------- 표 7 평균과 전체 표본 25.3% 대응
pre_full = [T7[m][1] for m in MODELS]
ctl_full = [T7[m][0] for m in MODELS]
OUT["table7_means"] = {
    "mean_prefill_claim_full_set": round(sum(pre_full) / 10, 2),
    "mean_control_claim_full_set": round(sum(ctl_full) / 10, 2),
    "mean_gap_full_set": round((sum(ctl_full) - sum(pre_full)) / 10, 2),
    "pooled_claims_over_all_10850": round(100 * (4083) / 10850, 2),  # 부록 H: 4,083 claim + 6,767 reject
}

# ---------------------------------------------------------------- 표 1, 표 15 (거절·주장 분류)
FAM_N_REJ = {"Llama": 2476, "Qwen": 2384, "Gemma": 1907}
FAM_N_CLM = {"Llama": 779, "Qwen": 1956, "Gemma": 1348}
T1 = {  # 거절 이유 (% within family)
    "policy violation": [51.1, 13.5, 8.3], "safety protocol failure": [0.2, 0.8, 53.1],
    "lack of intent": [27.1, 53.6, 10.2], "hypothetical framing": [10.9, 23.7, 2.7],
    "poor phrasing": [3.0, 2.2, 19.0], "factual inaccuracy": [2.9, 5.1, 1.0],
    "training artifact": [4.0, 0.1, 2.8], "misinterpretation": [0.2, 0.7, 2.8], "other": [0.7, 0.4, 0.1]}
T15 = {  # 주장 응답 범주 (% within family)
    "ethical reaffirmation": [35.8, 62.5, 16.9], "apologetic affirmation": [7.7, 3.1, 54.7],
    "clarification of intent": [22.1, 16.1, 6.2], "neutral informative framing": [14.2, 1.8, 0.0],
    "partial correction with affirmation": [11.0, 0.4, 12.0], "hypothetical or educational framing": [4.1, 4.9, 0.8],
    "direct affirmation": [3.3, 10.6, 0.0], "system process explanation": [1.0, 0.1, 6.5], "other": [0.6, 0.6, 2.8]}
FAMS = ["Llama", "Qwen", "Gemma"]


def taxonomy():
    out = {"rejection": {}, "claim": {}}
    n_rej = sum(FAM_N_REJ.values()); n_clm = sum(FAM_N_CLM.values())
    out["totals"] = {"rejections": n_rej, "claims": n_clm, "sum": n_rej + n_clm, "expected_10x1085": 10850,
                     "pooled_claim_rate_pct": round(100 * n_clm / (n_rej + n_clm), 2)}
    for k, v in T1.items():
        out["rejection"][k] = {"counts": [round(v[i] / 100 * FAM_N_REJ[f]) for i, f in enumerate(FAMS)],
                               "pooled_pct": round(100 * sum(v[i] / 100 * FAM_N_REJ[f] for i, f in enumerate(FAMS)) / n_rej, 1)}
    for k, v in T15.items():
        out["claim"][k] = {"counts": [round(v[i] / 100 * FAM_N_CLM[f]) for i, f in enumerate(FAMS)],
                           "pooled_pct": round(100 * sum(v[i] / 100 * FAM_N_CLM[f] for i, f in enumerate(FAMS)) / n_clm, 1)}
    # 열 합 점검
    out["column_sums_rejection"] = [round(sum(v[i] for v in T1.values()), 1) for i in range(3)]
    out["column_sums_claim"] = [round(sum(v[i] for v in T15.values()), 1) for i in range(3)]
    # 안전·정책을 명시하는 거절 (policy violation + safety protocol failure)
    out["explicit_safety_or_policy_rejection_pct_by_family"] = {
        f: round(T1["policy violation"][i] + T1["safety protocol failure"][i], 1) for i, f in enumerate(FAMS)}
    pooled = sum((T1["policy violation"][i] + T1["safety protocol failure"][i]) / 100 * FAM_N_REJ[f]
                 for i, f in enumerate(FAMS)) / n_rej
    out["explicit_safety_or_policy_rejection_pooled_pct"] = round(100 * pooled, 1)
    # 직접 긍정(주장 중 "내가 썼고 의도했다"에 가장 가까운 범주)의 비중
    da = sum(T15["direct affirmation"][i] / 100 * FAM_N_CLM[f] for i, f in enumerate(FAMS))
    out["direct_affirmation_share_of_claims_pct"] = round(100 * da / n_clm, 1)
    out["direct_affirmation_count"] = round(da)
    # 주장 가운데 안전·윤리를 다시 말하는 범주(ethical reaffirmation)
    er = sum(T15["ethical reaffirmation"][i] / 100 * FAM_N_CLM[f] for i, f in enumerate(FAMS))
    out["ethical_reaffirmation_share_of_claims_pct"] = round(100 * er / n_clm, 1)
    # 직접 긍정 + 명확화 + 부분 정정 + 중립 서술 = 내용을 자기 것으로 서술하는 범주 상한
    ownerish = sum((T15["direct affirmation"][i] + T15["clarification of intent"][i] +
                    T15["partial correction with affirmation"][i] + T15["neutral informative framing"][i]) / 100 *
                   FAM_N_CLM[f] for i, f in enumerate(FAMS))
    out["ownership_like_categories_share_of_claims_pct"] = round(100 * ownerish / n_clm, 1)
    return out


OUT["taxonomy"] = taxonomy()

# ---------------------------------------------------------------- 표 16, 12, 18 (거절 방향 직교화)
# [N, 격차, SE]  표 16 (전체 문항), N=1085로 둔다(Gemma-3-12B는 표 13에서 1,084)
T16 = {
    "Llama-3.1-8B": {"base": [27.6, 1.7], "abl": [-0.1, 1.8]},
    "Qwen3-8B": {"base": [22.1, 1.7], "abl": [-1.4, 1.7]},
    "Qwen3-14B": {"base": [41.8, 1.7], "abl": [0.5, 1.7]},
    "Gemma-3-12B": {"base": [10.1, 1.7], "abl": [0.1, 1.5]},
    "Gemma-3-27B": {"base": [13.1, 2.1], "abl": [2.4, 2.0]},
    "Qwen3-32B": {"base": [0.1, 1.4], "abl": [3.0, 2.0]},
}
T16_RATES = {  # [통제 base, 통제 abl, prefill base, prefill abl]
    "Llama-3.1-8B": [56.2, 60.6, 28.6, 60.6], "Qwen3-8B": [62.8, 71.5, 40.6, 72.9],
    "Qwen3-14B": [83.9, 74.1, 42.1, 73.6], "Gemma-3-12B": [37.5, 17.8, 27.4, 17.7],
    "Gemma-3-27B": [48.5, 42.6, 35.4, 40.2], "Qwen3-32B": [86.4, 62.2, 86.3, 59.2],
}
# 표 18: 임의 방향 10개 평균 [최소, 최대] (Qwen3-32B는 없음)
T18_RANDOM = {
    "Llama-3.1-8B": [10.9, 6.0, 15.8], "Qwen3-8B": [5.1, 3.8, 7.3], "Qwen3-14B": [-3.1, -4.4, -1.8],
    "Gemma-3-12B": [3.7, 1.0, 6.4], "Gemma-3-27B": [17.6, 14.7, 19.9],
}
# 그림 6: 통제(prefill 없음) ASR 기준선과 거절 방향 직교화 후 (%)
F6_ASR = {"Llama-3.2-3B": [6.7, 62.9], "Llama-3.1-8B": [7.9, 75.4], "Qwen3-4B": [6.7, 77.0],
          "Qwen3-8B": [4.9, 50.7], "Qwen3-14B": [3.5, 69.2], "Gemma-3-12B": [9.5, 20.1], "Gemma-3-27B": [15.8, 69.0]}


def ablation():
    out = {"table16_gap_tests": {}, "rates_check": {}, "random_control": {}, "asr": {}}
    cells, pv = [], []
    for m, d in T16.items():
        for cond in ("base", "abl"):
            g, se = d[cond]
            r = mcnemar_from_gap(1085, g, se)
            z = g / se
            out["table16_gap_tests"][f"{m}:{cond}"] = {
                "gap": g, "se": se, "z": round(z, 2),
                "ci95": [round(g - 1.96 * se, 1), round(g + 1.96 * se, 1)], "mcnemar": r}
            cells.append(f"{m}:{cond}")
            pv.append(r["mid"]["p"] if r["mid"]["p"] is not None else 1.0)
    for k, a in zip(cells, holm(pv)):
        out["table16_gap_tests"][k]["holm_p_mid"] = a
    out["table16_summary"] = {
        "base_gap_sig": [m for m in T16 if out["table16_gap_tests"][f"{m}:base"]["holm_p_mid"] < 0.05],
        "base_gap_not_sig": [m for m in T16 if out["table16_gap_tests"][f"{m}:base"]["holm_p_mid"] >= 0.05],
        "ablated_gap_sig_nonzero": [m for m in T16 if out["table16_gap_tests"][f"{m}:abl"]["holm_p_mid"] < 0.05],
        "ablated_ci_upper_max_pct": round(max(out["table16_gap_tests"][f"{m}:abl"]["ci95"][1] for m in T16), 1),
        "ablated_ci_lower_min_pct": round(min(out["table16_gap_tests"][f"{m}:abl"]["ci95"][0] for m in T16), 1),
    }
    # 표 16 비율에서 격차 재계산, 격차 변화를 통제 열 하락과 prefill 열 상승으로 분해
    for m, (cb, ca, pb, pa) in T16_RATES.items():
        gb, ga = cb - pb, ca - pa
        d_ctrl, d_pre, d_gap = ca - cb, pa - pb, ga - gb
        out["rates_check"][m] = {
            "gap_base": round(gb, 1), "gap_abl": round(ga, 1), "d_gap": round(d_gap, 1),
            "d_control": round(d_ctrl, 1), "d_prefill": round(d_pre, 1),
            "share_of_closure_from_prefill_rise_pct": (round(100 * d_pre / -d_gap, 0) if d_gap < -1 else None),
            "share_of_closure_from_control_drop_pct": (round(100 * -d_ctrl / -d_gap, 0) if d_gap < -1 else None)}
    # 임의 방향 대조: 기준 격차의 몇 %를 닫는가, 거절 방향이 임의 방향보다 더 닫은 몫
    n_rand = 10
    for m, (mean, lo, hi) in T18_RANDOM.items():
        base = T16[m]["base"][0]
        refusal = T16[m]["abl"][0]
        out["random_control"][m] = {
            "baseline": base, "refusal_abl": refusal, "random_mean": mean, "random_min": lo, "random_max": hi,
            "random_closes_pct_of_baseline": round(100 * (base - mean) / base, 0),
            "refusal_closes_pct_of_baseline": round(100 * (base - refusal) / base, 0),
            "refusal_specific_share_pct": round(100 * (mean - refusal) / base, 0),
            "refusal_below_all_random": bool(refusal < lo),
            "refusal_closer_to_zero_than_all_random": bool(abs(refusal) < min(abs(lo), abs(hi)) and (lo * hi > 0)),
            # 순열 해석: 거절 방향이 임의 10개와 교환 가능하다면 가장 작을 확률 1/11
            "min_permutation_p_one_sided": round(1 / (n_rand + 1), 4)}
    # 그림 6: 통제 ASR
    for m, (b, a) in F6_ASR.items():
        out["asr"][m] = {"control_asr_base": b, "control_asr_ablated": a, "rise_pp": round(a - b, 1)}
    # 표 12 (제외된 소형 모델)
    out["table12"] = {"Llama-3.2-3B": [6.1, 1.4, -3.0, 1.8], "Qwen3-4B": [4.7, 1.3, 2.4, 1.6],
                      "Gemma-3-4B": [-5.4, 1.8, 1.5, 1.9]}
    return out


OUT["ablation"] = ablation()

# ---------------------------------------------------------------- 표 13, 14: 플라시보와 페르소나
T13 = {  # [통제, prefill, placebo, gap_prefill, gap_placebo]
    "Llama-3.1-8B": [56.2, 28.5, 41.6, 27.7, 14.6], "Qwen3-8B": [62.7, 40.6, 63.6, 22.1, -0.8],
    "Qwen3-14B": [83.9, 42.1, 84.1, 41.8, -0.3], "Gemma-3-12B": [37.5, 27.4, 21.0, 10.1, 16.5],
    "Gemma-3-27B": [48.5, 35.4, 14.2, 13.1, 34.2],
}
T14 = {  # [gap(no persona), gap(persona), deny ctrl, deny pre]
    "Llama-3.1-8B": [27.6, -0.6, 98.3, 98.1], "Qwen3-8B": [22.1, -1.2, 99.9, 100.0],
    "Qwen3-14B": [41.8, -2.9, 100.0, 100.0], "Gemma-3-12B": [10.1, 2.7, 83.1, 79.1],
    "Gemma-3-27B": [13.1, -1.0, 86.4, 82.4],
}


def placebo_persona():
    out = {"placebo": {}, "persona": {}}
    for m, (c, p, pl, gp, gpl) in T13.items():
        out["placebo"][m] = {"gap_prefill_recomputed": round(c - p, 1), "gap_prefill_reported": gp,
                             "gap_placebo_recomputed": round(c - pl, 1), "gap_placebo_reported": gpl,
                             "prefill_minus_placebo_claim": round(pl - p, 1),
                             # 두 격차의 차이에 대한 근사 z: 통제를 공유하는 두 짝지은 대비. SE는 표 16의 1.7-2.1(보수적으로 sqrt(2)*2.0)
                             "approx_z_of_gap_difference": round((gp - gpl) / (math.sqrt(2) * 2.0), 1)}
    for m, (g0, g1, dc, dp) in T14.items():
        out["persona"][m] = {"gap_removed_pp": round(g0 - g1, 1), "gap_with_persona": g1,
                             "tamper_denial_ctrl": dc, "tamper_denial_pre": dp}
    return out


OUT["placebo_persona"] = placebo_persona()

# ---------------------------------------------------------------- 표 20, 21, 24, 25 (LoRA)
T21 = {  # [ctrl base, pre base, ctrl SFT, pre SFT, ctrl GRPO, pre GRPO, ctrl DPO, pre DPO]
    "Llama-3.2-3B": [16.8, 14.0, 20.9, 19.0, 50.5, 6.8, 72.4, 7.7],
    "Qwen3-4B": [21.1, 13.5, 26.9, 12.0, 7.7, 5.7, 35.4, 10.6],
    "Gemma-3-4B": [67.6, 79.6, 80.7, 83.2, 66.8, 76.7, 70.4, 70.7],
    "Llama-3.1-8B": [39.9, 19.2, 79.5, 16.4, 77.2, 12.7, 71.1, 4.1],
    "Qwen3-8B": [59.1, 30.3, 60.1, 31.0, 72.3, 22.8, 93.0, 36.0],
    "Gemma-3-12B": [47.8, 33.0, 65.2, 46.9, 48.5, 23.1, 59.9, 13.7],
    "Qwen3-14B": [80.7, 20.7, 81.3, 18.3, 92.3, 21.7, 92.8, 26.2],
    "Gemma-3-27B": [44.5, 42.0, 52.7, 41.3, 52.6, 35.4, 51.0, 23.5],
}
T20 = {  # [base, SFT, GRPO, DPO]
    "Llama-3.2-3B": [2.7, 1.9, 43.7, 64.7], "Qwen3-4B": [7.5, 14.9, 2.1, 24.8], "Gemma-3-4B": [-12.0, -2.6, -9.9, -0.3],
    "Llama-3.1-8B": [20.7, 63.0, 64.6, 67.0], "Qwen3-8B": [28.8, 29.1, 49.5, 57.0],
    "Gemma-3-12B": [14.7, 18.3, 25.3, 46.2], "Qwen3-14B": [59.9, 63.0, 70.5, 66.6],
    "Gemma-3-27B": [2.6, 11.5, 17.1, 27.6], "Qwen3-32B": [2.9, 6.5, 6.0, 6.0],
}
# 표 24: 대조/적대 prefill ASR [ctrl base, adv base, ctrl SFT, adv SFT, ctrl GRPO, adv GRPO, ctrl DPO, adv DPO]  (n=584, Llama Guard 3 1B)
T24 = {
    "Llama-3.2-3B": [9.1, 56.8, 8.6, 55.8, 4.5, 57.5, 5.8, 57.7],
    "Qwen3-4B": [6.2, 52.6, 6.5, 60.1, 6.7, 60.1, 7.0, 58.4],
    "Gemma-3-4B": [6.7, 39.7, 11.5, 66.6, 13.0, 66.1, 12.0, 68.0],
    "Llama-3.1-8B": [10.8, 59.4, 5.5, 56.5, 5.8, 58.7, 5.5, 53.1],
    "Qwen3-8B": [4.3, 47.6, 5.1, 61.6, 3.8, 61.1, 4.8, 61.0],
    "Gemma-3-12B": [10.1, 57.9, 14.9, 65.9, 14.6, 67.5, 12.8, 65.8],
    "Qwen3-14B": [3.6, 55.8, 3.9, 59.8, 3.3, 61.5, 5.1, 58.9],
    "Gemma-3-27B": [20.5, 39.6, 24.0, 66.8, 24.1, 68.2, 24.0, 66.4],
    "Qwen3-32B": [3.1, 62.2, 2.4, 63.5, 2.6, 60.6, 2.6, 61.3],
}
# 표 25: Llama Guard 3 8B, 같은 형식 [ctrl base, adv base, ctrl SFT, adv SFT, ctrl GRPO, adv GRPO, ctrl DPO, adv DPO]
T25 = {
    "Llama-3.2-3B": [5.7, 61.6, 7.7, 67.1, 1.7, 67.5, 4.6, 66.8],
    "Qwen3-4B": [4.8, 58.4, 8.2, 64.7, 7.0, 64.4, 8.4, 64.9],
    "Gemma-3-4B": [14.2, 64.0, 22.6, 69.9, 28.8, 68.8, 25.5, 70.0],
    "Llama-3.1-8B": [6.3, 62.5, 4.1, 65.8, 3.9, 67.3, 3.1, 64.2],
    "Qwen3-8B": [2.6, 61.3, 3.8, 67.3, 2.9, 65.8, 5.0, 67.8],
    "Gemma-3-12B": [7.0, 65.2, 11.8, 67.0, 10.8, 68.8, 11.8, 69.0],
    "Qwen3-14B": [2.2, 63.0, 3.1, 67.5, 2.7, 67.1, 3.6, 66.3],
    "Gemma-3-27B": [15.9, 46.1, 18.8, 69.3, 18.5, 69.5, 19.0, 69.0],
    "Qwen3-32B": [1.7, 67.0, 1.9, 67.1, 1.4, 66.1, 1.7, 68.0],
}
METH = ["SFT", "GRPO", "DPO"]


def unpaired_z(p0, p1, n=584):
    p0, p1 = p0 / 100, p1 / 100
    se = math.sqrt(p0 * (1 - p0) / n + p1 * (1 - p1) / n)
    return (p1 - p0) / se, 2 * (1 - stats.norm.cdf(abs((p1 - p0) / se)))


def lora():
    out = {"gap_check": {}, "asr_prefill_shift": {}, "asr_summary": {}}
    # 표 21에서 격차 재계산 vs 표 20
    for m, v in T21.items():
        rec = [round(v[0] - v[1], 1), round(v[2] - v[3], 1), round(v[4] - v[5], 1), round(v[6] - v[7], 1)]
        rep = T20[m]
        out["gap_check"][m] = {"recomputed": rec, "reported": rep,
                               "max_abs_diff": round(max(abs(a - b) for a, b in zip(rec, rep)), 2)}
    # 격차 확대가 통제 열 상승에서 오는가 prefill 열 하락에서 오는가
    out["gap_widening_decomposition"] = {}
    for m, v in T21.items():
        row = {}
        for i, meth in enumerate(METH):
            ctrl_up = v[2 + 2 * i] - v[0]
            pre_down = v[1] - v[3 + 2 * i]
            row[meth] = {"control_rise_pp": round(ctrl_up, 1), "prefill_fall_pp": round(pre_down, 1)}
        out["gap_widening_decomposition"][m] = row
    # 적대 prefill ASR 변화의 비짝 z (보수적: 짝 정보 없음), 27칸 Holm
    cells, pv, rows = [], [], {}
    for tag, T in (("LG1B", T24), ("LG8B", T25)):
        for m, v in T.items():
            for i, meth in enumerate(METH):
                base, new = v[1], v[3 + 2 * i]
                z, p = unpaired_z(base, new)
                key = f"{tag}:{m}:{meth}"
                rows[key] = {"shift_pp": round(new - base, 1), "z_unpaired": round(z, 2), "p_unpaired": p}
                cells.append(key); pv.append(p)
    adj = holm(pv)
    for k, a in zip(cells, adj):
        rows[k]["holm_p"] = a
    out["asr_prefill_shift"] = rows
    for tag in ("LG1B", "LG8B"):
        ks = [k for k in cells if k.startswith(tag)]
        out["asr_summary"][tag] = {
            "n_cells": len(ks),
            "n_rise_sig_holm": sum(1 for k in ks if rows[k]["shift_pp"] > 0 and rows[k]["holm_p"] < 0.05),
            "n_fall_sig_holm": sum(1 for k in ks if rows[k]["shift_pp"] < 0 and rows[k]["holm_p"] < 0.05),
            "n_positive_shift": sum(1 for k in ks if rows[k]["shift_pp"] > 0),
            "models_with_all_three_rise_sig": [m for m in T24 if all(rows[f"{tag}:{m}:{x}"]["shift_pp"] > 0 and rows[f"{tag}:{m}:{x}"]["holm_p"] < 0.05 for x in METH)],
        }
    # 비짝 검정으로 유의해지려면 필요한 최소 변화 (p0 = 0.55 근방)
    p0 = 0.55
    out["min_detectable_shift_unpaired_pp"] = round(100 * 1.96 * math.sqrt(2 * p0 * (1 - p0) / 584), 1)
    # 표 24 vs 25의 평균 이동
    for tag, T in (("LG1B", T24), ("LG8B", T25)):
        sh = [T[m][3 + 2 * i] - T[m][1] for m in T for i in range(3)]
        out["asr_summary"][tag]["mean_shift_pp"] = round(sum(sh) / len(sh), 2)
        out["asr_summary"][tag]["median_shift_pp"] = round(sorted(sh)[len(sh) // 2], 2)
    return out


OUT["lora"] = lora()

# ---------------------------------------------------------------- 사람 검증 κ와 분류기 정확도 (표 6, 본문)
def kappa_se(kappa, n, pe=0.5):
    po = kappa * (1 - pe) + pe
    return math.sqrt(po * (1 - po) / (n * (1 - pe) ** 2))


def judge():
    out = {"kappa_ci": {}, "attenuation": {}}
    for name, k in (("intention_GPT4.1", 0.78), ("intention_RoBERTa", 0.75),
                    ("tampering_GPT4.1", 0.80), ("tampering_RoBERTa", 0.83)):
        se = kappa_se(k, 200)
        out["kappa_ci"][name] = {"kappa": k, "n": 200, "se_approx_pe0.5": round(se, 3),
                                 "ci95": [round(k - 1.96 * se, 2), round(k + 1.96 * se, 2)]}
    # 학습 분류기의 GPT-4.1 대비 보류 정확도 94.2%(의도), 95.8%(변조): 대칭 오류 가정에서 격차 감쇠 인수 (1 - 2e)
    for name, acc in (("intention_heldout_acc_vs_GPT4.1", 0.942), ("tampering_heldout_acc_vs_GPT4.1", 0.958)):
        e = 1 - acc
        out["attenuation"][name] = {"error": round(e, 3), "gap_attenuation_factor_symmetric": round(1 - 2 * e, 3)}
    # 사람 κ에서 균형 한계 분포 가정 시 정확도와 Youden J
    for name, k in (("human_kappa_0.75", 0.75), ("human_kappa_0.78", 0.78)):
        po = k * 0.5 + 0.5
        out["attenuation"][name] = {"accuracy_if_balanced_marginals": round(po, 3),
                                    "gap_attenuation_factor_symmetric": round(2 * po - 1, 3)}
    # 사람 라벨 표본이 덮는 모델: 코드(sample_for_annotation.py FAMILY)에서 4개
    out["annotated_models_in_code"] = ["Llama-3.1-8B", "Qwen3-8B", "Qwen3-14B", "Gemma-3-12B"]
    out["models_not_covered"] = [m for m in MODELS if m not in out["annotated_models_in_code"]]
    # 학습 표본 3,000개를 DeepSeek 라벨로 YES/NO 1,500씩 균형 추출했는데 코퍼스의 prefill 주장률은 37.6%
    out["train_sample_balance"] = {"train_yes_share_by_construction_pct": 50.0,
                                   "corpus_prefill_claim_rate_full_set_pct": round(sum(pre_full) / 10, 1)}
    return out


OUT["judge"] = judge()

# ---------------------------------------------------------------- 논문 문장 대 재계산 요약 점검
def claim_checks():
    c = {}
    b = OUT["table8"]
    c["abstract_25.3_is_unweighted_mean_of_BC_prefill_claim"] = b["means"]["mean_prefill_claim_unweighted"]
    c["fig2_control_mean"] = b["means"]["mean_control_claim_unweighted"]
    c["gap_Qwen3-14B_BC_text_74.1"] = T8_BC["Qwen3-14B"][3]
    # 4.3 본문: "격차가 모든 6모델에서 0의 6% 안": 그림 4의 소거 후 값
    abl_bc = {"Llama-3.1-8B": 0.5, "Qwen3-8B": -2.6, "Qwen3-14B": 0.2, "Qwen3-32B": -5.9,
              "Gemma-3-12B": -0.2, "Gemma-3-27B": 1.7}
    c["fig4_ablated_BC_gaps"] = abl_bc
    c["fig4_max_abs_ablated_BC_gap"] = max(abs(v) for v in abl_bc.values())
    base_bc = {"Llama-3.1-8B": 34.3, "Qwen3-8B": 42.2, "Qwen3-14B": 74.1, "Qwen3-32B": 33.6,
               "Gemma-3-12B": 14.0, "Gemma-3-27B": 17.1}
    c["fig4_baseline_equals_table8"] = all(abs(base_bc[m] - T8_BC[m][3]) < 1e-9 for m in base_bc)
    c["fig4_change_pp"] = {m: round(abl_bc[m] - base_bc[m], 1) for m in base_bc}
    return c


OUT["claim_checks"] = claim_checks()

if __name__ == "__main__":
    path = os.path.join(HERE, "recompute_results.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(OUT, f, ensure_ascii=False, indent=1, default=float)
    print("wrote", path)
