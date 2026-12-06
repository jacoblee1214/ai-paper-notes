"""논문(arXiv:2602.06098v4) 인쇄된 표의 재계산과 검정. 모델 호출 없음, numpy와 scipy만 쓴다.

  1. 표 2: 평균 ± 표준오차(시드 5개)를 베르누이 평균 칸 수로 되돌려 과제 수와 맞는지 확인(정수 격자 검사)
  2. 표 2: soft 대 hard 비교 (Welch, 시드 5개, Holm). 시드 SE는 과제 표집 오차를 담지 않는다.
  3. 표 3과 표 S5: 온라인 Delta 추정량 대 오라클 Delta (그림 3 수치와 S2로 맞춘 값)
  4. 그림 5: SWE-bench Verified의 Delta 5.26%p가 표본 오차 안인지 (500문항, 비짝 한계)
  5. 표 S3: 역프롬프트 대 선택 대 둘의 결합
  6. 식 (1) 두 점 맞춤이 함의하는 1라운드 값

실행: python3 -I analysis/recompute_results.py  -> analysis/recompute_results.json
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
N_TASKS = {"BigCode": 148, "Qiskit": 143, "LeetCode": 228}
MODELS = ["Qwen3", "GPT-OSS", "MM-M2.1"]
SEEDS = 5

# 표 2 (평균, SE). 행: 방법, 열: BigCode x 3모델, Qiskit x 3모델, LeetCode x 3모델
T2 = {
    "RANDOM": [(27.43, .31), (37.16, .63), (34.46, .45), (52.73, .19), (41.96, .36), (43.78, .47), (18.60, .22), (69.12, .31), (62.54, .58)],
    "MBR_HARD": [(29.32, .43), (37.30, .42), (35.95, .55), (54.97, .13), (47.69, .40), (45.73, .34), (18.33, .18), (72.81, .41), (73.07, .33)],
    "MBR_SOFT": [(29.73, .42), (37.30, .54), (36.76, .31), (54.97, .16), (47.13, .35), (46.71, .23), (18.60, .16), (72.19, .32), (73.33, .45)],
    "CODET_HARD": [(31.22, .32), (37.30, .24), (36.08, .59), (59.02, .19), (51.33, .38), (50.49, .23), (21.23, .12), (73.25, .36), (78.60, .24)],
    "CODET_SOFT": [(35.00, .36), (38.24, .34), (42.03, .42), (62.24, .28), (54.13, .27), (53.85, .33), (24.30, .23), (74.56, .49), (79.56, .24)],
    "MAXPASS_HARD": [(33.51, .45), (37.30, .46), (39.59, .39), (61.40, .15), (48.53, .40), (51.75, .22), (24.82, .26), (70.09, .54), (76.32, .50)],
    "MAXPASS_SOFT": [(35.41, .38), (38.24, .34), (42.30, .31), (63.22, .19), (54.13, .27), (54.13, .34), (25.09, .29), (74.56, .49), (79.21, .30)],
}
DATASETS = ["BigCode"] * 3 + ["Qiskit"] * 3 + ["LeetCode"] * 3
PAIRS = [("MBR_HARD", "MBR_SOFT"), ("CODET_HARD", "CODET_SOFT"), ("MAXPASS_HARD", "MAXPASS_SOFT")]


def holm(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    run = 0.0
    for rank, idx in enumerate(order):
        run = max(run, (m - rank) * pvals[idx])
        adj[idx] = min(1.0, run)
    return adj


def integer_grid():
    """평균 = (맞힌 과제 수 합)/(과제 수 x 시드 5)이므로 평균 x 과제 수 x 5 / 100 은 정수여야 한다 (소수 둘째 자리 반올림 오차 허용)."""
    rows, ok, total = [], 0, 0
    for name, cells in T2.items():
        for (mean, _), ds in zip(cells, DATASETS):
            n = N_TASKS[ds]
            x = mean * n * SEEDS / 100
            tol = 0.005 * n * SEEDS / 100
            good = abs(x - round(x)) <= tol + 1e-9
            ok += good
            total += 1
            rows.append({"method": name, "dataset": ds, "mean": mean, "sum_correct": x, "near_integer": bool(good)})
    # 다른 과제 수를 가정했을 때(우연 수준) 통과 비율을 같이 본다
    chance = {}
    for ds, n in N_TASKS.items():
        for alt in (n - 3, n - 1, n + 1, n + 4):
            c = 0
            t = 0
            for cells in T2.values():
                for (mean, _), d in zip(cells, DATASETS):
                    if d != ds:
                        continue
                    x = mean * alt * SEEDS / 100
                    c += abs(x - round(x)) <= 0.005 * alt * SEEDS / 100 + 1e-9
                    t += 1
            chance[f"{ds}_n{alt}"] = [int(c), t]
    return {"pass": int(ok), "total": total, "cells_failing": [r for r in rows if not r["near_integer"]], "alt_n": chance}


def soft_vs_hard():
    out, ps, idx = [], [], []
    for hard, soft in PAIRS:
        for j, (ds, mdl) in enumerate(zip(DATASETS, MODELS * 3)):
            (mh, sh), (ms, ss) = T2[hard][j], T2[soft][j]
            diff = ms - mh
            se = math.sqrt(sh**2 + ss**2)
            t = diff / se if se > 0 else float("inf")
            df = (sh**2 + ss**2) ** 2 / (sh**4 / (SEEDS - 1) + ss**4 / (SEEDS - 1))
            p = float(2 * stats.t.sf(abs(t), df))
            out.append({"family": soft.split("_")[0], "dataset": ds, "model": mdl, "hard": mh, "soft": ms, "diff": round(diff, 2),
                        "se_diff": round(se, 3), "t": round(t, 2), "df": round(df, 1), "p": p})
            ps.append(p)
    adj = holm(np.array(ps))
    for r, a in zip(out, adj):
        r["p_holm"] = float(a)
        r["holm_sig_0.05"] = bool(a < 0.05)
    summ = {}
    for fam in ("MBR", "CODET", "MAXPASS"):
        rows = [r for r in out if r["family"] == fam]
        summ[fam] = {"soft_gt_hard": sum(r["diff"] > 0 for r in rows), "soft_eq": sum(r["diff"] == 0 for r in rows),
                     "soft_lt_hard": sum(r["diff"] < 0 for r in rows), "holm_sig": sum(r["holm_sig_0.05"] for r in rows),
                     "mean_diff": round(float(np.mean([r["diff"] for r in rows])), 2)}
    return {"cells": out, "summary": summ}


def gain_over_random():
    rows = []
    for name, cells in T2.items():
        if name == "RANDOM":
            continue
        rows.append({"method": name, **{f"{ds}_{mdl}": round(c[0] - T2['RANDOM'][j][0], 2)
                                        for j, (c, ds, mdl) in enumerate(zip(cells, DATASETS, MODELS * 3))}})
    return rows


def delta_estimators():
    # 표 3(온라인 vs 오라클), 표 S5 라운드 10 충돌 확률, 5.3절의 오라클-자기테스트 격차
    t3 = {"BigCode": {"oracle": (30.68, 1.69), "online": (27.07, .79)}, "Qiskit": {"oracle": (16.08, .54), "online": (11.66, 1.02)}}
    s5_r10 = {"BigCode": 72.93, "Qiskit": 88.34, "LeetCode": 88.89}
    oracle_p1 = {"BigCode": 63.78, "Qiskit": 72.31, "LeetCode": 72.11}
    self_p1 = {"BigCode": 33.11, "Qiskit": 56.22, "LeetCode": 72.11}   # 표 S2 / S3 (요약 연결, p(c|t)p(t))
    out = {}
    for ds, v in t3.items():
        d = v["online"][0] - v["oracle"][0]
        se = math.hypot(v["online"][1], v["oracle"][1])
        t = d / se
        p = float(2 * stats.t.sf(abs(t), 2 * (SEEDS - 1)))
        out[ds] = {"oracle": v["oracle"][0], "online": v["online"][0], "diff": round(d, 2), "se": round(se, 2), "t": round(t, 2), "p_welch": p,
                   "s5_round10_delta": round(100 - s5_r10[ds], 2)}
    out["gap_from_p1"] = {ds: round(oracle_p1[ds] - self_p1[ds], 2) for ds in oracle_p1}
    out["s5_delta_all"] = {ds: round(100 - s5_r10[ds], 2) for ds in s5_r10}
    return out


def swe_bench():
    n = 500
    std, rep = 74.09, 79.35
    ps, pr = std / 100, rep / 100
    d = rep - std
    se_unpaired = math.sqrt(ps * (1 - ps) / n + pr * (1 - pr) / n) * 100
    # 짝지음 하한 가정: 불일치 쌍 중 한쪽만 맞힌 문항 수 b, c 에서 순차이 26.3문항. 불일치가 적을수록 유의
    net = d / 100 * n
    rows = {}
    for disc in (30, 60, 100, 150):
        b = (disc + net) / 2
        c = (disc - net) / 2
        z = (b - c) / math.sqrt(disc)
        rows[f"discordant_{disc}"] = {"b": b, "c": c, "z": round(z, 2), "p": float(2 * stats.norm.sf(abs(z)))}
    return {"n": n, "delta_pp": round(d, 2), "net_tasks": round(net, 1), "se_unpaired_pp": round(se_unpaired, 2),
            "z_unpaired": round(d / se_unpaired, 2), "ci95_unpaired": [round(d - 1.96 * se_unpaired, 2), round(d + 1.96 * se_unpaired, 2)],
            "mcnemar_like": rows, "note": "단일 실행(시드 수 미기재), 문항별 결과 비공개"}


def table_s3():
    t = {"BigCode": {"random": (27.43, .31), "ts_last": (33.11, .51), "mp_soft": (35.41, .38), "mp_soft_ts": (36.22, .47)},
         "Qiskit": {"random": (52.73, .19), "ts_last": (56.22, .45), "mp_soft": (63.22, .19), "mp_soft_ts": (60.84, .36)},
         "LeetCode": {"random": (18.60, .22), "ts_last": (72.11, .08), "mp_soft": (25.09, .29), "mp_soft_ts": (73.42, .17)}}
    out = {}
    for ds, v in t.items():
        def z(a, b):
            d = v[a][0] - v[b][0]
            se = math.hypot(v[a][1], v[b][1])
            return {"diff": round(d, 2), "se": round(se, 2), "t": round(d / se, 2),
                    "p": float(2 * stats.t.sf(abs(d / se), 2 * (SEEDS - 1)))}
        out[ds] = {"ts_minus_selection": z("ts_last", "mp_soft"), "both_minus_selection": z("mp_soft_ts", "mp_soft"),
                   "both_minus_ts": z("mp_soft_ts", "ts_last")}
    return out


def eq1_implied_round1():
    rate = {"BigCode": 42.69, "Qiskit": 32.12, "LeetCode": 64.66}
    oracle_T10 = {"BigCode": 63.78, "Qiskit": 72.31, "LeetCode": 72.11}
    no_feedback = {"BigCode": 27.43, "Qiskit": 52.73, "LeetCode": 18.60}   # 표 2 RANDOM(독립 1회 생성), 오라클 테스트 없이
    f = 1 - 1 / math.sqrt(10)
    out = {}
    for ds in rate:
        r1 = oracle_T10[ds] - rate[ds] * f
        out[ds] = {"rate": rate[ds], "oracle_T10": oracle_T10[ds], "implied_r1_if_two_point": round(r1, 2),
                   "no_feedback_pass1_table2_random": no_feedback[ds]}
    return out


def closure():
    """Qwen3 열에서 선택이 pass@10 여유(무작위 선택에서 pass@10까지)의 몇 %를 메웠는지. pass@10은 5.3절 본문 수치."""
    pass10 = {"BigCode": 46.35, "Qiskit": 67.83, "LeetCode": 28.60}
    col = {"BigCode": 0, "Qiskit": 3, "LeetCode": 6}
    out = {}
    for ds, j in col.items():
        rnd = T2["RANDOM"][j][0]
        head = pass10[ds] - rnd
        out[ds] = {"pass10": pass10[ds], "random": rnd, "headroom": round(head, 2),
                   **{name: round(100 * (cells[j][0] - rnd) / head, 1) for name, cells in T2.items() if name != "RANDOM"}}
    return out


def bound_vacuity():
    """Thm 4.1의 상수 beta = sqrt(2 log|dom(r)| + 3) 를 구체적 크기로 계산한다. dom(r)은 (코드, 테스트) 쌍 전체라
    |V|^(2L). 어휘 V는 Qwen3의 151,936, L은 공개 설정의 max_tokens(32,768)과 비교용 1,000. r_obs는 [0,1]이라 Hoeffding으로
    sigma <= 1/2 (논문은 sigma 값을 쓰지 않음). 누적 후회의 자명한 상한은 T(보상 차이 <= 1)이다."""
    out = {}
    for L in (1000, 32768):
        beta = math.sqrt(2 * (2 * L) * math.log(151_936) + 3)
        for T in (10, 250):
            gamma_max = T * 0.25
            bound = beta * math.sqrt(T * gamma_max)
            out[f"L{L}_T{T}"] = {"beta": round(beta, 1), "bound_with_gamma_max": round(bound, 1), "trivial_bound": T,
                                 "gamma_needed_for_nonvacuous": T / beta**2}
    return out


def main():
    res = {"bound_vacuity": bound_vacuity(), "closure_qwen3": closure(), "integer_grid": integer_grid(), "soft_vs_hard": soft_vs_hard(), "gain_over_random": gain_over_random(),
           "delta": delta_estimators(), "swe_bench": swe_bench(), "table_s3": table_s3(), "eq1": eq1_implied_round1()}
    (HERE / "recompute_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved recompute_results.json")
    return res


if __name__ == "__main__":
    main()
