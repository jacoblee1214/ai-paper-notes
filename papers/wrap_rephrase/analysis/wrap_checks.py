"""WRAP(arXiv:2401.16380) 표 재계산, 표본 오차, 속도 향상 읽기, 비용 산술.

입력: 논문 표의 값을 아래에 옮겨 적었다(Anthology 판 = ACL 2024 본회의 판 "AC", arXiv v1 "V1").
      그림에서 읽은 값은 analysis/fig_reads.json (analysis/read_figs.py).
출력: analysis/wrap_checks_results.json. 표본 추출 없이 닫힌 식과 산술만 쓴다(CPU 1초 안팎).
실행(폴더 안): OMP_NUM_THREADS=1 python3 analysis/wrap_checks.py
"""
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
out = {}

G8 = ["ARC-E", "BoolQ", "Wino", "PIQA", "HellaSwag", "TruthfulQA", "OBQA", "LogiQA"]
S5 = ["ARC-C", "SciQ", "PubMedQA", "MathQA", "MMLU"]

# ---------------------------------------------------------------- 표 (Anthology 판)
AC_T1_G = {  # (8 과제 값, 인쇄된 Avg)
    "Half C4 (85B)": ([53.2, 59.1, 57.3, 76.0, 61.0, 34.1, 34.2, 26.6], 50.2),
    "Full C4 (170B)": ([54.6, 54.2, 59.0, 76.1, 61.2, 33.5, 36.8, 26.9], 50.3),
    "RW (160B)": ([58.0, 60.7, 57.5, 74.9, 59.4, 36.8, 35.2, 26.8], 51.2),
    "RW (320B)": ([56.7, 61.1, 57.1, 75.2, 59.2, 36.0, 35.4, 27.2], 51.0),
    "Pythia-Pile (300B)": ([53.9, 63.3, 57.5, 71.0, 52.0, 38.9, 33.2, 27.3], 49.6),
    "TinyLlama (1T)": ([55.3, 57.8, 59.1, 73.3, 59.2, 37.6, 36.0, 27.0], 50.7),
    "Synthetic (85B)": ([57.7, 60.0, 58.8, 76.9, 57.8, 44.0, 34.2, 26.3], 52.0),
    "Synthetic+C4 (85B)": ([57.4, 62.2, 58.9, 76.0, 60.8, 40.6, 35.3, 27.1], 52.3),
}
AC_T1_S = {
    "Half C4 (85B)": ([29.5, 76.8, 57.2, 22.9, 24.2], 42.1),
    "Full C4 (170B)": ([29.7, 77.3, 57.4, 23.8, 23.9], 42.4),
    "RW (160B)": ([29.3, 81.4, 56.2, 23.4, 25.9], 43.2),
    "RW (320B)": ([30.0, 83.1, 57.4, 23.0, 25.4], 43.8),
    "Pythia-Pile (300B)": ([28.6, 79.2, 60.6, 24.3, 24.3], 43.4),
    "TinyLlama (1T)": ([30.1, 81.8, 61.4, 23.7, 25.8], 44.6),
    "Synthetic (85B)": ([32.3, 78.4, 60.2, 23.2, 24.6], 43.7),
    "Synthetic+C4 (85B)": ([31.5, 79.0, 61.5, 23.5, 24.8], 44.0),
}
# arXiv v1 표 1, 2 (같은 학습 실행에 다른 지표를 쓴 것으로 보임: ARC-E, HellaSwag, OBQA, SciQ 등이 크게 다름)
V1_T1_G = {
    "Half C4 (85B)": ([61.2, 59.1, 57.3, 74.9, 46.5, 34.1, 22.4, 23.5], 47.4),
    "Full C4 (170B)": ([61.6, 54.2, 59.0, 74.9, 46.8, 33.5, 25.0, 23.4], 47.3),
    "RW (160B)": ([61.6, 60.7, 57.5, 74.3, 45.2, 36.8, 21.8, 23.2], 47.6),
    "RW (320B)": ([60.7, 61.1, 57.1, 74.4, 45.6, 36.0, 22.6, 22.5], 47.5),
    "Pythia-Pile (300B)": ([60.5, 63.3, 57.5, 70.8, 40.4, 38.9, 22.2, 22.2], 47.0),
    "TinyLlama (1T)": ([60.3, 57.8, 59.1, 73.3, 45.0, 37.6, 21.8, 24.5], 47.4),
    "Synthetic (85B)": ([63.9, 60.0, 58.8, 76.1, 45.2, 44.0, 23.0, 24.1], 49.4),
    "Synthetic+C4 (85B)": ([64.1, 62.2, 58.9, 75.4, 46.2, 40.6, 24.1, 23.9], 49.4),
}
V1_T2_S = {
    "Half C4 (85B)": ([26.3, 84.5, 57.2, 23.4, 24.2], 43.1),
    "Full C4 (170B)": ([26.8, 85.0, 57.4, 24.3, 23.9], 43.5),
    "RW (160B)": ([27.2, 87.2, 56.2, 24.1, 25.9], 44.1),
    "RW (320B)": ([27.8, 88.0, 57.4, 23.0, 25.4], 44.3),
    "Pythia-Pile (300B)": ([26.1, 86.6, 60.6, 25.2, 24.3], 44.6),
    "TinyLlama (1T)": ([27.8, 88.9, 61.4, 24.1, 25.8], 45.6),
    "Synthetic (85B)": ([29.7, 87.0, 60.2, 23.4, 24.6], 45.0),
    "Synthetic+C4 (85B)": ([29.9, 87.6, 61.5, 23.9, 24.8], 45.5),
}
# 표 2, 4(350M), 5, 6, 7 (Anthology 판). 행 = (값, 인쇄된 Avg)
AC_T2_G = {
    "Med+C4-35B": ([53.2, 57.0, 55.7, 74.8, 57.6, 36.5, 33.2, 26.2], 49.3),
    "QA+C4-35B": ([55.1, 63.3, 55.7, 75.6, 57.9, 41.4, 34.0, 26.1], 51.1),
    "Med-35B": ([49.6, 59.5, 53.4, 73.4, 52.7, 36.3, 32.2, 26.0], 47.9),
    "QA-35B": ([55.9, 62.0, 53.9, 76.9, 54.7, 43.0, 34.0, 27.7], 51.0),
}
AC_T2_S = {
    "Med+C4-35B": ([29.6, 74.3, 46.2, 22.9, 25.2], 39.6),
    "QA+C4-35B": ([30.3, 76.8, 62.2, 23.0, 26.1], 43.7),
    "Med-35B": ([28.8, 73.8, 59.4, 22.6, 24.7], 41.9),
    "QA-35B": ([31.1, 77.4, 59.2, 22.4, 25.0], 43.0),
}
AC_T4_G = {
    "C4-18B": ([43.7, 52.8, 53.0, 70.1, 43.9, 37.8, 29.6, 26.5], 44.7),
    "C4-75B": ([43.9, 53.4, 51.6, 71.2, 44.2, 39.0, 29.6, 25.7], 44.8),
    "QA+C4-18B": ([47.3, 60.7, 52.2, 71.2, 44.6, 40.0, 31.0, 26.3], 46.7),
    "Med+C4-18B": ([43.6, 57.3, 53.6, 70.8, 43.4, 36.9, 31.0, 26.2], 45.4),
}
AC_T4_S = {
    "C4-18B": ([25.3, 66.6, 50.6, 22.0, 23.1], 37.5),
    "C4-75B": ([24.3, 66.8, 46.4, 22.1, 23.0], 36.5),
    "QA+C4-18B": ([27.3, 69.8, 56.0, 21.4, 22.9], 39.5),
    "Med+C4-18B": ([6.1, 67.6, 53.6, 21.7, 23.1], 38.4),  # ARC-C 6.1은 무작위(25%) 아래라 26.1의 오타로 보임
}
AC_T5_G = {
    "C4-35B": ([51.6, 55.2, 56.1, 75.2, 58.2, 36.0, 33.6, 27.8], 49.2),
    "C4-150B": ([52.2, 54.4, 56.4, 75.6, 58.6, 34.3, 35.8, 27.1], 49.3),
}
AC_T5_S = {
    "C4-35B": ([28.0, 74.3, 55.0, 22.0, 24.3], 40.7),
    "C4-150B": ([28.5, 75.8, 55.4, 22.6, 25.4], 41.5),
}
AC_T6_G = {
    "Combined-1:1-35B": ([53.7, 60.2, 57.7, 75.1, 56.9, 40.2, 34.2, 26.3], 50.5),
    "Combined-1:2-35B": ([54.3, 62.0, 57.0, 75.6, 58.2, 39.5, 36.2, 25.4], 51.0),
}
AC_T6_S = {
    "Combined-1:1-35B": ([30.9, 77.1, 61.2, 23.0, 23.9], 43.2),
    "Combined-1:2-35B": ([29.6, 76.7, 57.4, 23.6, 23.1], 42.1),
}
AC_T7 = {  # ARC, HellaSwag, MMLU, TruthfulQA, Wino, GSM8K (few-shot, Open LLM Leaderboard)
    "C4": ([31.7, 62.1, 26.7, 33.4, 57.9, 0.9], 35.5),
    "Falcon-RW": ([35.1, 63.6, 25.3, 36.0, 62.0, 0.5], 37.1),
    "Pythia-1.4b-Pile": ([32.7, 55.0, 25.6, 38.7, 57.3, 0.8], 35.0),
    "TinyLlama": ([33.9, 60.3, 26.0, 37.3, 59.5, 1.4], 36.4),
    "QA+C4-85B (300K)": ([36.4, 60.9, 25.5, 40.6, 59.4, 0.4], 37.2),
    "QA+C4-100B (350K)": ([35.5, 60.5, 26.8, 40.6, 61.3, 0.3], 37.5),
}

# ---------------------------------------------------------------- 1. 평균 재계산
avg_checks = []
for name, tbl in {
    "AC T1 general": AC_T1_G, "AC T1 specialized": AC_T1_S, "V1 T1 general": V1_T1_G, "V1 T2 specialized": V1_T2_S,
    "AC T2 general": AC_T2_G, "AC T2 specialized": AC_T2_S, "AC T4 general": AC_T4_G, "AC T4 specialized": AC_T4_S,
    "AC T5 general": AC_T5_G, "AC T5 specialized": AC_T5_S, "AC T6 general": AC_T6_G, "AC T6 specialized": AC_T6_S,
    "AC T7 leaderboard": AC_T7,
}.items():
    for row, (vals, printed) in tbl.items():
        m = float(np.mean(vals))
        avg_checks.append({"table": name, "row": row, "mean": round(m, 3), "printed": printed, "diff": round(m - printed, 3),
                           "flag": abs(m - printed) > 0.12})
out["avg_checks"] = avg_checks
out["avg_flags"] = [a for a in avg_checks if a["flag"]]
# ARC-C 오타 가설: 6.1 -> 26.1이면 Avg가 맞는가
v = AC_T4_S["Med+C4-18B"][0][:]
v[0] = 26.1
out["T4_arcc_fix_mean"] = round(float(np.mean(v)), 3)

# 본문 서술과 표
out["text_vs_table"] = {
    "TruthfulQA 서술 40.5 / 표 40.6": {"text": 40.5, "table": 40.6},
    "TruthfulQA '4% 감소'(44.0에서)": {"table_drop": round(44.0 - 40.6, 2)},
    "RW 320B vs 160B 'only 0.6%'": {"specialized": round(43.8 - 43.2, 2), "general": round(51.0 - 51.2, 2)},
}

# ---------------------------------------------------------------- 2. 평가셋 크기와 표본 오차
# lm-evaluation-harness 표준 분할의 알려진 크기(논문에는 적혀 있지 않음, 가정). TruthfulQA는 mc2 연속 지표지만 이항 근사로 본다.
N_TASK = {"ARC-E": 2376, "BoolQ": 3270, "Wino": 1267, "PIQA": 1838, "HellaSwag": 10042, "TruthfulQA": 817, "OBQA": 500, "LogiQA": 1572,
          "ARC-C": 1172, "SciQ": 1000, "PubMedQA": 500, "MathQA": 2985, "MMLU": 14042}
ALL13 = G8 + S5


def wilson(p, n, z=1.96):
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def newcombe(p1, n1, p2, n2, z=1.96):
    l1, u1 = wilson(p1, n1, z)
    l2, u2 = wilson(p2, n2, z)
    d = p1 - p2
    return d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def row13(g, s):
    return dict(zip(ALL13, list(g) + list(s)))


def compare(a, b, label):
    """a - b, 13 과제 (퍼센트 점). 짝짓지 않은 독립 이항 근사(짝 자료가 없어 보수적)."""
    r = {"label": label, "per_task": {}}
    var_sum = 0.0
    for t in ALL13:
        pa, pb = a[t] / 100, b[t] / 100
        d = (pa - pb) * 100
        lo, hi = newcombe(pa, N_TASK[t], pb, N_TASK[t])
        se = math.sqrt(pa * (1 - pa) / N_TASK[t] + pb * (1 - pb) / N_TASK[t]) * 100
        var_sum += se ** 2
        r["per_task"][t] = {"diff": round(d, 2), "se": round(se, 2), "z": round(d / se, 2), "newcombe95": [round(lo * 100, 2), round(hi * 100, 2)]}
    mean_d = float(np.mean([a[t] - b[t] for t in ALL13]))
    se_mean = math.sqrt(var_sum) / 13
    r["mean13_diff"] = round(mean_d, 3)
    r["mean13_se_items"] = round(se_mean, 3)
    r["mean13_z_items"] = round(mean_d / se_mean, 2)
    no_tqa = [t for t in ALL13 if t != "TruthfulQA"]
    r["mean12_no_tqa_diff"] = round(float(np.mean([a[t] - b[t] for t in no_tqa])), 3)
    r["tqa_share_of_total_gain"] = round((a["TruthfulQA"] - b["TruthfulQA"]) / sum(a[t] - b[t] for t in ALL13), 3)
    r["n_tasks_better"] = int(sum(a[t] > b[t] for t in ALL13))
    r["n_tasks_worse"] = int(sum(a[t] < b[t] for t in ALL13))
    r["n_tasks_better_z2"] = int(sum(r["per_task"][t]["z"] >= 1.96 for t in ALL13))
    return r


def table_rows(g_tbl, s_tbl):
    return {k: row13(g_tbl[k][0], s_tbl[k][0]) for k in g_tbl}


AC = table_rows(AC_T1_G, AC_T1_S)
V1 = table_rows(V1_T1_G, V1_T2_S)
cmp_out = {}
for ver, rows in (("AC", AC), ("V1", V1)):
    for base in ("Half C4 (85B)", "Full C4 (170B)", "RW (320B)", "TinyLlama (1T)"):
        cmp_out[f"{ver}: Synthetic+C4 - {base}"] = compare(rows["Synthetic+C4 (85B)"], rows[base], f"{ver}: Synthetic+C4 - {base}")
cmp_out["AC: Synthetic - Synthetic+C4"] = compare(AC["Synthetic (85B)"], AC["Synthetic+C4 (85B)"], "AC: Synthetic - Synthetic+C4")
out["table1_compare"] = cmp_out
# 일반(8) 평균과 전문(5) 평균의 차이
out["table1_group_means"] = {
    ver: {row: {"general8": round(float(np.mean([rows[row][t] for t in G8])), 2), "special5": round(float(np.mean([rows[row][t] for t in S5])), 2),
                "all13": round(float(np.mean([rows[row][t] for t in ALL13])), 2)} for row in rows}
    for ver, rows in (("AC", AC), ("V1", V1))
}
# PubMedQA 다수 클래스: 500문항 중 'yes' 55.2%가 알려진 값(가정)이라 55.2 근처 값은 다수 클래스 예측과 구분이 안 된다
out["pubmedqa_note"] = {"n": 500, "majority_yes_frac_assumed": 0.552,
                        "table2_values": {k: AC_T2_S[k][0][2] for k in AC_T2_S},
                        "se_points_at_p055": round(math.sqrt(0.55 * 0.45 / 500) * 100, 2)}

# 지표 판본 간 차이(같은 학습 실행에 대한 AC와 V1): 과제별 차이
metric_gap = {}
for t in ALL13:
    metric_gap[t] = {"AC_SyntheticC4": AC["Synthetic+C4 (85B)"][t], "V1_SyntheticC4": V1["Synthetic+C4 (85B)"][t],
                     "AC_HalfC4": AC["Half C4 (85B)"][t], "V1_HalfC4": V1["Half C4 (85B)"][t]}
out["version_task_values"] = metric_gap
out["version_identical_tasks"] = [t for t in ALL13 if all(AC[r][t] == V1[r][t] for r in AC)]

# 3개 실행 평균 주장: 표본 오차(문항)만으로는 실행 분산을 알 수 없으므로 문항 SE만 기록
# Few-shot 표 7: ARC(1172), Hella(10042), MMLU(14042), TQA(817), Wino(1267), GSM8K(1319)
N7 = [1172, 10042, 14042, 817, 1267, 1319]
t7 = {}
for a, b in (("QA+C4-85B (300K)", "C4"), ("QA+C4-85B (300K)", "Falcon-RW"), ("QA+C4-100B (350K)", "Falcon-RW"), ("QA+C4-85B (300K)", "TinyLlama")):
    va, vb = AC_T7[a][0], AC_T7[b][0]
    se2 = 0
    per = []
    for x, y, n in zip(va, vb, N7):
        pa, pb = x / 100, y / 100
        se = math.sqrt(pa * (1 - pa) / n + pb * (1 - pb) / n) * 100
        per.append(round((x - y) / se, 2))
        se2 += se ** 2
    d = float(np.mean(va) - np.mean(vb))
    t7[f"{a} - {b}"] = {"mean6_diff": round(d, 2), "mean6_se_items": round(math.sqrt(se2) / 6, 2), "z": round(d / (math.sqrt(se2) / 6), 2), "per_task_z": per}
out["table7_compare"] = t7

# ---------------------------------------------------------------- 3. 그림 1b 읽기: "약 3배 빠름"
R = json.loads((ROOT / "analysis" / "fig_reads.json").read_text(encoding="utf-8"))
f1b = {k: np.array(v) for k, v in R["fig1b_tokens_acc"].items()}


def first_reach(series, level):
    """series: (토큰, 정확도) 배열. 선형 보간으로 level에 처음 도달하는 토큰 수."""
    for i in range(1, len(series)):
        if series[i][1] >= level > series[i - 1][1]:
            t0, a0 = series[i - 1]
            t1, a1 = series[i]
            return float(t0 + (level - a0) * (t1 - t0) / (a1 - a0))
    return None


speed = {}
for base in ("C4-85B", "C4-170B", "RW-300B"):
    arr = f1b[base]
    last = float(arr[-1][1])
    best = float(arr[:, 1].max())
    last3 = float(arr[-3:, 1].mean())
    for lab, lvl in (("마지막 점", last), ("최고 점", best), ("마지막 3점 평균", last3)):
        t = first_reach(f1b["WRAP-85B"], lvl)
        speed[f"{base} {lab}={lvl:.2f}"] = {"WRAP이 도달한 토큰(B)": None if t is None else round(t, 1), "배수(300B 기준)": None if t is None else round(300 / t, 2)}
out["fig1b_speedup"] = speed
out["fig1b_final"] = {k: round(float(v[-1][1]), 2) for k, v in f1b.items()}
# 기준 점선은 C4-85B의 마지막 점이다(점선 y=112.36pt가 C4-85B 마지막 꼭짓점과 같음).
# 곡선 잡음: acc = a + b ln(t) (t >= 50B) 적합의 잔차 RMS
noise = {}
for k, v in f1b.items():
    m = v[:, 0] >= 50
    x, y = np.log(v[m, 0]), v[m, 1]
    A = np.vstack([np.ones_like(x), x]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ coef
    noise[k] = {"a": round(float(coef[0]), 3), "b": round(float(coef[1]), 3), "resid_rms": round(float(np.sqrt(np.mean(res ** 2))), 3), "n": int(m.sum())}
out["fig1b_log_fit"] = noise
# 적합 곡선으로 본 속도 향상: WRAP의 적합 곡선이 C4-85B 적합 곡선의 300B 값에 도달하는 토큰
c85 = noise["C4-85B"]
lvl = c85["a"] + c85["b"] * math.log(300)
w = noise["WRAP-85B"]
t_fit = math.exp((lvl - w["a"]) / w["b"])
out["fig1b_fit_speedup_vs_C4_85B"] = {"C4-85B 적합 300B 값": round(lvl, 2), "WRAP 적합이 도달하는 토큰(B)": round(t_fit, 1), "배수": round(300 / t_fit, 2)}
c170 = noise["C4-170B"]
lvl = c170["a"] + c170["b"] * math.log(300)
t_fit = math.exp((lvl - w["a"]) / w["b"])
out["fig1b_fit_speedup_vs_C4_170B"] = {"C4-170B 적합 300B 값": round(lvl, 2), "WRAP 적합이 도달하는 토큰(B)": round(t_fit, 1), "배수": round(300 / t_fit, 2)}

# 에폭 계산: 300B 토큰, 1:1 혼합이면 실제 150B + 합성 150B
out["epochs"] = {
    "C4-85B (300B 토큰)": round(300 / 85, 2), "C4-170B": round(300 / 170, 2),
    "WRAP-85B 실제 부분 (150B / 85B)": round(150 / 85, 2), "WRAP-85B 합성 부분 (150B / 85B 재작성)": round(150 / 85, 2),
    "WRAP-85B 전체 (150B+150B / 170B 코퍼스)": round(300 / 170, 2),
}

# ---------------------------------------------------------------- 4. 그림 2와 표 3(Pile 가중)
f2 = R["fig2_ppl"]
dom = [d for d in f2["C4-170B"] if d != "Average"]
# 표 3의 "Our Ratio"(EuroParl 포함 22행), 그림 2의 21개 영역에 대응
T3_OURS = {"ArXiv": 10.4, "Books2": 0.8, "Books": 11.8, "CC": 14.0, "Enron": 0.1, "EuroParl": 1.1, "FreeLaw": 5.3, "Github": 10.9, "PG-19": 1.5,
           "HNews": 0.6, "Math": 2.0, "NIH": 0.2, "OpenSubs": 1.3, "OWT2": 8.2, "Phil": 0.7, "Pubmed-A": 0.7, "Pubmed-C": 14.9, "StackX": 5.8,
           "Ubuntu": 1.3, "USPTO": 2.7, "Wiki": 3.4, "Youtube": 0.6}
T3_PUB = {"ArXiv": 9.0, "Books2": 0.8, "Books": 12.1, "CC": 18.11, "Enron": 0.1, "EuroParl": 0.7, "FreeLaw": 6.1, "Github": 7.6, "PG-19": 2.2,
          "HNews": 0.6, "Math": 1.2, "NIH": 0.3, "OpenSubs": 1.6, "OWT2": 10.0, "Phil": 0.4, "Pubmed-A": 3.1, "Pubmed-C": 14.4, "StackX": 5.1,
          "Ubuntu": 0.9, "USPTO": 3.7, "Wiki": 1.5, "Youtube": 0.6}
out["table3_sums"] = {"ours_22": round(sum(T3_OURS.values()), 2), "ours_21_no_europarl": round(sum(v for k, v in T3_OURS.items() if k != "EuroParl"), 2),
                      "pub_22": round(sum(T3_PUB.values()), 2), "n_domains_in_fig2": len(dom), "europarl_in_fig2": "EuroParl" in dom}
wv = np.array([T3_OURS[d] for d in dom], float)
wv = wv / wv.sum()
pv = np.array([T3_PUB[d] for d in dom], float)
pv = pv / pv.sum()
fig2 = {}
for k in f2:
    vals = np.array([f2[k][d] for d in dom])
    fig2[k] = {"bar_average": f2[k]["Average"], "unweighted_21": round(float(vals.mean()), 2), "weighted_ours": round(float(vals @ wv), 2),
               "weighted_published": round(float(vals @ pv), 2)}
out["fig2_averages"] = fig2
a, b, c = (np.array([f2[k][d] for d in dom]) for k in ("C4-170B", "C4-85B", "C4+QA-85B"))
red = {}
for lab, avg_fn in (("bar", lambda x: np.array([f2[k]["Average"] for k in x])), ):
    pass
for lab, key in (("bar_Average", "bar_average"), ("unweighted_21", "unweighted_21"), ("weighted_ours", "weighted_ours"), ("weighted_published", "weighted_published")):
    base170, base85, qa = fig2["C4-170B"][key], fig2["C4-85B"][key], fig2["C4+QA-85B"][key]
    red[lab] = {"vs_C4-170B": round(100 * (1 - qa / base170), 1), "vs_C4-85B": round(100 * (1 - qa / base85), 1),
                "ratio_vs_170B": round(base170 / qa, 2)}
out["fig2_reduction_pct"] = red
ratio = a / c
out["fig2_domain_ratio_170B_over_QA"] = {d: round(float(r), 2) for d, r in zip(dom, ratio)}
out["fig2_domains_worse"] = [d for d, r in zip(dom, ratio) if r < 1]
out["fig2_max_ratio"] = {"domain": dom[int(ratio.argmax())], "ratio": round(float(ratio.max()), 2)}
out["fig2_median_ratio"] = round(float(np.median(ratio)), 2)
f1c = R["fig1c_avg_ppl"]
out["fig1c_avg_ppl"] = f1c
out["fig1c_reduction_pct_vs_C4_170B"] = {k: round(100 * (1 - v / f1c["C4 170"]), 1) for k, v in f1c.items() if k.startswith("WRAP")}
out["claim_15pct_of_C4"] = {"18B/170B": round(18 / 170, 3), "35B/170B": round(35 / 170, 3), "25.5B가 15%": round(0.15 * 170, 1),
                            "그림 1c WRAP 350M(18B 풀) vs C4 1.3B(170B)": [f1c["WRAP 18"], f1c["C4 170"]]}

# ---------------------------------------------------------------- 5. 비용 산술 (9.1절)
gen_rate = 3e6          # 토큰/시간/A100 (논문)
gen_tok = 85e9
gen_h = gen_tok / gen_rate
train_tps = 0.5e6       # 토큰/초, 64 A100 (논문)
train_tok = 300e9
gpus = 64
train_s = train_tok / train_tps
train_gpu_h = train_s / 3600 * gpus
paper_train_gpu_h = 256 * 24
implied_tps = train_tok / (paper_train_gpu_h / gpus * 3600)
cost = {
    "생성 GPU시간(85B / 3M per h)": round(gen_h),
    "논문 서술 생성 GPU시간": 25000,
    "학습 GPU시간 (300B / 0.5M tok/s * 64 GPU)": round(train_gpu_h),
    "학습 GPU일": round(train_gpu_h / 24, 1),
    "논문 서술 학습 256 GPU일 -> GPU시간": paper_train_gpu_h,
    "논문 서술이 내포하는 처리량(토큰/초)": round(implied_tps),
    "논문 서술 / 자체 처리량 계산": round(paper_train_gpu_h / train_gpu_h, 3),
}
# 총비용 비교, 1.3B: 기준선 = C4-300B 학습 / WRAP = 생성 + 학습(100B 토큰으로 같은 정확도: 3배 빠름 가정)
for label, tr in (("학습 6k(논문)", paper_train_gpu_h), ("학습 10.7k(자체 계산)", train_gpu_h)):
    for glabel, g in (("생성 25k(논문)", 25000), ("생성 28.3k(자체 계산)", gen_h), ("Qwen-1.8B 3배 빠름 8.3k", 25000 / 3), ("Qwen+추측적 디코딩 3-5배 추가 1.7k-2.8k", 25000 / 3 / 4)):
        wrap_total = g + tr / 3
        cost[f"1.3B 총비용 {glabel} + {label}/3"] = {"WRAP": round(wrap_total), "기준선": round(tr), "WRAP/기준선": round(wrap_total / tr, 2)}
out["cost_1p3B"] = cost
# 손익분기 모델 크기: 학습 비용 T(N) >= gen * s/(s-1)  (s = 학습 토큰 기준 속도 향상, 생성 비용은 모델 크기와 무관하다고 가정)
PEAK = 312e12  # A100 bf16
be = {}
for mfu in (0.195, 0.3, 0.4, 0.5):
    for s in (2.0, 3.0):
        for glabel, g in (("생성 28.3k", gen_h), ("생성 25k", 25000)):
            need_h = g * s / (s - 1)
            N = need_h * 3600 * mfu * PEAK / (6 * train_tok)
            be[f"MFU {mfu}, s={s}, {glabel}"] = {"학습 GPU시간 필요": round(need_h), "손익분기 매개변수(B)": round(N / 1e9, 1)}
out["breakeven_params"] = be
out["mfu_1p3B_from_paper_throughput"] = round(6 * 1.3e9 * train_tps / (gpus * PEAK), 3)
out["mfu_implied_13B_30k_gpu_h"] = round(6 * 13e9 * train_tok / (30000 * 3600 * PEAK), 3)
out["flops_gen_vs_train"] = {
    "생성 FLOPs 2*7.24e9*85e9": 2 * 7.24e9 * 85e9, "1.3B 학습 6*1.3e9*300e9": 6 * 1.3e9 * 300e9,
    "WRAP 학습(100B) 6*1.3e9*100e9": 6 * 1.3e9 * 100e9,
    "생성 MFU(3M tok/h, A100)": round(2 * 7.24e9 * (gen_rate / 3600) / PEAK, 4),
}



# ---------------------------------------------------------------- 6. 반복 유효 데이터 (data_constrained 식, R*_D = 15.39), 모델 크기, 5배 주장
def d_eff(unique, total, rstar=15.39):
    r = total / unique - 1
    return unique * (1 + rstar * (1 - math.exp(-r / rstar)))


out["effective_data_B"] = {
    "C4-85B, 300B 토큰": round(d_eff(85, 300), 1), "C4-170B, 300B 토큰": round(d_eff(170, 300), 1),
    "C4-85B R*=6 (구간 하한)": round(d_eff(85, 300, 6.0), 1), "C4-170B R*=6": round(d_eff(170, 300, 6.0), 1),
    "RW-320B, 300B 토큰": round(d_eff(320, 300) if 300 > 320 else 300, 1),
    "RW-160B, 300B 토큰": round(d_eff(160, 300), 1),
}
V = 50304  # Megatron GPT-2 어휘(패딩 포함, 가정)
def gpt_params(L, d, vocab=V, ctx=1024):
    return 12 * L * d * d + 13 * L * d + vocab * d + ctx * d


out["params_M"] = {"128M (12층, 768)": round(gpt_params(12, 768) / 1e6, 1), "350M (24층, 1024)": round(gpt_params(24, 1024) / 1e6, 1),
                   "1.3B (24층, 2048)": round(gpt_params(24, 2048) / 1e6, 1)}
out["tokens_per_step_check"] = {"300k steps x 1M tokens (B)": 300000 * 1e6 / 1e9, "배치 1M 토큰 / 1024 문맥 (시퀀스)": round(1e6 / 1024, 1)}
out["claim_5x_data"] = {"170B/35B": round(170 / 35, 2), "그림 1c WRAP 35 vs C4 170": [f1c["WRAP 35"], f1c["C4 170"]]}
out["generation_flops_note"] = {"7B 생성 85B 토큰 FLOPs / 1.3B 300B 학습 FLOPs": round(2 * 7.24e9 * 85e9 / (6 * 1.3e9 * 300e9), 3)}
print(out["effective_data_B"], out["params_M"], out["claim_5x_data"])

(ROOT / "analysis" / "wrap_checks_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

# 요약 출력
print("평균 불일치:", [(a["table"], a["row"], a["mean"], a["printed"]) for a in out["avg_flags"]])
print("T4 ARC-C 26.1 가정 평균:", out["T4_arcc_fix_mean"])
for k, v in out["table1_compare"].items():
    print(k, "mean13", v["mean13_diff"], "se", v["mean13_se_items"], "z", v["mean13_z_items"], "no TQA", v["mean12_no_tqa_diff"], "TQA share", v["tqa_share_of_total_gain"],
          "better/worse", v["n_tasks_better"], v["n_tasks_worse"], "z>=1.96:", v["n_tasks_better_z2"])
print(out["table1_group_means"]["AC"]["Half C4 (85B)"], out["table1_group_means"]["AC"]["Synthetic+C4 (85B)"])
print(out["version_identical_tasks"])
print(json.dumps(out["table7_compare"], ensure_ascii=False))
print(json.dumps(out["fig1b_speedup"], ensure_ascii=False))
print(out["fig1b_final"], out["fig1b_log_fit"])
print(out["fig1b_fit_speedup_vs_C4_85B"], out["fig1b_fit_speedup_vs_C4_170B"])
print(out["table3_sums"])
print(out["fig2_averages"], out["fig2_reduction_pct"])
print(out["fig2_max_ratio"], out["fig2_median_ratio"], out["fig2_domains_worse"])
print(out["fig1c_reduction_pct_vs_C4_170B"])
print(json.dumps(out["cost_1p3B"], ensure_ascii=False, indent=0))
print(out["mfu_1p3B_from_paper_throughput"], out["mfu_implied_13B_30k_gpu_h"], out["flops_gen_vs_train"])
print({k: v for k, v in out["breakeven_params"].items() if "28.3k" in k})
