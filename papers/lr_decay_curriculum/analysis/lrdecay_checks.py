"""Luo 외(2026, arXiv:2511.18903, ICLR 2026) 검증 계산. numpy와 scipy만 쓴다. 학습, 표본 추출, 모델 추론은 없다.

part
  tables   표 1, 2, 6, 7, 10, 11, 12의 Core·Avg와 증감 재계산, 본문 수치(1.20, 1.64, 1.68, 2.7%)와 대조
  splits   표 값이 정수 정답 수로 나오는 평가 세트 크기를 찾고(ARC 개발 세트 여부), 이항 표준오차와 주요 증감의 z
  lrmass   학습률 x 데이터 순서 산술: 학습률 합(Sum eta)이 데이터 위치별로 어디에 놓이는지와 커리큘럼 노출 지표
  avgw     모델 평균(WMA, EMA, SMA)이 갱신에 곱하는 가중치와 표 5 검산, EMA의 두 정의(식 재귀, 알고리즘 1)
  toy      4절의 2차원 장난감 모형을 정확한 재귀(기댓값, 분산)로 계산하고 식 (1)-(3)과 정리 4.1의 상수를 확인
  fig5     그림 5(a)(b)의 마커 값(read_fig5.py가 읽음)으로 표 1·2와 대조하고, 기준선 대비 이득을 다시 계산
  all      위를 모두

실행: 저장소 루트에서 python lr_decay_curriculum/analysis/lrdecay_checks.py <part>  (각각 수 초, 메모리 100 MB 안팎)
입력: 표 값은 논문 PDF의 표에서 옮겨 이 파일에 적었다. 결과: analysis/lrdecay_checks_results.json
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "lrdecay_checks_results.json")


def save(part, obj):
    cur = json.load(open(RESULTS)) if os.path.exists(RESULTS) else {}
    cur[part] = obj
    json.dump(cur, open(RESULTS, "w"), indent=1, ensure_ascii=False)


# ------------------------------------------------------------------ 표 값 (논문에서 옮김)
# 열: MMLU, ARC-c, ARC-e, CSQA | OBQA, PIQA, SIQA, Wino | 인쇄된 Core, 인쇄된 Avg, 인쇄된 Core 증감, Avg 증감
NAMES = ["MMLU", "ARC-c", "ARC-e", "CSQA", "OBQA", "PIQA", "SIQA", "Wino"]
T1 = {  # 표 1: 기준선 = WSD + Uniform (행 3)
    "Cos Uniform":        ([30.49, 38.13, 59.47, 49.14, 42.20, 71.87, 45.19, 56.51], 44.31, 49.13, -1.90, -1.43),
    "Cos Ascend":         ([30.80, 39.80, 59.12, 51.27, 42.60, 71.55, 45.65, 57.06], 45.25, 49.73, -0.96, -0.83),
    "WSD Uniform":        ([30.77, 42.14, 61.05, 50.86, 45.20, 72.42, 45.75, 56.27], 46.21, 50.56, None, None),
    "WSD Ascend":         ([31.58, 38.80, 61.05, 50.37, 45.80, 71.82, 46.01, 57.30], 45.45, 50.34, -0.76, -0.22),
    "WMA Const Uniform":  ([30.87, 37.12, 58.95, 53.24, 43.40, 71.76, 46.26, 57.38], 45.04, 49.87, -1.17, -0.69),
    "SMA Const Uniform":  ([31.22, 36.12, 59.82, 53.97, 43.40, 71.98, 46.42, 57.85], 45.28, 50.10, -0.93, -0.46),
    "EMA Const Uniform":  ([31.39, 36.45, 59.82, 53.48, 42.40, 72.14, 46.32, 57.54], 45.29, 49.94, -0.92, -0.62),
    "WMA Const Ascend":   ([31.67, 39.80, 61.40, 53.07, 45.00, 71.93, 45.45, 57.14], 46.49, 50.68, 0.28, 0.12),
    "SMA Const Ascend":   ([32.28, 40.80, 62.11, 52.91, 44.80, 71.60, 45.80, 57.22], 47.02, 50.94, 0.81, 0.38),
    "EMA Const Ascend":   ([32.17, 40.80, 61.75, 53.07, 44.80, 71.55, 45.85, 57.62], 46.95, 50.95, 0.74, 0.39),
}
T1_BASE = "WSD Uniform"
T2 = {  # 표 2: 기준선 = U,U WSD
    "WSD U,U":       ([29.23, 33.78, 53.86, 49.55, 40.40, 71.87, 44.78, 56.43], 41.61, 47.49, None, None),
    "WSD U,A":       ([29.44, 34.45, 52.63, 50.12, 41.00, 71.76, 44.42, 56.75], 41.66, 47.57, 0.05, 0.08),
    "WSD A,A":       ([30.22, 33.11, 56.84, 47.34, 39.40, 71.55, 44.78, 56.67], 41.88, 47.49, 0.27, 0.00),
    "WSD A-T":       ([29.93, 37.12, 54.39, 49.47, 39.00, 72.20, 45.14, 56.83], 42.73, 48.01, 1.12, 0.52),
    "EMA Const U,U": ([29.84, 32.78, 52.28, 51.52, 42.00, 71.60, 44.68, 56.99], 41.60, 47.71, -0.01, 0.22),
    "EMA Const U,A": ([29.75, 35.12, 51.75, 48.57, 42.20, 70.51, 44.83, 56.91], 41.30, 47.45, -0.31, -0.04),
    "EMA Const A,A": ([30.31, 36.45, 57.54, 50.12, 41.40, 72.14, 45.09, 56.43], 43.61, 48.69, 2.00, 1.20),
    "EMA Const A-T": ([30.81, 36.29, 57.89, 50.29, 44.50, 70.62, 44.68, 54.46], 43.82, 48.69, 2.21, 1.20),
    "SMA Const A-T": ([30.65, 36.79, 57.37, 50.78, 43.60, 70.89, 44.73, 54.74], 43.90, 48.69, 2.29, 1.20),
}
T2_BASE = "WSD U,U"
T6 = {  # 표 6 (PreSelect 순서): 기준선 = 첫 행 = Ascend WSD (Uniform 행 없음)
    "WSD Ascend":        ([31.12, 35.79, 57.89, 48.81, 41.00, 71.82, 46.21, 58.41], 43.40, 48.88, None, None),
    "EMA Const Ascend":  ([31.85, 37.46, 61.05, 49.39, 38.40, 70.51, 45.34, 55.33], 44.94, 48.67, 1.54, -0.21),
    "EMA WSMD Ascend":   ([31.98, 39.80, 61.93, 49.39, 39.60, 70.78, 45.60, 55.96], 45.77, 49.38, 2.37, 0.50),
    "SMA WSMD Ascend":   ([31.99, 39.46, 62.11, 50.04, 39.40, 71.06, 46.06, 55.96], 45.90, 49.51, 2.50, 0.63),
}
T6_BASE = "WSD Ascend"
T7 = {  # 표 7 (WebOrganizer만): 기준선 = WSD Uniform
    "WSD Uniform":        ([28.92, 34.45, 47.72, 47.83, 36.60, 72.03, 43.76, 56.67], 39.73, 46.00, None, None),
    "WSD Ascend":         ([29.09, 32.78, 51.58, 47.42, 38.00, 72.14, 44.73, 55.09], 40.22, 46.35, 0.49, 0.35),
    "EMA WSMD Uniform":   ([28.28, 34.11, 47.89, 48.81, 39.20, 71.65, 43.76, 55.56], 39.77, 46.16, 0.04, 0.16),
    "EMA WSMD Ascend":    ([28.56, 31.10, 50.88, 48.89, 39.60, 71.44, 44.11, 56.75], 39.86, 46.42, 0.13, 0.42),
    "EMA Const Uniform":  ([28.03, 33.44, 47.72, 47.42, 40.60, 70.78, 43.65, 55.72], 39.15, 45.92, -0.58, -0.08),
    "EMA Const Ascend":   ([29.32, 33.11, 55.09, 48.89, 38.40, 71.00, 45.29, 55.41], 41.60, 47.06, 1.87, 1.06),
}
T7_BASE = "WSD Uniform"
T11 = {  # 표 11: 상수·코사인에서 Uniform, Ascend, Descend (Core 열 없음)
    "Const Uniform": [30.30, 30.43, 55.61, 49.80, 44.60, 70.29, 45.19, 56.20],
    "Const Ascend":  [31.14, 39.46, 61.23, 49.96, 43.00, 70.51, 43.14, 56.51],
    "Const Descend": [29.43, 33.11, 45.96, 45.21, 41.00, 69.86, 44.98, 56.75],
    "Cos Uniform":   [30.49, 38.13, 59.47, 49.14, 42.20, 71.87, 45.19, 56.51],
    "Cos Ascend":    [30.80, 39.80, 59.12, 51.27, 42.60, 71.55, 45.65, 57.06],
    "Cos Descend":   [29.51, 34.11, 52.98, 48.81, 42.60, 72.42, 45.45, 55.17],
}
T11_AVG = {"Const Uniform": 47.80, "Const Ascend": 49.37, "Const Descend": 45.79,
           "Cos Uniform": 49.13, "Cos Ascend": 49.73, "Cos Descend": 47.63}
T12 = {  # 표 12 (0.5B): 접기 전략, 최대 학습률
    "1e-4 Uniform": [25.70, 28.43, 37.72, 34.32, 30.20, 61.81, 40.99, 50.83],
    "1e-4 Sorting": [26.57, 28.76, 38.42, 35.63, 28.80, 61.97, 41.40, 50.36],
    "1e-4 Folding": [25.69, 29.43, 38.77, 35.22, 32.20, 61.43, 40.99, 50.04],
    "3e-3 Uniform": [28.68, 33.78, 50.35, 45.95, 36.60, 68.66, 43.65, 53.35],
    "3e-3 Sorting": [27.78, 37.12, 47.89, 44.47, 37.40, 67.85, 43.30, 55.80],
    "3e-3 Folding": [28.33, 33.11, 48.25, 43.82, 38.80, 69.21, 43.76, 52.88],
}
T12_AVG = {"1e-4 Uniform": 38.75, "1e-4 Sorting": 38.99, "1e-4 Folding": 39.22,
           "3e-3 Uniform": 45.13, "3e-3 Sorting": 45.20, "3e-3 Folding": 44.77}
T10_COLS = ["GSM8K", "MBPP", "CEval", "MMLU", "ARC-C", "ARC-E", "CSQA", "BoolQ"]
T10 = {"Baseline": [24.64, 38.91, 40.83, 48.53, 51.86, 78.13, 67.32, 71.38],
       "Ours": [24.72, 38.13, 42.12, 48.97, 55.25, 77.95, 68.39, 74.77]}
T10_AVG = {"Baseline": 52.70, "Ours": 53.79}


def core(v): return sum(v[:4]) / 4
def avg(v): return sum(v) / 8


# ------------------------------------------------------------------ tables
def part_tables():
    out = {}
    for tname, tab, base in [("T1", T1, T1_BASE), ("T2", T2, T2_BASE), ("T6", T6, T6_BASE), ("T7", T7, T7_BASE)]:
        b = tab[base][0]
        rows = {}
        worst = 0.0
        for k, (v, pc, pa, dc, da) in tab.items():
            c, a = core(v), avg(v)
            dcc, daa = c - core(b), a - avg(b)
            err = [abs(c - pc), abs(a - pa)]
            if dc is not None:
                err += [abs(dcc - dc), abs(daa - da)]
            worst = max(worst, max(err))
            rows[k] = dict(core=round(c, 3), avg=round(a, 3), d_core=round(dcc, 3), d_avg=round(daa, 3),
                           printed=dict(core=pc, avg=pa, d_core=dc, d_avg=da), max_err=round(max(err), 3))
        out[tname] = dict(baseline=base, rows=rows, worst_abs_err=round(worst, 3))
    # 표 10
    t10 = {}
    for k, v in T10.items():
        t10[k] = dict(avg=round(sum(v) / 8, 3), printed=T10_AVG[k])
    d = [round(T10["Ours"][i] - T10["Baseline"][i], 2) for i in range(8)]
    t10["deltas"] = dict(zip(T10_COLS, d))
    t10["avg_delta"] = round(sum(T10["Ours"]) / 8 - sum(T10["Baseline"]) / 8, 3)
    out["T10"] = t10
    # 표 11, 12 평균
    t11 = {k: dict(avg=round(avg(v), 3), printed=T11_AVG[k]) for k, v in T11.items()}
    out["T11"] = t11
    out["T11_ascend_minus_uniform"] = dict(
        const=round(avg(T11["Const Ascend"]) - avg(T11["Const Uniform"]), 3),
        cos=round(avg(T11["Cos Ascend"]) - avg(T11["Cos Uniform"]), 3),
        wsd=round(avg(T1["WSD Ascend"][0]) - avg(T1["WSD Uniform"][0]), 3))
    t12 = {k: dict(avg=round(avg(v), 3), printed=T12_AVG[k]) for k, v in T12.items()}
    out["T12"] = t12
    # 본문 수치 대조
    best_t2 = avg(T2["EMA Const A-T"][0]) - avg(T2["WSD U,U"][0])
    out["text_claims"] = dict(
        table2_ema_AT_minus_WSD_UU_avg=round(best_t2, 3),
        table2_ema_AT_minus_WSD_UU_core=round(core(T2["EMA Const A-T"][0]) - core(T2["WSD U,U"][0]), 3),
        table2_ema_AA_core=round(core(T2["EMA Const A,A"][0]) - core(T2["WSD U,U"][0]), 3),
        sec2_relative_const_SMA_vs_cos_uniform_pct=round(100 * (avg(T1["SMA Const Ascend"][0]) / avg(T1["Cos Uniform"][0]) - 1), 3),
        note="2.7%는 본문 E.1의 Const+SMA 대 Cos+Uniform 상대 개선. 단위는 %이지 점수 점이 아니다.",
        table1_best_vs_baseline_avg=round(avg(T1["EMA Const Ascend"][0]) - avg(T1["WSD Uniform"][0]), 3),
    )
    # 표 1·11 코사인 행이 같은 값인지
    out["T1_T11_cos_rows_equal"] = (T1["Cos Uniform"][0] == T11["Cos Uniform"] and T1["Cos Ascend"][0] == T11["Cos Ascend"])
    # 표 6: 표 1의 Uniform WSD(같은 데이터라면)와 비교
    b1 = T1["WSD Uniform"][0]
    out["T6_vs_T1_uniform_wsd"] = {k: dict(d_avg_vs_uniform_wsd=round(avg(v[0]) - avg(b1), 3),
                                           d_core_vs_uniform_wsd=round(core(v[0]) - core(b1), 3)) for k, v in T6.items()}
    save("tables", out)
    return out


# ------------------------------------------------------------------ splits
KNOWN = {"MMLU": [14042], "ARC-c": [299, 1172], "ARC-e": [570, 2376], "CSQA": [1221, 1140],
         "OBQA": [500], "PIQA": [1838, 3084], "SIQA": [1954], "Wino": [1267, 1767]}


def violations(vals, n):
    """정수 정답 수 k로 100k/n을 소수 둘째 자리까지 쓴 값이 아닌 칸의 수"""
    bad = 0
    for x in vals:
        k = round(x / 100 * n)
        if abs(round(100 * k / n, 2) - x) > 0.0051:
            bad += 1
    return bad


def part_splits():
    allrows = []
    for tab in (T1, T2, T6, T7):
        allrows += [v[0] for v in tab.values()]
    allrows += list(T11.values())  # 표 12는 0.5B이고 같은 세트라고 가정해 포함
    allrows += list(T12.values())
    out = {"consistent_known": {}, "smallest_consistent_n": {}, "se": {}}
    se = {}
    for i, nm in enumerate(NAMES):
        vals = [r[i] for r in allrows]
        out["consistent_known"][nm] = {str(n): violations(vals, n) for n in KNOWN[nm]}
        out.setdefault("cells", {})[nm] = len(vals)
        small = [n for n in range(50, 3000) if violations(vals, n) <= 1]
        out["smallest_consistent_n"][nm] = small[:6]
    # 사용할 n: 모든 값을 정수로 만드는 알려진 크기 가운데 가장 작은 것(ARC는 개발 세트)
    use = {}
    for nm in NAMES:
        cands = [n for n in KNOWN[nm] if out["consistent_known"][nm][str(n)] <= 1]
        use[nm] = min(cands) if cands else KNOWN[nm][0]
    # 위반 칸 확인(어느 표의 어느 칸이 정수 정답 수가 아닌가)
    rows_named = []
    for tn, tab in (("T1", T1), ("T2", T2), ("T6", T6), ("T7", T7)):
        rows_named += [(tn + " " + k, v[0]) for k, v in tab.items()]
    rows_named += [("T11 " + k, v) for k, v in T11.items()] + [("T12 " + k, v) for k, v in T12.items()]
    out["violating_cells"] = []
    for i, nm in enumerate(NAMES):
        for rn, v in rows_named:
            if violations([v[i]], use[nm]):
                out["violating_cells"].append(dict(task=nm, n=use[nm], row=rn, value=v[i], count=round(v[i] / 100 * use[nm], 2)))
    out["n_used"] = use
    # 표 1, 2의 값 평균으로 p를 잡아 이항 SE
    pbar = {}
    for i, nm in enumerate(NAMES):
        pbar[nm] = float(np.mean([r[i] for r in allrows])) / 100
    se_i = {nm: math.sqrt(pbar[nm] * (1 - pbar[nm]) / use[nm]) * 100 for nm in NAMES}
    out["se"]["per_task_pp"] = {k: round(v, 3) for k, v in se_i.items()}
    # ARC가 시험 세트(1172, 2376)라고 가정한 경우의 SE도 병기
    alt = dict(use); alt["ARC-c"] = 1172; alt["ARC-e"] = 2376
    se_alt = {nm: math.sqrt(pbar[nm] * (1 - pbar[nm]) / alt[nm]) * 100 for nm in NAMES}
    def agg(s, idx): return math.sqrt(sum(s[NAMES[i]] ** 2 for i in idx)) / len(idx)
    out["se"]["avg8_pp"] = round(agg(se_i, range(8)), 3)
    out["se"]["core4_pp"] = round(agg(se_i, range(4)), 3)
    out["se"]["avg8_pp_if_ARC_test"] = round(agg(se_alt, range(8)), 3)
    out["se"]["core4_pp_if_ARC_test"] = round(agg(se_alt, range(4)), 3)
    # 증감의 SE: 독립이면 sqrt(2) 배, 문항 단위 상관 rho이면 sqrt(2(1-rho)) 배
    def d_se(base, rho): return base * math.sqrt(2 * (1 - rho))
    out["se"]["diff_avg8_pp"] = {f"rho={r}": round(d_se(out["se"]["avg8_pp"], r), 3) for r in (0.0, 0.5, 0.8)}
    out["se"]["diff_core4_pp"] = {f"rho={r}": round(d_se(out["se"]["core4_pp"], r), 3) for r in (0.0, 0.5, 0.8)}
    # 주요 증감의 z (Avg는 8과제, Core는 4과제)
    def z(d, base, rho): return round(d / d_se(base, rho), 2)
    key = {
        "T1 EMA Const Ascend - WSD Uniform (avg)": avg(T1["EMA Const Ascend"][0]) - avg(T1["WSD Uniform"][0]),
        "T1 EMA Const Ascend - EMA Const Uniform (avg)": avg(T1["EMA Const Ascend"][0]) - avg(T1["EMA Const Uniform"][0]),
        "T1 SMA Const Ascend - WSD Uniform (core)": core(T1["SMA Const Ascend"][0]) - core(T1["WSD Uniform"][0]),
        "T2 EMA Const A-T - WSD U,U (avg)": avg(T2["EMA Const A-T"][0]) - avg(T2["WSD U,U"][0]),
        "T2 EMA Const A,A - WSD U,U (core)": core(T2["EMA Const A,A"][0]) - core(T2["WSD U,U"][0]),
        "T2 EMA Const A-T - EMA Const U,U (avg)": avg(T2["EMA Const A-T"][0]) - avg(T2["EMA Const U,U"][0]),
        "T7 EMA Const Ascend - WSD Uniform (avg)": avg(T7["EMA Const Ascend"][0]) - avg(T7["WSD Uniform"][0]),
        "T11 Const Ascend - Const Uniform (avg)": avg(T11["Const Ascend"]) - avg(T11["Const Uniform"]),
        "T11 Cos Ascend - Cos Uniform (avg)": avg(T11["Cos Ascend"]) - avg(T11["Cos Uniform"]),
        "T1 WSD Ascend - WSD Uniform (avg)": avg(T1["WSD Ascend"][0]) - avg(T1["WSD Uniform"][0]),
    }
    zs = {}
    for k, d in key.items():
        is_core = "(core)" in k
        base = out["se"]["core4_pp"] if is_core else out["se"]["avg8_pp"]
        zs[k] = dict(delta=round(d, 3), z_rho0=z(d, base, 0.0), z_rho05=z(d, base, 0.5), z_rho08=z(d, base, 0.8))
    out["z"] = zs
    # 과제 하나가 이득에서 차지하는 비율: 표 2와 표 1
    def share(a, b):
        d = [x - y for x, y in zip(a, b)]
        tot = sum(d)
        return {NAMES[i]: round(d[i], 2) for i in range(8)}, round(tot / 8, 3)
    out["task_deltas"] = {
        "T2 EMA Const A-T - WSD U,U": share(T2["EMA Const A-T"][0], T2["WSD U,U"][0]),
        "T1 EMA Const Ascend - WSD Uniform": share(T1["EMA Const Ascend"][0], T1["WSD Uniform"][0]),
        "T11 Const Ascend - Const Uniform": share(T11["Const Ascend"], T11["Const Uniform"]),
        "T7 EMA Const Ascend - WSD Uniform": share(T7["EMA Const Ascend"][0], T7["WSD Uniform"][0]),
    }
    # 같은 이름의 Uniform 기준선이 서로 다른 표에서 ARC-c가 얼마나 흔들리는지
    arcc = {k: v[0][1] for k, v in T1.items() if "Uniform" in k}
    arcc["T11 Const Uniform"] = T11["Const Uniform"][1]
    out["arc_c_uniform_rows"] = arcc
    # 한 과제 안에서 Uniform 행들의 표준편차(스케줄 차이 포함) 대비 이항 SE
    for nm, idx in (("ARC-c", 1), ("CSQA", 3), ("MMLU", 0)):
        vals = [v[0][idx] for k, v in T1.items() if "Uniform" in k] + [T11["Const Uniform"][idx]]
        out.setdefault("uniform_rows_sd_vs_se", {})[nm] = dict(sd=round(float(np.std(vals, ddof=1)), 3), binom_se=round(se_i[nm], 3), rows=len(vals))
    # 표 10 (3.2B 이어서 사전학습): 평가 세트 크기는 정수 정답 수 검사로 BoolQ 3270, MBPP 257(정제판)이 맞고
    # 나머지는 공개 분할 크기를 가정한다(ARC는 시험 세트 1172, 2376과 개발 세트 299, 570을 모두 계산).
    n10 = dict(zip(T10_COLS, [1319, 257, 1346, 14042, 1172, 2376, 1221, 3270]))
    n10_small = dict(n10); n10_small["ARC-C"] = 299; n10_small["ARC-E"] = 570
    t10 = {}
    for label, nn in (("test_arc", n10), ("dev_arc", n10_small)):
        se_t = [math.sqrt(((T10["Baseline"][i] + T10["Ours"][i]) / 200) * (1 - (T10["Baseline"][i] + T10["Ours"][i]) / 200) / nn[c]) * 100
                for i, c in enumerate(T10_COLS)]
        se_avg = math.sqrt(sum(x * x for x in se_t)) / 8
        delta = (sum(T10["Ours"]) - sum(T10["Baseline"])) / 8
        t10[label] = dict(se_task_pp=[round(x, 2) for x in se_t], se_avg8_pp=round(se_avg, 3),
                          delta_avg8=round(delta, 3), z_rho0=round(delta / (se_avg * math.sqrt(2)), 2),
                          z_rho05=round(delta / se_avg, 2),
                          z_task_rho0={c: round((T10["Ours"][i] - T10["Baseline"][i]) / (se_t[i] * math.sqrt(2)), 2) for i, c in enumerate(T10_COLS)})
    t10["boolq_extra_questions"] = round((T10["Ours"][7] - T10["Baseline"][7]) / 100 * 3270, 1)
    t10["mbpp_questions_diff"] = round((T10["Ours"][1] - T10["Baseline"][1]) / 100 * 257, 1)
    t10["gains_from_two_tasks_share"] = round(((T10["Ours"][4] - T10["Baseline"][4]) + (T10["Ours"][7] - T10["Baseline"][7])) / (sum(T10["Ours"]) - sum(T10["Baseline"])), 3)
    out["table10"] = t10
    save("splits", out)
    return out


# ------------------------------------------------------------------ lrmass
T_STEPS = round(30e9 / (4096 * 512))  # 14305


def lr_wsd(T, peak, end, frac, warm=0, kind="1sqrt"):
    t = np.arange(T) + 0.5
    eta = np.full(T, peak, float)
    td = (1 - frac) * T
    m = t > td
    r = (t[m] - td) / (T - td)
    if kind == "1sqrt":
        eta[m] = peak * (1 - np.sqrt(r)) + end * np.sqrt(r)
    else:
        eta[m] = peak + (end - peak) * r
    if warm:
        eta[:warm] *= (np.arange(warm) + 1) / warm
    return eta


def lr_cos(T, peak, end, warm=0):
    t = np.arange(T) + 0.5
    a = end / peak
    eta = peak * ((1 + a) / 2 + (1 - a) / 2 * np.cos(np.pi * t / T))
    if warm:
        eta[:warm] *= (np.arange(warm) + 1) / warm
    return eta


def metrics(eta):
    T = len(eta)
    u = (np.arange(T) + 0.5) / T
    s = eta.sum()
    return dict(share_last10=float(eta[int(0.9 * T):].sum() / s), share_last20=float(eta[int(0.8 * T):].sum() / s),
                mean_rank_weighted=float((eta * u).sum() / s), curriculum_exposure=float((eta * u).sum() / s - 0.5),
                lr_end_over_peak=float(eta[-1] / eta.max()))


def part_lrmass():
    T, peak = T_STEPS, 3e-3
    warm = int(0.01 * T)  # 워밍업 길이는 논문에 없어 1%로 가정(민감도는 아래)
    sched = {
        "constant": np.full(T, peak),
        "WSD 6% -> 1e-5": lr_wsd(T, peak, 1e-5, 0.06, warm),
        "WSD 18% -> 1e-5": lr_wsd(T, peak, 1e-5, 0.18, warm),
        "WSD 37% -> 1e-5": lr_wsd(T, peak, 1e-5, 0.37, warm),
        "cosine -> 1e-5": lr_cos(T, peak, 1e-5, warm),
        "WSD 18% -> 1e-3 (WSMD)": lr_wsd(T, peak, 1e-3, 0.18, warm),
        "WSD 18% -> 2e-3": lr_wsd(T, peak, 2e-3, 0.18, warm),
    }
    sched["constant"] = lr_wsd(T, peak, peak, 0.0, warm)
    out = {"steps": T, "warmup_assumed_steps": warm, "schedules": {}}
    for k, e in sched.items():
        out["schedules"][k] = {a: round(b, 4) for a, b in metrics(e).items()}
    # 워밍업 민감도
    sens = {}
    for w in (0, int(0.01 * T), int(0.05 * T)):
        e = lr_wsd(T, peak, 1e-5, 0.18, w)
        sens[str(w)] = round(metrics(e)["curriculum_exposure"], 4)
    out["warmup_sensitivity_WSD18"] = sens
    # 관측된 상수/코사인/WSD에서 Ascend - Uniform (8과제 평균, 표 1·11)
    obs = {"constant": 49.37 - 47.80, "cosine -> 1e-5": 49.73 - 49.13, "WSD 18% -> 1e-5": 50.34 - 50.56}
    out["observed_ascend_minus_uniform_avg8"] = {k: round(v, 3) for k, v in obs.items()}
    out["proxy_vs_observed"] = {k: dict(proxy=out["schedules"][k]["curriculum_exposure"], observed=round(obs[k], 3)) for k in obs}
    # 학습률이 "중요도 가중"이라는 서술의 정량: 마지막 20% 데이터가 받는 학습률 몫 대 20%
    out["claim_check"] = {k: round(out["schedules"][k]["share_last20"] / 0.20, 3) for k in out["schedules"]}
    # Adam은 갱신 크기가 학습률에 거의 비례하므로 1차 근사. SGD 이차 모형이라면 평탄 방향(곡률 h)에서
    # 갱신 t의 최종 기여가 eta_t * prod_{s>t}(1-eta_s h)이다. 곡률 h가 작으면 (eta_t) 비례, 크면 최근 몇 스텝에 집중.
    hs = [1e-1, 1e0, 1e1, 1e2]  # eta*h 스케일 확인을 위해 곡률(무차원 아님)
    contrib = {}
    for k in ("constant", "WSD 18% -> 1e-5", "WSD 18% -> 1e-3 (WSMD)", "cosine -> 1e-5"):
        e = sched[k]
        row = {}
        for h in hs:
            # 최종 오차에 남는 갱신의 가중치: eta_t * prod_{s>t}(1 - eta_s h), 로그 누적합으로 계산
            lg = np.log1p(-np.minimum(e * h, 0.999999))
            tail = np.concatenate([np.cumsum(lg[::-1])[::-1][1:], [0.0]])
            w = e * np.exp(tail)
            row[f"h={h:g}"] = round(float(w[int(0.8 * T):].sum() / w.sum()), 4)
        contrib[k] = row
    out["quadratic_last20_share_by_curvature"] = contrib
    # 최종 반복해가 "본" 데이터의 평균 품질 순위(u = 0..1). 균일 순서는 항상 0.5.
    # 1차원 이차 모형의 기여 가중치 w_t = eta_t prod_{s>t}(1 - eta_s h)로 sum w u / sum w를 계산한다.
    qual = {}
    for k in ("constant", "WSD 6% -> 1e-5", "WSD 18% -> 1e-5", "WSD 37% -> 1e-5", "cosine -> 1e-5", "WSD 18% -> 1e-3 (WSMD)"):
        e = sched[k]
        u = (np.arange(T) + 0.5) / T
        row = {}
        for h in (0.03, 0.1, 0.3, 1.0, 3.0):
            lg = np.log1p(-np.minimum(e * h, 0.999999))
            tail = np.concatenate([np.cumsum(lg[::-1])[::-1][1:], [0.0]])
            w = e * np.exp(tail)
            row[f"h={h:g}"] = round(float((w * u).sum() / w.sum()), 4)
        qual[k] = row
    out["quadratic_mean_rank_seen_by_final_iterate"] = qual
    # 한 번 더: 가중치 합(감쇠 후 남는 총 기여) 대비 상수 일정. 평탄 방향의 총 이동량 sum w
    out["note"] = ("커리큘럼 이득의 순서(관측): 상수 +1.57 > 코사인 +0.60 > WSD -0.22(8과제 평균 Ascend - Uniform). "
                   "학습률 합 지표와 이차 모형 지표는 모두 코사인을 WSD보다 아래에 둔다. 관측과 어긋나지만 차이는 표본 오차 안이다.")
    save("lrmass", out)
    return out


# ------------------------------------------------------------------ avgw
def update_weights(w):
    """가중치 w_1..w_N(오래된 것부터)로 체크포인트를 평균하면 구간 k(체크포인트 k-1에서 k까지)의 갱신에 곱해지는 값 = sum_{i>=k} w_i."""
    w = np.asarray(w, float)
    return np.cumsum(w[::-1])[::-1]


def part_avgw():
    out = {}
    # 표 5 검산: w_i = eta_i - eta_{i+1}, w_N = eta_N, eta_i는 1-sqrt 감쇠(최종 5%)를 r = 0, .2, ..., 1에서
    r = np.linspace(0, 1, 6)
    eta = (1 - np.sqrt(r)) + 0.05 * np.sqrt(r)
    wma = np.concatenate([eta[:-1] - eta[1:], [eta[-1]]])
    printed = np.array([0.4249, 0.1760, 0.1350, 0.1138, 0.1003, 0.0500])
    out["table5"] = dict(computed=[round(x, 4) for x in wma], printed=printed.tolist(),
                         max_abs_diff=round(float(np.abs(wma - printed).max()), 5), sum=round(float(wma.sum()), 6))
    # EMA 두 가지 정의 (N = 6, alpha = 0.2)
    N, a = 6, 0.2
    # (1) 부록 B의 재귀: M_avg^(1) = M_1, M_avg^(i) = a M_i + (1-a) M_avg^(i-1)  -> 최신이 a
    w_rec = np.array([(1 - a) ** (N - 1)] + [a * (1 - a) ** (N - i) for i in range(2, N + 1)])
    # (2) 알고리즘 1: sum_i a^i theta_{T-i s} / sum a^i, i = 0이 최신
    w_alg = np.array([a ** (N - j) for j in range(1, N + 1)]); w_alg = w_alg / w_alg.sum()
    sma = np.full(N, 1 / N)
    schemes = {"WMA(표 5)": wma, "EMA 재귀(a=0.2)": w_rec, "EMA 알고리즘 1(a^i)": w_alg, "SMA": sma}
    out["weights_oldest_to_newest"] = {k: [round(float(x), 4) for x in v] for k, v in schemes.items()}
    # 구간별 갱신 가중: 창 안의 N개 체크포인트 중 첫 번째(오래된) 체크포인트 이전의 갱신은 가중 1.
    # 구간 k = 체크포인트 k-1 -> k (k = 2..N): 곱해지는 값. 마지막 구간(체크포인트 N-1 -> N)은 w_N.
    uw = {k: [round(float(x), 4) for x in update_weights(v)[1:]] for k, v in schemes.items()}
    out["update_multiplier_for_intervals_in_window"] = uw
    out["last_interval_multiplier"] = {k: round(float(v[-1]), 4) for k, v in schemes.items()}
    # 앞쪽 가중이 감쇠 일정과 같은 유효 학습률 일정이 되는지: WMA는 eta_i로 정확히 같음
    out["wma_effective_eta_matches"] = bool(np.allclose(update_weights(wma)[1:], eta[1:]))
    # 평균의 유효 학습률 합이 상수 대비 얼마나 줄어드는지(창 안의 합 / 창 길이)
    out["window_lr_mass_ratio"] = {k: round(float(update_weights(v)[1:].sum() / (N - 1)), 4) for k, v in schemes.items()}
    # 같은 데이터를 학습률 일정으로 쓸 때: WSD(1-sqrt, 끝 5%) 마지막 구간의 학습률 = 5%
    out["note"] = ("EMA 재귀(a=0.2)에서 최신 체크포인트 가중은 0.2, 알고리즘 1(a^i)에서는 0.8이다. "
                   "두 정의는 마지막 구간 갱신에 0.2 대 0.8을 곱한다.")
    save("avgw", out)
    return out


# ------------------------------------------------------------------ toy
def ascend_x1(M):
    d = 1.0 / M
    t = np.arange(1, M + 1)
    return (M - t) * d  # x_t = x^{(M-t+1)} -> x1 = (M-t) d


def eta_wsd_invk(M, T0, peak=0.5):
    eta = np.full(M, peak)
    k = np.arange(2, T0 + 1)  # t = M-T0+2 .. M
    eta[M - T0 + 1:] = 1.0 / k
    return eta


def eta_wsd_linear(M, T0, peak=0.5, floor=0.0):
    eta = np.full(M, peak)
    s = (np.arange(1, T0 + 1)) / T0
    eta[M - T0:] = peak + (floor - peak) * s
    return eta


def run_ascend(eta, M, L=1.0):
    x1 = ascend_x1(M) * L
    w1 = L
    V = 0.0
    sig2 = L * L / 3.0
    for t in range(M):
        w1 = (1 - eta[t]) * w1 + eta[t] * x1[t]
        V = (1 - eta[t]) ** 2 * V + eta[t] ** 2 * sig2
    return 0.5 * (w1 ** 2 + V), w1, V


def run_uniform(eta, M, L=1.0):
    d = L / M
    mu = (M - 1) * d / 2
    ex2 = d * d * (M - 1) * (2 * M - 1) / 6
    m1, s1, V = L, L * L, 0.0
    sig2 = L * L / 3.0
    for t in range(M):
        e = eta[t]
        s1 = (1 - e) ** 2 * s1 + 2 * e * (1 - e) * m1 * mu + e * e * ex2
        m1 = (1 - e) * m1 + e * mu
        V = (1 - e) ** 2 * V + e * e * sig2
    return 0.5 * (s1 + V), m1


def run_swa(eta0, M, n, L=1.0):
    """상수 학습률 eta0에서 마지막 n개 가중치의 평균. x축은 결정적, y축은 계수 벡터로 분산을 정확히 계산."""
    x1 = ascend_x1(M) * L
    sig2 = L * L / 3.0
    w1 = L
    a = np.zeros(M)  # a[s] = 현재 w2에서 x2^(s)의 계수
    w1_sum = 0.0
    c = np.zeros(M)
    for t in range(M):
        w1 = (1 - eta0) * w1 + eta0 * x1[t]
        a *= (1 - eta0)
        a[t] = eta0
        if t >= M - n:
            w1_sum += w1
            c += a
    w1bar = w1_sum / n
    c /= n
    V = float((c ** 2).sum() * sig2)
    return 0.5 * (w1bar ** 2 + V), w1bar, V


def part_toy():
    out = {"loss_definition": "L(w) = 0.5 ||w||^2, L = 1, d = 1/M (논문 식 L(w) = 1/2 ||w - w*||^2, w* = 0)"}
    Ms = [64, 128, 256, 512, 1024, 2048, 4096]
    rows = []
    for M in Ms:
        T01 = M - int(0.9 * M)  # 0.1M
        T0m = int(round(M ** (2 / 3)))
        lu_half, _ = run_uniform(np.full(M, 0.5), M)
        lu_invt, _ = run_uniform(1.0 / np.arange(1, M + 1), M)
        l_wsd, w1_wsd, V_wsd = run_ascend(eta_wsd_invk(M, T01), M)
        l_wsmd, w1_m, V_m = run_ascend(eta_wsd_invk(M, T0m), M)
        l_lin, _, _ = run_ascend(eta_wsd_linear(M, T01), M)
        l_const, _, _ = run_ascend(np.full(M, 0.5), M)
        l_swa, w1_s, V_s = run_swa(0.5, M, T0m)
        # 최적 T0(1/k 감쇠)와 그 손실
        grid = sorted(set(int(x) for x in np.unique(np.round(np.geomspace(2, M // 2, 40)))))
        best = min((run_ascend(eta_wsd_invk(M, T), M)[0], T) for T in grid)
        rows.append(dict(M=M, T0_01M=T01, T0_M23=T0m, uniform_eta_half=lu_half, uniform_eta_1_over_t=lu_invt,
                         uniform_lower_bound=0.5 * (((M - 1) / M) / 2) ** 2,
                         ascend_WSD_invk_0p1M=l_wsd, ascend_WSD_linear_0p1M=l_lin, ascend_const_eta_half=l_const,
                         ascend_WSMD_invk_M23=l_wsmd, ascend_SWA_M23=l_swa,
                         best_T0_invk=best[1], best_T0_loss=best[0],
                         x_part_WSD=0.5 * w1_wsd ** 2, y_part_WSD=0.5 * V_wsd))
    out["rows"] = rows
    # 거듭제곱 지수 적합 (M >= 256)
    lm = np.log([r["M"] for r in rows])
    def slope(key, lo=2):
        y = np.log([r[key] for r in rows])
        return float(np.polyfit(lm[lo:], y[lo:], 1)[0])
    out["slopes_logloss_vs_logM"] = {k: round(slope(k), 3) for k in
        ("uniform_eta_half", "uniform_eta_1_over_t", "ascend_WSD_invk_0p1M", "ascend_WSD_linear_0p1M", "ascend_WSMD_invk_M23", "ascend_SWA_M23", "best_T0_loss")}
    out["slope_expected"] = {"Eq1_uniform": 0, "Eq2_WSD_0.1M": 0, "Eq3_WSMD": -2 / 3, "Thm4.1_SWA": -2 / 3}
    # 상수 비: 균일 하한 대 WSD(0.1M)
    out["ratio_uniform_over_WSD_0p1M"] = {r["M"]: round(r["uniform_eta_1_over_t"] / r["ascend_WSD_invk_0p1M"], 1) for r in rows}
    out["ratio_WSD_0p1M_over_WSMD"] = {r["M"]: round(r["ascend_WSD_invk_0p1M"] / r["ascend_WSMD_invk_M23"], 2) for r in rows}
    out["ratio_WSD_0p1M_over_SWA"] = {r["M"]: round(r["ascend_WSD_invk_0p1M"] / r["ascend_SWA_M23"], 2) for r in rows}
    # 닫힌 식 확인: 1/k 감쇠는 마지막 T0개 점의 평균 -> w1 = (T0 d)/2 + ..., Lemma F.2 근사 0.5 (T0 d/2)^2 + (L^2/3)/(2 T0)
    cl = []
    for M in (256, 1024, 4096):
        T0 = M - int(0.9 * M)
        d = 1.0 / M
        approx = 0.5 * ((T0 * d / 2) ** 2 + (1 / 3) / T0)
        exact = run_ascend(eta_wsd_invk(M, T0), M)[0]
        cl.append(dict(M=M, T0=T0, approx=approx, exact=exact, rel=exact / approx - 1))
    out["lemma_F2_approx_check"] = cl
    # 교차점: 이 장난감에서 어느 M에서부터 WSMD(M^{2/3})가 WSD(0.1M)를 이기는가
    cross = None
    for M in [16, 32, 64, 128, 256, 512, 1024, 2048, 4096]:
        T01 = max(2, M - int(0.9 * M)); T0m = max(2, int(round(M ** (2 / 3))))
        a = run_ascend(eta_wsd_invk(M, T01), M)[0]; b = run_ascend(eta_wsd_invk(M, T0m), M)[0]
        if b < a and cross is None:
            cross = M
    out["wsmd_beats_wsd_from_M"] = cross
    # 실제 스텝 수(30B 토큰 / 2.1M 토큰 = 14305)에 해당하는 M에서의 비
    M = T_STEPS
    T01 = M - int(0.9 * M); T0m = int(round(M ** (2 / 3)))
    a = run_ascend(eta_wsd_invk(M, T01), M)[0]; b = run_ascend(eta_wsd_invk(M, T0m), M)[0]
    c = run_swa(0.5, M, T0m)[0]
    out["at_real_M"] = dict(M=M, T0_01M=T01, T0_M23=T0m, WSD=a, WSMD=b, SWA=c, ratio_WSD_over_WSMD=a / b,
                            ratio_WSD_over_SWA=a / c, x_floor_WSD=0.5 * (T01 / M / 2) ** 2)
    # 균일 표집 하한은 학습 일정이 달라도 같은가: 몇 개의 일정으로 최솟값
    M = 1024
    scan = {}
    for name, e in {"1/t": 1 / np.arange(1, M + 1), "const 0.5": np.full(M, 0.5), "const 0.05": np.full(M, 0.05),
                    "WSD invk 0.1M": eta_wsd_invk(M, 102), "linear to 0": np.linspace(0.5, 0.0, M)}.items():
        scan[name] = run_uniform(e, M)[0]
    out["uniform_M1024_by_schedule"] = scan
    save("toy", out)
    return out


# ------------------------------------------------------------------ fig5
def part_fig5():
    f = json.load(open(os.path.join(HERE, "fig5_reads.json")))
    def get(panel, name, lr):
        best = min(f[panel][name], key=lambda p: abs(math.log(p[0] / lr)))
        return best[1]
    out = {}
    # 표 대조 (패널 a: 표 1, 패널 b: 표 2)
    checks = []
    for panel, name, lr, tab, key in [
        ("a", "Ascend+WSD", 1e-5, T1, "WSD Ascend"), ("a", "Uniform+WSD", 1e-5, T1, "WSD Uniform"),
        ("a", "Ascend+EMA", 3e-3, T1, "EMA Const Ascend"), ("a", "Uniform+EMA", 3e-3, T1, "EMA Const Uniform"),
        ("b", "Ascend+WSD", 1e-5, T2, "WSD A-T"), ("b", "Uniform+WSD", 1e-5, T2, "WSD U,U"),
        ("b", "Ascend+EMA", 3e-3, T2, "EMA Const A-T")]:
        try:
            r = get(panel, name, lr)
        except ValueError:
            r = None
        checks.append(dict(panel=panel, series=name, ending_lr=lr, fig_value=None if r is None else round(r, 2),
                           table_row=key, table_avg=tab[key][2]))
    # 종료 학습률 3e-3 = 상수 학습률(WSD 없음): 표 11 상수 행과 대조
    for name, key in (("Uniform+WSD", "Const Uniform"), ("Ascend+WSD", "Const Ascend")):
        r = get("a", name, 3e-3)
        checks.append(dict(panel="a", series=name, ending_lr=3e-3, fig_value=round(r, 2), table_row="T11 " + key,
                           table_avg=T11_AVG[key]))
    out["fig_vs_table"] = checks
    out["fig_vs_table_max_abs_diff_excluding_b_uniform_wsd"] = round(max(
        abs(c["fig_value"] - c["table_avg"]) for c in checks
        if c["fig_value"] is not None and not (c["panel"] == "b" and c["series"] == "Uniform+WSD")), 3)
    # 기준선, 최고값
    res = {}
    for panel in ("a", "b"):
        s = f[panel]
        base = get(panel, "Uniform+WSD", 1e-5)
        asc = max(v for n in ("Ascend+EMA", "Ascend+WSD") for _, v in s[n])
        asc_n = max(((v, n, lr) for n in ("Ascend+EMA", "Ascend+WSD") for lr, v in s[n]))
        uni = max(((v, n, lr) for n in ("Uniform+EMA", "Uniform+WSD") for lr, v in s[n]))
        # 이웃 격자 점 사이의 요동: 2차 차분의 표준편차 / sqrt(6) (독립 잡음 가정, 곡선의 실제 굴곡을 포함하므로 상한)
        noise = {}
        for n, pts in s.items():
            y = np.array([v for _, v in sorted(pts)])
            if len(y) >= 4:
                d2 = y[2:] - 2 * y[1:-1] + y[:-2]
                noise[n] = round(float(np.sqrt(np.mean(d2 ** 2) / 6)), 3)
        sig = float(np.mean(list(noise.values())))
        k = {"a": 8, "b": 6}[panel]
        # 독립 N(0, sig^2) k개의 최댓값 기댓값
        from scipy.stats import norm
        pts = np.linspace(-6, 6, 24001)
        cdf = norm.cdf(pts); pdf = norm.pdf(pts)
        emax = float(np.trapz(pts * k * cdf ** (k - 1) * pdf, pts))
        res[panel] = dict(
            baseline_uniform_wsd_1e5=round(base, 2),
            best_ascend=dict(value=round(asc_n[0], 2), series=asc_n[1], ending_lr=asc_n[2]),
            best_uniform=dict(value=round(uni[0], 2), series=uni[1], ending_lr=uni[2]),
            gain_vs_baseline=round(asc_n[0] - base, 2),
            gain_best_vs_best_uniform=round(asc_n[0] - uni[0], 2),
            roughness_sigma_per_series=noise, roughness_sigma_mean=round(sig, 3),
            expected_max_of_k_noise=dict(k=k, factor=round(emax, 3), pp=round(emax * sig, 3)),
            n_points={n: len(p) for n, p in s.items()})
    out["summary"] = res
    out["headline_check"] = dict(abstract=1.64, sec34=1.68,
                                 fig5b_best_ascend_minus_uniform_wsd_1e5=res["b"]["gain_vs_baseline"],
                                 fig5b_best_ascend_minus_table2_UU=round(res["b"]["best_ascend"]["value"] - T2["WSD U,U"][2], 2))
    save("fig5", out)
    return out


PARTS = {"tables": part_tables, "splits": part_splits, "lrmass": part_lrmass, "avgw": part_avgw,
         "toy": part_toy, "fig5": part_fig5}

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, fn in PARTS.items():
        if which in ("all", name):
            r = fn()
            print("==", name)
            print(json.dumps(r, indent=1, ensure_ascii=False)[:6000])
