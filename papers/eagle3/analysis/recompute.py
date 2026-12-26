"""EAGLE-3 (arXiv:2503.01840v3) 분석: 인쇄된 표와 그림에서 읽은 값으로 재계산한다. 표준 라이브러리만 쓴다(1초 이내).

실행(저장소 루트에서): python3 -I eagle3/analysis/recompute.py  -> eagle3/analysis/recompute_results.json

입력:
  - 표 1은 analysis/table1_printed.json(논문 인쇄값을 옮긴 것)을 읽고, paper/paper.txt가 있으면 pdftotext 결과와 같은지 확인한다.
  - 표 2-5와 본문 수치는 손으로 옮겼다.
  - 그림 1, 4, 7의 점 값은 벡터가 아니라 래스터 그림에서 읽은 값이다(400 dpi 렌더 + 눈금선으로 보정 + 색 마커 중앙값, +-0.01 이내로 본다).
모델 추론, 학습, 시뮬레이션은 하지 않는다. 부트스트랩은 인쇄된 표의 칸을 다시 뽑는 것뿐이다.
"""
import json
import math
import random
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PAPER_TXT = ROOT / "paper" / "paper.txt"
OUT = HERE / "recompute_results.json"

TASKS = ["MT-bench", "HumanEval", "GSM8K", "Alpaca", "CNN/DM"]

# ---------------------------------------------------------------- 표 1 읽기
T1_ROWS = [  # (온도, 모델, 방법) 인쇄 순서
    (0, "V13B", "SpS"), (0, "V13B", "PLD"), (0, "V13B", "Medusa"), (0, "V13B", "Lookahead"),
    (0, "V13B", "Hydra"), (0, "V13B", "EAGLE"), (0, "V13B", "EAGLE-2"), (0, "V13B", "EAGLE-3"),
    (0, "L31-8B", "EAGLE-2"), (0, "L31-8B", "EAGLE-3"),
    (0, "L33-70B", "EAGLE-2"), (0, "L33-70B", "EAGLE-3"),
    (0, "DSL-8B", "EAGLE-2"), (0, "DSL-8B", "EAGLE-3"),
    (1, "V13B", "SpS"), (1, "V13B", "EAGLE"), (1, "V13B", "EAGLE-2"), (1, "V13B", "EAGLE-3"),
    (1, "L31-8B", "EAGLE-2"), (1, "L31-8B", "EAGLE-3"),
    (1, "L33-70B", "EAGLE-2"), (1, "L33-70B", "EAGLE-3"),
    (1, "DSL-8B", "EAGLE-2"), (1, "DSL-8B", "EAGLE-3"),
]


def parse_paper_txt():
    lines = PAPER_TXT.read_text(encoding="utf-8").splitlines()
    start = next(i for i, l in enumerate(lines) if "Temperature=0" in l)
    end = next(i for i, l in enumerate(lines) if "Temperature=1" in l)
    end2 = next(i for i, l in enumerate(lines) if l.strip().startswith("et al., 2024), Lookahead"))
    data_lines = [l for l in lines[start + 1:end] + lines[end + 1:end2] if len(re.findall(r"\d+\.\d{2}", l)) >= 12]
    assert len(data_lines) == len(T1_ROWS), (len(data_lines), len(T1_ROWS))
    table = []
    for (temp, model, method), line in zip(T1_ROWS, data_lines):
        assert method in line, (method, line)
        nums = [float(x) for x in re.findall(r"\d+\.\d{2}", line)][-12:]
        sp = nums[0::2]
        tau = nums[1::2]
        table.append({"temp": temp, "model": model, "method": method,
                      "speedup": sp[:5], "tau": tau[:5], "mean_speedup": sp[5], "mean_tau": tau[5]})
    return table


def read_table1():
    """공개본에는 paper.txt가 없으므로 인쇄값을 옮긴 table1_printed.json을 읽는다. paper.txt가 있으면 두 값이 같은지 확인한다."""
    printed = json.loads((HERE / "table1_printed.json").read_text(encoding="utf-8"))
    if PAPER_TXT.exists():
        assert parse_paper_txt() == printed, "table1_printed.json 이 paper.txt 와 다르다"
    return printed


def mean(x):
    return sum(x) / len(x)


def sd(x):
    m = mean(x)
    return math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1))


def linfit(xs, ys):
    mx, my = mean(xs), mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    a = my - b * mx
    ss_res = sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys))
    ss_tot = sum((y - my) ** 2 for y in ys)
    return a, b, 1 - ss_res / ss_tot, ss_res


def main():
    res = {}
    t1 = read_table1()
    res["table1_n_rows"] = len(t1)

    # ------------------------------------------------ 1. 평균 열 재계산
    mean_diffs = []
    for r in t1:
        ds = round(mean(r["speedup"]), 2) - r["mean_speedup"]
        dt = round(mean(r["tau"]), 2) - r["mean_tau"]
        mean_diffs.append({"temp": r["temp"], "model": r["model"], "method": r["method"],
                           "d_speedup": round(ds, 3), "d_tau": round(dt, 3)})
    res["mean_column_check"] = {
        "n_rows": len(mean_diffs),
        "max_abs_diff_speedup": max(abs(d["d_speedup"]) for d in mean_diffs),
        "max_abs_diff_tau": max(abs(d["d_tau"]) for d in mean_diffs),
        "rows_off_by_more_than_0.011": [d for d in mean_diffs if abs(d["d_speedup"]) > 0.011 or abs(d["d_tau"]) > 0.011],
    }

    # ------------------------------------------------ 2. 속도 향상 대 tau: 주기 비용 c = tau / speedup
    viol = []
    cyc = {}
    for r in t1:
        for t, s, tau in zip(TASKS, r["speedup"], r["tau"]):
            if s > tau:
                viol.append({"temp": r["temp"], "model": r["model"], "method": r["method"], "task": t,
                             "speedup": s, "tau": tau})
        if r["method"] in ("EAGLE-2", "EAGLE-3"):
            cyc[f'T{r["temp"]}/{r["model"]}/{r["method"]}'] = round(r["mean_tau"] / r["mean_speedup"], 3)
    cc = {"EAGLE-2": [], "EAGLE-3": []}
    for r in t1:
        if r["method"] in cc:
            cc[r["method"]] += [tau / sp for sp, tau in zip(r["speedup"], r["tau"])]
    res["cell_cycle_cost_range"] = {m: [round(min(v), 3), round(max(v), 3), round(mean(v), 3)] for m, v in cc.items()}
    dsl = next(r for r in t1 if (r["temp"], r["model"], r["method"]) == (0, "DSL-8B", "EAGLE-2"))
    res["dsl_t0_eagle2_cell_cycle_costs"] = {t: round(tau / sp, 3) for t, sp, tau in zip(TASKS, dsl["speedup"], dsl["tau"])}
    c_other = mean([tau / sp for sp, tau in list(zip(dsl["speedup"], dsl["tau"]))[:4]])
    res["dsl_t0_eagle2_cnn_implied"] = {"cycle_cost_other_4_tasks": round(c_other, 3),
                                        "speedup_if_tau_3.33_correct": round(3.33 / c_other, 2),
                                        "tau_if_speedup_3.53_correct": round(3.53 * c_other, 2)}
    res["speedup_greater_than_tau_cells"] = viol
    res["cycle_cost_tau_over_speedup_mean_columns"] = cyc

    # ------------------------------------------------ 3. EAGLE-3 대 EAGLE-2 (칸별, 평균 열)
    idx = {(r["temp"], r["model"], r["method"]): r for r in t1}
    cells = []
    for temp in (0, 1):
        for model in ("V13B", "L31-8B", "L33-70B", "DSL-8B"):
            e2, e3 = idx[(temp, model, "EAGLE-2")], idx[(temp, model, "EAGLE-3")]
            for k, t in enumerate(TASKS):
                cells.append({"temp": temp, "model": model, "task": t,
                              "speedup_e2": e2["speedup"][k], "speedup_e3": e3["speedup"][k],
                              "ratio_speedup": e3["speedup"][k] / e2["speedup"][k],
                              "ratio_tau": e3["tau"][k] / e2["tau"][k]})
    n_e3_not_higher = [c for c in cells if c["speedup_e3"] <= c["speedup_e2"]]
    rs = [c["ratio_speedup"] for c in cells]
    rt = [c["ratio_tau"] for c in cells]
    mean_col = {}
    for temp in (0, 1):
        for model in ("V13B", "L31-8B", "L33-70B", "DSL-8B"):
            e2, e3 = idx[(temp, model, "EAGLE-2")], idx[(temp, model, "EAGLE-3")]
            mean_col[f"T{temp}/{model}"] = {
                "ratio_speedup": round(e3["mean_speedup"] / e2["mean_speedup"], 3),
                "ratio_tau": round(e3["mean_tau"] / e2["mean_tau"], 3)}
    vals_s = [v["ratio_speedup"] for v in mean_col.values()]
    res["e3_vs_e2"] = {
        "n_cells": len(cells),
        "cells_where_e3_speedup_not_higher": n_e3_not_higher,
        "ratio_speedup_min": round(min(rs), 3), "ratio_speedup_max": round(max(rs), 3),
        "ratio_speedup_mean_of_cells": round(mean(rs), 3),
        "ratio_tau_min": round(min(rt), 3), "ratio_tau_max": round(max(rt), 3), "ratio_tau_mean_of_cells": round(mean(rt), 3),
        "cells_outside_20_40_percent": sum(1 for v in rs if v < 1.20 or v > 1.40),
        "cells_below_1.20": sum(1 for v in rs if v < 1.20), "cells_above_1.40": sum(1 for v in rs if v > 1.40),
        "mean_column_ratios": mean_col,
        "mean_of_mean_column_speedup_ratio": round(mean(vals_s), 3),
        "mean_column_speedup_ratio_min": min(vals_s), "mean_column_speedup_ratio_max": max(vals_s),
        "temp0_mean": round(mean([v["ratio_speedup"] for k, v in mean_col.items() if k.startswith("T0")]), 3),
        "temp1_mean": round(mean([v["ratio_speedup"] for k, v in mean_col.items() if k.startswith("T1")]), 3),
    }
    # 군집 부트스트랩: 8개 (온도, 모델) 묶음을 다시 뽑고 묶음 안의 5칸 평균 비율을 평균
    rng = random.Random(0)
    groups = {}
    for c in cells:
        groups.setdefault((c["temp"], c["model"]), []).append(c["ratio_speedup"])
    gm = [mean(v) for v in groups.values()]
    boots = sorted(mean([rng.choice(gm) for _ in gm]) for _ in range(10000))
    cell_boots = sorted(mean([rng.choice(rs) for _ in rs]) for _ in range(10000))
    res["e3_vs_e2"]["cluster_bootstrap_mean_ratio_ci95"] = [round(boots[249], 3), round(boots[9749], 3)]
    res["e3_vs_e2"]["cell_bootstrap_mean_ratio_ci95"] = [round(cell_boots[249], 3), round(cell_boots[9749], 3)]
    res["e3_vs_e2"]["within_group_sd_of_task_ratios"] = {f"T{k[0]}/{k[1]}": round(sd(v), 3) for k, v in groups.items()}
    # 같은 (모델, 칸)에서 온도 1 대 0의 속도 향상 유지율
    res["temp1_over_temp0_mean_speedup"] = {
        f"{m}/{meth}": round(idx[(1, m, meth)]["mean_speedup"] / idx[(0, m, meth)]["mean_speedup"], 3)
        for m in ("V13B", "L31-8B", "L33-70B", "DSL-8B") for meth in ("EAGLE-2", "EAGLE-3")}

    # 헤드라인 수치
    mx = max((c["speedup_e3"], c["model"], c["task"], c["temp"]) for c in cells)
    mn = min((c["speedup_e3"], c["model"], c["task"], c["temp"]) for c in cells)
    res["headline"] = {"max_e3_speedup_cell": mx, "min_e3_speedup_cell": mn,
                       "max_tau_e3": max(max(r["tau"]) for r in t1 if r["method"] == "EAGLE-3")}

    # ------------------------------------------------ 4. 그림 1(래스터에서 읽음) 과 표 1·2 대조, 같은 데이터 비교
    fig1 = {  # x = ShareGPT 대비 데이터 규모 1, 2, 4, 8. L31 8B, MT-bench, T=0
        "scale": [1, 2, 4, 8],
        "e3_speedup": [3.71, 3.99, 4.24, 4.40], "e2_speedup": [3.17, 3.27, 3.29, 3.30],
        "e3_tau": [5.21, 5.59, 5.91, 6.13], "e2_tau": [4.05, 4.15, 4.17, 4.19],
    }
    res["fig1_digitized"] = fig1
    t_e2 = idx[(0, "L31-8B", "EAGLE-2")]
    t_e3 = idx[(0, "L31-8B", "EAGLE-3")]
    res["fig1_vs_table1"] = {
        "table1_e2_speedup_tau_mtbench": [t_e2["speedup"][0], t_e2["tau"][0]],
        "fig1_e2_at_scale1": [fig1["e2_speedup"][0], fig1["e2_tau"][0]],
        "fig1_e2_at_scale8": [fig1["e2_speedup"][3], fig1["e2_tau"][3]],
        "table1_e3_speedup_tau_mtbench": [t_e3["speedup"][0], t_e3["tau"][0]],
        "fig1_e3_at_scale8": [fig1["e3_speedup"][3], fig1["e3_tau"][3]],
    }
    s1e3, s8e3, s1e2, s8e2 = fig1["e3_speedup"][0], fig1["e3_speedup"][3], fig1["e2_speedup"][0], fig1["e2_speedup"][3]
    head = t_e3["speedup"][0] / t_e2["speedup"][0]  # 표 1의 비교: E3(8x) 대 E2(1x)
    arch_1x = s1e3 / s1e2
    arch_8x = s8e3 / s8e2
    data_e3 = s8e3 / s1e3
    data_e2 = s8e2 / s1e2
    res["data_confound_speedup_mtbench_l31"] = {
        "headline_e3_8x_over_e2_1x": round(head, 3),
        "same_data_1x": round(arch_1x, 3), "same_data_8x": round(arch_8x, 3),
        "data_gain_e3_1x_to_8x": round(data_e3, 3), "data_gain_e2_1x_to_8x": round(data_e2, 3),
        "log_share_of_headline_from_arch_at_1x": round(math.log(arch_1x) / math.log(head), 3),
        "log_share_of_headline_from_e3_own_data_gain": round(math.log(data_e3) / math.log(head), 3),
    }
    tau_head = t_e3["tau"][0] / t_e2["tau"][0]
    res["data_confound_tau_mtbench_l31"] = {
        "headline": round(tau_head, 3), "same_data_1x": round(fig1["e3_tau"][0] / fig1["e2_tau"][0], 3),
        "same_data_8x": round(fig1["e3_tau"][3] / fig1["e2_tau"][3], 3)}

    # ------------------------------------------------ 5. 스케일링 곡선 적합
    def scaling(ys, label):
        xs = [math.log2(s) for s in fig1["scale"]]
        a, b, r2, ss = linfit(xs, ys)
        # 로그-로그(거듭제곱)
        lx = [math.log(s) for s in fig1["scale"]]
        ly = [math.log(y) for y in ys]
        a2, b2, r22, _ = linfit(lx, ly)
        # 포화형 y = yinf - A * s^(-k): k 격자 탐색, 나머지는 선형 최소제곱
        best = None
        for i in range(1, 400):
            k = i * 0.01
            z = [s ** (-k) for s in fig1["scale"]]
            c, d, _, ssr = linfit(z, ys)  # y = c + d z, d<0
            if best is None or ssr < best[0]:
                best = (ssr, k, c, d)
        ssr, k, yinf, dd = best
        out = {"label": label, "values": ys,
               "increment_per_doubling": [round(ys[i + 1] - ys[i], 3) for i in range(3)],
               "loglinear": {"slope_per_doubling": round(b, 4), "intercept": round(a, 4), "r2": round(r2, 4),
                             "pred_16x": round(a + b * 4, 3), "pred_32x": round(a + b * 5, 3), "pred_64x": round(a + b * 6, 3)},
               "powerlaw": {"exponent": round(b2, 4), "r2_in_log": round(r22, 4),
                            "pred_16x": round(math.exp(a2 + b2 * math.log(16)), 3),
                            "pred_64x": round(math.exp(a2 + b2 * math.log(64)), 3)},
               "saturating_3param": {"y_inf": round(yinf, 3), "k": round(k, 2), "A": round(-dd, 3), "ssr": round(ssr, 5),
                                     "pred_16x": round(yinf + dd * 16 ** (-k), 3), "pred_64x": round(yinf + dd * 64 ** (-k), 3)},
               "loglinear_ssr": round(ss, 5)}
        # 앞 3점으로 맞춰 4번째 점 예측(log-linear)
        a3, b3, _, _ = linfit(xs[:3], ys[:3])
        out["loglinear_fit_on_first3_predicts_8x"] = round(a3 + b3 * 3, 3)
        out["observed_8x"] = ys[3]
        out["total_gain_1x_to_8x_percent"] = round((ys[3] / ys[0] - 1) * 100, 1)
        return out

    res["scaling"] = {
        "e3_speedup": scaling(fig1["e3_speedup"], "EAGLE-3 speedup"),
        "e3_tau": scaling(fig1["e3_tau"], "EAGLE-3 tau"),
        "e2_speedup": scaling(fig1["e2_speedup"], "EAGLE-2 speedup"),
        "e2_tau": scaling(fig1["e2_tau"], "EAGLE-2 tau"),
        "note": "점 4개, 단일 실행, 구간 없음. 그림 1에서 읽은 값(+-0.01). 모형 3개를 구분할 수 없다.",
    }

    # ------------------------------------------------ 6. 그림 4, 7 (래스터에서 읽음) 일관성
    fig4 = {
        "scale": [1, 2, 4, 8],
        "a0_EAGLE": [0.756, 0.778, 0.781, 0.784], "a0_EAGLE_wo_fea": [0.751, 0.784, 0.799, 0.813],
        "a0_EAGLE3": [0.723, 0.758, 0.783, 0.801],
        "a1_EAGLE": [0.667, 0.682, 0.686, 0.689], "a1_EAGLE_wo_fea": [0.224, 0.203, 0.260, 0.313],
        "a1_EAGLE3": [0.697, 0.736, 0.760, 0.778],
    }
    fig7 = {"EAGLE": [0.710, 0.640, 0.600, 0.570, 0.590, 0.561, 0.510, 0.530],
            "EAGLE3": [0.801, 0.781, 0.781, 0.791, 0.791, 0.791, 0.810, 0.801]}
    res["fig4_digitized"] = fig4
    res["fig7_digitized"] = fig7
    res["fig4_checks"] = {
        "e3_minus_wo_fea_0alpha_by_scale": [round(a - b, 3) for a, b in zip(fig4["a0_EAGLE3"], fig4["a0_EAGLE_wo_fea"])],
        "e3_minus_eagle_0alpha_by_scale": [round(a - b, 3) for a, b in zip(fig4["a0_EAGLE3"], fig4["a0_EAGLE"])],
        "e3_gain_0alpha_1x_to_8x": round(fig4["a0_EAGLE3"][3] - fig4["a0_EAGLE3"][0], 3),
        "e3_gain_1alpha_1x_to_8x": round(fig4["a1_EAGLE3"][3] - fig4["a1_EAGLE3"][0], 3),
        "eagle_gain_0alpha_1x_to_8x": round(fig4["a0_EAGLE"][3] - fig4["a0_EAGLE"][0], 3),
        "eagle_gain_1alpha_1x_to_8x": round(fig4["a1_EAGLE"][3] - fig4["a1_EAGLE"][0], 3),
    }
    res["fig7_vs_fig4_eagle"] = {
        "fig7_eagle_0alpha_1alpha": fig7["EAGLE"][:2], "fig4_eagle_0alpha_by_scale": fig4["a0_EAGLE"],
        "fig4_eagle_1alpha_by_scale": fig4["a1_EAGLE"],
        "note": "그림 7의 EAGLE(0.71, 0.64)은 그림 4의 EAGLE 어느 데이터 규모(0.756-0.784, 0.667-0.689)와도 맞지 않는다.",
    }

    def chain_tau(alphas):
        tot, prod = 1.0, 1.0
        for a in alphas:
            prod *= a
            tot += prod
        return tot

    ct_e, ct_3 = chain_tau(fig7["EAGLE"]), chain_tau(fig7["EAGLE3"])
    res["chain_tau_from_fig7"] = {
        "formula": "tau_chain = 1 + sum_k prod_{j<k} alpha_j (n-alpha를 위치별 조건부 수락률로 봄, 보너스 토큰 포함)",
        "eagle": round(ct_e, 3), "eagle3": round(ct_3, 3), "ratio": round(ct_3 / ct_e, 3),
        "table1_tau_ratio_l31_mtbench_e3_over_e2": round(t_e3["tau"][0] / t_e2["tau"][0], 3),
        "table2_tau_e3_over_remove_fea_con": round(6.13 / 5.37, 3),
        "e3_tree_over_chain_tau": round(6.13 / ct_3, 3)}

    # ------------------------------------------------ 7. 표 2 절제
    abl = {"MT-bench": {"EAGLE-2": (3.16, 4.05), "+remove_fea_con": (3.82, 5.37), "+fused": (4.40, 6.13)},
           "GSM8K": {"EAGLE-2": (3.39, 4.24), "+remove_fea_con": (3.77, 5.22), "+fused": (4.48, 6.23)}}
    ab_out = {}
    for ds, v in abl.items():
        s0, s1, s2 = v["EAGLE-2"][0], v["+remove_fea_con"][0], v["+fused"][0]
        t0, t1_, t2 = v["EAGLE-2"][1], v["+remove_fea_con"][1], v["+fused"][1]
        tot = math.log(s2 / s0)
        ab_out[ds] = {"speedup_step1": round(s1 / s0, 3), "speedup_step2": round(s2 / s1, 3),
                      "log_share_step1": round(math.log(s1 / s0) / tot, 3), "log_share_step2": round(math.log(s2 / s1) / tot, 3),
                      "tau_step1": round(t1_ / t0, 3), "tau_step2": round(t2 / t1_, 3)}
    ab_out["table1_consistency"] = {
        "mtbench_e2_matches": [t_e2["speedup"][0], t_e2["tau"][0]] == [3.16, 4.05],
        "gsm8k_e2_matches": [t_e2["speedup"][2], t_e2["tau"][2]] == [3.39, 4.24],
        "mtbench_e3_matches": [t_e3["speedup"][0], t_e3["tau"][0]] == [4.40, 6.13],
        "gsm8k_e3_matches": [t_e3["speedup"][2], t_e3["tau"][2]] == [4.48, 6.23]}
    res["ablation_table2"] = ab_out

    # ------------------------------------------------ 8. 표 3, 4, 5 (처리량)
    bs3 = [2, 4, 8, 16, 24, 32, 48, 56, 64]
    t3 = {"EAGLE": [1.40, 1.38, 1.23, 1.02, 0.93, 0.94, 0.88, 0.99, 0.99],
          "EAGLE-3": [1.81, 1.82, 1.62, 1.48, 1.39, 1.32, 1.38, 1.34, 1.38]}
    bs5 = [2, 4, 8, 16, 24, 32, 48, 56]
    t5 = {"EAGLE": [1.30, 1.25, 1.21, 1.10, 1.03, 0.93, 0.82, 0.71],
          "EAGLE-3": [1.75, 1.68, 1.58, 1.49, 1.42, 1.36, 1.21, 1.01]}

    def last_ge1(bs, v):
        ok = [b for b, x in zip(bs, v) if x >= 1.0]
        return max(ok) if ok else None

    def nonmono(v):
        return [(i, round(v[i + 1] - v[i], 2)) for i in range(len(v) - 1) if v[i + 1] > v[i]]

    res["table3_sglang_h100_chain3"] = {
        "e3_over_eagle_by_bs": {b: round(a / e, 3) for b, a, e in zip(bs3, t3["EAGLE-3"], t3["EAGLE"])},
        "eagle_first_bs_below_1": next(b for b, x in zip(bs3, t3["EAGLE"]) if x < 1.0),
        "eagle_values_from_32": t3["EAGLE"][5:], "eagle3_values_from_32": t3["EAGLE-3"][5:],
        "eagle3_nonmonotone_steps_(index, delta)": nonmono(t3["EAGLE-3"]),
        "eagle_nonmonotone_steps": nonmono(t3["EAGLE"]),
        "eagle3_bs64_percent": 38, "intro_says_percent": 40,
        "e3_range_bs32_to_64": [min(t3["EAGLE-3"][5:]), max(t3["EAGLE-3"][5:])]}
    res["table5_vllm_chain2"] = {
        "e3_over_eagle_by_bs": {b: round(a / e, 3) for b, a, e in zip(bs5, t5["EAGLE-3"], t5["EAGLE"])},
        "eagle_last_bs_ge1": last_ge1(bs5, t5["EAGLE"]), "eagle3_last_bs_ge1": last_ge1(bs5, t5["EAGLE-3"]),
        "argmax_bs_eagle": bs5[t5["EAGLE"].index(max(t5["EAGLE"]))],
        "argmax_bs_eagle3": bs5[t5["EAGLE-3"].index(max(t5["EAGLE-3"]))],
        "text_claims": "max improvement at bs 24 (EAGLE) and 56 (EAGLE-3); table maximum is at bs 2; text matches only 'last bs with >=1.0x'",
        "caption_hardware": "A100", "text_hardware": "RTX3090"}
    base, e2s, e3s = 158.34, 244.10, 373.25
    params_target = 8.03e9
    bytes_per_token = params_target * 2
    hbm = 3.35e12  # H100 SXM 사양값
    roof = hbm / bytes_per_token
    res["table4_sglang_bs1"] = {
        "speedup_e2": round(e2s / base, 3), "speedup_e3": round(e3s / base, 3), "e3_over_e2": round(e3s / e2s, 3),
        "table1_l31_mtbench_t0": [t_e2["speedup"][0], t_e3["speedup"][0], round(t_e3["speedup"][0] / t_e2["speedup"][0], 3)],
        "roofline_tokens_per_s_bf16_8.03B_on_3.35TBps": round(roof, 1),
        "baseline_fraction_of_roofline": round(base / roof, 3),
        "e3_tokens_per_s_over_roofline": round(e3s / roof, 3),
        "implied_cycle_ms_if_tau_6.13": round(1000 * 6.13 / e3s, 2), "vanilla_ms_per_token": round(1000 / base, 2),
        "implied_cycle_cost_ratio_if_tau_6.13": round((1000 * 6.13 / e3s) / (1000 / base), 2),
        "note": "SGLang 실험의 tau는 논문에 없다. 6.13은 표 1 값을 가정한 것이며 SGLang의 트리 설정이 다르면 성립하지 않는다."}

    # ------------------------------------------------ 9. 초안 모델 크기(공개 config.json과 cnets.py의 층 정의에서 산술)
    h, ff, nh, nkv, hd, vocab, dvocab, nl = 4096, 14336, 32, 8, 128, 128256, 32000, 32
    fc = 3 * h * h
    attn = (2 * h) * (nh * hd) + 2 * (2 * h) * (nkv * hd) + (nh * hd) * h
    mlp = 3 * h * ff
    norms = 4 * h
    head = h * dvocab
    draft_train = fc + attn + mlp + norms + head
    emb = vocab * h
    target = nl * ((h * nh * hd) + 2 * h * nkv * hd + nh * hd * h + 3 * h * ff + 2 * h) + h + 2 * emb
    res["draft_params_llama31_8b"] = {
        "fc_3h_to_h": fc, "attn_qkv_o_with_2h_input": attn, "mlp": mlp, "norms": norms, "lm_head_32k": head,
        "trainable_total": draft_train, "frozen_embedding_copy": emb,
        "target_total": target, "trainable_over_target": round(draft_train / target, 4),
        "bytes_per_draft_step_fp16_GB": round(draft_train * 2 / 1e9, 3), "target_bytes_fp16_GB": round(target * 2 / 1e9, 2),
        "memory_bound_draft_step_cost_over_target_forward": round(draft_train / target, 4),
        "depth8_draft_cost_over_one_target_forward": round(8 * draft_train / target, 3),
        "cycle_cost_prediction_1_plus_8_steps": round(1 + 8 * draft_train / target, 3),
        "cycle_cost_measured_table1_l31_t0_mean": round(t_e3["mean_tau"] / t_e3["mean_speedup"], 3),
        "cycle_cost_measured_mtbench": round(t_e3["tau"][0] / t_e3["speedup"][0], 3),
        "full_vocab_head_params_if_128k": h * vocab,
        "note": "bf16/fp16, 메모리 대역폭 한계 가정의 어림. EAGLE-2에는 같은 어림이 맞지 않는다(03 §6)."}
    # EAGLE-2 같은 어림: 초안층 + 전체 어휘 head(목표 head 공유) — 맞는지 시험
    e2_step = (2 * h * h) + (h * nh * hd + 2 * h * nkv * hd + nh * hd * h) + mlp + norms + h * vocab
    res["draft_params_llama31_8b"]["eagle2_like_step_params_assuming_fc2h_and_full_head"] = e2_step
    res["draft_params_llama31_8b"]["eagle2_like_cycle_cost_prediction_depth6"] = round(1 + 6 * e2_step / target, 3)
    res["draft_params_llama31_8b"]["eagle2_cycle_cost_measured_table1_l31_t0_mean"] = round(t_e2["mean_tau"] / t_e2["mean_speedup"], 3)

    def llama_like(hid, ff_, layers, heads, kvh, vocab_, draft_v, tie=False):
        hd_ = hid // heads
        att = hid * heads * hd_ + 2 * hid * kvh * hd_ + heads * hd_ * hid
        per = att + 3 * hid * ff_ + 2 * hid
        tgt = layers * per + hid + 2 * vocab_ * hid
        dr = 3 * hid * hid + ((2 * hid) * (heads * hd_) + 2 * (2 * hid) * (kvh * hd_) + heads * hd_ * hid) + 3 * hid * ff_ + 4 * hid + hid * draft_v
        return tgt, dr
    by_model = {}
    for name, (hid, ff_, layers, heads, kvh, vocab_, draft_v, key) in {
            "V13B(Vicuna-13B)": (5120, 13824, 40, 40, 40, 32000, 32000, "V13B"),
            "L31-8B": (4096, 14336, 32, 32, 8, 128256, 32000, "L31-8B"),
            "L33-70B": (8192, 28672, 80, 64, 8, 128256, 32000, "L33-70B")}.items():
        tgt, dr = llama_like(hid, ff_, layers, heads, kvh, vocab_, draft_v)
        meas = idx[(0, key, "EAGLE-3")]
        by_model[name] = {"target_params_B": round(tgt / 1e9, 2), "draft_trainable_params_M": round(dr / 1e6, 1),
                          "draft_over_target": round(dr / tgt, 4),
                          "predicted_cycle_cost_depth8": round(1 + 8 * dr / tgt, 3),
                          "measured_cycle_cost_T0_mean": round(meas["mean_tau"] / meas["mean_speedup"], 3)}
    res["draft_cost_model_by_target"] = by_model
    res["draft_cost_model_note"] = "메모리 대역폭 한계 어림(가중치 바이트 비). 세 모델 중 L31-8B만 우연히 맞고 V13B는 과대, L33-70B는 과소 예측. 모형은 인용하지 않는다."

    # ------------------------------------------------ 10. 표본 수, 데이터 규모
    res["sample_sizes"] = {"prompts_per_task_in_public_eval_files": {"mt_bench": 80, "humaneval": 80, "gsm8k": 80, "alpaca": 80, "sum(cnn_dm)": 79},
                           "table1_prompts_total_approx": 399, "mt_bench_turns": 160,
                           "benchmarks_full_sizes": {"humaneval": 164, "gsm8k_test": 1319},
                           "training_data": {"sharegpt": 68000, "ultrachat_200k": 464000, "sum": 532000, "ratio_to_sharegpt": round(532000 / 68000, 2)}}

    # ------------------------------------------------ 11. 판 차이
    res["versions"] = {"v1": "2025-03-03, vLLM 표 하나(Table 3, 배치 2-56)", "v2": "SGLang 표 추가", "v3": "2025-04-23, 현재 분석 판"}

    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
