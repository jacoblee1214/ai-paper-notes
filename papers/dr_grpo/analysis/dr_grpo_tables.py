"""Dr. GRPO 논문(arXiv:2503.20783 v2)의 표 재계산과 통계 점검, 그림 곡선 판독. 모델 실행 없음.

1) 표 1·4: 평균 열 재계산, 각 칸이 k/n(AIME 30, AMC 83, MATH500 500, Minerva 272, OlympiadBench 675 문항, 그리디)으로 표현되는지,
   Wilson 구간, 머리 비교(Oat-Zero-7B 대 기준선)의 비짝 검정(짝지은 문항별 결과가 공개되지 않아 McNemar는 불가).
2) 그림 5·8·9의 벡터 곡선을 PDF에서 읽어(좌표 보정은 축 눈금 글자·눈금선) 시드 3개 구간과 단일 실행 차이를 비교.

실행: python3 -I dr_grpo_tables.py  (저장소의 paper/paper.pdf 필요, pymupdf, numpy, scipy)  -> tables_results.json
"""
import json
from math import sqrt
from pathlib import Path

import numpy as np
import pymupdf
from scipy import stats

HERE = Path(__file__).resolve().parent
PDF = HERE.parent / "paper" / "paper.pdf"
OUT = HERE / "tables_results.json"

N = {"AIME24": 30, "AMC": 83, "MATH500": 500, "Minerva": 272, "OlympiadBench": 675}
BENCH = list(N)

# 표 1 (Qwen2.5-Math), 표 4 (전부). 값은 논문 그대로 (%).
TABLE1 = {
    "Qwen2.5-Math-1.5B 4-shot": [0.0, 20.0, 50.4, 12.1, 15.9, 19.7],
    "Qwen2.5-Math-1.5B R1 template": [0.0, 9.6, 21.2, 6.6, 2.2, 7.9],
    "Qwen2.5-Math-1.5B Qwen template": [20.0, 32.5, 33.0, 12.5, 22.8, 24.2],
    "Qwen2.5-Math-1.5B No template": [16.7, 43.4, 61.8, 15.1, 28.4, 33.1],
    "Qwen2.5-Math-7B 4-shot": [3.3, 22.5, 61.6, 10.7, 20.9, 23.8],
    "Qwen2.5-Math-7B R1 template": [0.0, 0.0, 0.0, 0.0, 0.1, 0.0],
    "Qwen2.5-Math-7B Qwen template": [16.7, 38.6, 50.6, 9.9, 16.6, 26.5],
    "Qwen2.5-Math-7B No template": [0.2, 45.8, 69.0, 21.3, 34.7, 38.2],
}
TABLE4 = {
    "Qwen2.5-Math-1.5B": [20.0, 32.5, 33.0, 12.5, 22.8, 24.2],
    "Qwen2.5-Math-1.5B*": [16.7, 43.4, 61.8, 15.1, 28.4, 33.1],
    "Oat-Zero-1.5B": [20.0, 53.0, 74.2, 25.7, 37.6, 42.1],
    "R1-Distill-Qwen-1.5B @3k": [2.5, 21.7, 52.2, 16.3, 17.3, 22.0],
    "R1-Distill-Qwen-1.5B @8k": [20.0, 49.4, 77.4, 25.0, 35.8, 41.5],
    "Qwen2.5-Math-1.5B-Instruct": [10.0, 48.2, 74.2, 26.5, 40.2, 39.8],
    "Llama-3.2-3B": [0.0, 2.4, 6.4, 6.3, 1.3, 3.3],
    "Llama-3.2-3B + Dr.GRPO": [3.3, 7.2, 10.0, 11.0, 2.2, 6.8],
    "Llama-3.2-3B-FineMath": [0.0, 3.6, 18.4, 5.9, 2.2, 6.0],
    "Llama-3.2-3B-FineMath + Dr.GRPO": [3.3, 10.8, 38.0, 12.9, 9.0, 14.8],
    "Llama-3.2-3B-NuminaQA": [0.0, 0.0, 0.6, 0.0, 0.1, 0.14],
    "Oat-Zero-3B": [6.7, 18.1, 50.0, 14.3, 14.7, 20.7],
    "Llama-3.2-3B-Instruct": [6.7, 15.7, 38.8, 11.8, 12.6, 17.1],
    "Qwen2.5-Math-7B": [16.7, 38.6, 50.6, 9.9, 16.6, 26.5],
    "Qwen2.5-Math-7B*": [0.2, 45.8, 69.0, 21.3, 34.7, 38.2],
    "SimpleRL-Zero-7B": [26.7, 60.2, 78.2, 27.6, 40.3, 46.6],
    "PRIME-Zero-7B": [16.7, 62.7, 83.8, 36.0, 40.9, 48.0],
    "OpenReasoner-Zero-7B @3k": [13.3, 47.0, 79.2, 31.6, 44.0, 43.0],
    "OpenReasoner-Zero-7B @8k": [13.3, 54.2, 82.4, 31.6, 47.9, 45.9],
    "Oat-Zero-7B": [43.3, 62.7, 80.0, 30.1, 41.0, 51.4],
    "R1-Distill-Qwen-7B @3k": [10.0, 26.2, 60.1, 23.0, 23.1, 28.5],
    "R1-Distill-Qwen-7B @8k": [33.3, 68.4, 88.1, 35.9, 47.7, 54.7],
    "Qwen2.5-Math-7B-Instruct": [16.7, 53.0, 83.6, 29.8, 42.7, 45.1],
}


def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def counts(val, n):
    """val(%, 소수 1자리)와 반올림해서 같아지는 정수 k 목록."""
    return [k for k in range(n + 1) if abs(100 * k / n - val) < 0.055]


def check_table(table):
    rows = {}
    for name, v in table.items():
        accs, avg = v[:5], v[5]
        ks = {}
        bad = []
        for b, a in zip(BENCH, accs):
            c = counts(a, N[b])
            ks[b] = c[0] if len(c) == 1 else (c[0] if c else None)
            if not c:
                bad.append(b)
        mean5 = float(np.mean(accs))
        implied = {}
        # 평균이 맞으려면 AIME는 얼마여야 하나 (다른 4개가 맞다고 가정)
        implied_aime = 5 * avg - sum(accs[1:])
        k_all = sum(ks[b] for b in BENCH if ks[b] is not None) if not bad else None
        pooled = 100 * k_all / sum(N.values()) if k_all is not None else None
        rows[name] = {"acc": accs, "avg_reported": avg, "avg_recomputed": round(mean5, 2),
                      "avg_diff": round(mean5 - avg, 2), "not_k_over_n": bad,
                      "aime_implied_by_avg": round(implied_aime, 2), "pooled_acc_1560": None if pooled is None else round(pooled, 2),
                      "k": ks}
    return rows


def two_prop(k1, n1, k2, n2):
    # 비짝 Fisher exact (양측)
    _, p = stats.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])
    return p


def headline(t4):
    out = {}
    ref = t4["Oat-Zero-7B"]
    kref = {b: round(ref[i] * N[b] / 100) for i, b in enumerate(BENCH)}
    for other in ["SimpleRL-Zero-7B", "PRIME-Zero-7B", "OpenReasoner-Zero-7B @3k", "Qwen2.5-Math-7B*", "R1-Distill-Qwen-7B @8k", "Qwen2.5-Math-7B-Instruct"]:
        v = t4[other]
        ko = {b: round(v[i] * N[b] / 100) for i, b in enumerate(BENCH)}
        if other == "Qwen2.5-Math-7B*":
            ko["AIME24"] = 6  # 평균이 맞으려면 AIME는 20.0(6/30)이어야 함(표의 0.2는 오기로 판단)
        res = {"per_bench_fisher_p": {b: round(two_prop(kref[b], N[b], ko[b], N[b]), 4) for b in BENCH}}
        p1 = [kref[b] / N[b] for b in BENCH]
        p2 = [ko[b] / N[b] for b in BENCH]
        m1, m2 = np.mean(p1), np.mean(p2)
        se1 = sqrt(sum(p * (1 - p) / N[b] for p, b in zip(p1, BENCH))) / 5
        se2 = sqrt(sum(p * (1 - p) / N[b] for p, b in zip(p2, BENCH))) / 5
        se = sqrt(se1 ** 2 + se2 ** 2)
        res["avg_diff_pts"] = round(100 * (m1 - m2), 2)
        res["avg_diff_se_unpaired_pts"] = round(100 * se, 2)
        res["avg_diff_z"] = round((m1 - m2) / se, 2)
        res["avg_diff_ci95_pts"] = [round(100 * (m1 - m2 - 1.96 * se), 2), round(100 * (m1 - m2 + 1.96 * se), 2)]
        out[other] = res
    return out


def poly(x):
    out = []
    for it in x["items"]:
        if it[0] == "l":
            if not out:
                out.append(it[1])
            out.append(it[2])
        elif it[0] == "c":
            if not out:
                out.append(it[1])
            out.append(it[4])
    return [(float(a.x), float(a.y)) for a in out]


class Axis:
    def __init__(self, t0, v0, t1, v1):
        self.a = (v1 - v0) / (t1 - t0)
        self.t0, self.v0 = t0, v0

    def __call__(self, t):
        return self.v0 + (t - self.t0) * self.a


def digitize():
    doc = pymupdf.open(PDF)
    res = {}
    # ---- 그림 5 (쪽 7): 한 번 실행. 위: 학습 보상, 학습 길이. 아래: 평가 정답 길이, 오답 길이, 평균 벤치마크.
    d7 = doc[6].get_drawings()
    xs = {  # 눈금선 (pt) -> 값
        "top1": Axis(136.5, 0, 232.1, 150), "top2": Axis(264.1, 0, 359.7, 150),
        "bot3": Axis(137.1, 0, 235.4, 150), "bot4": Axis(264.7, 0, 363.0, 150), "bot5": Axis(392.4, 0, 490.6, 150),
    }
    yy = {
        "top1": Axis(257.2, 0.2, 218.1, 0.6), "top2": Axis(261.1, 400, 220.2, 1000),
        "bot3": Axis(342.2, 200, 304.9, 400), "bot4": Axis(345.1, 1000, 305.4, 1800), "bot5": Axis(331.4, 10, 308.6, 20),
    }
    ids = {"top1": (47, 48), "top2": (70, 71), "bot3": (94, 95), "bot4": (115, 116), "bot5": (134, 135)}  # (Dr.GRPO, GRPO)
    fig5 = {}
    for k, (idr, igr) in ids.items():
        fig5[k] = {}
        for name, i in (("dr_grpo", idr), ("grpo", igr)):
            pts = poly(d7[i])
            fig5[k][name] = {"step": [round(xs[k](x), 1) for x, _ in pts], "y": [round(yy[k](y), 3) for _, y in pts]}
    res["fig5"] = fig5

    # ---- 그림 8, 9 (쪽 15)
    d15 = doc[14].get_drawings()
    ax8 = {"rew": (Axis(135.6, 0, 226.6, 150), Axis(180.3, 0.2, 155.3, 0.4)), "len": (Axis(266.7, 0, 357.7, 150), Axis(180.1, 400, 150.0, 600)),
           "acc": (Axis(398.4, 0, 491.9, 150), Axis(177.0, 10, 149.0, 20))}
    ids8 = {"rew": (15, 16, 17, 18), "len": (36, 37, 38, 39), "acc": (57, 58, 59, 60)}  # Dr, w/o len, w/o std, GRPO
    names8 = ["dr_grpo", "grpo_no_len_norm", "grpo_no_std_norm", "grpo"]
    fig8 = {}
    for k, ii in ids8.items():
        fig8[k] = {}
        for nm, i in zip(names8, ii):
            pts = poly(d15[i])
            fig8[k][nm] = {"step": [round(ax8[k][0](x), 1) for x, _ in pts], "y": [round(ax8[k][1](y), 3) for _, y in pts]}
    res["fig8"] = fig8

    ax9 = {"acc": (Axis(202.0, 0, 275.1, 200), Axis(509.1, 0, 419.6, 25)), "len": (Axis(336.2, 0, 409.3, 200), Axis(500.1, 700, 425.7, 1200))}
    fig9 = {}
    for k, (i_gr, i_dr, i_bgr, i_bdr) in {"acc": (92, 93, 72, 73), "len": (119, 120, 99, 100)}.items():
        fig9[k] = {}
        for nm, i_line, i_band in (("grpo", i_gr, i_bgr), ("dr_grpo", i_dr, i_bdr)):
            line = poly(d15[i_line])
            band = poly(d15[i_band])
            n = len(line)
            # 밴드: 첫 두 점은 시작점의 중복, 이후 위쪽 n-1점, 아래쪽 n-1점(역순)
            body = band[2:-1]
            up = body[: n - 1]
            lo = body[n - 1:][::-1]
            sx, sy = ax9[k]
            steps = [sx(x) for x, _ in line]
            mean = [sy(y) for _, y in line]
            half = [abs(sy(u[1]) - sy(l[1])) / 2 for u, l in zip(up, lo)]
            fig9[k][nm] = {"step": [round(s, 1) for s in steps], "mean": [round(m, 3) for m in mean], "std_half_width": [None] + [round(h, 3) for h in half]}
    res["fig9"] = fig9
    return res


def fig_stats(dig):
    out = {}
    # 그림 9: 시드 3개 평균±표준편차 밴드. 마지막 구간(스텝 >= 96) 점들에서 Dr.GRPO - GRPO 차이와 Welch t
    for k in ("acc", "len"):
        g, d = dig["fig9"][k]["grpo"], dig["fig9"][k]["dr_grpo"]
        rows = []
        for i, s in enumerate(g["step"]):
            if i == 0:
                continue
            sg, sd = g["std_half_width"][i], d["std_half_width"][i]
            diff = d["mean"][i] - g["mean"][i]
            se = sqrt(sg ** 2 / 3 + sd ** 2 / 3)
            t = diff / se if se > 0 else float("nan")
            df = (sg ** 2 / 3 + sd ** 2 / 3) ** 2 / ((sg ** 2 / 3) ** 2 / 2 + (sd ** 2 / 3) ** 2 / 2)
            p = 2 * (1 - stats.t.cdf(abs(t), df))
            rows.append({"step": s, "grpo": g["mean"][i], "dr": d["mean"][i], "diff": round(diff, 3), "sd_grpo": sg, "sd_dr": sd, "welch_t": round(t, 2), "p": round(p, 3)})
        order = sorted(range(len(rows)), key=lambda i: rows[i]["p"])
        m = len(rows)
        run = 0.0
        for rank, i in enumerate(order):
            run = max(run, min(1.0, (m - rank) * rows[i]["p"]))
            rows[i]["p_holm"] = round(run, 3)
        late = [r for r in rows if r["step"] >= 90]
        out["fig9_" + k] = {"rows": rows, "late_mean_diff": round(float(np.mean([r["diff"] for r in late])), 3),
                            "late_n_points": len(late), "late_points_p_lt_0.05": sum(1 for r in late if r["p"] < 0.05),
                            "points_p_lt_0.05": sum(1 for r in rows if r["p"] < 0.05), "points_holm_lt_0.05": sum(1 for r in rows if r["p_holm"] < 0.05), "n_points": len(rows)}
    # 그림 5(단일 실행): 평균 벤치마크 정확도 차이를 그림 9의 시드 표준편차(약 1.4점)와 견줌, 길이 차이
    f5 = dig["fig5"]
    a_dr, a_gr = f5["bot5"]["dr_grpo"], f5["bot5"]["grpo"]
    out["fig5_acc_diff_pts"] = [round(x - y, 2) for x, y in zip(a_dr["y"], a_gr["y"])]
    out["fig5_acc_steps"] = a_dr["step"]
    sd9 = [x for x in dig["fig9"]["acc"]["grpo"]["std_half_width"][1:] + dig["fig9"]["acc"]["dr_grpo"]["std_half_width"][1:]]
    out["fig9_acc_sd_median_pts"] = round(float(np.median(sd9)), 2)
    out["fig5_acc_max_abs_diff_pts"] = round(max(abs(x) for x in out["fig5_acc_diff_pts"][1:]), 2)
    f5l = f5["top2"]
    out["fig5_train_len_last"] = {"dr": f5l["dr_grpo"]["y"][-1], "grpo": f5l["grpo"]["y"][-1]}
    out["fig5_incorrect_len_last"] = {"dr": f5["bot4"]["dr_grpo"]["y"][-1], "grpo": f5["bot4"]["grpo"]["y"][-1]}
    out["fig5_correct_len_last"] = {"dr": f5["bot3"]["dr_grpo"]["y"][-1], "grpo": f5["bot3"]["grpo"]["y"][-1]}
    out["fig5_acc_last"] = {"dr": a_dr["y"][-1], "grpo": a_gr["y"][-1]}
    # 그림 8(단일 실행): 마지막 5개 평가점의 평균 정확도
    f8 = dig["fig8"]["acc"]
    out["fig8_acc_last5_mean"] = {k: round(float(np.mean(v["y"][-5:])), 2) for k, v in f8.items()}
    out["fig8_trainlen_last5_mean"] = {k: round(float(np.mean(v["y"][-5:])), 1) for k, v in dig["fig8"]["len"].items()}
    out["fig8_trainreward_last5_mean"] = {k: round(float(np.mean(v["y"][-5:])), 3) for k, v in dig["fig8"]["rew"].items()}
    return out


def main():
    res = {}
    res["table1"] = check_table(TABLE1)
    res["table4"] = check_table(TABLE4)
    res["headline_vs_oat_zero_7b"] = headline(TABLE4)
    # AIME 30문항에서 13/30 대 8/30 Wilson 구간
    res["wilson_aime"] = {f"{k}/30": [round(100 * x, 1) for x in wilson(k, 30)] for k in (0, 1, 2, 3, 4, 5, 6, 8, 10, 13)}
    # 상대 개선 "약 60%" 확인
    t1 = TABLE1
    res["claim_60pct"] = {
        "7B no template vs 4-shot avg": round(100 * (t1["Qwen2.5-Math-7B No template"][5] / t1["Qwen2.5-Math-7B 4-shot"][5] - 1), 1),
        "1.5B no template vs 4-shot avg": round(100 * (t1["Qwen2.5-Math-1.5B No template"][5] / t1["Qwen2.5-Math-1.5B 4-shot"][5] - 1), 1),
        "7B no template vs Qwen template avg": round(100 * (t1["Qwen2.5-Math-7B No template"][5] / t1["Qwen2.5-Math-7B Qwen template"][5] - 1), 1),
        "7B no template minus 4-shot (pts)": round(t1["Qwen2.5-Math-7B No template"][5] - t1["Qwen2.5-Math-7B 4-shot"][5], 1),
        "RL gain over best-template base (Oat-Zero-7B 51.4 - 38.2)": round(51.4 - 38.2, 1),
        "RL gain over Qwen-template base (51.4 - 26.5)": round(51.4 - 26.5, 1),
    }
    dig = digitize()
    res["digitized"] = dig
    res["figure_stats"] = fig_stats(dig)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", OUT)
    for name, r in {**res["table1"], **res["table4"]}.items():
        flag = []
        if abs(r["avg_diff"]) > 0.06:
            flag.append("AVG %+.2f" % r["avg_diff"])
        if r["not_k_over_n"]:
            flag.append("not k/n: %s" % r["not_k_over_n"])
        if flag:
            print(name, flag, "implied AIME", r["aime_implied_by_avg"])
    print(json.dumps(res["headline_vs_oat_zero_7b"], ensure_ascii=False)[:1500])
    print(json.dumps(res["claim_60pct"], ensure_ascii=False))
    fs = res["figure_stats"]
    for k in ("fig9_acc", "fig9_len"):
        print(k, fs[k]["late_mean_diff"], fs[k]["late_n_points"], fs[k]["late_points_p_lt_0.05"], fs[k]["points_p_lt_0.05"], fs[k]["points_holm_lt_0.05"], fs[k]["n_points"])
        for r in fs[k]["rows"]:
            print("  ", r)
    for k in fs:
        if k.startswith("fig5") or k.startswith("fig8") or k == "fig9_acc_sd_median_pts":
            print(k, fs[k])


if __name__ == "__main__":
    main()
