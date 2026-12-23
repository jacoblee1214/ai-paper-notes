"""논문 인쇄 표(표 1, 3, 4–9)에서 주장을 다시 계산한다. 모델 출력 없이 표 값과 문항 수만 쓴다.

입력: ../paper/paper.txt (pdftotext -layout). 출력: recompute_results.json
- 표 1 = 표 4·5의 부분집합인가
- 항등식 CL = BS - ACC (식 1) 행별 검산
- 정확도를 만드는 정수 (n, k): 같은 정답 수에 다른 분모 가능성
- ECE·BS 상대 감소율(초록의 40%, 본문의 8%), 병합 방식별(표 8)·SmoothECE(표 9)
- 표에 인쇄된 ± 반폭으로 만든 차이 구간 (독립 가정), 부트스트랩 구간 겹침
- 이산화 격자 s에 대한 민감도(표 7), 기준 모델 선택에 필요한 라벨 수 N*의 유한 모집단 보정(표 3)
실행: python3 recompute.py   (numpy만 필요)
"""
import json
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
TXT = (HERE.parent / "paper" / "paper.txt").read_text(encoding="utf-8").splitlines()

MODELS = ["Qwen3-8B", "LLaMA-3.1-8B", "Ministral-3-8B"]
DATASETS = ["MMLU-Redux", "CSQA", "MMLU"]
N_FULL = {"MMLU-Redux": 5700, "CSQA": 1221, "MMLU": 14042}      # 부록 F.1의 평가 분할 크기
METHODS = ["Base Model (Q0 )", "Instruct Model (Q1 )", "Temperature Scaling", "Histogram Binning",
           "Isotonic Regression", "GPcalib", "PBR", "BCT", "ConfAvg", "DACA", "Dummy Reference", "Ours"]
KEY = {"Base Model (Q0 )": "Base", "Instruct Model (Q1 )": "Instruct", "Temperature Scaling": "TS",
       "Histogram Binning": "HB", "Isotonic Regression": "IR", "GPcalib": "GP", "PBR": "PBR", "BCT": "BCT",
       "ConfAvg": "ConfAvg", "DACA": "DACA", "Dummy Reference": "Dummy", "Ours": "Ours"}


def clean(s):
    return s.replace("−", "-").replace("†", "").replace("✗", " ").replace("✓", " ")


def find(prefix, start=0):
    for i in range(start, len(TXT)):
        if TXT[i].lstrip().startswith(prefix):
            return i
    raise KeyError(prefix)


def parse_big_table(start_marker, end_marker):
    """표 4–6: {모델: {방법: {acc, acc_hw, bs, bs_hw, ece, ece_hw, cl, cl_hw}}}"""
    a, b = find(start_marker), find(end_marker)
    out, model = {}, None
    for line in TXT[a:b]:
        t = line.strip()
        for mdl in MODELS:
            if t == mdl:
                model = mdl
                out[model] = {}
        for meth in METHODS:
            if t.startswith(meth) and model:
                nums = re.findall(r"(-?\d+\.\d+)±(\d+\.\d+)", clean(t))
                has_acc = bool(re.search(r"\d%", clean(t)))
                v = [(float(x), float(h)) for x, h in nums]
                row = {}
                if has_acc:
                    row["acc"], row["acc_hw"] = v[0][0] / 100, v[0][1] / 100
                    v = v[1:]
                assert len(v) == 3, (t, v)
                row["bs"], row["bs_hw"] = v[0]
                row["ece"], row["ece_hw"] = v[1]
                row["cl"], row["cl_hw"] = v[2]
                out[model][KEY[meth]] = row
    return out


def parse_table1():
    a, b = find("Table 1:"), find("5   Results")
    out, model = {}, None
    for line in TXT[a:b]:
        t = clean(line.strip())
        for mdl in MODELS:
            if t == mdl:
                model = mdl
                out[model] = {}
        for meth, key in [("Base Model (Q0 )", "Base"), ("Instruct Model (Q1 )", "Instruct"), ("TS (Supervised)", "TS"),
                          ("DACA (Label-Free)", "DACA"), ("Ours (Label-Free)", "Ours")]:
            if t.startswith(meth) and model:
                toks = re.findall(r"-?\d+\.\d+%?|–", t[len(meth):])
                assert len(toks) == 8, (t, toks)
                row = {}
                for ds, chunk in (("MMLU-Redux", toks[:4]), ("CSQA", toks[4:])):
                    acc = None if chunk[0] == "–" else float(chunk[0].rstrip("%")) / 100
                    row[ds] = {"acc": acc, "bs": float(chunk[1]), "ece": float(chunk[2]), "cl": float(chunk[3])}
                out[model][key] = row
    return out


def parse_table7():
    a, b = find("Table 7:"), find("Table 8:")
    out, ds, model_cols = {}, None, MODELS
    names = {"MMLU-Redux": "MMLU-Redux", "CommonSenseQA": "CSQA", "MMLU": "MMLU"}
    for line in TXT[a:b]:
        t = line.strip()
        if t in names:
            ds = names[t]
            out[ds] = {}
        m = re.match(r"(Base|Instruct|0\.1|0\.05|0\.02|0\.01 \(Main\)|0\.005|0\.002)\s+(.*)", t)
        if m and ds:
            vals = re.findall(r"(\d+\.\d+)±(\d+\.\d+)", m.group(2))
            if len(vals) == 3:
                out[ds][m.group(1).replace(" (Main)", "")] = {mdl: (float(v), float(h)) for mdl, (v, h) in zip(MODELS, vals)}
    return out


def parse_table8():
    a, b = find("Table 8:"), find("Table 9:")
    schemes = ["UWB-10", "UWB-15", "UWB-OPT", "UMB-10", "UMB-15", "UMB-OPT"]
    rows = []
    for line in TXT[a:b]:
        t = line.strip()
        m = re.search(r"(Instruct|DACA|Ours)\s+((?:\d+\.\d+±\d+\.\d+\s*){6})", t)
        if m:
            vals = re.findall(r"(\d+\.\d+)±(\d+\.\d+)", m.group(2))
            rows.append((m.group(1), {s: float(v) for s, (v, _) in zip(schemes, vals)}))
    assert len(rows) == 27, len(rows)
    out = {}
    for i, (name, d) in enumerate(rows):
        ds, mi = DATASETS[i // 9], (i % 9) // 3
        out.setdefault(ds, {}).setdefault(MODELS[mi], {})[name] = d
    return out


def parse_table9():
    a = find("Table 9:")
    cols = ["MMLU", "MMLU-Redux", "CSQA"]
    out, mi = {}, -1
    for line in TXT[a:]:
        t = line.strip()
        m = re.match(r"(?:Qwen3-8B|LLaMA-3\.1-8B|Ministral-3-8B)?\s*Matched n\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)", t)
        if m:
            mi += 1
            out[MODELS[mi]] = {"matched_n": dict(zip(cols, [int(x.replace(",", "")) for x in m.groups()]))}
            continue
        m = re.match(r"(Base|Instruct|TS \(Supervised\)|DACA \(Label-Free\)|Ours \(Label-Free\))\s+(.*)", t)
        if m and mi >= 0:
            trip = re.findall(r"(\d+\.\d+) \[(\d+\.\d+), (\d+\.\d+)\]", m.group(2))
            if len(trip) == 3:
                key = m.group(1).split()[0].replace("TS", "TS")
                out[MODELS[mi]][key] = {c: {"est": float(e), "lo": float(lo), "hi": float(hi)} for c, (e, lo, hi) in zip(cols, trip)}
    return out


def parse_table3():
    a = find("Table 3:")
    out = {}
    for i in range(a, a + 20):
        t = TXT[i].strip()
        for mdl in MODELS:
            if t.startswith(mdl):
                v = re.findall(r"(\d+\.\d+)±(\d+\.\d+)", t)
                if len(v) == 3:
                    out[mdl] = {"MMLU": v[0], "MMLU-Redux": v[1], "CSQA": v[2]}
    return {k: {d: float(x[0]) for d, x in v.items()} for k, v in out.items()}


# ---------------------------------------------------------------- 계산
def feasible_nk(acc_pct, n_lo, n_hi, decimals=2):
    """인쇄된 정확도(%)를 만드는 (n, k): round(100k/n, 2) == acc_pct. n_lo..n_hi 범위."""
    res = []
    for n in range(n_lo, n_hi + 1):
        for k in range(int(n * (acc_pct - 0.01) / 100) - 1, int(n * (acc_pct + 0.01) / 100) + 2):
            if 0 <= k <= n and abs(round(100 * k / n, decimals) - acc_pct) < 1e-9:
                res.append((n, k))
    return res


def main():
    T = {"MMLU-Redux": parse_big_table("Table 4:", "Table 5:"), "CSQA": parse_big_table("Table 5:", "Table 6:"),
         "MMLU": parse_big_table("Table 6:", "Table 7:")}
    T1, T3, T7, T8, T9 = parse_table1(), parse_table3(), parse_table7(), parse_table8(), parse_table9()
    R = {}

    # 1) 표 1 = 표 4·5
    mism = []
    for mdl in MODELS:
        for key in ("Base", "Instruct", "TS", "DACA", "Ours"):
            for ds in ("MMLU-Redux", "CSQA"):
                a, b = T1[mdl][key][ds], T[ds][mdl][key]
                for f in ("bs", "ece", "cl"):
                    if abs(a[f] - b[f]) > 1e-12:
                        mism.append((mdl, key, ds, f, a[f], b[f]))
                if a["acc"] is not None and abs(a["acc"] - b.get("acc", -9)) > 1e-12:
                    mism.append((mdl, key, ds, "acc", a["acc"], b.get("acc")))
    R["table1_vs_table4_5_mismatches"] = mism

    # 2) CL = BS - ACC. 정확도가 '–'인 사후 보정 방법은 Instruct의 정확도(답을 안 바꿈)를 쓴다.
    resid, bad = [], []
    for ds in DATASETS:
        for mdl in MODELS:
            inst_acc = T[ds][mdl]["Instruct"]["acc"]
            for key, r in T[ds][mdl].items():
                acc = r.get("acc", inst_acc)
                e = r["cl"] - (r["bs"] - acc)
                resid.append(abs(e))
                if abs(e) > 1.5e-4:           # BS, CL은 소수 넷째 자리, ACC는 0.01% 반올림: 최대 1.5e-4
                    bad.append((ds, mdl, key, round(e, 5)))
    R["cl_identity"] = {"rows": len(resid), "max_abs_resid": max(resid), "rows_over_rounding": bad}

    # 3) 정확도의 정수 (n, k)
    acc_rows = {}
    for ds in DATASETS:
        for mdl in MODELS:
            nm = T9[mdl]["matched_n"][ds]
            inst, ours = T[ds][mdl]["Instruct"]["acc"] * 100, T[ds][mdl]["Ours"]["acc"] * 100
            lo = N_FULL[ds] - 60 if ds != "CSQA" else N_FULL[ds] - 10
            fi, fo = feasible_nk(round(inst, 2), lo, N_FULL[ds]), feasible_nk(round(ours, 2), lo, N_FULL[ds])
            common_n = sorted({n for n, _ in fi} & {n for n, _ in fo})
            acc_rows[f"{ds}|{mdl}"] = {
                "instruct_acc_pct": round(inst, 2), "ours_acc_pct": round(ours, 2), "matched_n_table9": nm,
                "instruct_feasible_at_full_n": [k for n, k in fi if n == N_FULL[ds]],
                "ours_feasible_at_full_n": [k for n, k in fo if n == N_FULL[ds]],
                "instruct_feasible_at_matched_n": [k for n, k in fi if n == nm],
                "ours_feasible_at_matched_n": [k for n, k in fo if n == nm],
                "common_n_in_range": common_n[:5],
                "n_range": [lo, N_FULL[ds]]}
    R["accuracy_integer_check"] = acc_rows

    # 4) 상대 감소율
    def red(a, b):
        return (a - b) / a

    ece_red, bs_red = {}, {}
    for ds in DATASETS:
        for mdl in MODELS:
            i, o = T[ds][mdl]["Instruct"], T[ds][mdl]["Ours"]
            ece_red[f"{ds}|{mdl}"] = red(i["ece"], o["ece"])
            bs_red[f"{ds}|{mdl}"] = red(i["bs"], o["bs"])
    R["ece_reduction_uwb10"] = ece_red
    R["bs_reduction"] = bs_red
    R["ece_reduction_min"], R["bs_reduction_min"] = min(ece_red.values()), min(bs_red.values())
    # 병합 방식별
    schemes = ["UWB-10", "UWB-15", "UWB-OPT", "UMB-10", "UMB-15", "UMB-OPT"]
    alt = {s: {} for s in schemes}
    for ds in DATASETS:
        for mdl in MODELS:
            d = T8[ds][mdl]
            for s in schemes:
                alt[s][f"{ds}|{mdl}"] = red(d["Instruct"][s], d["Ours"][s])
    R["ece_reduction_by_binning"] = {s: {"min": min(v.values()), "max": max(v.values()),
                                          "n_ge_40pct": sum(x >= 0.40 for x in v.values())} for s, v in alt.items()}
    R["ece_reduction_by_binning_detail"] = alt
    # SmoothECE
    sm, sm_overlap, outside = {}, {}, []
    for mdl in MODELS:
        for ds in DATASETS:
            i, o = T9[mdl]["Instruct"][ds], T9[mdl]["Ours"][ds]
            sm[f"{ds}|{mdl}"] = red(i["est"], o["est"])
            sm_overlap[f"{ds}|{mdl}"] = {"ours_vs_instruct_disjoint": o["hi"] < i["lo"],
                                          "ours_vs_DACA": "ours_lower_disjoint" if o["hi"] < T9[mdl]["DACA"][ds]["lo"] else
                                          ("ours_higher_disjoint" if o["lo"] > T9[mdl]["DACA"][ds]["hi"] else "overlap"),
                                          "ours_vs_TS": "ours_lower_disjoint" if o["hi"] < T9[mdl]["TS"][ds]["lo"] else
                                          ("ours_higher_disjoint" if o["lo"] > T9[mdl]["TS"][ds]["hi"] else "overlap"),
                                          "ours_vs_Base": "ours_lower_disjoint" if o["hi"] < T9[mdl]["Base"][ds]["lo"] else
                                          ("ours_higher_disjoint" if o["lo"] > T9[mdl]["Base"][ds]["hi"] else "overlap")}
            for key in ("Base", "Instruct", "TS", "DACA", "Ours"):
                e = T9[mdl][key][ds]
                if not (e["lo"] <= e["est"] <= e["hi"]):
                    outside.append((mdl, ds, key, e["est"], e["lo"], e["hi"]))
    R["smoothece_reduction"] = sm
    R["smoothece_reduction_min"] = min(sm.values())
    R["smoothece_intervals"] = sm_overlap
    R["smoothece_point_outside_own_interval"] = outside

    # 5) 인쇄된 ± 반폭으로 만든 차이 구간 (두 추정이 독립이라고 가정: 같은 문항을 쓰면 양의 상관이라 이 구간이 보수적)
    diffs = {}
    for ds in DATASETS:
        for mdl in MODELS:
            row = {}
            for other in ("Instruct", "DACA", "TS", "Base", "ConfAvg", "Dummy"):
                for met in ("ece", "bs"):
                    if other not in T[ds][mdl]:
                        continue
                    a, b = T[ds][mdl][other], T[ds][mdl]["Ours"]
                    d = a[met] - b[met]
                    hw = math.hypot(a[met + "_hw"], b[met + "_hw"])
                    row[f"{met}:{other}-Ours"] = {"diff": round(d, 4), "hw_indep": round(hw, 4),
                                                   "excludes_0": abs(d) > hw, "sign": "+" if d > 0 else "-"}
            diffs[f"{ds}|{mdl}"] = row
    R["printed_interval_differences"] = diffs
    summary = {}
    for other in ("Instruct", "DACA", "TS", "Base", "ConfAvg", "Dummy"):
        for met in ("ece", "bs"):
            ks = [v[f"{met}:{other}-Ours"] for v in diffs.values() if f"{met}:{other}-Ours" in v]
            summary[f"{met}:{other}-Ours"] = {
                "n": len(ks), "ours_lower_signif": sum(k["excludes_0"] and k["sign"] == "+" for k in ks),
                "ours_higher_signif": sum(k["excludes_0"] and k["sign"] == "-" for k in ks),
                "ours_lower_point": sum(k["sign"] == "+" for k in ks)}
    R["printed_interval_summary"] = summary

    # 정확도 차이: 문항 수 기반 (독립 가정)의 구간과 정수 환산
    acc_diff = {}
    for ds in DATASETS:
        for mdl in MODELS:
            i, o = T[ds][mdl]["Instruct"], T[ds][mdl]["Ours"]
            d = o["acc"] - i["acc"]
            hw = math.hypot(i["acc_hw"], o["acc_hw"])
            acc_diff[f"{ds}|{mdl}"] = {"diff_pp": round(100 * d, 2), "hw_indep_pp": round(100 * hw, 2),
                                        "diff_in_items_at_full_n": round(d * N_FULL[ds], 1)}
    R["accuracy_difference"] = acc_diff

    # 인쇄된 ECE 반폭이 함의하는 병합 내 표준편차(상한 0.5)
    implied = {}
    for ds in DATASETS:
        for mdl in MODELS:
            for key in ("Instruct", "Ours"):
                hw = T[ds][mdl][key]["ece_hw"]
                implied[f"{ds}|{mdl}|{key}"] = round(math.sqrt(N_FULL[ds]) * hw / 1.96, 3)
    R["implied_within_bin_sd_of_z_minus_c"] = {"max": max(implied.values()), "detail": implied}

    # 6) 더미 기준이 설명하는 몫
    dummy = {}
    for ds in DATASETS:
        for mdl in MODELS:
            i, d, o = (T[ds][mdl][k] for k in ("Instruct", "Dummy", "Ours"))
            dummy[f"{ds}|{mdl}"] = {"ece_share": (i["ece"] - d["ece"]) / (i["ece"] - o["ece"]),
                                    "bs_share": (i["bs"] - d["bs"]) / (i["bs"] - o["bs"])}
    R["dummy_share_of_ours_gain"] = dummy

    # 7) 이산화 격자 민감도 (표 7)
    s_keys = ["0.1", "0.05", "0.02", "0.01", "0.005", "0.002"]
    sens = {}
    for ds in DATASETS:
        for mdl in MODELS:
            inst = T7[ds]["Instruct"][mdl][0]
            vals = {s: T7[ds][s][mdl][0] for s in s_keys}
            best_s = min(vals, key=vals.get)
            worst_s = max(vals, key=vals.get)
            sens[f"{ds}|{mdl}"] = {"instruct": inst, "default_0.01": vals["0.01"], "best_s": best_s, "best": vals[best_s],
                                   "worst_s": worst_s, "worst": vals[worst_s],
                                   "red_default": red(inst, vals["0.01"]), "red_worst": red(inst, vals[worst_s]),
                                   "ece_by_s": vals, "reduction_by_s": {s: red(inst, v) for s, v in vals.items()},
                                   "table7_default_equals_main": abs(vals["0.01"] - T[ds][mdl]["Ours"]["ece"]) < 1e-12}
    R["discretization_sensitivity"] = sens

    # 8) 표 3의 N*: 유한 평가 집합에서 비복원 추출. 분산이 (1/N - 1/n)에 비례한다고 보고 무한 모집단에서 필요한 N을 환산
    fpc = {}
    n_eval = {"MMLU": 14042, "MMLU-Redux": 5700, "CSQA": 1221}
    for mdl in MODELS:
        for ds in DATASETS:
            N = T3[mdl][ds]
            n = n_eval[ds]
            fpc[f"{ds}|{mdl}"] = {"N_star": N, "frac_of_eval_set": round(N / n, 3),
                                   "N_infinite_pop_approx": round(N * n / (n - N), 1)}
    R["n_star_finite_population"] = fpc
    R["n_star_750_over_calibration_9741"] = 750 / 9741

    (HERE / "recompute_results.json").write_text(json.dumps(R, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    return R


if __name__ == "__main__":
    R = main()
    print("표1-표4/5 불일치:", R["table1_vs_table4_5_mismatches"])
    print("CL 항등식:", R["cl_identity"]["rows"], "행, 최대 잔차", round(R["cl_identity"]["max_abs_resid"], 5),
          "초과", R["cl_identity"]["rows_over_rounding"])
    print("ECE 감소율 최소(UWB-10)", round(R["ece_reduction_min"], 3), "BS 감소율 최소", round(R["bs_reduction_min"], 3),
          "SmoothECE 최소", round(R["smoothece_reduction_min"], 3))
    for s, v in R["ece_reduction_by_binning"].items():
        print(s, {k: round(x, 3) for k, x in v.items()})
