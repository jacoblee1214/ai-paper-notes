"""GPT-3 논문 공개 수치의 재계산 전부. 결과는 results.json.

실행(저장소 루트에서):
  python3 -I gpt3/analysis/extract_tables.py gpt3/paper/paper.txt gpt3/data/tables.json
  python3 -I gpt3/analysis/extract_fig31.py gpt3/paper/paper.pdf gpt3/analysis/fig31_points.json gpt3/.scratch/fig31.png
  .venv/bin/python gpt3/analysis/run_checks.py gpt3/data/tables.json gpt3/analysis/fig31_points.json gpt3/analysis/results.json
V1 파라미터 수, V2 학습 계산량, V3 학습 데이터 혼합, V4 그림 3.1 멱법칙, V5 크기 추세, V6 설정 간 차이 검정,
V7 시드 간 차이, V8 표 H.1 이상 징후, V9 오염 분석(표 C.1)
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import minimal_impl as m  # noqa: E402

tables = json.load(open(sys.argv[1]))
fig = json.load(open(sys.argv[2]))
OUT = sys.argv[3]
H1, C1, D1 = tables["h1"], tables["c1"], tables["d1"]
SIZES = ["Small", "Med", "Large", "XL", "2.7B", "6.7B", "13B", "175B"]
T21 = ["Small", "Medium", "Large", "XL", "2.7B", "6.7B", "13B", "175B"]
R = {}


def h1(name, metric):
    return next(r for r in H1 if r["name"] == name and r["metric"] == metric)


def r3(x, k=3):
    return None if x is None else round(float(x), k)


# ------------------------------------------------------------------ V1 파라미터 수
v1 = []
d1_gpt3 = {r["model"].replace("GPT-3 ", ""): r for r in D1 if r["model"].startswith("GPT-3")}
for sz, key in zip(SIZES, T21):
    c = m.TABLE_2_1[key]
    L, d = c["n_layer"], c["d_model"]
    ex = m.n_params_exact(L, d)
    row = dict(size=key, n_layer=L, d_model=d, n_heads=c["n_heads"], d_head=c["d_head"],
               heads_x_dhead=c["n_heads"] * c["d_head"], table_2_1=c["n_params"], approx_12Ld2=m.n_params_approx(L, d),
               exact=ex, exact_nonembed=m.n_nonembed_exact(L, d), torch_meta=m.count_params_torch(L, d),
               d1_params=d1_gpt3[sz.replace("Med", "Medium")]["params_M"] * 1e6 if sz != "Med" else d1_gpt3["Medium"]["params_M"] * 1e6)
    row["exact_over_table"] = r3(ex / c["n_params"], 4)
    row["exact_over_d1"] = r3(ex / row["d1_params"], 4)
    if key == "13B":
        ex2 = m.n_params_exact(L, 5120)
        row["exact_d5120"] = ex2
        row["exact_d5120_over_d1"] = r3(ex2 / row["d1_params"], 4)
    v1.append(row)
R["V1_params"] = v1
# XL: 24 헤드 x 128 = 3072 != 2048. 헤드 16개이면 맞음
R["V1_xl_head_note"] = dict(heads_x_dhead=24 * 128, d_model=2048, heads_for_dhead128=2048 // 128,
                            d_head_if_24_heads=round(2048 / 24, 2))

# ------------------------------------------------------------------ V2 학습 계산량
v2 = []
for r in D1:
    rec = r["flops_per_param_token"] * r["params_M"] * 1e6 * r["tokens_B"] * 1e9
    v2.append(dict(model=r["model"], reported_flops=r["flops"], recomputed_flops=rec, ratio_flops=r3(rec / r["flops"], 4),
                   reported_pf=r["pf_days"], recomputed_pf=r3(m.to_pf_days(rec), 3), ratio_pf=r3(m.to_pf_days(rec) / r["pf_days"], 4)))
R["V2_table_D1"] = v2
v2b = []
for sz, key in zip(SIZES, T21):
    c = m.TABLE_2_1[key]
    L, d = c["n_layer"], c["d_model"] if key != "13B" else 5120
    N_tot = d1_gpt3[sz.replace("Med", "Medium")]["params_M"] * 1e6
    N_ne = m.n_nonembed_exact(L, d)
    f_d1 = m.train_flops(N_tot, 300e9)
    f_nom = m.train_flops(c["n_params"], 300e9)
    f_ne = m.train_flops(N_ne, 300e9)
    att = m.attention_flops_ratio(L, d, 2048, N_ne)
    att_tot = m.attention_flops_ratio(L, d, 2048, N_tot)
    v2b.append(dict(size=key, pf_d1=r3(m.to_pf_days(f_d1), 2), pf_6N_table21=r3(m.to_pf_days(f_nom), 2), pf_nonembed=r3(m.to_pf_days(f_ne), 2),
                    nonembed_over_d1=r3(f_ne / f_d1, 3), attention_ratio_vs_6N_nonembed=r3(att, 4), attention_ratio_vs_6N_total=r3(att_tot, 4),
                    pf_with_attention=r3(m.to_pf_days(f_ne * (1 + att)), 2), tokens_per_param=r3(300e9 / N_tot, 2)))
R["V2_gpt3_compute"] = v2b
c175 = m.to_pf_days(m.train_flops(174.6e9, 300e9))
R["V2_chinchilla_rule"] = dict(note="D=20N 경험칙은 이 저장소 밖 기억(Hoffmann 2022). 97번에서 확인 필요",
                               C_flops=m.train_flops(174.6e9, 300e9),
                               N_opt=math.sqrt(m.train_flops(174.6e9, 300e9) / 6 / 20), D_opt=20 * math.sqrt(m.train_flops(174.6e9, 300e9) / 6 / 20),
                               tokens_per_param_actual=300 / 174.6)

# ------------------------------------------------------------------ V3 학습 데이터 혼합 (표 2.2)
mix = [("Common Crawl (filtered)", 410, 60, 0.44), ("WebText2", 19, 22, 2.9), ("Books1", 12, 8, 1.9),
       ("Books2", 55, 8, 0.43), ("Wikipedia", 3, 3, 3.4)]
v3 = []
for nm, q, w, ep in mix:
    nom = w / 100 * 300 / q
    lo = (w - .5) / 100 * 300 / (q + .5)
    hi = (w + .5) / 100 * 300 / (q - .5)
    v3.append(dict(dataset=nm, tokens_B=q, weight_pct=w, epochs_reported=ep, epochs_from_weight=r3(nom, 3),
                   epochs_interval_rounding=[r3(lo, 3), r3(hi, 3)], inside=bool(lo <= ep <= hi),
                   weight_implied_by_epochs_pct=r3(ep * q / 300 * 100, 2), tokens_seen_B_from_epochs=r3(ep * q, 1)))
R["V3_mix"] = dict(rows=v3, weight_sum_pct=sum(w for _, _, w, _ in mix), tokens_seen_from_epochs_B=r3(sum(ep * q for _, q, _, ep in mix), 1),
                   tokens_seen_from_weights_B=r3(sum(w / 100 * 300 for _, _, w, _ in mix), 1),
                   cc_epoch_share_of_total=r3(0.44 * 410 / 300, 3))

# ------------------------------------------------------------------ V4 그림 3.1
env = fig["envelope"]
lc, ll = np.array(env["logC"]), np.array(env["logL_center"])
C, L = 10 ** lc, 10 ** ll
v4 = dict(calibration=dict(grid_resid_x_dex=r3(fig["calib_resid_x_dex"], 5), grid_resid_y_dex=r3(fig["calib_resid_y_dex"], 5)),
          dashed_line_read=dict(a=r3(fig["dashed_fit"]["a"], 3), b=r3(-fig["dashed_fit"]["slope"], 4), n_px=fig["dashed_fit"]["n_px"],
                                paper=dict(a=2.57, b=0.048)))
fits = []
for lo, hi in [(-5, 2.4), (-5, 3.6), (-6, 3.6), (-4, 3), (-2, 3.6), (0, 3.6), (-6, -2)]:
    k = (lc >= lo) & (lc <= hi)
    a, b = m.fit_power_law(C[k], L[k])
    ah, bh = m.fit_power_law(C[k], L[k], delta=0.01)
    ci = m.block_bootstrap_power_law(C[k], L[k], n_boot=1000, seed=7)
    cih = m.block_bootstrap_power_law(C[k], L[k], n_boot=300, seed=8, delta=0.01)
    a48, _ = m.fit_power_law(C[k], L[k], fixed_exponent=0.048)
    fits.append(dict(range_log10C=[lo, hi], n_cols=int(k.sum()), ls=dict(a=r3(a), b=r3(b, 4)), huber=dict(a=r3(ah), b=r3(bh, 4)),
                     b_ci95_ls=[r3(x, 4) for x in ci["b"]], a_ci95_ls=[r3(x, 3) for x in ci["a"]], b_ci95_huber=[r3(x, 4) for x in cih["b"]],
                     a_when_b_fixed_0048=r3(a48), curvature_c2=r3(m.loglog_curvature(C[k], L[k]), 5),
                     contains_0048=bool(ci["b"][0] <= 0.048 <= ci["b"][1])))
v4["envelope_fits"] = fits
dev = ll - (np.log10(2.57) - 0.048 * lc)
v4["envelope_minus_paper_line_dex_by_decade"] = {str(lo): r3(dev[(lc >= lo) & (lc < lo + 1)].mean(), 4) for lo in range(-6, 4) if ((lc >= lo) & (lc < lo + 1)).any()}
e = fig["end_175B"]
Cend, Lend = 10 ** e["logC"], 10 ** e["logL"]
pred = 2.57 * Cend ** -0.048
v4["end_175B"] = dict(C_read=r3(Cend, 1), L_read=r3(Lend, 3), C_table_D1=3640, C_nonembed_6ND=r3(m.to_pf_days(m.train_flops(m.n_nonembed_exact(96, 12288), 300e9)), 1),
                      L_line_at_Cread=r3(pred, 3), above_line_pct=r3((Lend / pred - 1) * 100, 2),
                      read_error_dex=0.0026, above_line_pct_err=r3((10 ** 0.0026 - 1) * 100, 2))
a_env, b_env = fits[0]["ls"]["a"], fits[0]["ls"]["b"]
v4["envelope_break"] = dict(note="logC 2.4 부근에서 13B 곡선이 끝나고 175B 곡선만 남아 하한 곡선이 위로 뜀", C13B_end_table_D1=268, log10=r3(math.log10(268), 3))
v4["end_175B"]["L_envelope_fit_at_Cread"] = r3(a_env * Cend ** -b_env, 3)
R["V4_fig31"] = v4

# ------------------------------------------------------------------ 문항 수 (표 C.1 개수 -> 표 H.1 과제)
NMAP = {"HellaSwag": "HellaSwag", "LAMBADA": "LAMBADA", "StoryCloze": "StoryCloze", "NQs": "NQs", "TriviaQA": "TriviaQA", "WebQs": "WebQs",
        "Winograd": "Winograd", "Winogrande": "Winogrande", "PIQA": "PIQA", "ARC (Challenge)": "ARC (Challenge)", "ARC (Easy)": "ARC (Easy)",
        "OpenBookQA": "OpenBookQA", "RACE-h": "RACE-h", "RACE-m": "RACE-m", "BoolQ": "BoolQ", "CB": "CB", "Copa": "COPA", "RTE": "RTE", "WiC": "WiC",
        "WSC": "WSC", "MultiRC": "MultiRC", "ReCoRD": "ReCoRD", "ANLI R1": "ANLI R1", "ANLI R2": "ANLI R2", "ANLI R3": "ANLI R3",
        "SAT Analogies": "SAT Analogies", "Symbol Insertion": "Symbol Insertion", "Cycled Letters": "Cycled Letters", "Anagrams 1": "Anagrams 1",
        "Anagrams 2": "Anagrams 2", "Reversed Words": "Reversed Words"}
c1 = {r["name"]: r for r in C1}
n_of = {}
for h, cname in NMAP.items():
    n_of[h] = c1[cname]["total_n"]
for t in ["2D+", "2D-", "3D+", "3D-", "4D+", "4D-", "5D+", "5D-", "2Dx", "1DC"]:
    n_of[t] = 2000  # 3.9.1절: 과제당 2,000개
ACC_TASKS = [r["name"] for r in H1 if r["metric"] == "acc" and r["name"] in n_of]
# 격자 검사: 점수 x n 이 정수에 가까운가 (소수점 자리 수 반올림 안에서)
gran = []
for t in ACC_TASKS:
    r = h1(t, "acc")
    n = n_of[t]
    ok = tot = 0
    for s_ in ("zero", "one", "few"):
        for sz in SIZES:
            v = r[s_][sz]
            # 보고 자릿수는 3 유효숫자. 한 칸(100/n)이 반올림 허용치의 2배보다 클 때만 검정력이 있다
            tol = 0.5 * 10 ** (math.floor(math.log10(v)) - 2) if v >= 1 else 0.005
            tol = max(tol, 0.005)
            if 100 / n <= 2 * tol:
                continue
            tot += 1
            k = round(v / 100 * n)
            if abs(k / n * 100 - v) <= tol + 1e-9:
                ok += 1
    gran.append(dict(task=t, n=n, consistent=ok, informative_cells=tot))
R["n_granularity_check"] = dict(rows=[g for g in gran if g["informative_cells"]], cells_ok=sum(g["consistent"] for g in gran), cells=sum(g["informative_cells"] for g in gran))

# ------------------------------------------------------------------ V5 크기 추세와 설정 간 격차
N_NOM = np.array([125e6, 350e6, 760e6, 1.3e9, 2.7e9, 6.7e9, 13e9, 175e9])
x = np.log10(N_NOM)
sg = h1("SuperGLUE", "average")
v5 = {}
for s in ("zero", "one", "few"):
    y = np.array([sg[s][z] for z in SIZES])
    sl, se = m.ols_slope(x, y)
    v5.setdefault("superglue_slope_per_decade", {})[s] = dict(slope=r3(sl, 2), se=r3(se, 2))
v5["superglue_gap_few_minus_zero"] = [r3(sg["few"][z] - sg["zero"][z], 1) for z in SIZES]
v5["superglue_gap_few_minus_one"] = [r3(sg["few"][z] - sg["one"][z], 1) for z in SIZES]
# 과제별 (정확도 과제, 제로샷 퇴화 제외)
per = []
for t in ACC_TASKS:
    r = h1(t, "acc")
    if t in ("WiC",) or t.startswith(("Reversed", "5D", "4D")):
        continue
    sl = {s: m.ols_slope(x, [r[s][z] for z in SIZES]) for s in ("zero", "one", "few")}
    per.append(dict(task=t, slope_zero=r3(sl["zero"][0], 2), slope_few=r3(sl["few"][0], 2), d_slope=r3(sl["few"][0] - sl["zero"][0], 2),
                    gap_small=r3(r["few"]["Small"] - r["zero"]["Small"], 2), gap_175=r3(r["few"]["175B"] - r["zero"]["175B"], 2)))
d_slope = np.array([p["d_slope"] for p in per])
gap_small = np.array([p["gap_small"] for p in per]); gap_175 = np.array([p["gap_175"] for p in per])
rng = np.random.default_rng(11)
bs_d = [np.median(rng.choice(d_slope, d_slope.size)) for _ in range(5000)]
bs_g = [np.median(rng.choice(gap_175 - gap_small, d_slope.size)) for _ in range(5000)]
v5["per_task"] = per
v5["n_tasks"] = len(per)
v5["median_d_slope"] = dict(est=r3(np.median(d_slope), 2), ci95=[r3(np.percentile(bs_d, 2.5), 2), r3(np.percentile(bs_d, 97.5), 2)],
                            frac_positive=r3(np.mean(d_slope > 0), 3))
v5["median_gap175_minus_gapSmall"] = dict(est=r3(np.median(gap_175 - gap_small), 2), ci95=[r3(np.percentile(bs_g, 2.5), 2), r3(np.percentile(bs_g, 97.5), 2)],
                                          frac_positive=r3(np.mean(gap_175 - gap_small > 0), 3))
acc_rows = [r for r in H1 if r["metric"] == "acc"]
rng2 = np.random.default_rng(12)
agg = {}
for sz in SIZES:
    zero = np.array([r["zero"][sz] for r in acc_rows]); one = np.array([r["one"][sz] for r in acc_rows]); few = np.array([r["few"][sz] for r in acc_rows])
    gap = few - zero
    bs = [rng2.choice(gap, gap.size).mean() for _ in range(3000)]
    agg[sz] = dict(zero=r3(zero.mean(), 1), one=r3(one.mean(), 1), few=r3(few.mean(), 1), gap_few_zero=r3(gap.mean(), 1),
                   gap_ci95=[r3(np.percentile(bs, 2.5), 1), r3(np.percentile(bs, 97.5), 1)])
    nw = np.array([r["name"] != "WiC" for r in acc_rows])
    agg[sz]["gap_without_wic"] = r3((gap[nw]).mean(), 1)
v5["aggregate_over_acc_rows"] = dict(n_rows=len(acc_rows), by_size=agg)
R["V5_trend"] = v5

# ------------------------------------------------------------------ V6 175B 설정 간 차이 (이항 SE, 독립 가정 = 보수적)
v6 = []
for t in ACC_TASKS:
    r = h1(t, "acc")
    n = n_of[t]
    z, o, f = (r[s]["175B"] / 100 for s in ("zero", "one", "few"))
    row = dict(task=t, n=n, K=r["K"], zero=r3(z * 100, 1), one=r3(o * 100, 1), few=r3(f * 100, 1), se_few=r3(100 * m.binom_se(f, n), 2))
    d, zz = m.two_prop_z(f, n, z, n)
    row["few_minus_zero"] = r3(d * 100, 2)
    row["z_few_zero"] = r3(zz, 2)
    d2, z2 = m.two_prop_z(o, n, z, n)
    row["z_one_zero"] = r3(z2, 2)
    d3, z3 = m.two_prop_z(f, n, o, n)
    row["z_few_one"] = r3(z3, 2)
    if r["sota"] is not None:
        d4, z4 = m.two_prop_z(f, n, r["sota"] / 100, 10 ** 9)  # SOTA는 상수로 취급
        row["sota"] = r["sota"]
        row["few_minus_sota"] = r3(d4 * 100, 2)
        row["z_few_sota"] = r3(z4, 2)
    v6.append(row)
R["V6_settings_175B"] = v6
tested = [x for x in v6 if x["n"] >= 100 and x["zero"] not in (0.0,) and x["task"] not in ("WiC",)]
R["V6_summary"] = dict(
    n_tasks=len(tested),
    few_gt_zero_z196=sum(1 for x in tested if x["z_few_zero"] > 1.96),
    few_lt_zero_z196=sum(1 for x in tested if x["z_few_zero"] < -1.96),
    few_vs_zero_within_se=sum(1 for x in tested if abs(x["z_few_zero"]) <= 1.96),
    one_gt_zero_z196=sum(1 for x in tested if x["z_one_zero"] > 1.96),
    few_gt_one_z196=sum(1 for x in tested if x["z_few_one"] > 1.96),
    few_gt_one_within=sum(1 for x in tested if abs(x["z_few_one"]) <= 1.96),
    few_lt_one=sum(1 for x in tested if x["z_few_one"] < -1.96),
    few_ge_sota=[(x["task"], x["few_minus_sota"], x["z_few_sota"]) for x in tested if x.get("few_minus_sota") is not None and x["few_minus_sota"] > 0],
    few_within_5_of_sota=sum(1 for x in tested if x.get("few_minus_sota") is not None and -5 <= x["few_minus_sota"] <= 0),
    n_with_sota=sum(1 for x in tested if x.get("few_minus_sota") is not None))

# ------------------------------------------------------------------ V7 시드 간 차이: 표 C.1 총점(시드 다름) 대 표 H.1 퓨샷 175B
SEEDMAP = {"Quac": ("Quac", "f1"), "SQuADv2": ("SQuADv2", "f1"), "DROP": ("DROP", "f1"), "CoQa": ("CoQA", "f1"), "ReCoRD": ("ReCoRD", "acc"),
           "Winograd": ("Winograd", "acc"), "BoolQ": ("BoolQ", "acc"), "MultiRC": ("MultiRC", "f1a"), "RACE-h": ("RACE-h", "acc"),
           "LAMBADA": ("LAMBADA", "acc"), "WSC": ("WSC", "acc"), "PIQA": ("PIQA", "acc"), "RACE-m": ("RACE-m", "acc"), "WebQs": ("WebQs", "acc"),
           "ANLI R1": ("ANLI R1", "acc"), "ANLI R2": ("ANLI R2", "acc"), "ANLI R3": ("ANLI R3", "acc"), "TriviaQA": ("TriviaQA", "acc"),
           "WiC": ("WiC", "acc"), "RTE": ("RTE", "acc"), "CB": ("CB", "acc"), "Symbol Insertion": ("Symbol Insertion", "acc"),
           "Anagrams 2": ("Anagrams 2", "acc"), "Reversed Words": ("Reversed Words", "acc"), "OpenBookQA": ("OpenBookQA", "acc"),
           "ARC (Easy)": ("ARC (Easy)", "acc"), "Anagrams 1": ("Anagrams 1", "acc"), "COPA": ("Copa", "acc"), "ARC (Challenge)": ("ARC (Challenge)", "acc"),
           "HellaSwag": ("HellaSwag", "acc"), "NQs": ("NQs", "acc"), "Cycled Letters": ("Cycled Letters", "acc"), "SAT Analogies": ("SAT Analogies", "acc"),
           "StoryCloze": ("StoryCloze", "acc"), "Winogrande": ("Winogrande", "acc")}
v7 = []
for cname, (hname, met) in SEEDMAP.items():
    c = c1[cname]
    r = h1(hname, met)
    few = r["few"]["175B"]
    p = few / 100
    n = c["total_n"]
    se = 100 * m.binom_se(p, n) if met != "bleu" else None
    v7.append(dict(task=cname, n=n, c1_total=c["total_acc"], h1_few=few, diff=r3(c["total_acc"] - few, 2), se_binom=r3(se, 2),
                   z=r3((c["total_acc"] - few) / se, 2) if se else None, same=bool(abs(c["total_acc"] - few) < 0.051)))
diffs = [x for x in v7 if not x["same"]]
R["V7_seed"] = dict(rows=v7, n_rows=len(v7), n_identical=sum(x["same"] for x in v7), n_differ=len(diffs),
                    rms_diff_differ=r3(float(np.sqrt(np.mean([x["diff"] ** 2 for x in diffs]))), 2),
                    max_abs_diff=max(diffs, key=lambda x: abs(x["diff"]))["task"] + " " + str(max(abs(x["diff"]) for x in diffs)),
                    rms_z_all=r3(float(np.sqrt(np.mean([x["z"] ** 2 for x in v7 if x["z"] is not None]))), 2))

# ------------------------------------------------------------------ V8 표 H.1 이상 징후
v8 = {}
# SuperGLUE 평균 재계산
def sg_avg(s, sz):
    cb = (h1("CB", "acc")[s][sz] + h1("CB", "f1")[s][sz]) / 2
    mr = (h1("MultiRC", "acc")[s][sz] + h1("MultiRC", "f1a")[s][sz]) / 2
    rc = (h1("ReCoRD", "acc")[s][sz] + h1("ReCoRD", "f1")[s][sz]) / 2
    vals = [h1("BoolQ", "acc")[s][sz], cb, h1("Copa", "acc")[s][sz], h1("RTE", "acc")[s][sz], h1("WiC", "acc")[s][sz], h1("WSC", "acc")[s][sz], mr, rc]
    return sum(vals) / 8
rows = []
for s in ("zero", "one", "few"):
    for sz in SIZES:
        rows.append(dict(setting=s, size=sz, reported=sg[s][sz], recomputed=r3(sg_avg(s, sz), 2), diff=r3(sg_avg(s, sz) - sg[s][sz], 2)))
v8["superglue_avg"] = dict(rows=rows, max_abs_diff=max(abs(x["diff"]) for x in rows),
                           n_within_0_06=sum(1 for x in rows if abs(x["diff"]) <= 0.06))
mr = h1("MultiRC", "acc")
v8["multirc_zero_equals_one"] = dict(acc=all(mr["zero"][z] == mr["one"][z] for z in SIZES), f1a=all(h1("MultiRC", "f1a")["zero"][z] == h1("MultiRC", "f1a")["one"][z] for z in SIZES))
wic = h1("WiC", "acc")
v8["wic_zero_all_0"] = all(wic["zero"][z] == 0.0 for z in SIZES)
tie_small = tie_med = tot = 0
tied_small_tasks = []
for r in H1:
    if r["metric"] in ("BLEU-mb", "BLEU-sb"):
        continue
    tot += 1
    if r["one"]["Small"] == r["few"]["Small"]:
        tie_small += 1
        tied_small_tasks.append(f'{r["name"]} {r["metric"]}')
    if r["one"]["Med"] == r["few"]["Med"]:
        tie_med += 1
v8["small_one_equals_few"] = dict(rows=tot, tied_small=tie_small, tied_med=tie_med, tied_small_tasks=tied_small_tasks)
tie_all = {z: sum(1 for r in H1 if r["metric"] not in ("BLEU-mb", "BLEU-sb") and r["one"][z] == r["few"][z]) for z in SIZES}
v8["one_equals_few_by_size"] = tie_all
v8["lambada_small_few_worse_than_zero"] = dict(zero=h1("LAMBADA", "acc")["zero"]["Small"], one=h1("LAMBADA", "acc")["one"]["Small"], few=h1("LAMBADA", "acc")["few"]["Small"])
# 비단조: 정확도 과제에서 크기 증가에 따라 175B 이전에 하락하는 칸
nonmono = []
for t in ACC_TASKS:
    r = h1(t, "acc")
    for s in ("zero", "one", "few"):
        vals = [r[s][z] for z in SIZES]
        drops = sum(1 for a, b in zip(vals, vals[1:]) if b < a - 1e-9)
        nonmono.append(drops)
v8["accuracy_cells_nonmonotone_steps_total"] = int(sum(nonmono))
v8["accuracy_cells_n"] = len(nonmono)
zs_ = {}
for sz in SIZES:
    adj = sg_avg("zero", sz) + (50.0 - h1("WiC", "acc")["zero"][sz]) / 8
    zs_[sz] = dict(zero_reported=sg["zero"][sz], zero_wic_at_chance=r3(adj, 1), few=sg["few"][sz], gap_reported=r3(sg["few"][sz] - sg["zero"][sz], 1),
                   gap_wic_at_chance=r3(sg["few"][sz] - adj, 1))
v8["superglue_zero_wic_adjusted"] = zs_
R["V8_h1_anomalies"] = v8

# ------------------------------------------------------------------ V9 오염 분석 (표 C.1)
v9 = []
for r in C1:
    n, nc, nd = r["total_n"], r["clean_n"], r["dirty_n"]
    fd = nd / n
    row = dict(task=r["name"], metric=r["metric"], N=r["N"], total=r["total_acc"], n=n, n_dirty=nd, n_clean=nc, clean_pct_reported=r["clean_pct"],
               clean_pct_recomputed=r3(100 * nc / n, 1), count_sum_ok=bool(nd + nc == n), dirty_frac=r3(fd, 4),
               dirty=r["dirty_acc"], clean=r["clean_acc"], rel_reported=r["rel_diff_pct"],
               rel_recomputed=r3((r["clean_acc"] / r["total_acc"] - 1) * 100, 1))
    if r["dirty_acc"] is not None:
        mix_total = fd * r["dirty_acc"] + (1 - fd) * r["clean_acc"]
        row["weighted_total"] = r3(mix_total, 2)
        row["weighted_total_diff"] = r3(mix_total - r["total_acc"], 2)
    # SE (정확도·F1, F1은 [0,1] 값의 분산 상한 p(1-p) 사용)
    if r["metric"] in ("acc", "f1") and nc > 0 and nd > 0:
        p = r["clean_acc"] / 100
        se = 100 * m.clean_minus_all_se(p, nc, n)
        diff = r["clean_acc"] - r["total_acc"]
        row.update(diff_pts=r3(diff, 2), se_pts=r3(se, 2), z=r3(diff / se, 2), upper_inflation_pts=r3(-diff + 1.96 * se, 2))
        if r["dirty_acc"] is not None:
            d2, z2 = m.two_prop_z(r["dirty_acc"] / 100, nd, r["clean_acc"] / 100, nc)
            row["dirty_minus_clean_pts"] = r3(d2 * 100, 2)
            row["z_dirty_clean"] = r3(z2, 2)
    v9.append(row)
R["V9_contamination_rows"] = v9
use = [x for x in v9 if "z" in x]
SYNTH = {"Symbol Insertion", "Cycled Letters", "Anagrams 1", "Anagrams 2", "Reversed Words"}
big = [x for x in use if x["n_clean"] >= 30 and x["se_pts"] >= 0.1]  # SE가 표 반올림(0.05) 아래인 행은 z가 무의미
nat = [x for x in big if x["task"] not in SYNTH]
zs = np.array([x["z"] for x in big])
from scipy.stats import spearmanr  # noqa: E402
rho_all = spearmanr([x["dirty_frac"] for x in use], [x["diff_pts"] for x in use])
rho_rel = spearmanr([x["dirty_frac"] for x in use], [x["rel_reported"] for x in use])
rho_big = spearmanr([x["dirty_frac"] for x in big], [x["diff_pts"] for x in big])
def pooled(rows):
    num = den = 0.0
    for x in rows:
        w = 1 / x["se_pts"] ** 2
        fd = x["dirty_frac"]
        num += w * fd * (-x["diff_pts"])
        den += w * fd ** 2
    est, se = num / den, 1 / math.sqrt(den)
    return dict(est=r3(est, 2), se=r3(se, 2), ci95=[r3(est - 1.96 * se, 2), r3(est + 1.96 * se, 2)], n=len(rows))


delta_hat = delta_se = None
# 과제별 설계 효율: 95% 상한 부풀림
R["V9_summary"] = dict(
    n_rows=len(v9), n_with_se=len(use), n_clean_ge_30=len(big),
    n_abs_z_gt_196=int(np.sum(np.abs(zs) > 1.96)), expected_by_chance=r3(0.05 * len(big), 1),
    z_gt_196=[(x["task"], x["z"]) for x in big if x["z"] > 1.96], z_lt_m196=[(x["task"], x["z"]) for x in big if x["z"] < -1.96],
    stouffer_mean_z=r3(float(zs.sum() / math.sqrt(len(zs))), 2), mean_z=r3(float(zs.mean()), 2), rms_z=r3(float(np.sqrt(np.mean(zs ** 2))), 2),
    spearman_dirtyfrac_vs_diff_all=dict(rho=r3(rho_all.statistic, 3), p=r3(rho_all.pvalue, 3), n=len(use)),
    spearman_dirtyfrac_vs_rel=dict(rho=r3(rho_rel.statistic, 3), p=r3(rho_rel.pvalue, 3), n=len(use)),
    spearman_dirtyfrac_vs_diff_clean30=dict(rho=r3(rho_big.statistic, 3), p=r3(rho_big.pvalue, 3), n=len(big)),
    spearman_natural=dict(rho=r3(spearmanr([x["dirty_frac"] for x in nat], [x["diff_pts"] for x in nat]).statistic, 3), p=r3(spearmanr([x["dirty_frac"] for x in nat], [x["diff_pts"] for x in nat]).pvalue, 3)),
    pooled_dirty_minus_clean_pts_all=pooled(big), pooled_dirty_minus_clean_pts_natural=pooled(nat),
    n_natural=len(nat), natural_z_neg=sum(1 for x in nat if x["z"] < 0), natural_z_pos=sum(1 for x in nat if x["z"] > 0),
    natural_abs_z_gt_196=[(x["task"], x["z"]) for x in nat if abs(x["z"]) > 1.96],
    natural_upper_inflation_gt_2=[(x["task"], x["upper_inflation_pts"]) for x in nat if x["upper_inflation_pts"] > 2],
    natural_upper_inflation_le_2=[(x["task"], x["upper_inflation_pts"]) for x in nat if x["upper_inflation_pts"] <= 2],
    se_below_rounding=[x["task"] for x in use if x["se_pts"] < 0.1],
    n_se_gt_2pts=sum(1 for x in big if x["se_pts"] > 2), n_se_le_1pt=sum(1 for x in big if x["se_pts"] <= 1),
    n_clean_lt_100=sum(1 for x in v9 if x["n_clean"] < 100), n_clean_lt_30=sum(1 for x in v9 if x["n_clean"] < 30),
    n_dirty_frac_ge_50=sum(1 for x in v9 if x["dirty_frac"] >= .5), n_dirty_frac_ge_90=sum(1 for x in v9 if x["dirty_frac"] >= .9),
    N_lt_13=sum(1 for x in v9 if x["N"] < 13), N_values=sorted({x["N"] for x in v9}),
    spearman_N_vs_dirty_frac=dict(rho=r3(spearmanr([x["N"] for x in v9], [x["dirty_frac"] for x in v9]).statistic, 3),
                                  p=r3(spearmanr([x["N"] for x in v9], [x["dirty_frac"] for x in v9]).pvalue, 3)),
    pct_mismatch=sum(1 for x in v9 if abs(x["clean_pct_reported"] - x["clean_pct_recomputed"]) > 1.0),
    count_sum_bad=sum(1 for x in v9 if not x["count_sum_ok"]),
    rel_mismatch=[(x["task"], x["rel_reported"], x["rel_recomputed"]) for x in v9 if abs(x["rel_reported"] - x["rel_recomputed"]) > 1.0],
    weighted_total_mismatch=[(x["task"], x["weighted_total_diff"]) for x in v9 if x.get("weighted_total_diff") is not None and abs(x["weighted_total_diff"]) > 0.15],
)
R["V9_flagged"] = {k: next((x for x in v9 if x["task"] == k), None) for k in ("PIQA", "Winograd", "DROP", "Quac", "LAMBADA", "SQuADv2", "Reversed Words", "Anagrams 1")}

json.dump(R, open(OUT, "w"), ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print("saved", OUT)
