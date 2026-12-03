"""Fantastic Pretraining Optimizers (arXiv:2509.02046) 표 재계산.
입력: analysis/parsed_tables.json (논문 부록 표), analysis/repo_results.json (공식 코드 Results)
출력: analysis/recompute_results.json
실행: tools/memguard.sh 1024 python3 -I analysis/recompute.py   (CPU, 수 초)
"""
import json, pathlib, warnings
import numpy as np
from scipy.optimize import curve_fit

warnings.filterwarnings("ignore")
HERE = pathlib.Path(__file__).resolve().parent
P = json.loads((HERE / "parsed_tables.json").read_text())
R = json.loads((HERE / "repo_results.json").read_text())

NAME = {"AdamW": "adamw", "NAdamW": "nadamw", "Mars": "mars", "Cautious": "cautious", "Lion": "lion",
        "Adam-Mini": "mini", "Muon": "muon", "Scion": "scion", "Kron": "kron", "SOAP": "soape"}
SIZES = ["130m", "300m", "520m", "1.2b"]
NPAR = {"130m": 130e6, "300m": 300e6, "520m": 520e6, "1.2b": 1.2e9}
RATIOS = [1, 2, 4, 8]
OPTS = list(NAME.values())

# 1) 논문 표 -> 손실 행렬 (B.4 평가 표)
paper = {}
for key, v in P["evals"].items():
    o, s = key.split("|")
    for r, L in zip(RATIOS, v["loss"]):
        paper[(NAME[o], s, r)] = L
# 1.2B와 16x는 부록 E, F의 첫 행(최적 설정)
for key, v in P["sweeps"].items():
    o, s, r = key.split("|")
    r = int(r[:-1])
    o2 = {"Soap": "soape", "Adam-Mini": "mini"}.get(o, o.lower())
    if s == "1.2b" or r == 16:
        paper[(o2, s, r)] = v["first_row"]

repo_min = {}
repo_base = {}
for key, v in R.items():
    o, s, r = key.split("|")
    r = int(r[:-1])
    repo_min[(o, s, r)] = v["min_loss"]
    repo_base[(o, s, r)] = v["baseline"]

out = {}

# 2) 논문 표 vs 공식 코드 Results
diff = []
for k, L in sorted(paper.items()):
    if k in repo_min:
        diff.append({"opt": k[0], "size": k[1], "ratio": k[2], "paper": L, "repo_min": repo_min[k],
                     "repo_baseline": repo_base[k], "d_min": round(L - repo_min[k], 4)})
out["paper_vs_repo"] = diff
out["paper_vs_repo_mismatch_gt_0.002"] = [d for d in diff if abs(d["d_min"]) > 0.002 and d["paper"] < 5]
out["paper_missing_in_repo"] = [list(k) for k in paper if k not in repo_min]
out["repo_missing_in_paper"] = [list(k) for k in repo_min if k not in paper and k[0] != "sophia"]

# 손실 행렬: 코드(min_loss) 기준을 주로 쓰고, 논문 표 기준도 같이 계산한다.
def matrix(src):
    return {k: v for k, v in src.items()}

def scaling(D, a, B, b):
    return a * D ** (-B) + b

def fit_adamw(M, size, ratios):
    D = np.array(ratios, float)
    L = np.array([M[("adamw", size, r)] for r in ratios])
    p0 = [L[0] - L[-1], 0.5, L[-1]]
    popt, _ = curve_fit(scaling, D, L, p0=p0, maxfev=20000)
    return popt

def speedup(popt, L, D):
    a, B, b = popt
    x = (L - b) / a
    if x <= 0:
        return float("nan")
    return ((x) ** (-1.0 / B)) / D

def table(M, ratios_fit_by_size):
    res = {}
    for s in SIZES:
        popt = fit_adamw(M, s, ratios_fit_by_size[s])
        res[s] = {"fit": [float(x) for x in popt]}
        for o in OPTS:
            if o == "adamw":
                continue
            for r in RATIOS:
                if (o, s, r) in M:
                    res[s][f"{o}|{r}"] = speedup(popt, M[(o, s, r)], r)
    return res

fit_main = {s: RATIOS for s in SIZES}                      # 논문 서술: 1-8x
fit_code = {s: [r for r in [1, 2, 4, 8, 16] if ("adamw", s, r) in repo_min] for s in SIZES}  # 코드: 있는 배수 전부
# 논문 표 기준(SOAP 300m 1x는 B.4 표의 5.437이 오기라 부록 C 표의 3.231로 대체)
Mp = matrix(paper)
Mp[("soape", "300m", 1)] = P["sweeps"]["Soap|300m|1x"]["first_row"]
out["note_soap_300m_1x_typo"] = {"table28_value": P["evals"]["SOAP|300m"]["loss"][0], "table80_first_row": Mp[("soape", "300m", 1)]}
out["speedup_paper_tables_fit1to8"] = table(Mp, fit_main)
out["speedup_repo_min_fit1to8"] = table(matrix(repo_min), fit_main)
out["speedup_repo_min_fit_code"] = table(matrix(repo_min), fit_code)

# 3) 손실 격차 (적합 없이): AdamW - 옵티마이저
gap = {}
for s in SIZES:
    for r in RATIOS:
        for o in OPTS:
            if o != "adamw" and (o, s, r) in repo_min and ("adamw", s, r) in repo_min:
                gap[f"{o}|{s}|{r}"] = round(repo_min[("adamw", s, r)] - repo_min[(o, s, r)], 4)
out["loss_gap_adamw_minus_opt_repo_min"] = gap

# 4) 순위와 1위-2위 격차 (논문 표 기준)
rank = []
for s in SIZES:
    for r in [1, 2, 4, 8, 16]:
        cand = [(Mp[(o, s, r)], o) for o in OPTS if (o, s, r) in Mp and Mp[(o, s, r)] < 5]
        if len(cand) < 3:
            continue
        cand.sort()
        rank.append({"size": s, "ratio": r, "n_opt": len(cand), "first": cand[0][1], "second": cand[1][1],
                     "third": cand[2][1], "gap12": round(cand[1][0] - cand[0][0], 4),
                     "gap13": round(cand[2][0] - cand[0][0], 4), "top3_loss": [c[0] for c in cand[:3]]})
out["ranking_paper_tables"] = rank
# 행렬 기반 3종(Muon, Soap, Kron) 사이의 격차
mm = []
for s in SIZES:
    for r in [1, 2, 4, 8, 16]:
        vals = {o: Mp.get((o, s, r)) for o in ["muon", "soape", "kron"]}
        if sum(v is not None for v in vals.values()) >= 2:
            mm.append({"size": s, "ratio": r, **{k: v for k, v in vals.items()}})
out["matrix_trio"] = mm

# 5) 잡음 전파: 모든 손실에 N(0, sigma^2)을 더해 속도 향상의 구간을 본다
rng = np.random.default_rng(0)
def mc(opt, size, ratio, sigma, n=1000, fit=RATIOS):
    vals = []
    for _ in range(n):
        Mn = {k: v + rng.normal(0, sigma) for k, v in repo_min.items() if k[1] == size and (k[0] in ("adamw", opt))}
        try:
            popt = fit_adamw(Mn, size, fit)
            vals.append(speedup(popt, Mn[(opt, size, ratio)], ratio))
        except Exception:
            pass
    v = np.array([x for x in vals if np.isfinite(x) and x < 50])
    return {"n_valid": int(len(v)), "n_try": n, "median": float(np.median(v)) if len(v) else None,
            "p05": float(np.percentile(v, 5)) if len(v) else None, "p95": float(np.percentile(v, 95)) if len(v) else None}
mcres = {}
for sigma in [0.001, 0.002, 0.003]:
    for opt in ["muon", "soape", "nadamw"]:
        for size in SIZES:
            mcres[f"{opt}|{size}|8x|sigma={sigma}"] = mc(opt, size, 8, sigma)
out["mc_speedup_8x"] = mcres

# 6) 모델 크기 추세 (8x): log10 N에 대한 선형 적합
trend = {}
for o in ["muon", "soape", "nadamw", "kron", "scion"]:
    for src_name, src in [("paper_tables", out["speedup_paper_tables_fit1to8"]), ("repo_min", out["speedup_repo_min_fit1to8"])]:
        xs, ys = [], []
        for s in SIZES:
            v = src[s].get(f"{o}|8")
            if v is not None and np.isfinite(v):
                xs.append(np.log10(NPAR[s])); ys.append(v)
        if len(xs) >= 3:
            sl, ic = np.polyfit(xs, ys, 1)
            trend[f"{o}|{src_name}"] = {"sizes": [s for s in SIZES if src[s].get(f'{o}|8') is not None], "speedups": [round(y, 3) for y in ys], "slope_per_decade": round(float(sl), 3)}
out["trend_8x_vs_logN"] = trend
# 평균 속도 향상(1-8x 평균) vs 크기
avg = {}
for o in ["muon", "soape", "nadamw", "kron", "scion", "mars", "cautious", "lion", "mini"]:
    row = {}
    for s in SIZES:
        v = [out["speedup_repo_min_fit1to8"][s].get(f"{o}|{r}") for r in RATIOS]
        v = [x for x in v if x is not None and np.isfinite(x)]
        if len(v) == 4:
            row[s] = round(float(np.mean(v)), 3)
    avg[o] = row
out["mean_speedup_over_ratios_repo_min"] = avg

# 7) 부록 B.1 스케일링 법칙 L(N,D) = a N^-A + b D^-B + c 재적합
def law(X, a, A, b, B, c):
    N, D = X
    return a * N ** (-A) + b * D ** (-B) + c

def fit_law(M, opt, noise=0.0):
    N, D, L = [], [], []
    for s in SIZES:
        for r in RATIOS:
            if (opt, s, r) in M:
                N.append(NPAR[s]); D.append(r * 20 * NPAR[s]); L.append(M[(opt, s, r)] + (rng.normal(0, noise) if noise else 0))
    N, D, L = map(np.array, (N, D, L))
    p0 = [21.4, 0.155, 276, 0.28, 1.73]
    popt, _ = curve_fit(law, (N, D), L, p0=p0, maxfev=200000)
    rms = float(np.sqrt(np.mean((law((N, D), *popt) - L) ** 2)))
    return popt, rms, len(L)

law_out = {}
for o in ["adamw", "muon"]:
    popt, rms, n = fit_law(repo_min, o)
    law_out[o] = {"params_a_A_b_B_c": [float(x) for x in popt], "rms": rms, "n_points": n}
law_out["paper_B1"] = {"adamw": [21.4289, 0.1555, 276.4235, 0.2804, 1.7324], "muon": [32.7458, 0.1864, 59.0221, 0.2074, 1.8063]}

def delta_at(pa, pm, N, ratio=1):
    D = ratio * 20 * N
    return float(law((N, D), *pm) - law((N, D), *pa))

pa_p, pm_p = law_out["paper_B1"]["adamw"], law_out["paper_B1"]["muon"]
pa_r, pm_r = law_out["adamw"]["params_a_A_b_B_c"], law_out["muon"]["params_a_A_b_B_c"]
Ns = np.logspace(8, 11, 301)
def crossing(pa, pm, ratio=1):
    d = np.array([delta_at(pa, pm, N, ratio) for N in Ns])
    idx = np.where(d > 0)[0]
    return float(Ns[idx[0]]) if len(idx) else None
law_out["crossing_N_1x_paper_params"] = crossing(pa_p, pm_p)
law_out["crossing_N_1x_refit_params"] = crossing(pa_r, pm_r)
law_out["delta_muon_minus_adamw_at_7B_1x_paper"] = delta_at(pa_p, pm_p, 7e9)
law_out["delta_muon_minus_adamw_at_7B_1x_refit"] = delta_at(pa_r, pm_r, 7e9)
law_out["delta_at_1p2B_1x_paper"] = delta_at(pa_p, pm_p, 1.2e9)
law_out["delta_at_130M_1x_paper"] = delta_at(pa_p, pm_p, 130e6)
# 잡음 시험: 손실에 sigma=3e-3 잡음을 넣고 다시 적합했을 때 7B에서 Muon이 AdamW보다 높은 비율
for sigma in [0.002, 0.003]:
    ds = []
    for _ in range(300):
        try:
            a, _, _ = fit_law(repo_min, "adamw", sigma)
            m, _, _ = fit_law(repo_min, "muon", sigma)
            ds.append(delta_at(a, m, 7e9))
        except Exception:
            pass
    ds = np.array(ds)
    law_out[f"mc7B_sigma{sigma}"] = {"n": int(len(ds)), "frac_muon_worse": float(np.mean(ds > 0)), "p05": float(np.percentile(ds, 5)), "p95": float(np.percentile(ds, 95))}
out["scaling_law_B1"] = law_out

# 8) 튜닝 예산(공식 코드 Results의 1차원 ablation 런 수)
bud = {}
for key, v in R.items():
    o = key.split("|")[0]
    b = bud.setdefault(o, {"settings": 0, "ablation_runs_with_loss": 0, "ablation_runs_missing": 0})
    b["settings"] += 1
    b["ablation_runs_with_loss"] += v["n_ablation_runs"]
    b["ablation_runs_missing"] += v["n_ablation_missing_loss"]
out["tuning_budget_repo_results"] = bud

# 9) 스칼라 계열 변형의 AdamW 대비 손실 격차 (논문 표 기준, 1-8x) 와 3e-3 안에 드는 설정 수
sc = {}
for o in ["nadamw", "mars", "cautious", "lion", "mini"]:
    g = []
    for s in SIZES[:3]:
        for r in RATIOS:
            g.append(round(Mp[("adamw", s, r)] - Mp[(o, s, r)], 4))
    sc[o] = {"gaps_130m_300m_520m_x_1_2_4_8": g, "n_gap_gt_3e-3": sum(x > 3e-3 for x in g), "n_abs_le_3e-3": sum(abs(x) <= 3e-3 for x in g),
             "n_negative_lt_-3e-3": sum(x < -3e-3 for x in g)}
out["scalar_variants_gap_vs_adamw_paper_tables"] = sc

# 10) 손실 -> 속도 향상 민감도: d ln(D_AdamW)/dL = -1/(B (L - beta)). AdamW 8x 손실에서 평가.
sens = {}
for sz in SIZES:
    a, B, b = fit_adamw(repo_min, sz, RATIOS)
    L8 = repo_min[("adamw", sz, 8)]
    k = 1.0 / (B * (L8 - b))
    sens[sz] = {"B": float(B), "L8_minus_beta": float(L8 - b), "dlnD_per_nat": float(k), "speedup_pct_per_0.002_loss": float(100 * (np.exp(0.002 * k) - 1))}
out["sensitivity_8x"] = sens
(HERE / "recompute_results.json").write_text(json.dumps(out, indent=1, default=lambda x: None))
print("done")
