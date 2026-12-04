"""Snell et al. (arXiv:2408.03314)의 그림 점(PDF 벡터)을 읽어 수치를 복원하고 검정한다.
입력: paper/paper.pdf (extract_vectors.py가 .scratch/vec_page*.json 으로 저장한 좌표를 쓴다)
출력: analysis/recompute_figures_results.json
설정: 논문은 MATH 500문항 테스트(Lightman 분할), 난이도 5구간(문항 100개씩)이다.
점의 읽기 오차는 축 눈금 간격의 약 0.1-0.2칸(정확도 0.3-0.5%p)로 본다.
"""
import json, math
import numpy as np

V = lambda p: json.load(open(f".scratch/vec_page{p}.json"))
N_Q, N_BIN = 500, 100
OUT = {}

def close(c, k, tol=0.012):
    return all(abs(a - b) < tol for a, b in zip(c, k))

def lines_by_color(d, key, ncol=None):
    for l in d["lines"]:
        if len(l["pts"]) >= 4 and close(l["color"], key):
            yield l

def pick(d, color, npts, nth=0):
    ls = [l for l in d["lines"] if close(l["color"], color) and len(l["pts"]) == npts]
    return ls[nth]["pts"]

def se(p, n):
    return math.sqrt(max(p * (1 - p), 1e-9) / n)

def z_unpaired(p1, p2, n):
    return (p1 - p2) / math.sqrt(se(p1, n) ** 2 + se(p2, n) ** 2)

def mde(p, n, rho):
    """상관 rho인 두 정확도 차이의 95% 최소 검출 차이(%p). rho=0은 비짝."""
    return 1.96 * math.sqrt(2 * (1 - rho)) * se(p, n) * 100

# ---------------------------------------------------------------- 0. FLOPs 대응식 (Sec 7)
def k_mult(M, R):
    """작은 모델의 추론 계산을 몇 배로 늘리면 M배 큰 모델과 총 FLOPs가 같아지나. X=6 N Dp, Y=2 N Di, R=Di/Dp."""
    return M + 3 * (M - 1) / R

flops = {"M": 14}
flops["k_for_R"] = {str(R): round(k_mult(14, R), 1) for R in (0.16, 0.79, 22)}
flops["log2_k_for_R"] = {str(R): round(math.log2(k_mult(14, R)), 2) for R in (0.16, 0.79, 22)}
flops["R_for_k"] = {str(k): round(3 * 13 / (k - 14), 3) for k in (16, 64, 256, 2048)}
# 식 유도 검산: X + k*Y = M(X+Y)  ->  k = M + (M-1) X/Y, X/Y = 3 Dp/Di = 3/R
sym = []
for M in (2, 14):
    for R in (0.1, 1, 10):
        X, Y = 6 * 1.0 * 1.0, 2 * 1.0 * R  # N=1, Dp=1, Di=R
        k = (M * (X + Y) - X) / Y
        sym.append(abs(k - k_mult(M, R)) < 1e-9)
flops["derivation_check_all_true"] = all(sym)
# 로그 x축에서 별 위치(그림 9 왼쪽: 2^4, 2^6, 2^8)와 일치하는지
flops["fig9_star_x_log2"] = [4, 6, 8]
# 난이도 추정 비용: 예측 난이도 구간은 문항당 2048 생성(Sec 3.2)을 쓴다
flops["predicted_difficulty_cost_generations"] = 2048
flops["R_at_which_2048_gens_fit_budget"] = round(3 * 13 / (2048 - 14), 4)
# 검증기 비용 민감도: 검증기가 생성과 같은 크기이고 각 샘플을 한 번 채점하면 생성당 비용이 2배
flops["verifier_cost_doubles_effective_budget"] = {str(R): round(k_mult(14, R) / 2, 1) for R in (0.16, 0.79, 22)}
OUT["flops"] = flops

# ---------------------------------------------------------------- 1. 그림 9: 계산 대응 비교
d15 = V(15)
BLUE5 = (0.298, 0.447, 0.69)
LEVEL = {1: (0.506, 0.447, 0.702), 2: (0.761, 0.31, 0.333), 3: (0.342, 0.652, 0.406), 4: (0.861, 0.519, 0.322), 5: BLUE5}
rev = lambda y: (225.13 - y) / (225.13 - 112.19) * 100
sea = lambda y: (225.13 - y) / 24.69 * 20
lines15 = {}
for lvl, c in LEVEL.items():
    ls = [l for l in d15["lines"] if close(l["color"], c) and len(l["pts"]) in (9, 5)]
    lines15[lvl] = {"rev": [rev(y) for x, y in ls[0]["pts"]], "sea": [sea(y) for x, y in ls[1]["pts"]]}
STAR = {1: 86.3, 2: 51.2, 3: 36.1, 4: 16.3, 5: 6.4}  # 별 y좌표를 환산한 값(두 패널 일치, 읽기 오차 0.1)
fig9 = {"stars_14x_greedy_pass1": STAR, "star_mean_over_bins": round(float(np.mean(list(STAR.values()))), 1)}
RIDX_REV = {"R=0.16": 8, "R=0.79": 6, "R=22": 4}      # x = 2^8, 2^6, 2^4
RIDX_SEA = {"R=0.16": 4, "R=0.79": 3, "R=22": 2}      # 5점: 2^0,2^2,2^4,2^6,2^8
rows = []
for method, tab, ridx in (("revisions", "rev", RIDX_REV), ("search", "sea", RIDX_SEA)):
    for R, i in ridx.items():
        for lvl in range(1, 6):
            ttc = lines15[lvl][tab][i]
            star = STAR[lvl]
            p1, p2 = ttc / 100, star / 100
            z = z_unpaired(p1, p2, N_BIN) if 0.001 < min(p1, p2) else float("nan")
            rows.append({"method": method, "R": R, "bin": lvl, "ttc": round(ttc, 1), "star": star,
                         "diff_pp": round(ttc - star, 1), "rel_pct": round((ttc / star - 1) * 100, 1), "z_unpaired": round(z, 2)})
        mean_ttc = float(np.mean([lines15[l][tab][i] for l in range(1, 6)]))
        rows.append({"method": method, "R": R, "bin": "mean(1-5)", "ttc": round(mean_ttc, 1), "star": fig9["star_mean_over_bins"],
                     "diff_pp": round(mean_ttc - fig9["star_mean_over_bins"], 1),
                     "rel_pct": round((mean_ttc / fig9["star_mean_over_bins"] - 1) * 100, 1),
                     "z_unpaired": round(z_unpaired(mean_ttc / 100, fig9["star_mean_over_bins"] / 100, N_Q), 2)})
fig9["rows"] = rows
fig9["curves"] = {str(l): {k: [round(v, 1) for v in vs] for k, vs in t.items()} for l, t in lines15.items()}
OUT["fig9"] = fig9

# 그림 1 오른쪽 막대의 라벨(저자 표기)과 비교: 쉬운/중간/어려운이 어느 구간인지 역추정
FIG1 = {("revisions", "R=0.16"): (21.6, 27.8, 11.8), ("revisions", "R=0.79"): (16.7, 3.5, -11.9), ("revisions", "R=22"): (5.4, -24.3, -37.2),
        ("search", "R=0.16"): (19.1, -5.6, 0.0), ("search", "R=0.79"): (2.2, -35.6, -35.3), ("search", "R=22"): (2.0, -30.6, -52.9)}
best = None
import itertools
cands = {}
for trio in itertools.product(range(1, 6), repeat=3):
    if not (trio[0] < trio[1] < trio[2]):
        continue
    err = []
    for (m, R), lab in FIG1.items():
        for lvl, l in zip(trio, lab):
            r = next(x for x in rows if x["method"] == m and x["R"] == R and x["bin"] == lvl)
            err.append(abs(r["rel_pct"] - l))
    cands[trio] = (float(np.mean(err)), float(np.max(err)))
ranked = sorted(cands.items(), key=lambda kv: kv[1][0])[:3]
OUT["fig1_bars_vs_fig9"] = {"labels_author": {f"{m} {R}": v for (m, R), v in FIG1.items()},
                             "best_bin_triples_(easy,medium,hard)": [{"bins": list(k), "mean_abs_err_pp": round(v[0], 2), "max_abs_err_pp": round(v[1], 2)} for k, v in ranked]}
# 5구간 전체 평균으로 본 상대 개선(그림 1에서 빠진 구간 1·5 포함)
OUT["fig1_all_bins_relative"] = {f"{x['method']} {x['R']}": x["rel_pct"] for x in rows if x["bin"] == "mean(1-5)"}

# ---------------------------------------------------------------- 2. 그림 4: 검색의 compute-optimal
d10 = V(10)
acc4 = lambda y: 10 + (303.62 - y) / 21.15 * 5
lg4 = lambda x: (x - 340.31) / 21.18
def curve4(color, n):
    pts = pick(d10, color, n)
    return [(round(lg4(x), 2), acc4(y)) for x, y in pts]
RED, PURP, GRN, BLU, ORG = (0.769, 0.306, 0.322), (0.506, 0.447, 0.702), (0.333, 0.659, 0.408), BLUE5, (0.867, 0.518, 0.322)
maj4, orm4, prm4, orc4, prd4 = curve4(RED, 10), curve4(PURP, 10), curve4(GRN, 10), curve4(BLU, 5), curve4(ORG, 5)

def equiv_budget(curve, acc):
    """curve(log2 N, acc)에서 acc에 처음 도달하는 log2 N을 선형 보간. 없으면 None."""
    for (x0, a0), (x1, a1) in zip(curve, curve[1:]):
        if (a0 - acc) * (a1 - acc) <= 0 and a1 != a0:
            return x0 + (acc - a0) / (a1 - a0) * (x1 - x0)
    return None

def efficiency(co, base, label, n=N_Q):
    rows = []
    for lg, a in co:
        if lg == 0:
            continue
        # 같은 정확도를 기준선이 내려면 필요한 log2 예산, 그리고 오차 +-1 표준오차에서의 범위
        row = {"co_budget": int(round(2 ** lg)), "co_acc": round(a, 1)}
        for tag, da in (("mid", 0), ("lo", -se(a / 100, n) * 100), ("hi", se(a / 100, n) * 100)):
            e = equiv_budget(base, a + da)
            row[f"base_equiv_{tag}"] = None if e is None else round(2 ** e, 1)
        row["same_budget_base_acc"] = round(next(b for x, b in base if abs(x - lg) < 0.01), 1)
        row["gain_pp_same_budget"] = round(a - row["same_budget_base_acc"], 1)
        row["multiplier_mid"] = None if row["base_equiv_mid"] is None else round(row["base_equiv_mid"] / row["co_budget"], 2)
        rows.append(row)
    return rows

fig4 = {"curves": {"majority": maj4, "orm_bon_w": orm4, "prm_bon_w": prm4, "co_oracle": orc4, "co_predicted": prd4}}
fig4["oracle_vs_prm_bon"] = efficiency(orc4, prm4, "oracle")
fig4["predicted_vs_prm_bon"] = efficiency(prd4, prm4, "predicted")
# 4배 주장 지점: 오라클 16 대 BoN 64
a16 = next(a for x, a in orc4 if abs(x - 4) < 0.01); b64 = next(a for x, a in prm4 if abs(x - 6) < 0.01)
p16 = next(a for x, a in prd4 if abs(x - 4) < 0.01)
fig4["claim_16_vs_64"] = {"oracle_16": round(a16, 1), "predicted_16": round(p16, 1), "prm_bon_64": round(b64, 1),
                          "diff_oracle_pp": round(a16 - b64, 1), "diff_predicted_pp": round(p16 - b64, 1),
                          "se_each_pp": round(se(b64 / 100, N_Q) * 100, 1),
                          "z_unpaired_oracle": round(z_unpaired(a16 / 100, b64 / 100, N_Q), 2),
                          "mde95_rho0.5_pp": round(mde(b64 / 100, N_Q, 0.5), 1), "mde95_rho0.8_pp": round(mde(b64 / 100, N_Q, 0.8), 1)}
fig4["gap_oracle_minus_predicted_pp"] = {str(int(round(2 ** lg))): round(a - b, 1) for (lg, a), (_, b) in zip(orc4, prd4)}
OUT["fig4_search"] = fig4

# ---------------------------------------------------------------- 3. 그림 8: 수정의 compute-optimal
d13 = V(13)
acc8 = lambda y: 20 + (570.17 - y) / 23.24 * 5
lg8 = lambda x: (x - 340.45) / 23.8
l9 = [l for l in d13["lines"] if len(l["pts"]) == 9]
def sel(color, y0):  # 시작 y로 실선(576.42, BoN 가중)과 점선(576.87, 다수결)을 가른다
    return next(l for l in l9 if close(l["color"], color) and abs(l["pts"][0][1] - y0) < 0.2)
solid = [sel(BLUE5, 576.42), sel(ORG, 576.42), sel(RED, 576.42)]
dashed = [sel(BLUE5, 576.87), sel(ORG, 576.87), sel(RED, 576.87)]
def c8(l): return [(round(lg8(x), 2), acc8(y)) for x, y in l["pts"]]
oracle_s, pred_s, par_s = [c8(l) for l in solid]   # 파랑, 주황, 빨강 순서(파일 순서로 확인)
oracle_m, pred_m, par_m = [c8(l) for l in dashed]
fig8 = {"curves_bon_weighted": {"oracle": oracle_s, "predicted": pred_s, "parallel": par_s},
        "curves_majority": {"oracle": oracle_m, "predicted": pred_m, "parallel": par_m}}
fig8["oracle_vs_parallel_bonw"] = efficiency(oracle_s, par_s, "oracle")
fig8["predicted_vs_parallel_bonw"] = efficiency(pred_s, par_s, "predicted")
fig8["oracle_vs_parallel_majority"] = efficiency(oracle_m, par_m, "oracle_m")
fig8["predicted_vs_parallel_majority"] = efficiency(pred_m, par_m, "predicted_m")
o64 = next(a for x, a in oracle_s if abs(x - 6) < 0.01); p256 = next(a for x, a in par_s if abs(x - 8) < 0.01)
pr64 = next(a for x, a in pred_s if abs(x - 6) < 0.01)
fig8["claim_64_vs_256"] = {"oracle_64": round(o64, 1), "predicted_64": round(pr64, 1), "parallel_256": round(p256, 1),
                           "diff_oracle_pp": round(o64 - p256, 1), "diff_predicted_pp": round(pr64 - p256, 1),
                           "z_unpaired_oracle": round(z_unpaired(o64 / 100, p256 / 100, N_Q), 2),
                           "mde95_rho0.5_pp": round(mde(p256 / 100, N_Q, 0.5), 1)}
fig8["predicted_non_monotone"] = [round(a, 1) for _, a in pred_s]
OUT["fig8_revisions"] = fig8

# ---------------------------------------------------------------- 4. 그림 3: 검색 방법 비교와 난이도별
d9 = V(9)
acc3 = lambda y: 10 + (230.86 - y) / 21.68 * 5
lg3 = lambda x: (x - 94.17) / 21.035
legend3 = [("bon_weighted", ORG, 10), ("majority", GRN, 10), ("beam_sqrtN", RED, 5), ("beam_M4", BLUE5, 5),
           ("lookahead1_sqrtN", PURP, 4), ("lookahead3_sqrtN", (0.576, 0.471, 0.376), 4), ("lookahead3_M4", (0.855, 0.545, 0.765), 4)]
fig3 = {"left": {}}
for name, c, n in legend3:
    pts = pick(d9, c, n)
    fig3["left"][name] = [(round(lg3(x), 1), round(acc3(y), 1)) for x, y in pts]
bl = dict(fig3["left"]["beam_M4"]); bn = dict(fig3["left"]["bon_weighted"])
# 빔(M=4)과 BoN의 같은 예산 차이
fig3["beamM4_minus_bon_by_log2budget"] = {str(k): round(bl[k] - bn.get(k, float("nan")), 1) for k in bl if k in bn}
# 오른쪽: 막대. 방법(색)별 5구간 x 4예산(4,16,64,256). 파일 순서: 예산 1번째에 5구간, 2번째 ...
H3 = lambda y: (230.86 - y) / 28.385 * 20
bars = [b for b in d9["bars"] if abs(b["y1"] - 230.86) < 0.05 and b["x0"] > 340]
def bar_series(color):
    bs = [b for b in bars if close(b["color"], color, 0.01)]
    out = {i: {g: 0.0 for g in (4, 16, 64, 256)} for i in range(1, 6)}  # 높이 0인 막대는 PDF에 그려지지 않는다
    for b in bs:
        bi = int((b["x0"] - 344.08 + 1) // 40.57)
        g = [4, 16, 64, 256][int(round((b["x0"] - 344.08 - bi * 40.57) / 6.76))]
        out[bi + 1][g] = round(H3(b["y0"]), 1)
    return out
right = {"beam": bar_series(BLUE5), "bon_weighted": bar_series(ORG), "majority": bar_series(GRN)}
fig3["right"] = right
tests = []
for b in range(1, 6):
    for g in (4, 16, 64, 256):
        pb, pn = right["beam"][b][g], right["bon_weighted"][b][g]
        tests.append({"bin": b, "budget": g, "beam": pb, "bon_w": pn, "diff": round(pb - pn, 1),
                      "z_unpaired": round(z_unpaired(max(pb, 0.5) / 100, max(pn, 0.5) / 100, N_BIN), 2),
                      "mde95_rho0.5": round(mde(max(pn, 0.5) / 100, N_BIN, 0.5), 1)})
fig3["beam_vs_bon_by_bin"] = tests
fig3["beam_budget_trend_bins1_2"] = {str(b): {str(g): right["beam"][b][g] for g in (4, 16, 64, 256)} for b in (1, 2)}
fig3["bon_budget_trend_bins1_2"] = {str(b): {str(g): right["bon_weighted"][b][g] for g in (4, 16, 64, 256)} for b in (1, 2)}
tr = []
for b in (1, 2):
    p_hi, p_lo = right["beam"][b][16], right["beam"][b][256]  # 16 대 256(최대치 근처에서 하락했나)
    mx = max(right["beam"][b].values())
    tr.append({"bin": b, "beam_max": mx, "beam_256": p_lo, "drop_pp": round(mx - p_lo, 1),
               "z_unpaired": round(z_unpaired(mx / 100, p_lo / 100, N_BIN), 2)})
fig3["beam_overoptimization_drop"] = tr
OUT["fig3_search_methods"] = fig3

# ---------------------------------------------------------------- 5. PRM 집계(그림 13)와 PRM 대 ORM(그림 14)
d24, d25 = V(24), V(25)
acc13 = lambda y: 10 + (255.78 - y) / 23.58 * 5
lg13 = lambda x: (x - 198.68) / 29.76
legend13 = [("prm_min", PURP), ("prm_prod", RED), ("prm_last", BLUE5), ("base_majority", ORG), ("orm", GRN)]
fig13 = {}
for name, c in legend13:
    pts = pick(d24, c, 9)
    fig13[name] = [round(acc13(y), 1) for x, y in pts]
OUT["fig13_prm_aggregation"] = {"log2N_0_to_8": fig13}
dd = []
for i in range(9):
    last, mn, prod, orm = fig13["prm_last"][i], fig13["prm_min"][i], fig13["prm_prod"][i], fig13["orm"][i]
    dd.append({"N": 2 ** i, "last": last, "min": mn, "prod": prod, "orm": orm,
               "last_minus_min": round(last - mn, 1), "z_unpaired": round(z_unpaired(last / 100, mn / 100, N_Q), 2),
               "mde95_rho0.5": round(mde(last / 100, N_Q, 0.5), 1), "mde95_rho0.8": round(mde(last / 100, N_Q, 0.8), 1)})
OUT["fig13_prm_aggregation"]["last_vs_min"] = dd
acc14 = lambda y: 10 + (255.67 - y) / 23.58 * 5
fig14 = {}
for name, c in (("prm_bon_w", BLUE5), ("base_majority", ORG), ("orm_bon_w", GRN)):
    fig14[name] = [round(acc14(y), 1) for x, y in pick(d25, c, 12)]
gap = []
for i in range(12):
    a, b = fig14["prm_bon_w"][i], fig14["orm_bon_w"][i]
    gap.append({"N": 2 ** i, "prm": a, "orm": b, "diff": round(a - b, 1), "z_unpaired": round(z_unpaired(a / 100, b / 100, N_Q), 2),
                "mde95_rho0.5": round(mde(a / 100, N_Q, 0.5), 1), "mde95_rho0.8": round(mde(a / 100, N_Q, 0.8), 1)})
OUT["fig14_prm_vs_orm"] = {"curves": fig14, "gap": gap}

# ---------------------------------------------------------------- 6. 그림 6: 수정 모델 pass@1과 순차 대 병렬
d12 = V(12)
acc6l = lambda y: 17 + (227.3 + 4 - y) / 14.45  # 눈금 17의 중심 y ~ 231.2
mk = [m for m in d12["markers"] if close(m["color"], BLUE5, 0.01) and m["cx"] < 290 and 100 < m["cy"] < 232]
steps = sorted(mk, key=lambda m: m["cx"])
p1 = [acc6l(m["cy"]) for m in steps]
OUT["fig6_left_pass1"] = {"steps": len(p1), "first3_mean": round(float(np.mean(p1[:3])), 1), "step0": round(p1[0], 1),
                          "last10_mean": round(float(np.mean(p1[-10:])), 1), "max": round(max(p1), 1),
                          "se_each_step_pp(2000 samples)": round(se(0.2, 2000) * 100, 2)}
acc6r = lambda y: 20 + (213.6 - y) / 25.5 * 5  # 눈금 20 y~213.6, 25 y~188.1 (간격 25.5)
lg6 = lambda x: (x - 344.08) / 31.56
ls6 = [l for l in d12["lines"] if len(l["pts"]) == 7]
names6 = ["seq_bonw", "par_bonw", "seq_maj", "par_maj"]
fig6 = {n: [round(acc6r(y), 1) for x, y in l["pts"]] for n, l in zip(names6, ls6)}
OUT["fig6_right"] = fig6
fg = []
for i in range(7):
    a, b = fig6["seq_bonw"][i], fig6["par_bonw"][i]
    am, bm = fig6["seq_maj"][i], fig6["par_maj"][i]
    fg.append({"N": 2 ** i, "seq_bonw": a, "par_bonw": b, "diff_bonw": round(a - b, 1), "seq_maj": am, "par_maj": bm, "diff_maj": round(am - bm, 1),
               "z_unpaired_bonw": round(z_unpaired(a / 100, b / 100, N_Q), 2), "mde95_rho0.5": round(mde(b / 100, N_Q, 0.5), 1)})
OUT["fig6_right"]["gap"] = fg

# ---------------------------------------------------------------- 7. 그림 7 오른쪽: 순차/병렬 비율 x 난이도 (N=128, 검증기 선택)
bars7 = [b for b in d13["bars"] if b["y1"] == 231.27]
cols = []
for b in bars7:
    c = tuple(b["color"])
    if c not in cols:
        cols.append(c)
assert len(cols) == 8
H7 = lambda y: (231.27 - y) / 26.7 * 20
t7 = {}
for ci, c in enumerate(cols):
    bs = sorted([b for b in bars7 if tuple(b["color"]) == c], key=lambda b: b["x0"])
    for bi, b in enumerate(bs):
        t7.setdefault(bi + 1, []).append(round(H7(b["y0"]), 1))
rat = [f"2^{e}" for e in (-7, -5, -3, -1, 1, 3, 5, 7)]  # 막대 순서(왼쪽부터). 눈금 기준 추정
sum7 = {}
for b, vals in t7.items():
    i_best = int(np.argmax(vals)); mx = max(vals)
    # 최고 막대와 1표준오차 안에 드는 막대 수
    s = se(mx / 100, N_BIN) * 100
    within = [rat[i] for i, v in enumerate(vals) if mx - v <= 1.96 * s * math.sqrt(2) * math.sqrt(1 - 0.5)]
    sum7[b] = {"acc_by_ratio_left_to_right": vals, "best_idx": i_best, "best_ratio_guess": rat[i_best], "range_pp": round(mx - min(vals), 1),
               "mde95_rho0.5_pp": round(mde(mx / 100, N_BIN, 0.5), 1), "n_ratios_within_mde": len(within)}
OUT["fig7_right"] = {"note": "ratio label 은 x축 눈금 기준 추정(2^-7..2^7)", "bins": sum7}


# ---------------------------------------------------------------- 8. 그림 사이의 일관성과 선택 낙관
cons = {}
rev_mean = [float(np.mean([lines15[l]["rev"][i] for l in range(1, 6)])) for i in range(9)]
cons["fig9_rev_bin_mean_vs_fig8_oracle_pp"] = [round(a - b, 1) for a, (_, b) in zip(rev_mean, oracle_s)]
sea_mean = [float(np.mean([lines15[l]["sea"][i] for l in range(1, 6)])) for i in range(5)]
cons["fig9_sea_bin_mean_vs_fig4_oracle_pp"] = [round(a - b, 1) for a, (_, b) in zip(sea_mean, orc4)]
# 같은 N=128 에서 그림 7(오른쪽, 비율별 단일 정책 정확도)의 구간별 최댓값 대 그림 9의 compute-optimal 값
best_fixed = [max(t7[b]) for b in range(1, 6)]
co128 = [lines15[b]["rev"][7] for b in range(1, 6)]
cons["N128_best_fixed_ratio_per_bin"] = [round(x, 1) for x in best_fixed]
cons["N128_compute_optimal_per_bin"] = [round(x, 1) for x in co128]
cons["N128_mean_best_fixed"] = round(float(np.mean(best_fixed)), 1)
cons["N128_mean_compute_optimal"] = round(float(np.mean(co128)), 1)
cons["N128_gap_pp(in-sample best minus 2-fold CV)"] = round(float(np.mean(best_fixed)) - float(np.mean(co128)), 1)
col_mean = [round(float(np.mean([t7[b][i] for b in range(1, 6)])), 1) for i in range(8)]
cons["N128_mean_over_bins_by_ratio_left_to_right"] = col_mean
cons["N128_best_single_ratio_mean"] = max(col_mean)
cons["N128_compute_optimal_minus_best_single_ratio_pp"] = round(cons["N128_mean_compute_optimal"] - max(col_mean), 1)
OUT["consistency"] = cons

# ---------------------------------------------------------------- 9. 검증기 채점 비용을 넣으면(생성당 비용 2배) 그림 9 결론이 어떻게 변하나
def interp(xs, ys, x):
    return float(np.interp(x, xs, ys))
sens = {}
for method, tab, xs in (("revisions", "rev", list(range(9))), ("search", "sea", [0, 2, 4, 6, 8])):
    for Rk, k in (("R=0.16", 257.8), ("R=0.79", 63.4), ("R=22", 15.8)):
        base = math.log2(k)
        for tag, lg in (("free_verifier", base), ("verifier_costs_same_as_generation", base - 1)):
            ys = [float(np.mean([lines15[l][tab][i] for l in range(1, 6)])) for i in range(len(xs))]
            a = interp(xs, ys, lg)
            sens[f"{method} {Rk} {tag}"] = {"log2_budget": round(lg, 2), "mean_acc": round(a, 1), "minus_star_pp": round(a - fig9["star_mean_over_bins"], 1)}
OUT["verifier_cost_sensitivity"] = sens

json.dump(OUT, open("analysis/recompute_figures_results.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: OUT[k] for k in ("flops",)}, ensure_ascii=False)[:600])
