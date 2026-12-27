"""논문 수치 점검. 입력은 analysis/fig_points.json(digitize_figs.py가 벡터 그림에서 읽은 값)과 논문 본문·부록의 숫자뿐이다.
논문은 최종 손실의 수치 표가 없고(부록 표는 하이퍼파라미터 격자뿐), 결과 파일도 공개되어 있지 않아 그림에서 읽은 값으로 재계산한다.
몬테카를로·학습 없음. 구간은 닫힌 식(정규 잡음 가정)으로 쓴다.
실행: python3 analysis/checks.py -> analysis/checks_results.json
"""
import json
import math
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIG = json.loads((HERE / "fig_points.json").read_text())
OUT = {}


def Phi(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


SIGMAS = [0.001, 0.002, 0.004]  # 시드 잡음 대리값(손실 단위). 같은 시드 ablation의 표준편차 0.001-0.0045, 외부 분석 0.002-0.003.
SIG = 0.002
THR = {s: 1.96 * math.sqrt(2) * s for s in SIGMAS}  # 두 단일 실행의 차이가 95%로 구별되는 최소 차이


# ------------------------------------------------------------------ 1. 산술 점검 (토큰, Chinchilla, 파라미터 수)
def swiglu_hidden(d, mult=256):
    h = int(2 * (4 * d) / 3)
    return mult * ((h + mult - 1) // mult)


def dense_params(d, L, V=50304):
    h = swiglu_hidden(d)
    return V * d + L * (4 * d * d + 3 * d * h)


def moe_params(d, L, E=8, k=2, V=50304):
    h = swiglu_hidden(d)
    tot = V * d + L * (4 * d * d + E * 3 * d * h + d * E)
    act = V * d + L * (4 * d * d + k * 3 * d * h + d * E)
    return tot, act


arith = {"params_M": {}, "tokens_B": {}}
for nm, (d, L) in {"124M": (768, 12), "210M": (768, 24), "583M": (1920, 11), "720M": (2048, 12)}.items():
    arith["params_M"][nm] = round(dense_params(d, L) / 1e6, 1)
tot, act = moe_params(768, 12)
arith["params_M"]["MoE total"] = round(tot / 1e6, 1)
arith["params_M"]["MoE active (top-2)"] = round(act / 1e6, 1)
for nm, (bs, it) in {
    "124M bs32 128k": (32 * 512, 128_000), "124M bs256 16k": (256 * 512, 16_000), "124M bs256 128k": (256 * 512, 128_000),
    "583M bs3936 6.5k": (3936 * 512, 6_500), "720M bs1984 8k": (1984 * 512, 8_000), "720M bs1984 16k": (1984 * 512, 16_000),
    "720M bs1984 48k": (1984 * 512, 48_000), "MoE bs256 42k": (256 * 512, 42_000), "MoE bs256 336k": (256 * 512, 336_000),
}.items():
    arith["tokens_B"][nm] = round(bs * it / 1e9, 2)
arith["chinchilla_20x_B"] = {"124M": round(20 * arith["params_M"]["124M"] / 1e3, 2), "210M": round(20 * arith["params_M"]["210M"] / 1e3, 2),
                             "583M": round(20 * arith["params_M"]["583M"] / 1e3, 2), "720M": round(20 * arith["params_M"]["720M"] / 1e3, 2),
                             "MoE total": round(20 * arith["params_M"]["MoE total"] / 1e3, 2),
                             "MoE active": round(20 * arith["params_M"]["MoE active (top-2)"] / 1e3, 2)}
arith["moe_44B_over_chinchilla"] = {"total_based": round(44.0 / arith["chinchilla_20x_B"]["MoE total"], 2),
                                    "active_based": round(44.0 / arith["chinchilla_20x_B"]["MoE active"], 2)}
arith["moe_5.5B_over_chinchilla"] = {"total_based": round(5.5 / arith["chinchilla_20x_B"]["MoE total"], 2),
                                     "active_based": round(5.5 / arith["chinchilla_20x_B"]["MoE active"], 2)}
arith["ratio_to_chinchilla_dense"] = {"124M 16.8B": round(16.8 / 2.48, 2), "124M 33.6B": round(33.6 / 2.48, 2), "210M 16.8B": round(16.8 / 4.2, 2),
                                      "720M 48B": round(48.8 / 14.4, 2), "720M 8B": round(8.13 / 14.4, 2)}
OUT["arith"] = arith

# ------------------------------------------------------------------ 2. 튜닝 예산
# 부록 B 본문: 학습한 모델 수 (옵티마이저별, 전 크기·배치·기간 합)
MODELS = {"AdamW": 750, "ADOPT": 145, "AdEMAMix": 238, "Lion": 158, "Signum": 165, "Muon": 231, "D-Muon": 135, "SOAP": 354,
          "Sophia": 199, "SF-AdamW": 133, "Prodigy": 195, "MARS-AdamW": 217, "MARS-Lion": 26, "MARS-Shampoo": 20}
tot = sum(MODELS.values())
others = [v for k, v in MODELS.items() if k != "AdamW"]
others_sorted = sorted(others)
med = (others_sorted[len(others_sorted) // 2 - 1] + others_sorted[len(others_sorted) // 2]) / 2 if len(others) % 2 == 0 else others_sorted[len(others) // 2]
# 표 7-19 (124M, 큰 배치 열)에서 값이 둘 이상인 축마다 값의 수 (논문 표를 손으로 옮김, 부록 E.1)
GRID = {
    "AdamW": {"lr": 5, "warmup": 6, "wd": 4, "sched": 3, "clip": 3, "b1": 2, "b2": 4, "final_lr(스케줄러마다)": 6},
    "ADOPT": {"lr": 5, "warmup": 3, "wd": 3, "sched": 3, "clip": 3, "b1": 2, "b2": 3},
    "AdEMAMix": {"lr": 5, "warmup": 3, "wd": 4, "sched": 3, "clip": 3, "b1": 2, "b2": 2, "b3": 2},
    "Lion": {"lr": 4, "warmup": 3, "wd": 4, "sched": 3, "clip": 3, "b1": 2, "b2": 2},
    "Signum": {"lr": 5, "warmup": 3, "wd": 5, "sched": 3, "clip": 3, "momentum": 4, "nesterov": 2},
    "Muon": {"lr_adamw": 5, "lr_muon": 3, "warmup": 3, "wd": 3, "sched": 3, "clip": 3, "momentum": 2, "b1_1d": 2, "b2_1d": 3, "ns_iters": 4, "nesterov": 2},
    "D-Muon": {"lr": 5, "warmup": 3, "wd": 3, "sched": 3, "clip": 3, "b1_1d": 2, "b2_1d": 3},
    "SOAP": {"lr": 5, "warmup": 6, "wd": 3, "sched": 3, "clip": 3, "precond_freq": 3, "b1": 3, "b2": 4},
    "Sophia": {"lr": 6, "warmup": 3, "wd": 3, "sched": 3, "clip": 3, "b1": 2, "b2": 4, "rho": 3},
    "SF-AdamW": {"lr": 6, "warmup": 6, "wd": 4, "clip": 3, "b1": 3, "b2": 5},
    "Prodigy": {"lr": 5, "warmup": 6, "wd": 3, "sched": 4, "clip": 3, "b1": 2, "b2": 2, "bias_corr": 2},
    "MARS-AdamW": {"lr_adamw": 4, "lr_mars": 2, "warmup": 3, "wd": 3, "sched": 3, "b1_1d": 3, "b2_1d": 3, "mars_b1": 2, "mars_b2": 2, "eta": 3},
}
grid = {}
for o, g in GRID.items():
    prod = 1
    for v in g.values():
        prod *= v
    coord = 1 + sum(v - 1 for v in g.values())
    grid[o] = {"axes_with_choices": sum(1 for v in g.values() if v > 1), "full_grid_size": prod, "one_at_a_time_runs": coord}
# 예산 대 순위: 124M 큰 배치 16.8B 손실 격차(AdamW - 옵티마이저, 양수 = 더 좋음)와 학습 모델 수의 Spearman
f5b = FIG["fig5b_bs256"]["series"]
gap16 = {o: f5b["AdamW"]["loss"][-1] - f5b[o]["loss"][-1] for o in f5b if o != "AdamW"}
mm = {"ADOPT": "ADOPT", "AdEMAMix": "AdEMAMix", "Lion": "Lion", "Signum": "Signum", "D-Muon": "D-Muon", "SOAP": "SOAP", "Sophia": "Sophia",
      "SF-AdamW": "SF-AdamW", "Prodigy": "Prodigy", "MARS": "MARS-AdamW"}


def ranks(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0] * len(v)
    for k, i in enumerate(order):
        r[i] = k + 1
    return r


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    n = len(a)
    return 1 - 6 * sum((x - y) ** 2 for x, y in zip(ra, rb)) / (n * (n * n - 1))


names = [o for o in gap16 if o in mm]
rho_budget = spearman([MODELS[mm[o]] for o in names], [gap16[o] for o in names])
OUT["budget"] = {
    "models_trained": MODELS, "sum_listed": tot, "sum_stated_in_text": 2900, "adamw_share": round(MODELS["AdamW"] / tot, 3),
    "median_of_others": med, "adamw_over_median_others": round(MODELS["AdamW"] / med, 2),
    "ratio_to_adamw": {k: round(v / MODELS["AdamW"], 2) for k, v in MODELS.items()},
    "grid_124M_large_batch": grid,
    "spearman_models_vs_gap_124M_bs256_16.8B": {"n": len(names), "rho": round(rho_budget, 2), "optimizers": names},
}

# ------------------------------------------------------------------ 3. 그림에서 읽은 손실: AdamW 대비 격차와 토큰 환산
TOK = {"fig5a_bs32": [1, 2.1, 4.2, 6.3, 8.4, 16.8], "fig5b_bs256": [1, 2.1, 4.2, 6.3, 8.4, 16.8], "fig13_210m": [1, 2.1, 4.2, 6.3, 8.4, 16.8]}


def aligned(series, ref_x):
    """x 위치(pt)를 AdamW의 x에 가장 가까운 칸에 맞춘다. 화면 밖으로 나간 점은 None."""
    out = {}
    for o, s in series.items():
        v = [None] * len(ref_x)
        for x, l in zip(s["x_pt"], s["loss"]):
            j = min(range(len(ref_x)), key=lambda k: abs(ref_x[k] - x))
            v[j] = l
        out[o] = v
    return out


settings = {}
for k in ("fig5a_bs32", "fig5b_bs256", "fig13_210m"):
    s = FIG[k]["series"]
    settings[k] = {"tokens": TOK[k], "loss": aligned(s, s["AdamW"]["x_pt"])}
f1 = {**FIG["fig1_left"]["series"], **FIG["fig1_right"]["series"]}
settings["fig1_720m"] = {"tokens": [8.13, 16.26, 48.77], "loss": {o: s["loss"] for o, s in f1.items()}}  # 토큰 정확값: 1M(1.016M) x 8k, 16k, 48k


def eq_tokens(T, L, loss):
    """AdamW 곡선(ln T에 대해 구간별 선형)에서 같은 손실에 이르는 토큰 수. 범위 밖이면 마지막(또는 첫) 구간을 연장하고 표시한다."""
    lt = [math.log(t) for t in T]
    # L은 T에 대해 감소. 구간 찾기
    for i in range(len(T) - 1):
        if L[i] >= loss >= L[i + 1]:
            f = (L[i] - loss) / (L[i] - L[i + 1])
            return math.exp(lt[i] + f * (lt[i + 1] - lt[i])), False
    i = len(T) - 2 if loss < L[-1] else 0
    f = (L[i] - loss) / (L[i] - L[i + 1])
    return math.exp(lt[i] + f * (lt[i + 1] - lt[i])), True


summary = {}
for k, st in settings.items():
    T = st["tokens"]
    A = st["loss"]["AdamW"]
    n = len(T)
    res = {}
    for o, v in st["loss"].items():
        if o == "AdamW":
            continue
        row = {"gap_adamw_minus_opt": [None if v[j] is None else round(A[j] - v[j], 4) for j in range(n)]}
        sp = []
        for j in range(n):
            if v[j] is None:
                sp.append(None)
                continue
            teq, extrap = eq_tokens(T, A, v[j])
            sp.append(round(teq / T[j], 3) if not extrap or j == n - 1 else None)
        row["speedup_token_equiv"] = sp
        res[o] = row
    # 마지막 열의 AdamW 기울기(손실/ln T, 마지막 구간)로 잡음 환산
    b = (A[-2] - A[-1]) / (math.log(T[-1]) - math.log(T[-2]))
    summary[k] = {"adamw_loss": A, "adamw_slope_last_segment_per_lnT": round(b, 4),
                  "speedup_ci_halfwidth_ln_at_sigma0.002": round(math.sqrt(2) * SIG / b, 3), "optimizers": res}
OUT["gap_and_speedup"] = summary

# 마지막 열에서 AdamW와의 구별 (σ별 문턱)
cls = {}
for k, st in settings.items():
    last = {o: v[-1] for o, v in st["loss"].items() if v[-1] is not None}
    A = last["AdamW"]
    c = {}
    for s_ in SIGMAS:
        t = THR[s_]
        better = sorted(o for o, x in last.items() if o != "AdamW" and A - x > t)
        worse = sorted(o for o, x in last.items() if o != "AdamW" and x - A > t)
        same = sorted(o for o, x in last.items() if o != "AdamW" and abs(A - x) <= t)
        c[f"sigma{s_}"] = {"threshold": round(t, 4), "better": better, "same": same, "worse": worse}
    # 쌍 구별: 전체 쌍 중 구별되는 쌍 수와 기대 뒤바뀜 쌍 수(닫힌 식)
    vals = sorted(last.values())
    pairs = list(combinations(vals, 2))
    pc = {}
    for s_ in SIGMAS:
        t = THR[s_]
        pc[f"sigma{s_}"] = {"pairs": len(pairs), "resolved": sum(1 for a, b in pairs if abs(a - b) > t),
                            "expected_misordered": round(sum(Phi(-abs(a - b) / (math.sqrt(2) * s_)) for a, b in pairs), 2)}
    cls[k] = {"n_optimizers": len(last), "vs_adamw": c, "pairs": pc}
OUT["classification_last_column"] = cls

# ------------------------------------------------------------------ 4. 막대 그림 (그림 6, 19)과 순위 일치
bars = {k: FIG[k]["bars_left_to_right"] for k in ("fig19_moe_5.5B", "fig19_moe_44B", "fig6_bs512_16.8B", "fig6_bs256_33.6B")}
for k, b in bars.items():
    b.pop("Muon(hatched)", None) if k.startswith("fig19") else None
bar_out = {}
for k, b in bars.items():
    A = b["AdamW"]
    bar_out[k] = {"gap_adamw_minus_opt": {o: round(A - v, 4) for o, v in b.items() if o != "AdamW"},
                  "span_best_to_adamw": round(A - min(b.values()), 4),
                  "n_within_0.0055_of_best": sum(1 for v in b.values() if v - min(b.values()) <= THR[0.002])}
# Fig 6 왼쪽: 1위 AdEMAMix 다음부터 AdamW까지가 얼마나 좁은 띠인가
f6 = bars["fig6_bs512_16.8B"]
cluster = {o: v for o, v in f6.items() if o not in ("AdEMAMix", "SF-AdamW", "Sophia", "Muon(hatched)")}
bar_out["fig6_left_cluster"] = {"members": sorted(cluster), "min": min(cluster.values()), "max": max(cluster.values()),
                                "width": round(max(cluster.values()) - min(cluster.values()), 4)}
OUT["bars"] = bar_out


def kendall(a, b):
    names = [o for o in a if o in b]
    conc = disc = 0
    dis_gaps = []
    for x, y in combinations(names, 2):
        s = (a[x] - a[y]) * (b[x] - b[y])
        if s > 0:
            conc += 1
        elif s < 0:
            disc += 1
            dis_gaps.append((x, y, round(abs(a[x] - a[y]), 4), round(abs(b[x] - b[y]), 4)))
    n = conc + disc
    return {"n_opt": len(names), "tau": round((conc - disc) / n, 3), "discordant_pairs": disc, "pairs": n,
            "discordant_gap_max_in_either": round(max((max(g[2], g[3]) for g in dis_gaps), default=0), 4),
            "discordant_with_both_gaps_gt_0.0055": sum(1 for g in dis_gaps if g[2] > THR[0.002] and g[3] > THR[0.002]),
            "rank_a": {o: r for o, r in zip(names, ranks([a[o] for o in names]))},
            "rank_b": {o: r for o, r in zip(names, ranks([b[o] for o in names]))},
            "discordant": [list(g) for g in dis_gaps]}


L5b16 = {o: v[-1] for o, v in settings["fig5b_bs256"]["loss"].items() if v[-1] is not None}
L5b84 = {o: v[4] for o, v in settings["fig5b_bs256"]["loss"].items() if v[4] is not None}
L5a16 = {o: v[-1] for o, v in settings["fig5a_bs32"]["loss"].items() if v[-1] is not None}
L13_16 = {o: v[-1] for o, v in settings["fig13_210m"]["loss"].items() if v[-1] is not None}
L13_8 = {o: v[4] for o, v in settings["fig13_210m"]["loss"].items() if v[4] is not None}
L1_48 = {o: v[-1] for o, v in settings["fig1_720m"]["loss"].items()}
L1_16 = {o: v[1] for o, v in settings["fig1_720m"]["loss"].items()}
Lmoe44 = {o: v for o, v in bars["fig19_moe_44B"].items() if o != "Muon(hatched)"}
Lmoe5 = {o: v for o, v in bars["fig19_moe_5.5B"].items()}
L6r = {o: v for o, v in bars["fig6_bs256_33.6B"].items() if o != "Muon(hatched)"}
L6l = {o: v for o, v in bars["fig6_bs512_16.8B"].items() if o != "Muon(hatched)"}
OUT["rank_agreement"] = {
    "124M bs256 16.8B vs 210M bs256 16.8B": kendall(L5b16, L13_16),
    "124M bs256 16.8B vs 124M bs32 16.8B": kendall(L5b16, L5a16),
    "124M bs256 16.8B vs 124M bs256 33.6B (그림 6 오른쪽)": kendall(L5b16, L6r),
    "124M bs256 16.8B vs 124M bs512 16.8B (그림 6 왼쪽)": kendall(L5b16, L6l),
    "124M bs256 16.8B vs 720M 48B": kendall(L5b16, L1_48),
    "124M bs256 16.8B vs MoE 44B": kendall(L5b16, Lmoe44),
    "124M bs256 8.4B vs MoE 5.5B": kendall(L5b84, Lmoe5),
    "210M 16.8B vs 720M 48B": kendall(L13_16, L1_48),
}

# ------------------------------------------------------------------ 5. 그림 15, 16 (하이퍼파라미터 효과의 크기)
f15 = FIG["fig15_final_lr_210m_adamw"]
fig15 = {}
for sch, d in f15.items():
    vals = list(d.values())
    base_key = {"cosine": "1e-5", "linear": "1e-6", "wsd": "5e-6"}[sch]
    # 큰 쪽 둘째 값(0.01 x 최대)과 최솟값
    ks = list(d.keys())
    fig15[sch] = {"loss_by_final_lr": d, "excess_of_0.1x_over_best": round(d[ks[0]] - min(vals), 4),
                  "spread_among_rest": round(max(vals[1:]) - min(vals[1:]), 4),
                  "gap_0.01x_minus_best": round(d[ks[1]] - min(vals), 4)}
OUT["fig15_final_lr"] = fig15
# 그림 16 (본문 숫자): 583M, 배치 2M, 13B 토큰
F16 = {"AdamW": {"ours": 2.958, "zloss_wd1e-4_0.1x": 2.984}, "SOAP": {"ours": 2.961, "zloss_wd1e-4_0.1x": 2.978}}
OUT["fig16"] = {
    "values": F16,
    "soap_minus_adamw": {"ours": round(F16["SOAP"]["ours"] - F16["AdamW"]["ours"], 3),
                         "zloss": round(F16["SOAP"]["zloss_wd1e-4_0.1x"] - F16["AdamW"]["zloss_wd1e-4_0.1x"], 3)},
    "change_by_recipe": {"AdamW": round(F16["AdamW"]["zloss_wd1e-4_0.1x"] - F16["AdamW"]["ours"], 3),
                         "SOAP": round(F16["SOAP"]["zloss_wd1e-4_0.1x"] - F16["SOAP"]["ours"], 3)},
    "reversal_gaps_over_threshold_sigma0.002": {"ours": abs(2.961 - 2.958) > THR[0.002], "zloss": abs(2.978 - 2.984) > THR[0.002]},
    "p_order_correct_sigma0.002": {"ours_adamw_better": round(Phi((2.961 - 2.958) / (math.sqrt(2) * SIG)), 3),
                                    "zloss_soap_better": round(Phi((2.984 - 2.978) / (math.sqrt(2) * SIG)), 3)},
}

# ------------------------------------------------------------------ 6. 같은 설정 비교용: 이웃 논문의 수치 (손으로 옮김, 출처는 각 폴더 03)
# fantastic_optimizers 03 V4-V8 (repo_min, 1-8x 적합): 8x 손실 격차(AdamW - 옵티마이저)와 속도 향상
FO = {"Muon": {"130M": (0.0233, 1.41), "300M": (0.0130, 1.26), "520M": (0.0126, 1.24), "1.2B": (0.0039, 1.10)},
      "SOAP": {"130M": (0.0231, 1.41), "300M": (0.0121, 1.24), "520M": (0.0139, 1.27), "1.2B": (0.0037, 1.09)},
      "MARS": {"130M": (0.0141, 1.22), "300M": (0.0042, 1.08), "520M": (0.0071, 1.12)},
      "Lion": {"130M": (0.0098, 1.15), "300M": (-0.0006, 1.00), "520M": (-0.0020, 0.96)}}
mine = {}
for o_fo, o in (("Muon", "D-Muon"), ("SOAP", "SOAP"), ("MARS", "MARS"), ("Lion", "Lion")):
    mine[o_fo] = {
        "124M_bs256_16.8B(6.7x)": (round(summary["fig5b_bs256"]["optimizers"][o]["gap_adamw_minus_opt"][-1], 4), summary["fig5b_bs256"]["optimizers"][o]["speedup_token_equiv"][-1]),
        "210M_bs256_16.8B(4x)": (round(summary["fig13_210m"]["optimizers"][o]["gap_adamw_minus_opt"][-1], 4), summary["fig13_210m"]["optimizers"][o]["speedup_token_equiv"][-1]),
        "720M_bs1M_48B(3.3x)": (round(summary["fig1_720m"]["optimizers"][o]["gap_adamw_minus_opt"][-1], 4), summary["fig1_720m"]["optimizers"][o]["speedup_token_equiv"][-1]),
        "124M_bs32_16.8B": (round(summary["fig5a_bs32"]["optimizers"][o]["gap_adamw_minus_opt"][-1], 4), summary["fig5a_bs32"]["optimizers"][o]["speedup_token_equiv"][-1]),
    }
OUT["cross_paper"] = {"fantastic_optimizers_8x(gap, speedup)": FO, "this_paper(gap, speedup)": mine,
                      "note": "FO는 C4 평가, 길이 4096, 배치 크기 조정, 130M-1.2B; 이 논문은 FineWeb, 길이 512, 배치 16k-1M 토큰. 같은 조건이 아니다."}
# SOAP, D-Muon의 격차가 배치 토큰 수와 함께 어떻게 변하나 (124M, 16.8B)
bsw = {}
for o in ("SOAP", "D-Muon", "AdEMAMix", "MARS", "Lion", "Signum", "Prodigy", "ADOPT"):
    bsw[o] = {"bs32(16k tok)": round(settings["fig5a_bs32"]["loss"]["AdamW"][-1] - settings["fig5a_bs32"]["loss"][o][-1], 4),
              "bs256(131k tok)": round(settings["fig5b_bs256"]["loss"]["AdamW"][-1] - settings["fig5b_bs256"]["loss"][o][-1], 4),
              "bs512(262k tok)": round(bars["fig6_bs512_16.8B"]["AdamW"] - bars["fig6_bs512_16.8B"][o], 4)}
OUT["batch_dependence_124M_16.8B_gap_adamw_minus_opt"] = bsw

(HERE / "checks_results.json").write_text(json.dumps(OUT, indent=1, ensure_ascii=False))
print(json.dumps({k: OUT[k] for k in ("arith", "budget")}, indent=1, ensure_ascii=False)[:3500])
