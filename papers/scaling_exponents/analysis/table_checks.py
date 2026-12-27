"""논문 표 3·E1·C3와 본문 수치의 재계산과 통계 점검. tables.json(read_tables.py가 PDF에서 읽음)만 쓴다.
표 한 장 안의 숫자 산술이라 수 초, 메모리 수 MB. 학습·표본 추출 없음.
출력: table_checks_results.json
"""
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
T = json.loads((HERE / "tables.json").read_text())
E1, C3, T3 = T["e1"], T["c3"], T["table3"]
SIZES = ["1.1B", "1.9B", "4B", "7B", "15.3B", "26.8B"]
# 표 C1 총 파라미터 수 (D = 3072, 4096, 6144, 8192, 12288, 16384)
NPAR = np.array([1104823296, 1875750912, 4021585920, 6972727296, 15290929152, 26830356480], float)
PARS = ["STP", "NTK", "muP", "MFP"]
OUT = {}


def fit_resid(y):
    """log10 N의 2차식(3모수)을 6점에 최소제곱 적합한 잔차 RSS (자유도 3)."""
    x = np.log10(NPAR)
    A = np.vander(x, 3)
    coef, *_ = np.linalg.lstsq(A, np.asarray(y), rcond=None)
    r = np.asarray(y) - A @ coef
    return float((r ** 2).sum()), r


def series(opt, par, col):
    return [E1[opt][par][s][col] for s in SIZES]


# 1. 표 3 = 표 E1의 26.8B 행인가
col_map = ["global_default", "perlayer_full_default", "perlayer_full_optimal", "perlayer_none_optimal"]
mism = []
for o in T3:
    for p in PARS:
        for j, c in enumerate(col_map):
            if abs(T3[o][p][j] - E1[o][p]["26.8B"][c]) > 1e-9:
                mism.append((o, p, c, T3[o][p][j], E1[o][p]["26.8B"][c]))
OUT["table3_vs_e1"] = dict(n_cells=48, mismatches=mism, table3_text_matches=T["table3_text_matches"])

# 2. 본문 수치: 최적 상수 범위, 15.3B STP 대 26.8B muP, 파라미터 비율
rng = {}
for o in ("SGD", "Adam", "Adam+PS", "Adafactor"):
    v = [x for p in PARS for x in C3[f"{o}|{p}"].values()]
    rng[o] = dict(min=min(v), max=max(v))
OUT["constants_range"] = rng
stp15 = E1["Adam"]["STP"]["15.3B"]["perlayer_full_optimal"]
mup27 = E1["Adam"]["muP"]["26.8B"]["perlayer_full_optimal"]
OUT["claim_15B_stp_beats_27B_mup"] = dict(stp_15_3B=stp15, mup_26_8B=mup27, margin=round(mup27 - stp15, 4),
                                          param_ratio=round(NPAR[4] / NPAR[5], 3))

# 3. 잡음 추정: 부드러운 곡선 적합 잔차
noise = {}
for o in ("SGD", "Adam", "Adam+PS"):
    cols = ["global_default", "global_optimal", "perlayer_full_default", "perlayer_full_optimal", "perlayer_none_optimal"]
    if o != "SGD":
        cols += ["perlayer_full_optimal_eps", "perlayer_none_optimal_eps"]
    rss, n = 0.0, 0
    per = {}
    inversions = 0
    worst = 0.0
    for c in cols:
        for p in PARS:
            y = series(o, p, c)
            r, _ = fit_resid(y)
            rss += r
            n += 3
            per[f"{p}|{c}"] = math.sqrt(r / 3)
            for i in range(5):
                if y[i + 1] > y[i]:
                    inversions += 1
                    worst = max(worst, y[i + 1] - y[i])
    noise[o] = dict(pooled_sd=math.sqrt(rss / n), n_series=len(cols) * 4, n_adjacent_pairs=len(cols) * 4 * 5,
                    inversions_larger_model_worse=inversions, worst_inversion=round(worst, 3),
                    median_series_sd=float(np.median(list(per.values()))))
OUT["noise_from_smoothness"] = noise
SD_ADAM = noise["Adam"]["pooled_sd"]
SD_PS = noise["Adam+PS"]["pooled_sd"]

# 4. Adam: STP 대 muP 격차
g = {}
for c in ("global_default", "global_optimal", "perlayer_full_default", "perlayer_full_optimal", "perlayer_none_optimal", "perlayer_full_optimal_eps"):
    gaps = [E1["Adam"]["muP"][s][c] - E1["Adam"]["STP"][s][c] for s in SIZES]
    g[c] = dict(gap_muP_minus_STP=[round(x, 3) for x in gaps], mean=round(float(np.mean(gaps)), 4),
                gap_over_sd_at_26_8B=round(gaps[-1] / SD_ADAM, 1), all_positive=all(x > 0 for x in gaps))
OUT["adam_stp_vs_mup"] = g

# 5. 동치류: 기본 epsilon 대 per-layer epsilon (Adam, 완전 정렬 + 최적 상수)
def pair_gap(o, p1, p2, c):
    return [abs(E1[o][p1][s][c] - E1[o][p2][s][c]) for s in SIZES]

eq = {}
for c in ("perlayer_full_optimal", "perlayer_full_optimal_eps"):
    a = pair_gap("Adam", "STP", "NTK", c)
    b = pair_gap("Adam", "muP", "MFP", c)
    between = [abs(np.mean([E1["Adam"][p][s][c] for p in ("STP", "NTK")]) - np.mean([E1["Adam"][p][s][c] for p in ("muP", "MFP")])) for s in SIZES]
    eq[c] = dict(stp_ntk=[round(x, 3) for x in a], mup_mfp=[round(x, 3) for x in b],
                 class_gap=[round(float(x), 3) for x in between],
                 mean_within=round(float(np.mean(a + b)), 4), mean_between=round(float(np.mean(between)), 4),
                 within_over_sd=round(float(np.mean(a + b)) / SD_ADAM, 1))
OUT["adam_equivalence_default_vs_per_layer_eps"] = eq
# "no align + optimal" 열도 (논문의 per-layer eps 열 7번은 no align)
c7 = "perlayer_none_optimal_eps"
a = pair_gap("Adam", "STP", "NTK", c7); b = pair_gap("Adam", "muP", "MFP", c7)
OUT["adam_equivalence_no_align_eps"] = dict(stp_ntk=[round(x, 3) for x in a], mup_mfp=[round(x, 3) for x in b])
# Adam + 매개변수 크기 곱셈(Adafactor족): c가 그대로라 STP-NTK, muP-MFP가 이론상 같다 (전역 학습률 + 최적 상수)
ps = {}
for c in ("global_optimal", "perlayer_none_optimal", "perlayer_full_optimal"):
    a = pair_gap("Adam+PS", "STP", "NTK", c); b = pair_gap("Adam+PS", "muP", "MFP", c)
    ps[c] = dict(stp_ntk=[round(x, 3) for x in a], mup_mfp=[round(x, 3) for x in b])
OUT["adam_ps_equivalence"] = ps

# 6. 최적 상수의 효과: default -> optimal (같은 지수)
eff = {}
for o in ("SGD", "Adam", "Adam+PS"):
    for pair in (("global_default", "global_optimal"), ("perlayer_full_default", "perlayer_full_optimal")):
        d = []
        for p in PARS:
            for s in SIZES:
                d.append(E1[o][p][s][pair[1]] - E1[o][p][s][pair[0]])
        d = np.array(d)
        at27 = [round(E1[o][p]["26.8B"][pair[1]] - E1[o][p]["26.8B"][pair[0]], 3) for p in PARS]
        eff[f"{o}|{pair[0]}->{pair[1]}"] = dict(n=len(d), n_worse=int((d > 0).sum()), mean_change=round(float(d.mean()), 4),
                                               worst_increase=round(float(d.max()), 3), change_at_26_8B=dict(zip(PARS, at27)))
OUT["optimal_constants_effect"] = eff

# 7. no align 대 full align (둘 다 최적 상수)
na = {}
for o in ("Adam", "Adam+PS"):
    sd = SD_ADAM if o == "Adam" else SD_PS
    for p in PARS:
        d = np.array([E1[o][p][s]["perlayer_none_optimal"] - E1[o][p][s]["perlayer_full_optimal"] for s in SIZES])
        na[f"{o}|{p}"] = dict(diff_none_minus_full=[round(float(x), 3) for x in d], mean=round(float(d.mean()), 4),
                              n_none_better=int((d < 0).sum()), mean_over_sd=round(float(d.mean()) / sd, 1))
OUT["none_vs_full_align"] = na

# 8. 학습률 지수 적합의 폭 이동 (그림 4, E1: D 128-16384 = 7 옥타브)
fits = {"full_align_STP": -0.05, "full_align_NTK": -0.02, "full_align_muP": -0.06, "full_align_MFP": 0.26,
        "no_align_lo": -0.58, "no_align_hi": -0.69}
OUT["lr_drift"] = {k: dict(exponent=v, factor_over_7_octaves=round(2 ** (7 * v), 3),
                           grid_steps_quarter_octave=round(7 * v / 0.25, 1), grid_steps_half_octave=round(7 * v / 0.5, 1)) for k, v in fits.items()}

# 9. 표 C3로 동치류 검산: 층 사이 상수 비의 이동
shiftk = {"SGD": 2, "Adam": 1, "Adam+PS": 0, "Adafactor": 0}
pairs = {"STP->NTK": ("STP", "NTK", dict(embedding=0.0, hidden=0.5, readout=0.5)),
         "muP->MFP": ("muP", "MFP", dict(embedding=0.5, hidden=0.5, readout=0.5))}
LB = math.log2(1024)
c3chk = []
for o, k in shiftk.items():
    for name, (p1, p2, th) in pairs.items():
        for layer in ("embedding", "readout"):
            obs = (math.log2(C3[f"{o}|{p2}"][layer] / C3[f"{o}|{p2}"]["hidden"]) - math.log2(C3[f"{o}|{p1}"][layer] / C3[f"{o}|{p1}"]["hidden"]))
            pred = LB * k * (th[layer] - th["hidden"])
            c3chk.append(dict(optimizer=o, pair=name, ratio=f"{layer}/hidden", observed_log2=round(obs, 2), predicted_log2=round(pred, 2),
                              diff_log2=round(obs - pred, 2)))
OUT["c3_equivalence"] = c3chk
OUT["c3_within_1_log2"] = sum(abs(r["diff_log2"]) <= 1 for r in c3chk)
OUT["c3_n"] = len(c3chk)

# 10. 시행 수 산술
OUT["trial_count"] = dict(bo_trials=16 * 800, note="표 C3: 4 옵티마이저 x 4 매개변수화 x 800 시행 = 12,800 (기준 폭 1024). 폭 14개 x 학습률 12개 이상 격자 x 설정 수는 별도")


# 12. 같은 설정의 반복 측정: SGD + muP에서 완전 정렬 지수는 모두 0이라 전역 학습률과 같다 (표 1 SGD full muP = 1,1,1)
rep = {"global_default_vs_full_default": [round(abs(E1["SGD"]["muP"][s]["global_default"] - E1["SGD"]["muP"][s]["perlayer_full_default"]), 3) for s in SIZES],
       "global_optimal_vs_full_optimal": [round(abs(E1["SGD"]["muP"][s]["global_optimal"] - E1["SGD"]["muP"][s]["perlayer_full_optimal"]), 3) for s in SIZES]}
OUT["sgd_mup_replicate_diffs"] = rep
# Adam+PS의 전역 학습률 열과 no align 열은 같은 설정(표 1 Adafactor no align = 전부 1)이다
same = sum(E1["Adam+PS"][p][s]["global_optimal"] == E1["Adam+PS"][p][s]["perlayer_none_optimal"] for p in PARS for s in SIZES)
OUT["adam_ps_global_equals_none_identical_cells"] = f"{same}/24"

# 13. 학습 토큰 수 산술: 50,000 스텝 x 배치 256 x 문맥 512 (본문 4절). 모든 폭에 같다.
tokens = 50000 * 256 * 512
OUT["tokens_per_param"] = dict(tokens=tokens, per_size={s: round(tokens / n, 3) for s, n in zip(SIZES, NPAR)},
                               chinchilla_20_tokens_per_param_needs={s: f"{20 * n / 1e9:.0f}B tokens" for s, n in zip(SIZES, NPAR)},
                               fraction_of_20x_at_26_8B=round(tokens / (20 * NPAR[-1]), 4),
                               flops_6ND_26_8B=float(6 * NPAR[-1] * tokens))

# 11. Adam 매개변수화 순위 (완전 정렬 + 최적 상수)에서 STP 지수 -0.05 등과 모든 크기 일관성
(HERE / "table_checks_results.json").write_text(json.dumps(OUT, indent=1, ensure_ascii=False))

print("표 3 vs E1 불일치:", len(mism))
print("상수 범위", {k: (v["min"], v["max"]) for k, v in rng.items()})
print("15.3B STP vs 26.8B muP", OUT["claim_15B_stp_beats_27B_mup"])
for o, v in noise.items():
    print("잡음", o, {k: (round(x, 4) if isinstance(x, float) else x) for k, x in v.items()})
for c, v in g.items():
    print("STP vs muP", c, v)
for c, v in eq.items():
    print("동치(Adam)", c, v)
print("no align eps", OUT["adam_equivalence_no_align_eps"])
for c, v in ps.items():
    print("PS 동치", c, v)
for k, v in eff.items():
    print("상수 효과", k, v)
for k, v in na.items():
    print("none-full", k, v)
for k, v in OUT["lr_drift"].items():
    print("LR 이동", k, v)
print("토큰/파라미터", OUT["tokens_per_param"])
print("SGD muP 반복 차이", rep, "PS 동일 셀", same)
print("C3 동치: 1 log2 이내", OUT["c3_within_1_log2"], "/", OUT["c3_n"])
for r in c3chk:
    print(r)
