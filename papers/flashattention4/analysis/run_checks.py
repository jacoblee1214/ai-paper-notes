"""03_analysis.md의 숫자를 만든다. 결과는 results.json. CPU, 수 초, 메모리 수백 MB 이하.

  1. roofline: 논문 Table 1, Table 3 재현, 머리 차원·하드웨어별 병목, 혼용 비율의 균형점(가정 포함)
  2. exp2 다항식: [0, 1) 위 2^22점 균일 격자(결정적)에서 차수 1-5의 상대 오차, bf16/fp16 반올림 뒤 일치율, minimax 대조
  3. 조건부 재스케일: 무작위 텐서 한 번(배치 4, 길이 512, 차원 128)에서 tau별 재스케일 횟수, 지수 상한, 오차
  4. 논문 Fig. 4-6의 TFLOPs(그림 숫자 레이블을 눈으로 옮김)를 roofline 상한과 비교

실행: python3 run_checks.py   (메모리 한도를 걸려면 tools/memguard.sh 1024 로 감싼다)
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

import minimal_impl as mi

OUT = Path(__file__).with_name("results.json")
res = {}

# ---------------------------------------------------------------- 1. roofline
rf = {}
t1 = {}
for (M, N, d) in [(128, 128, 128), (256, 128, 128)]:
    t1[f"{M}x{N}x{d}"] = mi.roofline_forward(M, N, d)
rf["table1_reproduced"] = t1
assert t1["128x128x128"] == dict(mma=1024.0, smem=768.0, exp=1024.0)
assert t1["256x128x128"] == dict(mma=2048.0, smem=1536.0, exp=2048.0)
b1 = mi.roofline_backward(128, 128, 128)
b2 = mi.roofline_backward(128, 128, 128, two_cta=True)
rf["table3_reproduced"] = {"1cta": b1, "2cta": b2}
assert (b1["mma"], b1["smem"], b1["exp"]) == (2560.0, 3328.0, 1024.0)
rf["backward_smem_over_mma"] = {"1cta": b1["smem"] / b1["mma"], "2cta": b2["smem"] / b2["mma"]}
rf["backward_util_ceiling"] = {"1cta": b1["mma"] / b1["smem"], "2cta": b2["mma"] / b2["smem"]}

# 순전파: 머리 차원과 하드웨어별 (타일 M=256, N=128; 병목은 max)
fwd = []
for hw_name, hw in [("H100", mi.H100), ("B200", mi.B200), ("B300", mi.B300)]:
    for d in (64, 128, 192, 256):
        r = mi.roofline_forward(256, 128, d, hw)
        smem_note = hw_name != "H100"        # SMEM 식은 Blackwell 128x128 MMA 타일 모형이라 H100에는 쓰지 않는다
        cand = {"mma": r["mma"], "exp": r["exp"]}
        if smem_note:
            cand["smem"] = r["smem"]
        bottleneck = max(cand, key=cand.get)
        fwd.append(dict(hw=hw_name, d=d, **r, bottleneck=bottleneck,
                        exp_over_mma=r["exp"] / r["mma"], mma_util_ceiling_if_exp_only=min(1.0, r["mma"] / r["exp"])))
rf["forward_grid_M256_N128"] = fwd
# 닫힌 식: exp/mma = F / (64 d) (F = tensor core FLOPs/clk/SM, MUFU 16/clk)
cf = []
for r in fwd:
    F = {"H100": 4096, "B200": 8192, "B300": 8192}[r["hw"]]
    mufu = 32 if r["hw"] == "B300" else 16
    pred = F / (4 * r["d"] * mufu)           # (MN/mufu)/(4MNd/F)
    cf.append(abs(pred - r["exp_over_mma"]) < 1e-12)
rf["exp_over_mma_closed_form"] = {"formula": "T_exp/T_MMA = F/(4 d mufu)", "all_match": all(cf)}

# 논문 서론의 "25-60%" 주장 확인: 순전파에서 어떤 자원이 MMA를 얼마나 넘나
over = []
for d in (64, 128):
    for M in (128, 256):
        r = mi.roofline_forward(M, 128, d)
        over.append(dict(M=M, d=d, smem_over_mma=r["smem"] / r["mma"] - 1, exp_over_mma=r["exp"] / r["mma"] - 1))
rf["forward_excess_over_mma"] = over

# 혼용 비율 f의 균형점 (가정 포함): MUFU 시간 (1-f)/16 = FP32 파이프 시간 (b + c f)/128 per element
# b: 에뮬레이션 없는 원소당 FP32 연산 수(fmax, 스케일 FMA, 합 덧셈, 변환), c: 원소당 추가 연산 수. FP32 128개/clk/SM은 논문 밖 사양.
bal = []
for b in (2, 4, 6):
    for c in (6, 10, 14):
        bal.append(dict(b=b, c=c, f_star=(8 - b) / (8 + c)))
rf["emulation_fraction_balance"] = bal
rf["emulation_fraction_balance_note"] = "f* = (8-b)/(8+c). b,c와 FP32 128/clk/SM은 우리 가정(논문에 없음). 중심 b=4, c=10 -> 0.222"

# 공식 코드의 혼용 비율 (n=128 원소 행)
fr = {}
for name, (freq, start) in {"fwd_hd128_causal_1cta(16,1)": (16, 1), "fwd_hd128_noncausal_2cta(10,1)": (10, 1),
                            "fp8_causal(8,1)": (8, 1), "hd192_2cta(16,0)": (16, 0), "hd192_causal(32,1)": (32, 1),
                            "hd256(14,0)": (14, 0)}.items():
    fr[name] = float(mi.emulation_mask(128, freq, 4, start).mean())
rf["code_effective_emulation_fraction_n128"] = fr
g0 = np.random.default_rng(15)
dS = [g0.standard_normal((256, 128)) for _ in range(2)]
Kt = [g0.standard_normal((128, 64)) for _ in range(2)]
q1, a1 = mi.dq_one_cta(dS, Kt)
q2, a2 = mi.dq_two_cta(dS, Kt)
rf["two_cta_dq"] = dict(max_abs_diff=float(np.abs(q1 - q2).max()), atomic_elems_1cta=a1, atomic_elems_2cta=a2)
res["roofline"] = rf

# ---------------------------------------------------------------- 2. exp2 다항식
NPT = 1 << 22                                   # 4,194,304 (논문 Table 2의 4M과 같은 규모, 이쪽은 균일 격자)
CH = 1 << 18
true_all = {}
poly = {}
for deg in range(1, 6):
    mx32 = 0.0; sum32 = 0.0; mx64 = 0.0; sum64 = 0.0
    mxbf = 0.0; sumbf = 0.0; match_bf = 0; within1_bf = 0; mx16 = 0.0; match16 = 0
    mx_ideal_bf = 0.0; sum_ideal_bf = 0.0
    for c0 in range(0, NPT, CH):
        x = (np.arange(c0, c0 + CH, dtype=np.float64) / NPT)
        x32 = x.astype(np.float32)               # k/2^22는 float32로 정확
        t = np.exp2(x)
        y32 = mi.exp2_poly(x32, deg).astype(np.float64)
        e32 = np.abs(y32 / t - 1)
        # 계수를 float64로 그대로 쓴 순수 근사 오차(반올림 없는 다항식)
        c = mi.POLY_EX2[deg]
        y64 = np.polyval(c[::-1], x)
        e64 = np.abs(y64 / t - 1)
        mx32 = max(mx32, e32.max()); sum32 += e32.sum(); mx64 = max(mx64, e64.max()); sum64 += e64.sum()
        tb = mi.round_bf16(t.astype(np.float32)).astype(np.float64)
        yb = mi.round_bf16(y32.astype(np.float32)).astype(np.float64)
        eb = np.abs(yb / t - 1)
        mxbf = max(mxbf, eb.max()); sumbf += eb.sum()
        ei = np.abs(tb / t - 1); mx_ideal_bf = max(mx_ideal_bf, ei.max()); sum_ideal_bf += ei.sum()
        match_bf += int((yb == tb).sum())
        # bf16 ulp 거리: 값이 [1,2)에 있어 간격 2^-7 (정수부 분리 전의 소수부 구간)
        within1_bf += int((np.abs(yb - tb) <= 2.0 ** -7 + 1e-12).sum())
        t16 = mi.round_fp16(t.astype(np.float32)).astype(np.float64)
        y16 = mi.round_fp16(y32.astype(np.float32)).astype(np.float64)
        e16 = np.abs(y16 / t - 1); mx16 = max(mx16, e16.max()); match16 += int((y16 == t16).sum())
    poly[deg] = dict(
        fp32_eval_max_rel=mx32, fp32_eval_mean_rel=sum32 / NPT,
        exact_arith_max_rel=mx64, exact_arith_mean_rel=sum64 / NPT,
        bf16_max_rel=mxbf, bf16_mean_rel=sumbf / NPT, ideal_bf16_max_rel=mx_ideal_bf, ideal_bf16_mean_rel=sum_ideal_bf / NPT,
        bf16_exact_match_fraction=match_bf / NPT, bf16_within_1ulp_fraction=within1_bf / NPT,
        fp16_exact_match_fraction=match16 / NPT, fp16_max_rel=mx16)
res["exp2_poly_grid_2p22"] = poly

# minimax 대조: p0 = 1 고정, 상대 오차 최소화(선형계획, 격자 4001점). 차수 1-5.
xs = np.linspace(0, 1, 4001)
mm = {}
for deg in range(1, 6):
    A = []; b = []
    for xi in xs:
        row = np.array([xi ** k for k in range(1, deg + 1)]) / 2.0 ** xi
        r0 = 1.0 / 2.0 ** xi - 1.0
        A.append(list(row) + [-1.0]); b.append(-r0)         # (1+p.x)/2^x - 1 <= t
        A.append(list(-row) + [-1.0]); b.append(r0)         # -( ... ) <= t
    sol = linprog([0.0] * deg + [1.0], A_ub=A, b_ub=b, bounds=[(None, None)] * deg + [(0, None)], method="highs")
    mm[deg] = dict(minimax_max_rel=float(sol.x[-1]), coeffs=[1.0] + [float(v) for v in sol.x[:-1]])
res["exp2_poly_minimax_p0_fixed"] = mm

# 전체 지수 범위 (정수부 포함): x in [-126, 8] 간격 2^-10
xr = np.arange(-126 * 1024, 8 * 1024 + 1, dtype=np.float64) / 1024
y = mi.exp2_poly(xr.astype(np.float32), 3).astype(np.float64)
res["exp2_poly_full_range_deg3"] = dict(range=[-126, 8], max_rel=float(np.abs(y / np.exp2(xr) - 1).max()))
xb = np.arange(-127 * 1024, -126 * 1024, dtype=np.float64) / 1024
yb_ = mi.exp2_poly(xb.astype(np.float32), 3).astype(np.float64)
res["exp2_poly_below_minus126_deg3"] = dict(range=[-127, -126], max_rel=float(np.abs(yb_ / np.exp2(xb) - 1).max()),
                                            max_abs=float(np.abs(yb_ - np.exp2(xb)).max()))

# ---------------------------------------------------------------- 3. 조건부 재스케일 (무작위 텐서 1회)
g = np.random.default_rng(20261207)
B, N, d = 4, 512, 128
Q, K, V = (g.standard_normal((B, N, d)) for _ in range(3))
Ref, lse_ref = mi.reference_attention(Q, K, V)
vmax = float(np.abs(V).max())
resc = {}
T = N // 128
resc["expected_rescales_per_row_tau0_iid"] = float(sum(1.0 / j for j in range(1, T + 1)))     # H_T, 점수가 교환 가능하면
resc["T_blocks"] = T
for scale_name, sc in [("x1", 1.0), ("x50", 50.0)]:
    Qs = Q * sc
    Rf, lf = mi.reference_attention(Qs, K, V)
    rows = {}
    for tau in (0, 2, 4, 8, 12):
        O, lse, st = mi.flash4_forward(Qs, K, V, block_n=128, tau=tau)
        rows[str(tau)] = dict(rescales_per_row=st["n_rescale"] / (B * N), max_log2_p=st["max_log2_p"],
                              max_abs_err=float(np.abs(O - Rf).max()), max_lse_err=float(np.abs(lse - lf).max()),
                              bound=mi.hardware_free_bound_fp32(N, T, vmax))
    resc[scale_name] = rows
# 느리게 오르는 점수(램프): 매 블록 최댓값이 tau보다 작게 오름 -> 낡은 최댓값이 쌓이는 최악의 경우
Kr = np.linspace(0, 40, 512)[None, :, None] / mi.LOG2E   # d=1 -> 점수(log2) = 0..40
Qr = np.ones((1, 4, 1)); Vr = g.standard_normal((1, 512, 1))
Rr, lr = mi.reference_attention(Qr, Kr, Vr)
ramp_rows = {}
for tau in (0, 8, 16):
    O, lse, st = mi.flash4_forward(Qr, Kr, Vr, block_n=128, tau=tau)
    ramp_rows[str(tau)] = dict(rescales_per_row=st["n_rescale"] / 4, max_log2_p=st["max_log2_p"], max_abs_err=float(np.abs(O - Rr).max()))
resc["ramp_0_to_40_log2"] = ramp_rows
# fp16 P에서 tau가 너무 크면 포화 (log2 65504 = 15.99). 앞 128개 키는 점수 0, 나머지는 점수 16.9(log2): 2^16.9 > 65504
Kr2 = np.concatenate([np.zeros(128), np.full(384, 16.9)])[None, :, None] / mi.LOG2E
Rr2, _ = mi.reference_attention(Qr, Kr2, Vr)
sat = {}
for tau in (8, 14, 17):
    with np.errstate(all="ignore"):
        O, _, st = mi.flash4_forward(Qr, Kr2, Vr, block_n=128, tau=tau, p_dtype="fp16")
    fin = bool(np.isfinite(O).all())
    sat[str(tau)] = dict(max_log2_p=st["max_log2_p"], finite=fin, max_abs_err=float(np.abs(O - Rr2).max()) if fin else None)
resc["fp16_saturation"] = sat
# 다항식과 혼용의 attention 오차 (이론 한계 2e/(1-e) max|v|)
pa = {}
for mode, kw in [("exact", {}), ("poly3", dict(exp2_mode="poly", poly_degree=3)), ("poly4", dict(exp2_mode="poly", poly_degree=4)),
                 ("mixed3_f16", dict(exp2_mode="mixed", poly_degree=3, emu_freq=16)), ("poly3_bf16P", dict(exp2_mode="poly", poly_degree=3, p_dtype="bf16")),
                 ("exact_bf16P", dict(p_dtype="bf16"))]:
    O, lse, st = mi.flash4_forward(Q, K, V, block_n=128, tau=8, **kw)
    deg = kw.get("poly_degree", None)
    eps = poly[deg]["fp32_eval_max_rel"] if deg else 0.0
    pa[mode] = dict(max_abs_err=float(np.abs(O - Ref).max()), eps_poly=eps,
                    bound_poly=2 * eps / (1 - eps) * vmax if deg else None)
resc["poly_attention_error_tau8"] = pa
res["rescale_random_tensor"] = dict(shape=[B, N, d], seed=20261207, vmax=vmax, **resc)

# ---------------------------------------------------------------- 4. 논문 Fig. 4-6 TFLOPs (그림 레이블을 눈으로 옮김)
L = ["1K", "2K", "4K", "8K", "16K", "32K"]
fig = {   # MLSys proceedings 판의 그림 번호 (arXiv v1과 번호가 다르다: 이쪽 Fig. 5 = 역전파, Fig. 6 = (192,128))
    "fig4_fwd_noncausal_d128": dict(FA4=[1355, 1468, 1532, 1579, 1601, 1613], cuDNN913=[1157, 1328, 1413, 1460, 1488, 1517],
                                    cuDNN919=[1346, 1474, 1552, 1585, 1609, 1613], Triton=[507, 594, 648, 676, 695, 703], FA2=[383, 406, 420, 427, 430, 432]),
    "fig4_fwd_causal_d128": dict(FA4=[744, 1053, 1279, 1426, 1526, 1576], cuDNN913=[717, 929, 1076, 1168, 1285, 1266],
                                 cuDNN919=[822, 1103, 1295, 1430, 1509, 1540], Triton=[351, 455, 546, 609, 647, 670], FA2=[292, 343, 375, 395, 404, 408]),
    "fig6_fwd_causal_d192_128": dict(FA4=[812, 1121, 1357, 1506, 1600, 1654], cuDNN913=[769, 999, 1167, 1276, 1375, 1382], cuDNN919=[860, 1133, 1311, 1415, 1515, 1563]),
    "fig5_bwd_noncausal_d128": dict(FA4=[936, 1166, 1331, 1430, 1457, 1412], cuDNN913=[857, 1016, 1116, 1171, 1212, 1107],
                                    cuDNN919=[928, 1108, 1231, 1300, 1280, 1274], FA2=[295, 333, 357, 374, 381, 386]),
    "fig5_bwd_causal_d128": dict(FA4=[614, 887, 1102, 1284, 1402, 1446], cuDNN913=[543, 732, 893, 1008, 1085, 1142],
                                 cuDNN919=[651, 894, 1090, 1218, 1293, 1337], FA2=[208, 252, 295, 323, 341, 355]),
}
PEAK_PAPER = 2250.0
PEAK_FORMULA = 8192 * 148 * 1.85e9 / 1e12 * 1.0   # TFLOPs/s
fo = {"peak_paper_TFLOPs": PEAK_PAPER, "peak_8192x148x1.85GHz_TFLOPs": PEAK_FORMULA}
for k, v in fig.items():
    o = {}
    for ref in ("cuDNN913", "cuDNN919", "Triton", "FA2"):
        if ref in v:
            r = [a / b for a, b in zip(v["FA4"], v[ref])]
            o[f"FA4_over_{ref}"] = dict(min=min(r), max=max(r), per_length=[round(x, 3) for x in r])
    o["FA4_util_of_2250_max"] = max(v["FA4"]) / PEAK_PAPER
    fo[k] = o
fo["claims"] = dict(abstract_max_over_cudnn913="1.3", abstract_max_over_triton="2.7", util_71pct=1613 / PEAK_PAPER)
# 상한 비교: 역전파 천장
fo["bwd_best_FA4_over_ceilings"] = dict(best=1457, util=1457 / PEAK_PAPER, of_1cta_ceiling=1457 / (PEAK_PAPER * rf["backward_util_ceiling"]["1cta"]),
                                        of_2cta_ceiling=1457 / (PEAK_PAPER * rf["backward_util_ceiling"]["2cta"]))
# 시간 환산: N=32k, 머리 16개, d=128
fl = 4 * 32768 ** 2 * 128 * 16
fo["fwd_32k_noncausal_ms_at_1613"] = fl / (1613e12) * 1e3
fo["fwd_flops_formula_32k"] = fl
res["paper_figures_vs_roofline"] = fo

# ---------------------------------------------------------------- 5. 부록 B 소거 표 (proceedings 판 Tables 5-12), seqlen 2k..32k, d=128, 16 heads
abl = {
    "default_noncausal": [1379.2, 1466.0, 1507.5, 1561.0, 1563.7], "default_causal": [1033.3, 1260.6, 1401.0, 1496.4, 1544.6],
    "qstage1_noncausal": [993.5, 1019.8, 1035.1, 1038.8, 1013.2], "qstage1_causal": [677.1, 812.8, 908.2, 960.9, 989.3],
    "no_e2e_noncausal": [1333.8, 1400.2, 1428.9, 1447.4, 1360.7], "no_e2e_causal": [1022.6, 1240.7, 1380.9, 1461.7, 1501.4],
    "always_rescale_noncausal": [1290.0, 1336.9, 1351.6, 1366.2, 1288.0], "always_rescale_causal": [964.4, 1154.4, 1272.7, 1313.3, 1372.0],
}
fig4 = {"noncausal": fig["fig4_fwd_noncausal_d128"]["FA4"][1:], "causal": fig["fig4_fwd_causal_d128"]["FA4"][1:]}
ab = {}
for cz in ("noncausal", "causal"):
    d0 = abl["default_" + cz]
    ab[cz] = dict(
        default_over_qstage1=[round(a / b, 3) for a, b in zip(d0, abl["qstage1_" + cz])],
        default_over_no_e2e=[round(a / b, 3) for a, b in zip(d0, abl["no_e2e_" + cz])],
        default_over_always_rescale=[round(a / b, 3) for a, b in zip(d0, abl["always_rescale_" + cz])],
        ablation_default_over_fig4_FA4=[round(a / b, 3) for a, b in zip(d0, fig4[cz])],
        default_util_of_2250=[round(a / PEAK_PAPER, 3) for a in d0])
res["appendixB_ablation_ratios"] = dict(tables=abl, **ab)

# 워프 단위(32행) 동기 재스케일: 같은 무작위 텐서에서 행당 재스케일 횟수 (T=4 블록)
grp = {}
for scale_name, sc in [("x1", 1.0), ("x50", 50.0)]:
    rows = {}
    for tau in (0, 2, 4, 8):
        o1 = mi.flash4_forward(Q * sc, K, V, 128, tau, rescale_group=1)[2]["n_rescale"] / (B * N)
        o32 = mi.flash4_forward(Q * sc, K, V, 128, tau, rescale_group=32)[2]["n_rescale"] / (B * N)
        rows[str(tau)] = dict(per_row_group1=o1, per_row_group32=o32)
    grp[scale_name] = rows
res["rescale_group32_random_tensor"] = grp

OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
print("wrote", OUT)
print(json.dumps({k: res[k] for k in ("roofline",)}, ensure_ascii=False, default=float)[:1500])
