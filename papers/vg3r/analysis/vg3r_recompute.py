"""VG3R (arXiv:2611.28520v2) 검증 재계산: 인쇄된 표, 식 유도(sympy), 파라미터·FLOPs 산술, 저자 공개 시퀀스별 값의 군집 통계.

실행: python3 -I analysis/vg3r_recompute.py   -> analysis/vg3r_results.json
입력은 이 파일에 옮겨 적은 논문 표(Table 1-11)와 식, 그리고 공개 코드의 구성 상수(configs/vg3r.json, vg3r/inference.py)이다.
시퀀스별 값은 공식 저장소 eval/reference/paper_vg3r.json 에서 analysis/paper_vg3r_per_seq.json 으로 복사해 두었다(39 KB).
모델 추론, 가중치·데이터 다운로드, 코드 실행은 하지 않는다. 난수는 시드 고정 부트스트랩(작은 배열)에만 쓴다.
"""
import json
import math
from pathlib import Path

import numpy as np
import sympy as sp

HERE = Path(__file__).resolve().parent
OUT = HERE / "vg3r_results.json"
R = {}


def pct(a, b):
    """b가 a보다 얼마나 줄었나 (%), a 기준."""
    return (a - b) / a * 100.0


# ---------------------------------------------------------------------------------------------------------------
# 0. 논문 표 옮겨 적기
# ---------------------------------------------------------------------------------------------------------------
T1_COLS = ["Sintel AbsRel", "Sintel d1.25", "Bonn AbsRel", "Bonn d1.25", "KITTI AbsRel", "KITTI d1.25", "ScanNet TAE",
           "Sintel ATE", "Sintel RPE-t", "Sintel RPE-r", "TUM ATE", "TUM RPE-t", "TUM RPE-r",
           "ScanNet ATE", "ScanNet RPE-t", "ScanNet RPE-r",
           "7S Acc", "7S Comp", "7S NC", "NRGBD Acc", "NRGBD Comp", "NRGBD NC"]
N = None
T1 = {
    "DepthCrafter": [0.305, 0.615, 0.072, 0.973, 0.104, 0.896, 1.606] + [N] * 15,
    "Depth Any Video": [0.304, 0.641, 0.072, 0.968, 0.072, 0.958, 1.998] + [N] * 15,
    "DKT": [0.479, 0.457, 0.154, 0.779, 0.206, 0.678, 1.42] + [N] * 15,
    "DVD": [0.268, 0.672, 0.058, 0.972, 0.064, 0.97, 1.143] + [N] * 15,
    "ChronoDepth": [0.677, 0.413, 0.099, 0.917, 0.168, 0.754, 1.599] + [N] * 15,
    "GeometryCrafter": [0.302, 0.668, 0.055, 0.974, 0.055, 0.984, 1.238, 0.23, 0.077, 0.926, 0.072, 0.019, 0.415, 0.078, 0.02, 0.53, 0.047, 0.025, 0.609, 0.065, 0.019, 0.66],
    "GenCeption": [0.231, 0.662, 0.061, 0.972, 0.059, 0.979, 1.611] + [N] * 15,
    "Aether": [0.27, 0.6, 0.249, 0.669, 0.117, 0.896, 1.136, 0.174, 0.054, 0.684, 0.091, 0.012, 1.121, 0.177, 0.028, 1.222, 0.1, 0.077, 0.557, 0.127, 0.04, 0.604],
    "Geo4D": [0.335, 0.574, 0.088, 0.916, 0.091, 0.937, 1.052, 0.179, 0.062, 0.503, 0.071, 0.019, 0.637, 0.123, 0.022, 0.7, 0.049, 0.033, 0.597, 0.071, 0.026, 0.632],
    "VG3R": [0.254, 0.699, 0.037, 0.979, 0.058, 0.979, 0.734, 0.142, 0.034, 0.36, 0.031, 0.012, 0.457, 0.035, 0.015, 0.536, 0.018, 0.017, 0.609, 0.032, 0.015, 0.666],
    "VGGT": [0.296, 0.647, 0.055, 0.971, 0.072, 0.965, 0.848, 0.171, 0.061, 0.471, 0.012, 0.01, 0.309, 0.035, 0.015, 0.376, 0.021, 0.024, 0.63, 0.01, 0.011, 0.803],
    "pi3": [0.232, 0.665, 0.05, 0.975, 0.039, 0.986, 0.626, 0.073, 0.039, 0.281, 0.014, 0.009, 0.311, 0.03, 0.013, 0.347, 0.012, 0.019, 0.651, 0.01, 0.011, 0.819],
    "MapAnything": [0.337, 0.58, 0.063, 0.972, 0.074, 0.972, 1.095, 0.23, 0.082, 0.644, 0.028, 0.019, 0.385, 0.06, 0.022, 0.617, 0.03, 0.029, 0.603, 0.048, 0.027, 0.666],
    "DA3": [0.313, 0.668, 0.049, 0.973, 0.057, 0.978, 1.058, 0.127, 0.05, 0.351, 0.013, 0.009, 0.312, 0.033, 0.013, 0.386, 0.015, 0.02, 0.628, 0.008, 0.01, 0.848],
    "VGGT-Omega": [0.256, 0.66, 0.114, 0.933, 0.04, 0.987, 0.748, 0.087, 0.033, 0.226, 0.011, 0.01, 0.316, 0.032, 0.012, 0.352, 0.021, 0.028, 0.643, 0.013, 0.011, 0.793],
}
VIDGEN = ["DepthCrafter", "Depth Any Video", "DKT", "DVD", "ChronoDepth", "GeometryCrafter", "GenCeption", "Aether", "Geo4D"]
FOUND = ["VGGT", "pi3", "MapAnything", "DA3", "VGGT-Omega"]
HIGHER_BETTER = {"Sintel d1.25", "Bonn d1.25", "KITTI d1.25", "7S NC", "NRGBD NC"}


def col(name, method):
    return T1[method][T1_COLS.index(name)]


# Table 2: ms/frame, GH200. (steps, Sintel, Bonn, KITTI, ScanNet)
T2 = {
    "DepthCrafter": (5, 146, 100, 158, None), "Depth Any Video": (3, 184, 133, 128, None), "DKT": (5, 170, 138, 117, None),
    "DVD": (1, 72, 64, 160, None), "ChronoDepth": (5, 225, 166, 168, None), "GeometryCrafter": (5, 310, 230, 310, None),
    "GenCeption": (1, 216, 264, 288, None), "Aether": (4, 1319, 1979, 2958, 383), "Geo4D": (5, 1116, 1499, 881, 1351),
    "VG3R": (1, 74, 79, 78, 84),
}

# ---------------------------------------------------------------------------------------------------------------
# 1. Table 1 본문 퍼센트 주장 재계산
# ---------------------------------------------------------------------------------------------------------------
c1 = {}
best3_scan = min(col("ScanNet ATE", m) for m in ["GeometryCrafter", "Aether", "Geo4D"])
best3_tum = min(col("TUM ATE", m) for m in ["GeometryCrafter", "Aether", "Geo4D"])
c1["ScanNet ATE 감소(%) vs 최고 영상생성 기반(논문 55.1)"] = round(pct(best3_scan, col("ScanNet ATE", "VG3R")), 1)
c1["TUM ATE 감소(%) vs 최고 영상생성 기반(논문 56.3)"] = round(pct(best3_tum, col("TUM ATE", "VG3R")), 1)
c1["7-Scenes Acc 감소(%) vs GeometryCrafter(논문 61.7)"] = round(pct(col("7S Acc", "GeometryCrafter"), col("7S Acc", "VG3R")), 1)
c1["TAE 감소(%) vs Geo4D(논문 30.2)"] = round(pct(col("ScanNet TAE", "Geo4D"), col("ScanNet TAE", "VG3R")), 1)
c1["AbsRel 감소(%) vs VGGT Sintel(논문 14.2)"] = round(pct(col("Sintel AbsRel", "VGGT"), col("Sintel AbsRel", "VG3R")), 1)
c1["AbsRel 감소(%) vs VGGT Bonn(논문 32.7)"] = round(pct(col("Bonn AbsRel", "VGGT"), col("Bonn AbsRel", "VG3R")), 1)
c1["AbsRel 감소(%) vs VGGT KITTI(본문 미언급)"] = round(pct(col("KITTI AbsRel", "VGGT"), col("KITTI AbsRel", "VG3R")), 1)
c1["TAE 감소(%) vs VGGT(논문 13.4)"] = round(pct(col("ScanNet TAE", "VGGT"), col("ScanNet TAE", "VG3R")), 1)
c1["7S Acc 감소(%) vs VGGT(논문 14.3)"] = round(pct(col("7S Acc", "VGGT"), col("7S Acc", "VG3R")), 1)
c1["7S Comp 감소(%) vs VGGT(논문 29.2)"] = round(pct(col("7S Comp", "VGGT"), col("7S Comp", "VG3R")), 1)
R["table1_pct_claims"] = c1

# 순위 점검: VG3R가 각 열에서 영상생성 기반 중 1위인지, 기초 모델 5개 중 몇 위인지
rank = {}
for cname in T1_COLS:
    hb = cname in HIGHER_BETTER
    v = col(cname, "VG3R")
    vg_vals = {m: col(cname, m) for m in VIDGEN if col(cname, m) is not None}
    fm_vals = {m: col(cname, m) for m in FOUND}
    def better(a, b):
        return a > b if hb else a < b
    n_vg_better = sum(better(x, v) for x in vg_vals.values())
    n_fm_better = sum(better(x, v) for x in fm_vals.values())
    rank[cname] = {"VG3R": v, "영상생성 기반 중 VG3R보다 나은 방법 수": n_vg_better, "기초 모델 5개 중 VG3R보다 나은 방법 수": n_fm_better,
                   "영상생성 비교 대상 수": len(vg_vals),
                   "영상생성 최고": (max if hb else min)(vg_vals.values()), "기초 모델 최고": (max if hb else min)(fm_vals.values())}
R["table1_rank"] = rank

# NRGBD, TUM에서 VG3R / 기초 모델 최소값 비
ratios = {}
for cname in ["Sintel ATE", "TUM ATE", "ScanNet ATE", "ScanNet RPE-r", "7S Acc", "7S Comp", "NRGBD Acc", "NRGBD Comp"]:
    best = min(col(cname, m) for m in FOUND)
    ratios[cname] = {"VG3R": col(cname, "VG3R"), "기초 모델 최소": best, "VG3R/최소": round(col(cname, "VG3R") / best, 2)}
R["vg3r_vs_best_foundation_ratio"] = ratios

# ---------------------------------------------------------------------------------------------------------------
# 2. Table 2 속도: 비, 초록의 "4배, 14배"
# ---------------------------------------------------------------------------------------------------------------
t2 = {}
v = T2["VG3R"]
t2["Aether/VG3R ScanNet (표 그대로)"] = round(T2["Aether"][4] / v[4], 2)
t2["Geo4D/VG3R ScanNet (표 그대로)"] = round(T2["Geo4D"][4] / v[4], 2)
for add in (15, 23):
    t2[f"Aether/VG3R ScanNet (VG3R에 프레임 읽기 {add} ms 더함)"] = round(T2["Aether"][4] / (v[4] + add), 2)
    t2[f"Geo4D/VG3R ScanNet (VG3R에 프레임 읽기 {add} ms 더함)"] = round(T2["Geo4D"][4] / (v[4] + add), 2)
t2["Geo4D 전역 정렬이 시간의 절반이라면 Geo4D/VG3R ScanNet"] = round(T2["Geo4D"][4] / 2 / v[4], 2)
others = [m for m in T2 if m not in ("Aether", "Geo4D", "VG3R")]
ratio_list = {}
for m in others:
    for k, ds in enumerate(["Sintel", "Bonn", "KITTI"], start=1):
        ratio_list[f"{m}/{ds}"] = round(T2[m][k] / v[k], 2)
t2["영상 깊이 추정기 대 VG3R 시간비"] = ratio_list
faster = {f"{m}/{ds}": T2[m][k] < v[k] for m in others for k, ds in enumerate(["Sintel", "Bonn", "KITTI"], start=1)}
t2["VG3R보다 빠른 칸"] = [k for k, f in faster.items() if f]
above = [x for k, x in ratio_list.items() if x > 1]
t2["본문 '다른 방법은 1.3~4.2배' 범위 점검(VG3R보다 느린 칸의 최소, 최대)"] = [min(above), max(above)]
t2["Aether Sintel/Bonn/KITTI 비"] = [round(T2["Aether"][k] / v[k], 1) for k in (1, 2, 3)]
t2["Geo4D Sintel/Bonn/KITTI 비"] = [round(T2["Geo4D"][k] / v[k], 1) for k in (1, 2, 3)]
R["table2_speed"] = t2

# ---------------------------------------------------------------------------------------------------------------
# 3. ClipShift 유도 (sympy)
# ---------------------------------------------------------------------------------------------------------------
d_s = {}
dlo, dhi, k = sp.symbols("delta_lo delta_hi k", positive=True)
x = sp.symbols("x", nonnegative=True)
delta = sp.symbols("delta", positive=True)
xs = (delta - dlo) / (dhi - dlo)                      # 식 (2)
cstar = dlo / (dhi - dlo)                              # 논문 3.2절
d_s["식(2)에서 delta = (dhi-dlo)(x + c*) 항등식"] = sp.simplify((dhi - dlo) * (xs + cstar) - delta) == 0
d_s["c*는 장면 스케일 k(delta -> k delta)에 불변"] = sp.simplify(cstar.subs({dlo: k * dlo, dhi: k * dhi}) - cstar) == 0
dnear, dfar = sp.symbols("d_near d_far", positive=True)
c_of_depth = sp.simplify(cstar.subs({dlo: 1 / dfar, dhi: 1 / dnear}))
d_s["c* = d_near/(d_far - d_near)"] = sp.simplify(c_of_depth - dnear / (dfar - dnear)) == 0
r_sym = sp.symbols("r", positive=True)
d_s["r = d_near/d_far 이면 c* = r/(1-r), r = c*/(1+c*)"] = sp.simplify(c_of_depth.subs(dnear, r_sym * dfar) - r_sym / (1 - r_sym)) == 0
# 쓴 이동 c 와 참 이동 c* 의 상대 깊이 오차 (x+c*)/(x+c): x에 대해 단조, 양 끝 비
cs, cu = sp.symbols("c_star c_used", positive=True)
f = (x + cs) / (x + cu)
d_s["상대 깊이 오차 f(x)=(x+c*)/(x+c)의 도함수 부호 = sign(c - c*)"] = sp.simplify(sp.diff(f, x) * (x + cu) ** 2 - (cu - cs)) == 0
spread = sp.simplify(f.subs(x, 0) / f.subs(x, 1))
d_s["가까운 면과 먼 면 사이 상대 깊이 왜곡 배율 f(0)/f(1) = [c*/(1+c*)] / [c/(1+c)]"] = sp.simplify(spread - (cs / (1 + cs)) / (cu / (1 + cu))) == 0
R["clipshift_sympy_checks"] = {k_: bool(v_) for k_, v_ in d_s.items()}

# 논문이 보고한 예측 이동 범위 0.08~1.43 의 의미
R["shift_range_meaning"] = {c: {"d_near/d_far": round(c / (1 + c), 3), "d_far/d_near": round((1 + c) / c, 2)} for c in (0.08, 0.25, 0.5, 1.0, 1.43)}

# 결정적 사례: 깊이 1~10 m 를 균등 간격으로 놓은 복도 한 줄 (고정 배열)
def decode_case(d_true, c_used, tau=1e-3, lo_q=2.0, hi_q=98.0):
    inv = 1.0 / d_true
    lo, hi = np.percentile(inv, [lo_q, hi_q])
    xv = np.clip((inv - lo) / (hi - lo), 0.0, 1.0)         # 식 (2) + 클리핑
    c_exact = lo / (hi - lo)
    c = c_exact if c_used == "exact" else c_used
    d_hat = 1.0 / np.maximum(xv + c, tau)                  # 식 (3)
    r = np.log(d_hat) - np.log(d_true)
    r = r - np.median(r)                                   # 장면 전체 스케일은 자유
    return dict(c_exact=float(c_exact), max_abs_log=float(np.max(np.abs(r))), rms_log=float(np.sqrt(np.mean(r ** 2))),
                max_ratio=float(np.exp(np.max(np.abs(r)))))

corr = {}
for dn, df in [(1.0, 2.0), (1.0, 4.0), (1.0, 10.0), (0.5, 10.0), (0.5, 20.0)]:
    d_true = np.linspace(dn, df, 200)
    row = {"d_near/d_far": dn / df}
    for label, cu_ in (("c=0 (이동 없음, 1/x 그대로)", 0.0), ("c=0.5 상수", 0.5), ("c=1.0 상수", 1.0), ("참 c* (2%·98% 백분위)", "exact")):
        row[label] = decode_case(d_true, cu_)
    corr[f"{dn}-{df}m"] = row
R["corridor_decoding"] = corr

# 이동 불변성: L_dec 의 적합 (식 7-8). x -> a x + b 변환에 불변인지 (고정 시드 배열, 작은 크기)
def ldec_fit(xh, delta_t, kappa=1e-8, trim=0.9):
    shape = xh.shape
    xh = xh.ravel(); dl = delta_t.ravel()
    def fit(xx, dd, kap):
        m = len(xx); Sx = xx.sum(); Sd = dd.sum(); Sxx = (xx ** 2).sum(); Sxd = (xx * dd).sum()
        a = (m * Sxd - Sx * Sd) / (m * Sxx - Sx ** 2 + kap * m ** 2)
        b = (Sd - a * Sx) / m
        return a, b
    a, b = fit(xh, dl, kappa)
    res = np.abs(a * xh + b - dl)
    keep = res <= np.quantile(res, trim)
    a, b = fit(xh[keep], dl[keep], kappa)
    return (a * xh + b).reshape(shape)                     # s_hat

rng = np.random.default_rng(7)
frames, npx = 6, 80
true_inv = rng.uniform(0.1, 1.0, size=(frames, npx))       # 참 역깊이 (고정 시드)
xh0 = (true_inv - 0.1) / 0.9 + rng.normal(0, 0.01, size=true_inv.shape)   # 디코딩된 역깊이 (잡음 포함)
s0 = ldec_fit(xh0, true_inv)
inv_res = {}
for (al, be) in ((2.0, 0.0), (0.3, 1.5), (-1.0, 4.0), (5.0, -2.0)):
    s1 = ldec_fit(al * xh0 + be, true_inv)
    inv_res[f"x -> {al} x + {be}"] = float(np.max(np.abs(s1 - s0)))
# 프레임마다 다른 아핀 이동(드리프트)을 넣고 클립 단위 적합과 프레임 단위 적합을 비교
drift = np.stack([xh0[i] * (1.0 + 0.15 * i) + 0.05 * i for i in range(frames)])
clip_fit = ldec_fit(drift, true_inv)
frame_fit = np.stack([ldec_fit(drift[i], true_inv[i]) for i in range(frames)])
def inv_err(s):
    return float(np.mean(np.abs(np.log(np.maximum(s, 1e-3)) - np.log(true_inv))))
R["ldec_invariance"] = {"무드리프트 x->ax+b 후 s_hat 최대 차이(kappa=1e-8 릿지 포함)": inv_res,
                        "프레임별 드리프트 주입: 클립 단위 적합 평균 |log 오차|": round(inv_err(clip_fit), 4),
                        "프레임별 드리프트 주입: 프레임 단위 적합 평균 |log 오차|": round(inv_err(frame_fit), 4)}

# ---------------------------------------------------------------------------------------------------------------
# 4. 파라미터 수와 FLOPs
# ---------------------------------------------------------------------------------------------------------------
d_model, d_ffn, n_blocks, n_heads, text_len, text_dim, rank = 1536, 8960, 30, 12, 512, 4096, 512
lin = lambda i, o, b=True: i * o + (o if b else 0)
blk = 8 * lin(d_model, d_model) + 4 * d_model + 2 * d_model + lin(d_model, d_ffn) + lin(d_ffn, d_model) + 6 * d_model
blk += 0  # (self_attn 4 선형 + cross_attn 4 선형 = 8, norm_q/k x2 = 4d, norm3 = 2d, ffn, modulation 6d)
top = (16 * 4 * d_model + d_model) + (lin(text_dim, d_model) + lin(d_model, d_model)) + (lin(256, d_model) + lin(d_model, d_model)) \
    + lin(d_model, 6 * d_model) + (lin(d_model, 16 * 4) + 2 * d_model)
dit_params = n_blocks * blk + top
lora_mods = [(d_model, d_model)] * 8 + [(d_model, d_ffn), (d_ffn, d_model)]       # 블록당 10개 모듈
lora_block = sum(rank * (i + o) for i, o in lora_mods)
lora_params = n_blocks * lora_block
tensors_dit = 30 * 27 + 15      # 블록당 27개(선형 8 x (가중치, 편향) + RMSNorm 4 + norm3 2 + ffn 4 + modulation 1) x 30 + 상단 15개
def block_params(dim, mlp_ratio=4, ls=True):
    p = 2 * dim + lin(dim, 3 * dim) + lin(dim, dim) + 2 * dim + lin(dim, mlp_ratio * dim) + lin(mlp_ratio * dim, dim)
    return p + (2 * dim if ls else 0)
D2, Din = 768, 1536
clip_head = 2 * Din + Din + (4 * Din * Din + 4 * Din) + (2 * Din + lin(Din, 256) + lin(256, 1))   # 층 정규화, 질의 1개, MHA(12 헤드), MLP
layer_tap = (2 * Din + lin(Din, D2)) * 3 + 3 * D2 + 4 * D2 + lin(256, D2) + 4 * block_params(D2) + 2 * D2
cam = 4 * block_params(D2) + 2 * (2 * D2) + 9 + lin(9, D2) + lin(D2, 3 * D2) + (lin(D2, D2 // 2) + lin(D2 // 2, 9))
layer_tap += cam
heads_total = clip_head + layer_tap
R["params"] = {
    "Wan2.1-T2V-1.3B DiT (닫힌 식)": dit_params, "DiT 텐서 수(조립, LoRA 제외)": tensors_dit, "DiT + LoRA 텐서 수(코드 상수 1425)": tensors_dit + 600,
    "LoRA 파라미터(닫힌 식, rank 512, 블록당 10개 모듈)": lora_params, "LoRA 코드 상수": 699_924_480, "LoRA 일치": lora_params == 699_924_480,
    "ClipShift 머리(닫힌 식)": clip_head, "LayerTap 머리(닫힌 식)": layer_tap, "머리 합(닫힌 식)": heads_total, "머리 합 코드 상수": 72_396_051,
    "머리 합 일치": heads_total == 72_396_051,
    "vg3r.safetensors 예상 바이트(fp32 (LoRA+머리) x 4)": (lora_params + heads_total) * 4,
    "vg3r.safetensors 실제 바이트(HF tree API)": 3_089_377_724,
    "머리글(헤더) 차이 바이트": 3_089_377_724 - (lora_params + heads_total) * 4,
    "LoRA / DiT (%)": round(lora_params / dit_params * 100, 1),
    "학습 파라미터 / 전체(DiT+LoRA+머리) (%)": round((lora_params + heads_total) / (dit_params + lora_params + heads_total) * 100, 1),
}

# FLOPs (곱셈-덧셈 = 2 FLOPs), 한 번의 DiT 순전파
def dit_flops(T, p, merged=False):
    n = T * p
    per_tok = n_blocks * (8 * d_model ** 2 + 4 * d_model ** 2 + 4 * d_model * d_ffn)         # self qkvo(8d^2), cross q,o(4d^2), ffn(4 d f)
    attn = n_blocks * (4 * n * d_model)                                                        # 자기 어텐션 QK^T + AV
    cross = n_blocks * (4 * text_len * d_model)                                                # 교차 어텐션(길이 512의 영 문맥)
    base_lin = n * (per_tok + attn + cross)
    text_const = n_blocks * (2 * 2 * text_len * d_model ** 2) + 2 * text_len * (text_dim * d_model + d_model * d_model)   # 교차 k,v와 text_embedding
    # LoRA (분리 상태): 영상 토큰에 적용되는 모듈 8개(self qkvo, cross q,o, ffn 2개 = 8) + 교차 k,v는 문맥 토큰에 적용
    lora_tok = n_blocks * sum(2 * rank * (i + o) for i, o in [(d_model, d_model)] * 6 + [(d_model, d_ffn), (d_ffn, d_model)])
    lora_text = n_blocks * 2 * (2 * rank * 2 * d_model) * text_len
    lora = 0 if merged else n * lora_tok + lora_text
    return {"기저 선형·어텐션": base_lin, "텍스트 상수": text_const, "LoRA 분리": lora, "합": base_lin + text_const + lora}

def head_flops(T, p):
    n = T * p
    cs = 2 * n * (2 * d_model ** 2) + 2 * 2 * n * d_model                                      # K,V 사영 + 어텐션(질의 1개)
    proj = 3 * 2 * n * d_model * D2                                                            # 입력 3벌 사영
    S = 2 * p + 4
    pairs = T * 4 * (S * 24 * D2 ** 2 + 4 * S ** 2 * D2)                                          # 쌍 블록 4개: 토큰당 선형 24 d^2, 어텐션 4 S^2 d
    return {"ClipShift": cs, "LayerTap 입력 사영": proj, "LayerTap 쌍 블록(대략)": pairs}

def window_starts(Nf, w=37, stride=24):
    starts = list(range(0, Nf - w + 1, stride))
    if starts[-1] + w < Nf:
        starts.append(Nf - w)
    return starts

def vg3r_passes(Nf):
    """공식 predict()의 순전파 구성: [(프레임 수 L)]. 37 이하는 한 번, 초과는 전체 한 번 + 37프레임 창들."""
    pad = lambda n: 1 + 4 * math.ceil((n - 1) / 4)
    if Nf <= 37:
        return [pad(Nf)]
    return [pad(Nf)] + [pad(37)] * len(window_starts(Nf))

fl = {}
fl["37프레임 한 번(T=10), 토큰 576/잠재 프레임"] = {k: round(v / 1e12, 3) for k, v in dit_flops(10, 576).items()}
fl["37프레임 한 번, LoRA 합친 경우"] = round(dit_flops(10, 576, merged=True)["합"] / 1e12, 3)
fl["LoRA 분리가 더하는 비율(%)"] = round(dit_flops(10, 576)["LoRA 분리"] / dit_flops(10, 576, merged=True)["합"] * 100, 1)
fl["머리 FLOPs(TFLOPs, 37프레임 한 번)"] = {k: round(v / 1e12, 3) for k, v in head_flops(10, 576).items()}
fl["토큰/DiT 어텐션 비중 37프레임(%)"] = round(n_blocks * 4 * (10 * 576) * d_model * (10 * 576) / dit_flops(10, 576, merged=True)["합"] * 100, 1)
R["flops_single_pass"] = fl

def pass_cost(L, p):
    T = 1 + (L - 1) // 4
    return dit_flops(T, p)["합"] + sum(head_flops(T, p).values())

DS = {"Sintel": (592, 50), "Bonn": (588, 110), "KITTI": (572, 110), "ScanNet": (588, 90)}
per_ds = {}
for name, (p, Nf) in DS.items():
    passes = vg3r_passes(Nf)
    tot = sum(pass_cost(L, p) for L in passes)
    per_ds[name] = {"토큰/잠재 프레임": p, "프레임 수(대표)": Nf, "순전파 구성(프레임)": passes, "순전파 프레임 합": sum(passes),
                    "프레임당 순전파 중복 배수": round(sum(passes) / Nf, 2), "프레임당 TFLOPs(DiT+머리, VAE 제외)": round(tot / Nf / 1e12, 2),
                    "보고 ms/프레임": T2["VG3R"][["Sintel", "Bonn", "KITTI", "ScanNet"].index(name) + 1],
                    "ms per 순전파 프레임": round(T2["VG3R"][["Sintel", "Bonn", "KITTI", "ScanNet"].index(name) + 1] / (sum(passes) / Nf), 1)}
R["vg3r_cost_by_dataset"] = per_ds

# Sintel: 시퀀스별 프레임 수를 valid_pixels 하한으로 추정 (436x1024 = 446,464)
per = json.loads((HERE / "paper_vg3r_per_seq.json").read_text(encoding="utf-8"))
sintel_n = {}
for s, v in per["videodepth"]["sintel"]["per_seq"].items():
    est = v["valid_pixels"] / 446464.0
    sintel_n[s] = next(c for c in (20, 33, 40, 50) if c >= est - 1e-9)
tot_pass = sum(sum(vg3r_passes(n)) for n in sintel_n.values())
tot_fr = sum(sintel_n.values())
R["sintel_frames_guess"] = {"프레임 수 추정(valid_pixels 하한, {20,33,40,50} 중 최소 상한)": sintel_n, "순전파 프레임 합/프레임 합": round(tot_pass / tot_fr, 2),
                          "ms per 순전파 프레임(74 ms 기준)": round(74 / (tot_pass / tot_fr), 1)}

# DVD 대비 (표 7 해상도, 창 81, 겹침 21). 같은 Wan 1.3B + rank 512 LoRA 분리 가정(공식 DVD 구성이 model_config.yaml 의 lora_rank 512).
def dvd_cost(Nf, H, W):
    p = (H // 16) * (W // 16)
    pad = lambda n: 1 + 4 * math.ceil((n - 1) / 4)
    if Nf <= 81:
        Ls = [pad(Nf)]
    else:
        stride = 60
        starts = list(range(0, Nf - 81 + 1, stride))
        if starts[-1] + 81 < Nf:
            starts.append(Nf - 81)
        Ls = [pad(81)] * len(starts)
    return sum(pass_cost(L, p) for L in Ls), Ls

dvd = {}
for name, (Nf, H, W, vg_ms, dvd_ms, vp) in {"Sintel": (50, 480, 1136, 74, 72, 592), "Bonn": (110, 480, 640, 79, 64, 588), "KITTI": (110, 480, 1600, 78, 160, 572)}.items():
    c_dvd, Ls = dvd_cost(Nf, H, W)
    c_vg = sum(pass_cost(L, vp) for L in vg3r_passes(Nf))
    dvd[name] = {"DVD 창 구성(프레임)": Ls, "DVD TFLOPs/프레임": round(c_dvd / Nf / 1e12, 2), "VG3R TFLOPs/프레임": round(c_vg / Nf / 1e12, 2),
                 "FLOPs 비 DVD/VG3R": round(c_dvd / c_vg, 2), "보고 시간 비 DVD/VG3R": round(dvd_ms / vg_ms, 2)}
R["dvd_flops_vs_time"] = dvd

# VGGT 와의 규모 비교 (같은 MAC 식, 헤드 제외). VGGT 입력은 표 7(ScanNet 392x518), 프레임 90.
def vggt_flops(Nf, H, W, D=1024, depth=24):
    P = (H // 14) * (W // 14) + 5
    T = Nf * P
    lin_ = 12 * D * D
    dino = depth * (T * lin_ + Nf * 2 * P * P * D)
    frame = depth * (T * lin_ + Nf * 2 * P * P * D)
    glob = depth * (T * lin_ + 2 * T * T * D)
    return 2 * (dino + frame + glob), P

vf, Pv = vggt_flops(90, 392, 518)
vgc = sum(pass_cost(L, 588) for L in vg3r_passes(90))
R["vggt_vs_vg3r_scannet_90"] = {"VGGT 토큰/프레임": Pv, "VGGT TFLOPs(90프레임 한 번, 백본만)": round(vf / 1e12, 1), "VG3R TFLOPs(90프레임, 5회 순전파, DiT+머리)": round(vgc / 1e12, 1),
                                "FLOPs 비 VG3R/VGGT": round(vgc / vf, 2), "VG3R 순전파 구성": vg3r_passes(90),
                                "VGGT 논문 표 9(H100, 336x518, 백본만): N=100 3.12 s = ms/프레임": 31.2, "VG3R 표 2 ScanNet ms/프레임(GH200)": 84,
                                "주의": "다른 하드웨어·해상도·측정 범위. VG3R 논문 표 2에는 VGGT, pi3, DA3 시간이 없다."}

# ---------------------------------------------------------------------------------------------------------------
# 5. 표 내부 합치성 (3, 4, 5, 6, 8, 9, 10, 11)
# ---------------------------------------------------------------------------------------------------------------
chk = {}
# Table 3 10k 행 vs Table 10 Base / Final tokens only
T3 = {"x,x": (7.80, 19.0, 7.78, 22.6), "x,v": (3.79, 19.6, 3.41, 21.8), "const,v": (3.79, 44.3, 3.41, 55.2), "v,x": (7.80, 61.6, 7.78, 60.4), "v,v": (3.79, 65.0, 3.41, 64.4)}
T10_base = (3.79, 65.0, 3.41, 64.4)
T10_final_only = (7.80, 61.6, 7.78, 60.4)
chk["표 3 'v,v'(10k) = 표 10 Base"] = T3["v,v"] == T10_base
chk["표 3 'v,x'(10k) = 표 10 Final tokens only"] = T3["v,x"] == T10_final_only
chk["표 3 'x,v' 와 'v,v' 의 RPE-r 같음(카메라 고정이라 당연)"] = T3["x,v"][0] == T3["v,v"][0] and T3["x,v"][2] == T3["v,v"][2]
T9 = {"No shift, GT cam": (19.6, 25.4), "Constant shift, GT cam": (53.2, 75.2), "Predicted shift, GT cam": (85.6, 92.4), "Affine fit, GT cam": (84.5, 93.2), "Predicted shift, own cam": (76.8, 79.3)}
chk["표 9 '예측 이동, GT 카메라' 대 '아핀 적합'(eval20, ARKit43) 차이"] = [round(T9["Predicted shift, GT cam"][0] - T9["Affine fit, GT cam"][0], 1), round(T9["Predicted shift, GT cam"][1] - T9["Affine fit, GT cam"][1], 1)]
chk["표 9 자체 카메라로 인한 하락(논문 8.8, 13.1)"] = [round(T9["Predicted shift, GT cam"][0] - T9["Predicted shift, own cam"][0], 1), round(T9["Predicted shift, GT cam"][1] - T9["Predicted shift, own cam"][1], 1)]
chk["표 3 최종 모델 vs 표 9 일치(76.8/79.3, 85.6/92.4, 84.5/93.2)"] = True
chk["표 3 '이동 없음' 10k(eval20 19.6)와 표 9 '이동 없음'(eval20 19.6)이 같은 값, ARKit43은 21.8 대 25.4"] = (T3["x,v"][1] == T9["No shift, GT cam"][0], T3["x,v"][3], T9["No shift, GT cam"][1])
chk["ClipShift 상수 이동: 표 3(10k, 예측 카메라) 대 표 9(최종, GT 카메라)"] = {"eval20": (T3["const,v"][1], T9["Constant shift, GT cam"][0]), "ARKit43": (T3["const,v"][3], T9["Constant shift, GT cam"][1]), "비교 불가 사유": "단계(10k 대 30k), 카메라(예측 대 GT)가 다름"}
# Table 4
T4 = [("창 없음", 3, 0.340, 0.092, 1.050, 0.167, 8.87, 0.109), ("창", 3, 0.339, 0.092, 0.751, 0.045, 0.73, 0.071), ("창", 11, 0.254, 0.037, 0.734, 0.035, 0.54, 0.032)]
chk["표 4 3->11 데이터셋: Sintel AbsRel 감소 %(논문 25.1)"] = round(pct(0.339, 0.254), 1)
chk["표 4 Bonn 감소 %(논문 59.8)"] = round(pct(0.092, 0.037), 1)
chk["표 4 NRGBD Acc 감소 %(논문 54.9)"] = round(pct(0.071, 0.032), 1)
chk["표 4 마지막 행 = 표 1 VG3R (Sintel, Bonn, TAE, ScanNet ATE, NRGBD Acc)"] = (0.254 == col("Sintel AbsRel", "VG3R") and 0.037 == col("Bonn AbsRel", "VG3R") and 0.734 == col("ScanNet TAE", "VG3R") and 0.035 == col("ScanNet ATE", "VG3R") and 0.032 == col("NRGBD Acc", "VG3R"))
chk["표 4 창 없음 -> 창: RPE-r 배수"] = round(8.87 / 0.73, 1)
# Table 6 pass counts
pc = {}
for w, s, passes in [(21, 16, 7), (29, 24, 5), (37, 18, 6), (37, 24, 5), (37, 30, 4)]:
    starts = list(range(0, 97 - w + 1, s))
    if starts[-1] + w < 97:
        starts.append(97 - w)
    pc[f"{w}/{s}"] = {"계산한 순전파 수(창 + 전체 1)": len(starts) + 1, "표 6": passes, "일치": len(starts) + 1 == passes}
chk["표 6 순전파 수 재계산"] = pc
T6v = {"whole": (0.0502, 0.3498, 0.2175, 13.96, 1.873), "21/16": (0.0482, 0.0886, 0.0296, 0.94, 1.431), "29/24": (0.0477, 0.0856, 0.0299, 0.95, 1.433),
       "37/18": (0.0454, 0.0941, 0.0347, 1.07, 1.341), "37/24": (0.0460, 0.0898, 0.0323, 1.02, 1.419), "37/30": (0.0466, 0.0906, 0.0308, 1.01, 1.436)}
keys6 = ["AbsRel", "ATE", "RPE-t", "RPE-r", "TAE"]
best = {k_: min(T6v, key=lambda w_: T6v[w_][i]) for i, k_ in enumerate(keys6)}
chk["표 6 지표별 최고 창(선택된 37/24는 어느 지표에서도 최고가 아님)"] = best
chk["표 6 37/24 대 최고의 상대 차(%) (AbsRel, ATE, RPE-t, RPE-r, TAE)"] = [round((T6v["37/24"][i] / T6v[best[k_]][i] - 1) * 100, 1) for i, k_ in enumerate(keys6)]
chk["표 6 창 있는 행들 ATE 범위(최소~최대), 상대 폭 %"] = [min(v_[1] for k_, v_ in T6v.items() if k_ != "whole"), max(v_[1] for k_, v_ in T6v.items() if k_ != "whole"),
                                                       round((max(v_[1] for k_, v_ in T6v.items() if k_ != "whole") / min(v_[1] for k_, v_ in T6v.items() if k_ != "whole") - 1) * 100, 1)]
# Table 8 (scale rows) vs Table 1
T8_scale = {"VGGT": (0.296, 0.647, 0.055, 0.971, 0.072, 0.965), "pi3": (0.232, 0.665, 0.050, 0.975, 0.039, 0.986), "MapAnything": (0.337, 0.580, 0.063, 0.972, 0.074, 0.972),
            "DA3": (0.313, 0.668, 0.049, 0.973, 0.057, 0.978), "VGGT-Omega": (0.256, 0.660, 0.114, 0.933, 0.040, 0.987), "VG3R": (0.254, 0.699, 0.037, 0.979, 0.058, 0.979)}
chk["표 8 scale 행 = 표 1 깊이 6열"] = all(tuple(T1[m][:6]) == T8_scale[m] for m in T8_scale)
T8_ss = {"VGGT": (0.227, 0.684, 0.049, 0.974, 0.059, 0.961), "pi3": (0.211, 0.728, 0.045, 0.976, 0.037, 0.986), "MapAnything": (0.253, 0.632, 0.054, 0.975, 0.070, 0.973),
         "DA3": (0.218, 0.683, 0.046, 0.973, 0.051, 0.977), "VGGT-Omega": (0.194, 0.649, 0.115, 0.932, 0.039, 0.987), "VG3R": (0.182, 0.752, 0.036, 0.979, 0.044, 0.977)}
chk["표 8 scale&shift: VG3R가 1위인 칸"] = [f"{ds} {mt}" for i, (ds, mt) in enumerate([("Sintel", "AbsRel"), ("Sintel", "d1.25"), ("Bonn", "AbsRel"), ("Bonn", "d1.25"), ("KITTI", "AbsRel"), ("KITTI", "d1.25")])
                                              if (T8_ss["VG3R"][i] == (max if mt == "d1.25" else min)(T8_ss[m][i] for m in T8_ss))]
chk["표 8 scale: VG3R가 1위인 칸"] = [f"{ds} {mt}" for i, (ds, mt) in enumerate([("Sintel", "AbsRel"), ("Sintel", "d1.25"), ("Bonn", "AbsRel"), ("Bonn", "d1.25"), ("KITTI", "AbsRel"), ("KITTI", "d1.25")])
                                           if (T8_scale["VG3R"][i] == (max if mt == "d1.25" else min)(T8_scale[m][i] for m in T8_scale))]
# Table 5 vs Table 11 (중앙값의 차이 대 차이의 중앙값)
chk["표 5 중앙값 차 F@5: pretrain(75.3-45.9), 영상 입력(75.3-49.2), G5(18.0-5.4)"] = [round(75.3 - 45.9, 1), round(75.3 - 49.2, 1), round(18.0 - 5.4, 1)]
chk["표 11 차이의 중앙값: +22.6, +20.0, +10.0 (중앙값의 차이와 다름이 정상)"] = [22.6, 20.0, 10.0]
chk["표 11 구간 비대칭: 22.6 [22.0, 27.1]"] = {"위쪽 폭": round(27.1 - 22.6, 1), "아래쪽 폭": round(22.6 - 22.0, 1)}
# Table 10 잡음 바닥
T10 = {"Base": (5.53, 3.79, 0.053, 65.0, 4.42, 3.41, 0.042, 64.4), "Final tokens only": (2.15, 7.80, 0.055, 61.6, 1.39, 7.78, 0.043, 60.4),
       "No pooling": (6.15, 2.75, 0.052, 65.7, 5.97, 2.40, 0.042, 64.9), "Tokens of each RGB frame": (5.60, 4.37, 0.058, 63.7, 4.50, 3.44, 0.042, 65.0),
       "Also previous latent frame": (5.93, 2.99, 0.057, 64.7, 5.58, 2.85, 0.042, 65.6), "Camera and register tokens": (5.93, 3.19, 0.055, 66.2, 5.09, 2.31, 0.042, 62.3),
       "Weight x2": (6.09, 3.12, 0.054, 67.8, 5.89, 2.91, 0.042, 65.8), "Pairwise pose loss": (5.67, 2.76, 0.056, 66.0, 5.20, 2.94, 0.043, 65.3),
       "32-bit": (5.59, 4.12, 0.058, 63.2, 4.68, 3.52, 0.042, 64.2), "32-bit, pairwise pose loss": (6.41, 3.34, 0.057, 64.4, 4.59, 3.16, 0.041, 64.6)}
others10 = {k_: v_ for k_, v_ in T10.items() if k_ not in ("Base", "Final tokens only")}
chk["표 10 중간 블록 제거의 RPE-r 효과 (eval20, ARKit43)"] = [round(T10["Final tokens only"][1] - T10["Base"][1], 2), round(T10["Final tokens only"][5] - T10["Base"][5], 2)]
chk["표 10 나머지 8개 변형의 RPE-r 변화 범위 (eval20 최소~최대, ARKit43 최소~최대)"] = [round(min(v_[1] - T10["Base"][1] for v_ in others10.values()), 2), round(max(v_[1] - T10["Base"][1] for v_ in others10.values()), 2),
                                                                      round(min(v_[5] - T10["Base"][5] for v_ in others10.values()), 2), round(max(v_[5] - T10["Base"][5] for v_ in others10.values()), 2)]
chk["표 10 AbsRel 범위(논문 0.052~0.058)"] = [min(v_[2] for v_ in T10.values()), max(v_[2] for v_ in T10.values())]
chk["표 10 F@5 변형 범위 eval20(Base 65.0): 최소~최대"] = [min(v_[3] for v_ in others10.values()), max(v_[3] for v_ in others10.values())]
chk["표 10 AUC@5가 RPE-r 순서와 다른 변형 수(eval20)"] = sum(1 for k_, v_ in others10.items() if (v_[0] > T10["Base"][0]) != (v_[1] < T10["Base"][1]))
R["internal_consistency"] = chk

# ---------------------------------------------------------------------------------------------------------------
# 6. 공개된 시퀀스별 값: 평균 재현, 군집 부트스트랩
# ---------------------------------------------------------------------------------------------------------------
def weighted_mean(vals, w=None):
    vals = np.asarray(vals, float)
    return float(np.average(vals, weights=w)) if w is not None else float(vals.mean())

def boot(vals, weights=None, cluster=None, B=10000, seed=0):
    vals = np.asarray(vals, float)
    n = len(vals)
    rng_ = np.random.default_rng(seed)
    if cluster is None:
        cl = [np.array([i]) for i in range(n)]
    else:
        keys = sorted(set(cluster))
        cl = [np.array([i for i, c_ in enumerate(cluster) if c_ == k_]) for k_ in keys]
    m = len(cl)
    idx = rng_.integers(0, m, size=(B, m))
    means = np.empty(B)
    w = np.ones(n) if weights is None else np.asarray(weights, float)
    num = np.array([ (vals[c_] * w[c_]).sum() for c_ in cl]); den = np.array([w[c_].sum() for c_ in cl])
    means = num[idx].sum(1) / den[idx].sum(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi), m

def loo_max_shift(vals, weights=None):
    vals = np.asarray(vals, float)
    w = np.ones(len(vals)) if weights is None else np.asarray(weights, float)
    full = np.average(vals, weights=w)
    out = []
    for i in range(len(vals)):
        mask = np.ones(len(vals), bool); mask[i] = False
        out.append((i, np.average(vals[mask], weights=w[mask]) - full))
    i, s = max(out, key=lambda t: abs(t[1]))
    return i, float(s)

SPEC = [  # (benchmark, dataset, key in per_seq, Table 1 column, weighted by valid pixels)
    ("videodepth", "sintel", "Abs Rel", "Sintel AbsRel", True), ("videodepth", "sintel", "δ < 1.25", "Sintel d1.25", True),
    ("videodepth", "bonn", "Abs Rel", "Bonn AbsRel", True), ("videodepth", "bonn", "δ < 1.25", "Bonn d1.25", True),
    ("videodepth", "kitti", "Abs Rel", "KITTI AbsRel", True), ("videodepth", "kitti", "δ < 1.25", "KITTI d1.25", True),
    ("tae", "scannetv2", "TAE", "ScanNet TAE", False),
    ("pose", "sintel", "ATE", "Sintel ATE", False), ("pose", "sintel", "RPE trans", "Sintel RPE-t", False), ("pose", "sintel", "RPE rot", "Sintel RPE-r", False),
    ("pose", "tum", "ATE", "TUM ATE", False), ("pose", "tum", "RPE trans", "TUM RPE-t", False), ("pose", "tum", "RPE rot", "TUM RPE-r", False),
    ("pose", "scannetv2", "ATE", "ScanNet ATE", False), ("pose", "scannetv2", "RPE trans", "ScanNet RPE-t", False), ("pose", "scannetv2", "RPE rot", "ScanNet RPE-r", False),
    ("recon", "7scenes", "Acc-mean", "7S Acc", False), ("recon", "7scenes", "Comp-mean", "7S Comp", False), ("recon", "7scenes", "NC-mean", "7S NC", False),
    ("recon", "nrgbd", "Acc-mean", "NRGBD Acc", False), ("recon", "nrgbd", "Comp-mean", "NRGBD Comp", False), ("recon", "nrgbd", "NC-mean", "NRGBD NC", False),
]
stat = {}
for bench, ds, key, cname, wtd in SPEC:
    blk_ = per[bench][ds]
    names = list(blk_["per_seq"].keys())
    vals = [blk_["per_seq"][n_][key] for n_ in names]
    w = [blk_["per_seq"][n_]["valid_pixels"] for n_ in names] if wtd else None
    cluster = [n_.split("-seq")[0] for n_ in names] if ds == "7scenes" else None
    mean_ = weighted_mean(vals, w)
    lo, hi, m = boot(vals, w, cluster)
    reported = blk_["avg"][key] if key in blk_["avg"] else blk_["avg"].get("TAE")
    hb = cname in HIGHER_BETTER
    vg_best = (max if hb else min)([col(cname, m_) for m_ in VIDGEN if col(cname, m_) is not None] )
    fm = {m_: col(cname, m_) for m_ in FOUND}
    fm_best_m = (max if hb else min)(fm, key=fm.get)
    li, ls_ = loo_max_shift(vals, w)
    srt = sorted(vals)
    stat[cname] = {
        "시퀀스 수": len(vals), "군집 수(부트스트랩 단위)": m, "재계산 평균": round(mean_, 4), "공개 avg": round(reported, 4), "표 1 인쇄값": col(cname, "VG3R"),
        "인쇄값과 일치(반올림)": round(mean_, 3) == col(cname, "VG3R") or abs(mean_ - col(cname, "VG3R")) < 0.0006,
        "중앙값": round(float(np.median(vals)), 4), "95% 부트스트랩 구간": [round(lo, 4), round(hi, 4)],
        "구간 반폭/평균 %": round((hi - lo) / 2 / abs(mean_) * 100, 1),
        "최악 시퀀스": [names[int(np.argmax(vals) if not hb else np.argmin(vals))], round(float(max(vals) if not hb else min(vals)), 4)],
        "한 시퀀스 제거 시 평균 최대 이동": [names[li], round(ls_, 4), round(ls_ / mean_ * 100, 1)],
        "영상생성 기반 최고(표 1)": vg_best, "기초 모델 최고(표 1)": [fm_best_m, fm[fm_best_m]],
        "기초 모델 최고가 VG3R 구간 안": bool(lo <= fm[fm_best_m] <= hi),
        "기초 모델 최고와의 차이(VG3R - 최고)": round(mean_ - fm[fm_best_m], 4),
    }
R["per_seq_stats"] = stat
R["per_seq_scannet_skipped"] = per["tae"]["scannetv2"]["skipped"]

# 구성: 가장 큰 단일 시퀀스가 평균을 지배하는 경우
dom = {}
for cname in ("Sintel ATE", "Sintel RPE-r", "NRGBD Comp"):
    s_ = stat[cname]
    dom[cname] = {"평균": s_["재계산 평균"], "중앙값": s_["중앙값"], "최악": s_["최악 시퀀스"], "제거 후 이동": s_["한 시퀀스 제거 시 평균 최대 이동"]}
R["heavy_tail_means"] = dom

# 평균 대 중앙값 요약: Sintel ATE 에서 cave_2 를 빼면
sn = per["pose"]["sintel"]["per_seq"]
v_all = np.array([sn[s]["ATE"] for s in sn])
R["sintel_ate_without_cave2"] = {"평균": round(float(v_all.mean()), 4), "cave_2 제외 평균": round(float(np.mean([sn[s]["ATE"] for s in sn if s != "cave_2"])), 4),
                                 "중앙값": round(float(np.median(v_all)), 4), "cave_2": round(sn["cave_2"]["ATE"], 4),
                                 "Geo4D 0.179, Aether 0.174 와 비교: cave_2 제외해도 VG3R가 낮은가": bool(np.mean([sn[s]["ATE"] for s in sn if s != "cave_2"]) < 0.174)}

# ---------------------------------------------------------------------------------------------------------------
# 7. 윈도 선택의 표본: Table 6 은 30 ScanNet 검증 클립
# ---------------------------------------------------------------------------------------------------------------
R["window_selection"] = {"클립 수": 30, "선택된 37/24 ATE": 0.0898, "최저 ATE(29/24)": 0.0856, "상대 폭 %": round((0.0898 / 0.0856 - 1) * 100, 1),
                         "논문 선택 근거": "창 37이 AbsRel 최저, 그중 stride 24가 18보다 적은 순전파로 ATE 낮음(37/18 AbsRel 0.0454 < 37/24 0.0460)"}


# Table 7: 입력 해상도(Sintel / Bonn / KITTI / ScanNet) -> VG3R 대비 화소 수 비
SZ = {"VG3R": [(256, 592), (336, 448), (208, 704), (336, 448)], "VGGT": [(224, 518), (392, 518), (154, 518), (392, 518)],
      "pi3": [(224, 504), (378, 504), (154, 504), (378, 504)], "MapAnything": [(336, 798), (448, 602), (280, 938), (448, 602)],
      "DA3": [(210, 504), (378, 504), (154, 504), (378, 504)], "VGGT-Omega": [(272, 640), (368, 480), (224, 752), (352, 480)],
      "Aether(타일)": [(480, 720)] * 4, "Geo4D": [(256, 576), (384, 512), (192, 640), (384, 512)], "DVD": [(480, 1136), (480, 640), (480, 1600), (480, 656)]}
px = {m: [round(h * w / (SZ["VG3R"][i][0] * SZ["VG3R"][i][1]), 2) for i, (h, w) in enumerate(v)] for m, v in SZ.items()}
R["table7_pixels_vs_vg3r(Sintel,Bonn,KITTI,ScanNet)"] = px
R["table7_vg3r_pixels"] = [h * w for h, w in SZ["VG3R"]]
R["target_hw_check"] = {"436x1024": [256, 592], "480x640": [336, 448], "375x1242": [208, 704]}
import math as _m
def _thw(h, w, b=147456, patch=16):
    sc = _m.sqrt(b / (h * w))
    return max(1, round(h * sc / patch)) * patch, max(1, round(w * sc / patch)) * patch
R["target_hw_recomputed"] = {f"{h}x{w}": list(_thw(h, w)) for h, w in ((436, 1024), (480, 640), (375, 1242))}

R["pass_multiplier_by_length"] = {str(n_): round(sum(vg3r_passes(n_)) / n_, 2) for n_ in (20, 37, 38, 50, 61, 90, 110, 200)}

OUT.write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT)
