"""Muon 갱신 규칙 한 스텝(많아야 10스텝) 검산. 학습 없음, 무작위 행렬에 갱신 식만 적용한다.

확인 항목
  S1  Lemma 1: 정확한 직교화 UV^T의 RMS = sqrt(r/(mn)) (SVD로 계산). 논문 증명의 중간 식 지적 포함
  S2  Newton-Schulz 계수 (a,b,c)=(3.4445,-4.7750,2.0315)의 스칼라 사상 f(x)=ax+bx^3+cx^5
  S3  무작위 행렬에 NS N=1..10을 적용한 출력의 RMS와 특이값 분포, 논문 식 0.2*sqrt(max(A,B))*O의 RMS
  S4  척도 불변성(NS(cG)=NS(G)), 키 큰 행렬 전치 처리(공식 코드)의 동치
  S5  AdamW 갱신 RMS: 잡음 경사에서 닫힌 식과 10스텝 확인 (논문 0.2~0.4 주장의 근거)
  S6  분리된 weight decay의 평형 가중치 RMS (닫힌 식) 와 표 8의 가중치 RMS 배율
  S7  공식 코드의 AdamW 대체 경로가 torch.optim.AdamW와 같은 갱신을 내는지 (5스텝)
  S8  bf16 Newton-Schulz와 fp32 결과의 차이
실행: python3 analysis/muon_update_check.py   (numpy, torch; BLAS 스레드 1)
"""
import json
import math
import resource
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
A_, B_, C_ = 3.4445, -4.7750, 2.0315
rng = np.random.default_rng(0)
out = {}


def ns(G, steps=5, dtype=np.float32):
    """공식 코드 zeropower_via_newtonschulz5의 numpy 판(전치 처리 포함, eps=1e-7)."""
    X = G.astype(dtype)
    tall = X.shape[0] > X.shape[1]
    if tall:
        X = X.T
    X = X / (np.linalg.norm(X) + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        Bm = B_ * A + C_ * (A @ A)
        X = A_ * X + Bm @ X
    return X.T if tall else X


def rms(X):
    return float(np.sqrt(np.mean(np.square(X.astype(np.float64)))))


# ---------- S1 ----------
s1 = []
for (m, n, r) in [(256, 256, 256), (256, 1024, 256), (512, 2048, 512), (1024, 256, 256), (256, 1024, 32)]:
    G = rng.standard_normal((m, r)) @ rng.standard_normal((r, n)) if r < min(m, n) else rng.standard_normal((m, n))
    U, S, Vt = np.linalg.svd(G, full_matrices=False)
    k = int(np.sum(S > S[0] * 1e-10))
    O = U[:, :k] @ Vt[:k]
    s1.append(dict(shape=[m, n], rank=k, rms_exact=rms(O), formula_sqrt_r_over_mn=math.sqrt(k / (m * n)),
                   scaled_0p2_sqrtmax=0.2 * math.sqrt(max(m, n)) * rms(O)))
out["S1_lemma1"] = s1

# ---------- S2 ----------
f = lambda x: A_ * x + B_ * x**3 + C_ * x**5
# 고정점: x(c x^4 + b x^2 + a-1)=0
fixed = sorted(float(r.real) for r in np.roots([C_, 0, B_, 0, A_ - 1]) if abs(r.imag) < 1e-9 and r.real > 0)
xs = np.logspace(-4, 0, 4001)
y5, y10 = xs.copy(), xs.copy()
for i in range(10):
    y10 = f(y10)
    if i == 4:
        y5 = y10.copy()
sel = lambda y, lo: y[xs >= lo]
out["S2_scalar_map"] = dict(
    f_at_1=f(1.0), positive_fixed_points=fixed,
    slope_at_0=A_, min_x_reaching_band_after5=None,
    after5_range_for_x_ge_1e3=[float(sel(y5, 1e-3).min()), float(sel(y5, 1e-3).max())],
    after5_range_for_x_ge_1e2=[float(sel(y5, 1e-2).min()), float(sel(y5, 1e-2).max())],
    after10_range_for_x_ge_1e3=[float(sel(y10, 1e-3).min()), float(sel(y10, 1e-3).max())],
    f_iter5_at=dict((f"{x:g}", float(np.interp(x, xs, y5))) for x in [1e-4, 1e-3, 3e-3, 1e-2, 1e-1, 1.0]),
    f_iter10_at=dict((f"{x:g}", float(np.interp(x, xs, y10))) for x in [1e-4, 1e-3, 3e-3, 1e-2, 1e-1, 1.0]),
)
# 5회 뒤 출력이 0.5 이상이 되는 최소 입력
out["S2_scalar_map"]["min_x_reaching_band_after5"] = float(xs[np.argmax(y5 > 0.5)])

# ---------- S3 ----------
s3 = []
for (m, n) in [(256, 256), (256, 1024), (512, 2048), (1024, 1024), (1024, 4096)]:
    G = rng.standard_normal((m, n)).astype(np.float32)
    exact_rms = math.sqrt(1 / max(m, n))
    row = dict(shape=[m, n], exact_rms=exact_rms, by_N={})
    for N in [1, 2, 3, 5, 7, 10]:
        O = ns(G, N)
        sv = np.linalg.svd(O, compute_uv=False)
        row["by_N"][str(N)] = dict(rms=rms(O), rms_over_exact=rms(O) / exact_rms,
                                   scaled_update_rms=0.2 * math.sqrt(max(m, n)) * rms(O),
                                   sv_min=float(sv.min()), sv_p05=float(np.percentile(sv, 5)),
                                   sv_median=float(np.median(sv)), sv_p95=float(np.percentile(sv, 95)), sv_max=float(sv.max()),
                                   frac_sv_below_0p5=float(np.mean(sv < 0.5)))
    s3.append(row)
out["S3_ns_rms_gaussian"] = s3
# 저랭크(실제 경사처럼 특이값이 몇 개에 몰린 행렬)
s3b = []
for (m, n, r) in [(1024, 1024, 16), (1024, 1024, 128), (512, 2048, 32)]:
    G = (rng.standard_normal((m, r)) @ rng.standard_normal((r, n)) + 0.01 * rng.standard_normal((m, n))).astype(np.float32)
    O = ns(G, 5)
    s3b.append(dict(shape=[m, n], rank=r, rms_ns5=rms(O), exact_rms_rank_r=math.sqrt(r / (m * n)),
                    exact_rms_fullrank=math.sqrt(1 / max(m, n)), scaled_update_rms=0.2 * math.sqrt(max(m, n)) * rms(O)))
out["S3_ns_rms_lowrank"] = s3b

# 10스텝 Muon(모멘텀 0.95, Nesterov) 갱신 RMS, 경사는 무작위
mom = {}
for (m, n) in [(512, 512), (512, 2048)]:
    M = np.zeros((m, n), np.float32)
    seq = []
    for t in range(10):
        g = rng.standard_normal((m, n)).astype(np.float32)
        M = 0.95 * M + g
        O = ns(g + 0.95 * M, 5)
        seq.append(0.2 * math.sqrt(max(m, n)) * rms(O))
    mom[f"{m}x{n}"] = [round(v, 4) for v in seq]
out["S3_muon_10steps_scaled_update_rms"] = mom

# ---------- S4 ----------
G = rng.standard_normal((300, 700)).astype(np.float32)
a1, a2 = ns(G, 5), ns(1000.0 * G, 5)
Gt = G.T.copy()
# 전치 처리 없이 직접 계산한 결과와 비교
def ns_notranspose(G, steps=5):
    X = G / (np.linalg.norm(G) + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        X = A_ * X + (B_ * A + C_ * (A @ A)) @ X
    return X
tall_direct = ns_notranspose(Gt, 5)
tall_code = ns(Gt, 5)
out["S4_invariance"] = dict(scale_invariance_max_abs_diff=float(np.abs(a1 - a2).max()),
                            tall_transpose_trick_max_abs_diff=float(np.abs(tall_direct - tall_code).max()),
                            tall_transpose_trick_rms=rms(tall_code))

# ---------- S5 ----------
b1, b2, eps = 0.9, 0.95, 1e-8
def adam_noise_rms_closed(t, b1=b1, b2=b2):
    """g~N(0,1) iid. E[m_t^2]=(1-b1)^2 sum b1^{2k}, E[v_t]=1-b2^t 를 쓰는 근사(분자·분모 독립 가정)."""
    k = np.arange(t)
    Em2 = (1 - b1) ** 2 * np.sum(b1 ** (2 * k))
    mhat2 = Em2 / (1 - b1**t) ** 2
    vhat = 1.0
    return math.sqrt(mhat2 / vhat)
closed = {str(t): adam_noise_rms_closed(t) for t in [1, 2, 5, 10, 50, 200, 2000]}
steady = math.sqrt((1 - b1) / (1 + b1))
# 10스텝 몬테카를로(512x512, 잡음 경사)
m_ = np.zeros((512, 512)); v_ = np.zeros((512, 512)); mc = []
for t in range(1, 11):
    g = rng.standard_normal((512, 512))
    m_ = b1 * m_ + (1 - b1) * g; v_ = b2 * v_ + (1 - b2) * g * g
    u = (m_ / (1 - b1**t)) / (np.sqrt(v_ / (1 - b2**t)) + eps)
    mc.append(rms(u))
const_g = []  # 일정한 경사(신호만): 갱신 RMS = 1
out["S5_adamw_update_rms"] = dict(closed_form_by_t=closed, steady_state_sqrt_ratio=steady,
                                  monte_carlo_steps_1_to_10=[round(v, 3) for v in mc],
                                  constant_gradient_rms=1.0)

# ---------- S6 ----------
def wd_equilibrium_rms(eta, lam, upd_rms):
    """W <- (1-eta*lam) W - eta*U, U가 W와 무관한 무작위 방향(성분 RMS=upd_rms)일 때 E[||W||^2]의 고정점."""
    return upd_rms * math.sqrt(eta / (lam * (2 - eta * lam)))
s6 = {
    "equilibrium_rms_eta4.2e-4_lam0.1_upd0.2": wd_equilibrium_rms(4.2e-4, 0.1, 0.2),
    "equilibrium_rms_eta4.2e-5_lam0.1_upd0.2": wd_equilibrium_rms(4.2e-5, 0.1, 0.2),
    "time_constant_steps_eta4.2e-4": 1 / (4.2e-4 * 0.1),
    "time_constant_steps_eta4.2e-5": 1 / (4.2e-5 * 0.1),
}
# 표 8: 갱신 RMS를 2배씩 늘릴 때 가중치 RMS 배율
t8 = {"AttnQ": [5.74e-3, 8.44e-3, 1.57e-2, 2.95e-2, 7.23e-2], "Mlp": [8.01e-3, 1.27e-2, 2.35e-2, 4.51e-2, 8.73e-2]}
s6["table8_weight_rms_ratio_per_doubling"] = {k: [round(v[i + 1] / v[i], 2) for i in range(4)] for k, v in t8.items()}
t1 = dict(query=[3.586e-2, 4.918e-2, 3.496e-2], mlp=[2.52e-2, 5.01e-2, 4.89e-2])
s6["table1_mlp_adjusted_over_baseline"] = t1["mlp"][2] / t1["mlp"][0]
s6["table1_mlp_update_rms_baseline_vs_adjusted"] = [0.2 * math.sqrt(1) / math.sqrt(4), 0.2]  # H x 4H: 0.2*sqrt(H)/sqrt(4H) vs 0.2
out["S6_weight_decay"] = s6

# ---------- S7, S8 (torch) ----------
import torch
torch.set_num_threads(1)
torch.manual_seed(0)
p1 = torch.randn(64, 32); p2 = p1.clone()
p2 = torch.nn.Parameter(p2); ref = torch.optim.AdamW([p2], lr=1e-3, weight_decay=0.1, betas=(0.9, 0.95), eps=1e-8)
# 공식 코드 AdamW 대체 경로를 그대로 옮김
w = p1.clone(); mb1 = torch.zeros_like(w); mb2 = torch.zeros_like(w)
lr, wd = 1e-3, 0.1
maxdiff = []
for step in range(1, 6):
    g = torch.randn_like(w)
    p2.grad = g.clone(); ref.step()
    mb1.lerp_(g, 1 - 0.9); mb2.lerp_(g.square(), 1 - 0.95)
    gg = mb1 / (1e-8 + mb2.sqrt())
    scale = (1 - 0.9**step) / (1 - 0.95**step) ** 0.5
    w.mul_(1 - lr * wd); w.add_(gg, alpha=-lr / scale)
    maxdiff.append(float((w - p2.detach()).abs().max()))
out["S7_code_adamw_vs_torch_max_abs_diff_by_step"] = maxdiff

def ns_torch(G, steps, dtype):
    X = G.to(dtype)
    tall = X.size(0) > X.size(1)
    if tall: X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        Bm = B_ * A + C_ * A @ A
        X = A_ * X + Bm @ X
    return (X.T if tall else X).float()
s8 = []
for (m, n) in [(256, 1024), (512, 512)]:
    G = torch.randn(m, n)
    o32 = ns_torch(G, 5, torch.float32); o16 = ns_torch(G, 5, torch.bfloat16)
    s8.append(dict(shape=[m, n], rms_fp32=float(o32.pow(2).mean().sqrt()), rms_bf16=float(o16.pow(2).mean().sqrt()),
                   rel_fro_diff=float((o16 - o32).norm() / o32.norm())))
out["S8_bf16_vs_fp32"] = s8

out["peak_rss_mb_getrusage"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
(ROOT / "analysis" / "muon_update_check_results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
print(json.dumps(out, indent=1, ensure_ascii=False))
