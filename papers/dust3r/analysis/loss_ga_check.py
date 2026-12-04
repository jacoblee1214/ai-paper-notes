"""DUSt3R 손실(식 2-4), 전역 정렬(식 5)의 성질, 파라미터·MAC·쌍 수·메모리 근사식 검산. numpy 만 쓴다(모델 추론 없음).
실행: cd analysis && python3 loss_ga_check.py   -> loss_ga_results.json
각 검사는 수 ms 에서 수 초이고 메모리 수십 MB 이하다."""
import json
import math

import numpy as np

R = {}
rng = np.random.default_rng(0)

# ======================================================================
# 1. 정규화된 3D 회귀 손실 (식 2, 3)
# ======================================================================


def norm_factor(x1, x2):
    """식 (3): 두 점 지도의 모든 유효 점의 원점까지 평균 거리"""
    d = np.concatenate([np.linalg.norm(x1, axis=-1).ravel(), np.linalg.norm(x2, axis=-1).ravel()])
    return d.mean()


def regr_loss(p1, p2, g1, g2, normalize=True):
    """식 (2): 화소별 || p/z - g/zbar || (유클리드). 화소 평균. 정규화를 끄면 z = zbar = 1"""
    z = norm_factor(p1, p2) if normalize else 1.0
    zb = norm_factor(g1, g2) if normalize else 1.0
    l1 = np.linalg.norm(p1 / z - g1 / zb, axis=-1)
    l2 = np.linalg.norm(p2 / z - g2 / zb, axis=-1)
    return l1.mean() + l2.mean(), l1, l2


H = W = 16
g1 = rng.normal(size=(H, W, 3)) + np.array([0, 0, 3.0])
g2 = rng.normal(size=(H, W, 3)) + np.array([0.5, 0, 3.0])
p1 = g1 + 0.1 * rng.normal(size=g1.shape)
p2 = g2 + 0.1 * rng.normal(size=g2.shape)
base, _, _ = regr_loss(p1, p2, g1, g2)
inv = {}
for lam in (0.01, 0.5, 7.0, 1e3):
    inv[f"pred x {lam}"] = float(abs(regr_loss(lam * p1, lam * p2, g1, g2)[0] - base))
    inv[f"gt x {lam}"] = float(abs(regr_loss(p1, p2, lam * g1, lam * g2)[0] - base))
R["loss_normalization_invariance_abs_diff"] = inv
R["loss_without_normalization_pred_x2_change"] = float(abs(regr_loss(2 * p1, 2 * p2, g1, g2, normalize=False)[0] - regr_loss(p1, p2, g1, g2, normalize=False)[0]))
# 정규화 손실의 예측 크기(스케일) 방향 기울기: d loss / d lambda at lambda=1 (중앙 차분)
eps = 1e-6
dl = (regr_loss((1 + eps) * p1, (1 + eps) * p2, g1, g2)[0] - regr_loss((1 - eps) * p1, (1 - eps) * p2, g1, g2)[0]) / (2 * eps)
R["loss_gradient_along_prediction_scale_at_1"] = float(dl)
# 즉 예측의 전체 크기는 손실에 보이지 않는다(게이지). 출력 스케일은 학습 신호가 없다.

# ======================================================================
# 2. 신뢰도 가중 손실 (식 4): f(C) = C * l - alpha * log C,  C = 1 + exp(c) > 1
# ======================================================================
alpha = 0.2  # 공식 학습 명령의 값(논문 본문에는 값이 없음)
ls = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
grid = np.concatenate([[1.0], 1 + np.exp(np.linspace(-12, 12, 400001))])
rows = []
for l in ls:
    f = grid * l - alpha * np.log(grid)
    k = int(np.argmin(f))
    c_star = max(1.0, alpha / l)
    f_star = l if l >= alpha else alpha * (1 + math.log(l / alpha))
    rows.append(dict(l=l, C_grid=float(grid[k]), C_closed=c_star, f_grid=float(f[k]), f_closed=f_star,
                     grad_wrt_l=c_star, ratio_f_over_l=f_star / l))
R["conf_loss_optimum"] = rows
R["conf_loss_optimum_max_abs_err_C_rel"] = max(abs(r["C_grid"] - r["C_closed"]) / r["C_closed"] for r in rows)
R["conf_loss_optimum_max_abs_err_f"] = max(abs(r["f_grid"] - r["f_closed"]) for r in rows)
# 최적 신뢰도가 C* = alpha / l 이면, 신뢰도 문턱 C > 3 (공식 demo 의 min_conf_thr=3)은 l < alpha/3 에 해당
R["conf_threshold_C3_implies_l_below"] = alpha / 3
R["conf_threshold_C3_in_units_of_mean_scene_distance_pct"] = 100 * alpha / 3
# 전역 정렬 가중치: 논문 식 (5)는 C, 공식 코드는 log C (conf='log')
R["ga_weight_ratio_raw_vs_log"] = {f"l={l}": dict(C=max(1.0, alpha / l), logC=math.log(max(1.0, alpha / l))) for l in (0.01, 0.0667, 0.2)}
w_lo, w_hi = alpha / 0.01, alpha / (alpha / 3)
R["ga_weight_ratio_l0.01_over_l0.0667"] = dict(raw=w_lo / w_hi, log=math.log(w_lo) / math.log(w_hi))

# ======================================================================
# 3. 전역 정렬 목적함수(식 5)의 게이지와 퇴화 방지 제약
# ======================================================================
N, K = 3, 7
edges = [(0, 1), (1, 2), (0, 2)]
Cw = {e: [rng.uniform(1, 5, K), rng.uniform(1, 5, K)] for e in edges}
X = {e: [rng.normal(size=(K, 3)), rng.normal(size=(K, 3))] for e in edges}


def rand_rot():
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


chi = [rng.normal(size=(K, 3)) for _ in range(N)]
Pe = {e: (rand_rot(), rng.normal(size=3)) for e in edges}
sig = {e: float(rng.uniform(0.5, 2.0)) for e in edges}


def obj(chi, Pe, sig):
    tot = 0.0
    for e in edges:
        for v, node in enumerate(e):
            Rm, t = Pe[e]
            pred = sig[e] * (X[e][v] @ Rm.T + t)
            tot += float(np.sum(Cw[e][v] * np.linalg.norm(chi[node] - pred, axis=-1)))
    return tot


f0 = obj(chi, Pe, sig)
gauge = {}
for lam in (1.0, 0.5, 2.0):
    Rg, tg = rand_rot(), rng.normal(size=3)
    chi2 = [lam * c @ Rg.T + tg for c in chi]
    sig2 = {e: lam * sig[e] for e in edges}
    Pe2 = {e: (Rg @ Pe[e][0], Rg @ Pe[e][1] + tg / (lam * sig[e])) for e in edges}
    gauge[f"lambda={lam}"] = dict(obj_ratio=obj(chi2, Pe2, sig2) / f0, prod_sigma_ratio=float(np.prod([sig2[e] for e in edges]) / np.prod([sig[e] for e in edges])),
                                  lam_pow_E=lam ** len(edges))
R["ga_gauge_check"] = gauge
R["ga_gauge_note"] = ("강체 변환(lambda=1)은 목적함수와 제약을 모두 보존하는 게이지(자유도 6)이고 논문이 따로 고정하지 않는다. "
                      "닮음 변환의 크기 lambda 는 목적함수를 정확히 lambda 배로 만들어(식 5가 거리의 1차) lambda->0 이 자명한 최솟값이 된다. "
                      "곱 제약 prod sigma_e = 1 은 sigma 를 lambda 배 하면 lambda^E 배가 되므로 lambda 를 1 로 고정한다.")


def ga_dofs(Nimg, E, h, w, camera_form=True):
    hw = h * w
    if camera_form:  # 공식 PointCloudOptimizer: 이미지마다 log-depth HW + 자세 6 + 초점 1 (주점 고정), 쌍마다 자세 6 + 스케일 1
        unknown = Nimg * (hw + 7) + 7 * E - 1 - 6
    else:  # 논문 식 (5) 그대로: chi 가 자유 점 지도
        unknown = 3 * Nimg * hw + 7 * E - 1 - 6
    resid = 6 * E * hw
    return unknown, resid


# ======================================================================
# 4. 쌍 수, GA 변수·잔차 수, 저장 메모리 하한
# ======================================================================
HW = 512 * 384  # 공식 가중치의 가장 큰 학습 해상도(512x384)
rows = []
for n in (2, 3, 5, 10, 20, 50, 100, 200, 1000):
    e_unordered = n * (n - 1) // 2
    e_ordered = n * (n - 1)
    unk, res = ga_dofs(n, e_ordered, 384, 512)
    # 저장 하한: pred_i, pred_j (3) + conf_i, conf_j (1) 사전 + 같은 값의 쌓은 사본(pred 3+3, weight 1+1) = 16 float / 화소 / 간선
    mem_gb = e_ordered * HW * 16 * 4 / 1e9
    rows.append(dict(N=n, pairs_unordered=e_unordered, passes_ordered=e_ordered, ga_unknowns=unk, ga_residual_scalars=res,
                     residual_per_unknown=res / unk, stored_prediction_GB_lower_bound=mem_gb))
R["pairs_and_ga_size_512x384"] = rows

# ======================================================================
# 5. 파라미터 수(닫힌 식)와 공개 체크포인트 대조
# ======================================================================


def block_params(d, kind):
    if kind == "enc":  # qkv(3d^2+3d) + proj(d^2+d) + fc1(4d^2+4d) + fc2(4d^2+d) + norm 2x(2d)
        return 12 * d * d + 13 * d
    if kind == "dec":  # self-attn(4d^2+4d) + cross-attn(4d^2+4d) + mlp(8d^2+5d) + norm 4x(2d)  (norm1, norm2, norm3, norm_y)
        return 16 * d * d + 21 * d


de, dd, patch = 1024, 768, 16
P = {}
P["patch_embed (conv 3x16x16 -> 1024)"] = 3 * patch * patch * de + de
P["encoder 24 blocks (d=1024)"] = 24 * block_params(de, "enc")
P["enc_norm + mask_token"] = 2 * de + de
P["decoder_embed (1024 -> 768)"] = de * dd + dd
P["decoder 2 x 12 blocks (d=768), 가중치 비공유"] = 2 * 12 * block_params(dd, "dec")
P["dec_norm"] = 2 * dd
P["linear head x2 (768 -> 4x16x16)"] = 2 * (dd * 4 * patch * patch + 4 * patch * patch)
total_linear = sum(P.values())
R["params_closed_form"] = P
R["params_total_linear_head"] = total_linear
ckpt_linear_512 = 2129650325  # 공식 DUSt3R_ViTLarge_BaseDecoder_512_linear.pth 의 Content-Length (HEAD 요청, 2026-12-04)
ckpt_dpt_512 = 2285005731
hf_dpt_params = 571171208  # Hugging Face naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt 의 safetensors 파라미터 수
R["ckpt_linear_512_bytes_div4"] = ckpt_linear_512 / 4
R["params_rel_diff_vs_ckpt_linear_pct"] = 100 * (total_linear - ckpt_linear_512 / 4) / (ckpt_linear_512 / 4)
R["hf_dpt512_params"] = hf_dpt_params
R["dpt_heads_params_implied"] = hf_dpt_params - (total_linear - P["linear head x2 (768 -> 4x16x16)"])
R["decoder_total_M"] = P["decoder 2 x 12 blocks (d=768), 가중치 비공유"] / 1e6
R["encoder_share_of_linear_total_pct"] = 100 * P["encoder 24 blocks (d=1024)"] / total_linear

# ======================================================================
# 6. 쌍 하나(순서 있는 한 번의 forward) MAC, 헤드 제외
# ======================================================================


def pair_macs(h, w):
    T = (h // 16) * (w // 16)
    enc = 24 * (12 * de * de * T + 2 * T * T * de)  # 한 이미지
    dec_block = 16 * dd * dd * T + 4 * T * T * dd  # self 2T^2 d + cross 2T^2 d
    dec = de * dd * T + 12 * dec_block  # decoder_embed + 12 블록, 한 가지
    lin_head = dd * 4 * patch * patch * T
    return dict(T=T, enc_one_image=enc, dec_one_branch=dec, total=2 * enc + 2 * dec, with_linear_head=2 * enc + 2 * dec + 2 * lin_head)


pm = {f"{h}x{w}": pair_macs(h, w) for h, w in ((224, 224), (384, 512), (512, 512))}
R["pair_macs"] = pm
t_pair = 0.040  # 논문 3.4절: "inference takes about 40 ms on an H100" (쌍 하나, 헤드 종류는 적혀 있지 않음)
R["implied_effective_TFLOPs_at_40ms_512x384"] = 2 * pm["384x512"]["total"] / t_pair / 1e12

# ======================================================================
# 7. VGGT(107번)와 비교: 같은 N 에서 총 MAC 과 시간
# ======================================================================
vggt_gmacs_336x518 = {1: 926.6, 2: 1931.6, 4: 4176.8, 8: 9607.9, 10: 12793.9, 20: 33427.0, 50: 142361.7, 100: 480704.5, 200: 1745333.2}
vggt_time_s = {1: 0.04, 2: 0.05, 4: 0.07, 8: 0.11, 10: 0.14, 20: 0.31, 50: 1.04, 100: 3.12, 200: 8.75}  # VGGT 표 9 (백본만, H100)
cmp_rows = []
for n, g in vggt_gmacs_336x518.items():
    if n < 2:
        continue
    for order, passes in (("unordered", n * (n - 1) // 2), ("ordered", n * (n - 1))):
        d_t = passes * pm["384x512"]["total"] / 1e9
        cmp_rows.append(dict(N=n, order=order, dust3r_passes=passes, dust3r_GMACs_pairs_only=d_t, vggt_GMACs=g, ratio=d_t / g,
                             dust3r_time_pairs_only_s_at_40ms=passes * t_pair, vggt_time_s=vggt_time_s[n]))
R["dust3r_vs_vggt"] = cmp_rows
# 어느 N 부터 DUSt3R 의 쌍 비용이 VGGT 보다 커지는가: 쌍 수 N(N-1) 대 VGGT 의 선형+이차 항
R["vggt_reported_dust3r_time_10_frames_s"] = 7.0  # VGGT 표 1 (전역 정렬 포함, H100). DUSt3R 논문에는 없는 값
R["pairs_forward_only_10_frames_s"] = dict(unordered=45 * t_pair, ordered=90 * t_pair)
R["implied_ga_time_10_frames_s_if_7s"] = dict(unordered=7.0 - 45 * t_pair, ordered=7.0 - 90 * t_pair)
R["ga_per_iter_ms_if_300_iters_10_frames"] = dict(unordered=1000 * (7.0 - 45 * t_pair) / 300, ordered=1000 * (7.0 - 90 * t_pair) / 300)
R["vggt_feedforward_10_frames_s"] = 0.2
R["speedup_vggt_over_dust3r_10_frames"] = 7.0 / 0.2

# ======================================================================
# 8. 점 지도 -> 초점거리 (식 5 바로 뒤의 식), 와이즈펠트 반복이 회복하는가
# ======================================================================
f_true = 480.0
W_, H_ = 64, 48
ii, jj = np.meshgrid(np.arange(W_), np.arange(H_), indexing="ij")
zs = rng.uniform(1.0, 5.0, size=(W_, H_))
ip, jp = ii - W_ / 2, jj - H_ / 2
Xp = np.stack([ip * zs / f_true, jp * zs / f_true, zs], axis=-1)
Cc = rng.uniform(1.0, 4.0, size=(W_, H_))


def weiszfeld(Xp, Cc, f0=100.0, iters=60):
    f = f0
    for _ in range(iters):
        r = np.sqrt((ip - f * Xp[..., 0] / Xp[..., 2]) ** 2 + (jp - f * Xp[..., 1] / Xp[..., 2]) ** 2)
        w = Cc / np.maximum(r, 1e-9)
        u = np.stack([Xp[..., 0] / Xp[..., 2], Xp[..., 1] / Xp[..., 2]], axis=-1)
        num = np.sum(w * (ip * u[..., 0] + jp * u[..., 1]))
        den = np.sum(w * (u[..., 0] ** 2 + u[..., 1] ** 2))
        f = num / den
    return f


R["focal_recovery_noise_free"] = dict(true=f_true, estimated=float(weiszfeld(Xp, Cc)))
Xn = Xp * (1 + 0.02 * rng.normal(size=Xp.shape))
R["focal_recovery_2pct_noise"] = dict(true=f_true, estimated=float(weiszfeld(Xn, Cc)))

json.dump(R, open("loss_ga_results.json", "w"), ensure_ascii=False, indent=1, default=float)
print(json.dumps({k: R[k] for k in ("loss_normalization_invariance_abs_diff", "loss_gradient_along_prediction_scale_at_1",
                                    "conf_loss_optimum_max_abs_err_C_rel", "conf_loss_optimum_max_abs_err_f", "ga_gauge_check",
                                    "params_total_linear_head", "params_rel_diff_vs_ckpt_linear_pct", "dpt_heads_params_implied",
                                    "decoder_total_M", "implied_effective_TFLOPs_at_40ms_512x384", "focal_recovery_noise_free",
                                    "focal_recovery_2pct_noise", "pairs_forward_only_10_frames_s", "implied_ga_time_10_frames_s_if_7s",
                                    "ga_per_iter_ms_if_300_iters_10_frames", "ga_weight_ratio_l0.01_over_l0.0667")},
                 ensure_ascii=False, indent=1, default=float))
print(json.dumps(R["pair_macs"], indent=1))
for r in R["pairs_and_ga_size_512x384"]:
    print(r["N"], r["passes_ordered"], round(r["ga_unknowns"] / 1e6, 2), "M unk", round(r["residual_per_unknown"], 1), "res/unk", round(r["stored_prediction_GB_lower_bound"], 1), "GB")
for r in R["dust3r_vs_vggt"]:
    print(r["N"], r["order"], round(r["ratio"], 2), r["dust3r_time_pairs_only_s_at_40ms"], r["vggt_time_s"])
