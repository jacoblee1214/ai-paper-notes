"""FuRA 식 검산 (결정적 numpy, 작은 고정 행렬, 학습 반복 없음).

검산 대상
  E2  : SVD FT의 한 걸음 유효 갱신  dW = -eta U S^2 U^T G              (논문 식 2)
  E5  : FuRA 기본(L 고정, R·S 학습)의 한 걸음 유효 갱신                  (논문 식 5)
  T2  : Table 2의 다섯 모서리 전부
  SQ  : U가 정방이면 U U^T = I, 즉 "열 공간 사영"이 항등이라는 점
  ADAM: 원소별 부호(Adam 극한)에서 S의 가중이 S^1 이 되는 점
  RK  : 블록별 열 공간 제약 + 전체 랭크 가능성 (Claim 1)
  QR  : SVD 대신 QR 기저를 써도 같은 사영이라는 점
  E61 : 에너지 비 기대값 k/d 의 정확한 식 (Beta 평균)
미분은 모두 중심 차분(float64)으로 따로 구해 해석식과 비교한다. 기울기 계산에 해석식을 재사용하지 않는다.
"""
import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np

rng = np.random.default_rng(20261210)
HERE = os.path.dirname(os.path.abspath(__file__))
res = {}


def fd_grad(f, x, h=1e-6):
    """중심 차분 기울기 (x는 임의 모양 배열)."""
    g = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        xp = x.copy(); xp[i] += h
        xm = x.copy(); xm[i] -= h
        g[i] = (f(xp) - f(xm)) / (2 * h)
    return g


def relerr(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


# ---- 고정된 작은 문제: W(a x b 블록), 손실 L(W) = 0.5 ||W X - Y||^2 ---------------------
a, b, T = 7, 4, 9          # a > b : 직사각 블록(U는 a x b, U U^T != I)
W = rng.standard_normal((a, b))
X = rng.standard_normal((b, T))
Y = rng.standard_normal((a, T))


def loss_W(Wm):
    return 0.5 * np.sum((Wm @ X - Y) ** 2)


G = (W @ X - Y) @ X.T                       # dL/dW (해석식, 아래에서 차분으로도 확인)
res["G_vs_fd"] = relerr(G, fd_grad(loss_W, W))

U, S, Vt = np.linalg.svd(W, full_matrices=False)    # U: a x b, S: b, Vt: b x b
res["U_orthonormal_cols"] = float(np.abs(U.T @ U - np.eye(b)).max())
res["UUt_minus_I_norm"] = float(np.linalg.norm(U @ U.T - np.eye(a)))   # 0이 아님 = 사영이 의미 있음

# ---- E5 / 기본 FuRA:  W = U diag(s) R, R,s 학습 -----------------------------------------
s0, R0 = S.copy(), Vt.copy()


def loss_sR(s, R):
    return loss_W(U @ np.diag(s) @ R)


gR = fd_grad(lambda R: loss_sR(s0, R), R0)
gs = fd_grad(lambda s: loss_sR(s, R0), s0)
# 한 걸음의 일차 효과: dW = U diag(s) dR + U diag(ds) R,  dR = -eta gR, ds = -eta gs  (eta=1로 두고 방향만 비교)
dW_fd = -(U @ np.diag(s0) @ gR + U @ np.diag(gs) @ R0)
# 논문 식 5
dW_eq5_R = -U @ np.diag(S ** 2) @ U.T @ G
dW_eq5_S = -U @ np.diag(np.diag(U.T @ G @ Vt.T)) @ Vt
res["E5_R_term_relerr"] = relerr(-(U @ np.diag(s0) @ gR), dW_eq5_R)
res["E5_S_term_relerr"] = relerr(-(U @ np.diag(gs) @ R0), dW_eq5_S)
res["E5_total_relerr"] = relerr(dW_fd, dW_eq5_R + dW_eq5_S)

# ---- T2: 다섯 모서리 ---------------------------------------------------------------------
# (n=1 방향: 입력쪽 부분공간 보존, W = A B, B (b x b_in) 고정/학습) -> 출력 직사각 대신 입력 직사각을 위해 a<b 블록 사용
a2, b2 = 4, 7
W2 = rng.standard_normal((a2, b2))
X2 = rng.standard_normal((b2, T)); Y2 = rng.standard_normal((a2, T))
loss2 = lambda Wm: 0.5 * np.sum((Wm @ X2 - Y2) ** 2)
G2 = (W2 @ X2 - Y2) @ X2.T
U2, S2, Vt2 = np.linalg.svd(W2, full_matrices=False)     # U2: 4x4, Vt2: 4x7
V2 = Vt2.T
t2 = {}
# 행 1: L 학습(출력), R = V^T 고정, S는 학습 L 안.  W = A Vt,  A = U diag(S) 학습
A0 = U2 @ np.diag(S2)
gA = fd_grad(lambda A: loss2(A @ Vt2), A0)
t2["row1_G V V^T"] = relerr(-gA @ Vt2, -G2 @ V2 @ V2.T)
# 행 2: L 학습, R = diag(S) V^T 고정.  W = A (S Vt),  A = U 학습
A0 = U2.copy()
gA = fd_grad(lambda A: loss2(A @ np.diag(S2) @ Vt2), A0)
t2["row2_G V S^2 V^T"] = relerr(-gA @ np.diag(S2) @ Vt2, -G2 @ V2 @ np.diag(S2 ** 2) @ V2.T)
# 행 3, 4, 5는 a>b 블록(첫 문제)에서
M0 = np.diag(S) @ Vt                                         # S가 학습 R 안
gM = fd_grad(lambda M: loss_W(U @ M), M0)
t2["row3_U U^T G"] = relerr(-U @ gM, -U @ U.T @ G)
Lf = U @ np.diag(S)                                          # S가 고정 L 안
gR4 = fd_grad(lambda R: loss_W(Lf @ R), Vt.copy())
t2["row4_U S^2 U^T G"] = relerr(-Lf @ gR4, -U @ np.diag(S ** 2) @ U.T @ G)
t2["row5_default"] = res["E5_total_relerr"]
res["T2_relerr"] = t2

# ---- E2: SVD FT (정방 가중치, U 전체 고정, Sigma V^T 학습) --------------------------------
d = 6
Wsq = rng.standard_normal((d, d)); Xs = rng.standard_normal((d, T)); Ys = rng.standard_normal((d, T))
lsq = lambda Wm: 0.5 * np.sum((Wm @ Xs - Ys) ** 2)
Gs = (Wsq @ Xs - Ys) @ Xs.T
Us, Ss, Vts = np.linalg.svd(Wsq)
# 식 2는 "V^T로부터의 효과"이므로 Sigma는 고정하고 V^T만 학습한다 (Sigma 갱신 항은 별도).
gV = fd_grad(lambda Vt_: lsq(Us @ np.diag(Ss) @ Vt_), Vts.copy())
dW_svdft = -Us @ np.diag(Ss) @ gV
res["E2_square_relerr"] = relerr(dW_svdft, -Us @ np.diag(Ss ** 2) @ Us.T @ Gs)
res["E2_square_UUt_is_identity"] = float(np.abs(Us @ Us.T - np.eye(d)).max())
res["E2_square_equals_minus_WWt_G"] = relerr(dW_svdft, -Wsq @ Wsq.T @ Gs)

# ---- ADAM: 원소별 부호 극한 -------------------------------------------------------------
# R의 기울기 gR = diag(S) U^T G.  부호 갱신이면 dR = -sign(gR) = -sign(U^T G) (S>0): S 크기가 사라진다.
gR_an = np.diag(S) @ U.T @ G
res["ADAM_sign_removes_S_scale"] = float(np.abs(np.sign(gR_an) - np.sign(U.T @ G)).max())
dW_sign = -U @ np.diag(S) @ np.sign(gR_an)                  # 결과 가중은 S^1
res["ADAM_effective_exponent_note"] = "dW_sign = -U diag(S) sign(U^T G): S의 거듭제곱 1 (SGD는 2)"
# 행별 크기: dW_sign의 U-좌표 행 i의 노름은 S_i에 비례
rows = np.linalg.norm(U.T @ dW_sign, axis=1)
res["ADAM_row_norm_over_S"] = (rows / S).tolist()

# ---- RK / Claim 1: 블록별 열 공간 제약과 전체 랭크 ----------------------------------------
dout, nblk, bb = 12, 3, 4                  # W: 12 x 12 (n=3 블록, 블록 12 x 4)
Wl = rng.standard_normal((dout, nblk * bb))
Ubl = []
for k in range(nblk):
    Uk, Sk, Vk = np.linalg.svd(Wl[:, k * bb:(k + 1) * bb], full_matrices=False)
    Ubl.append(Uk)
dM = [rng.standard_normal((bb, bb)) for _ in range(nblk)]                 # R 갱신은 임의 b x b
dWl = np.concatenate([Ubl[k] @ dM[k] for k in range(nblk)], axis=1)
res["rank_dW_full_layer"] = int(np.linalg.matrix_rank(dWl))
res["rank_cap_n_times_b"] = nblk * bb
res["rank_each_block"] = [int(np.linalg.matrix_rank(Ubl[k] @ dM[k])) for k in range(nblk)]
res["col_containment_err"] = float(max(
    np.linalg.norm((np.eye(dout) - Ubl[k] @ Ubl[k].T) @ (Ubl[k] @ dM[k])) for k in range(nblk)))
res["fraction_of_output_space_per_block"] = bb / dout       # 블록 하나가 닿는 출력 차원 비율
# LoRA r=bb 와의 대비: 랭크 상한
res["lora_rank_cap_same_trainable_budget_note"] = "LoRA r: rank<=r; FuRA: rank<=min(d_out, n*b)=min(d_out, d_in)"

# ---- QR: 같은 사영 ---------------------------------------------------------------------
Qb, _ = np.linalg.qr(W)
res["QR_projector_equals_UUt"] = float(np.linalg.norm(Qb @ Qb.T - U @ U.T))

# ---- E61: 에너지 비 기대값 ---------------------------------------------------------------
from scipy.stats import beta
tbl = {}
for dout_, k_, din_ in [(4096, 2250, 4096), (4096, 64, 4096), (1024, 128, 4096)]:
    # rho ~ Beta(k*din/2, (dout-k)*din/2) 이므로 평균 = k/dout (정확)
    m = beta(k_ * din_ / 2, (dout_ - k_) * din_ / 2).mean()
    tbl[f"{dout_}x{din_},k={k_}"] = [float(m), k_ / dout_]
res["E61_beta_mean_vs_k_over_d"] = tbl

with open(os.path.join(HERE, "derivation_check_results.json"), "w") as f:
    json.dump(res, f, indent=1, ensure_ascii=False)
print(json.dumps(res, indent=1, ensure_ascii=False))
