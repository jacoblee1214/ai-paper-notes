"""FlashAttention-4(Zadouri et al., 2026) 순전파의 알고리즘 부분만 짠 최소 구현(numpy, CPU).

GPU 커널이 아니다. 파이프라인, 워프 특수화, 텐서 메모리, 2-CTA는 모형화하지 않는다.
여기서 확인하는 것은 세 가지다.
  1. 블록 단위 online softmax attention (논문 §3.1.4의 m_j, l_j, O_j 점화식)
  2. 다항식 exp2 근사 (논문 식 (4), (5), 알고리즘 1-5단계)와 MUFU 혼용 (§3.1.3 "Partial emulation")
  3. 임계값 tau의 조건부 재스케일 (식 (6))
그리고 §3.1.1, §3.2.1의 roofline 식 (1)-(3), (7)-(10)을 함수로 옮겼다.

모든 지수는 밑 2다. 점수는 s = (q.k) * scale * log2(e) 로 두고 p = 2^(s - m)을 쓴다(공식 코드도 같다).
tau의 단위는 log2다(논문 tau = log2(256) = 8.0).

실행 예: python3 -c "import minimal_impl as mi; print(mi.roofline_forward(128,128,128))"
"""
from __future__ import annotations

import math

import numpy as np

LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453

# 공식 저장소 flash_attn/cute/utils.py의 POLY_EX2 (Sollya fpminimax, [0,1) 상대 오차, 계수는 float32 값).
# 논문은 계수를 싣지 않았다. 차수 1..5.
POLY_EX2 = {
    1: (1.0, 0.922497093677520751953125),
    2: (1.0, 0.6657850742340087890625, 0.330107033252716064453125),
    3: (1.0, 0.695146143436431884765625, 0.227564394474029541015625, 0.077119089663028717041015625),
    4: (1.0, 0.693042695522308349609375, 0.2412912547588348388671875,
        5.2225358784198760986328125e-2, 1.3434938155114650726318359375e-2),
    5: (1.0, 0.693151414394378662109375, 0.24016360938549041748046875, 5.5802188813686370849609375e-2,
        9.01452265679836273193359375e-3, 1.86810153536498546600341796875e-3),
}


# --------------------------------------------------------------------------------------
# roofline (논문 §3.1.1 식 (1)-(3), §3.2.1 식 (7)-(10))
# --------------------------------------------------------------------------------------
B200 = dict(mma_flops_per_clk=8192, mufu_ops_per_clk=16, smem_bytes_per_clk=128)   # 논문 §2.2
H100 = dict(mma_flops_per_clk=4096, mufu_ops_per_clk=16, smem_bytes_per_clk=128)   # 논문 §2.2 (Hopper)
B300 = dict(mma_flops_per_clk=8192, mufu_ops_per_clk=32, smem_bytes_per_clk=128)   # 논문 §2.2 (MUFU 두 배)


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


def roofline_forward(M: int, N: int, d: int, hw: dict = B200) -> dict:
    """순전파 타일 하나(M x N, 머리 차원 d)의 사이클. 식 (1), (2), (3). SMEM은 128x128 MMA 타일 모형(Blackwell 전용)."""
    t_mma = 4 * M * N * d / hw["mma_flops_per_clk"]
    # QK^T (SS): ceil(M/128) ceil(N/128) 번 MMA, 각각 128xd 와 dx128 를 읽음. PV (TS): ceil(M/128) ceil(d/128) 번, 각각 Nx128 를 읽음
    elems = _cdiv(M, 128) * _cdiv(N, 128) * 256 * d + _cdiv(M, 128) * _cdiv(d, 128) * 128 * N
    t_smem = elems * 2 / hw["smem_bytes_per_clk"]
    t_exp = M * N / hw["mufu_ops_per_clk"]
    return dict(mma=t_mma, smem=t_smem, exp=t_exp)


def roofline_backward(M: int, N: int, d: int, two_cta: bool = False, hw: dict = B200) -> dict:
    """역전파 타일의 사이클. 식 (7)-(10) (1-CTA 모형). 2-CTA는 논문 Table 3의 항목별 값을 M=N=d=128에서만 쓴다."""
    t_mma = 10 * M * N * d / hw["mma_flops_per_clk"]
    bw = hw["smem_bytes_per_clk"]
    smem_ops = (4 * M * d + 3 * N * d + M * N) * 2 / bw          # 식 (8): SS 3개 + TS 2개 피연산자
    smem_ds = 2 * M * N / bw                                      # dS를 bf16으로 SMEM에 씀
    smem_dq = 8 * M * d / bw                                      # dQ fp32 쓰기 + TMA 읽기
    t_exp = M * N / hw["mufu_ops_per_clk"]
    out = dict(mma=t_mma, smem_ops=smem_ops, smem_ds=smem_ds, smem_dq=smem_dq,
               smem=smem_ops + smem_ds + smem_dq, exp=t_exp)
    if two_cta:
        assert (M, N, d) == (128, 128, 128), "2-CTA 항목은 논문 Table 3의 M=N=d=128 값만 옮겼다"
        # Table 3 오른쪽 열(M=256): 피연산자 1536, dS 쓰기 256, dS DSMEM 384, dQ 512 -> 2688
        out.update(smem_ops=1536.0, smem_ds=256.0, smem_dsmem=384.0, smem_dq=512.0, smem=2688.0)
    return out


# --------------------------------------------------------------------------------------
# 다항식 exp2 (식 (4), (5))
# --------------------------------------------------------------------------------------
def _fma32(a, b, c):
    """float32 FMA 근사: 곱을 float64로 정확히 구하고 더한 뒤 float32로 한 번 반올림한다(이중 반올림은 무시)."""
    return (a.astype(np.float64) * b.astype(np.float64) + c.astype(np.float64)).astype(np.float32)


def exp2_poly(x, degree: int = 3) -> np.ndarray:
    """2^x 의 소프트웨어 근사(float32). 정수부 분리(Cody-Waite) + 소수부 다항식 + 지수 비트 합성.

    논문 알고리즘 1-5단계: (1) x를 -127 이상으로 자름, (2) floor, (3) x_frac = x - floor,
    (4) Horner로 다항식, (5) floor를 지수 필드로 옮겨 (정수 덧셈) 가수에 더한다.
    유효 범위는 -126 <= x < 128 이다(정수 덧셈 합성이라 지수 필드가 0 이하가 되면 값이 틀린다).
    """
    c = POLY_EX2[degree]
    x = np.maximum(np.asarray(x, dtype=np.float32), np.float32(-127.0))
    fl = np.floor(x)
    frac = (x - fl).astype(np.float32)                   # float32 안에서 정확하다(|x| < 2^23)
    out = np.full_like(frac, np.float32(c[-1]))
    for ci in reversed(c[:-1]):
        out = _fma32(out, frac, np.full_like(frac, np.float32(ci)))
    bits = out.view(np.int32) + (fl.astype(np.int32) << 23)
    return bits.view(np.float32)


def emulation_mask(n: int, freq: int, res: int = 4, start_frg: int = 1, frg_tile: int = 32) -> np.ndarray:
    """행 하나(n개 원소)에서 다항식으로 계산할 원소의 위치. 공식 코드 softmax.py apply_exp2_convert의 규칙.

    32개씩 조각으로 나누고, 마지막 조각과 start_frg 앞 조각은 MUFU, 나머지 조각에서는 짝(k, k+1)마다
    k % freq >= freq - res 이면 다항식. freq=0이면 전부 MUFU.
    """
    assert n % frg_tile == 0
    mask = np.zeros(n, dtype=bool)
    if freq == 0:
        return mask
    frg_cnt = n // frg_tile
    for j in range(frg_cnt):
        if j >= frg_cnt - 1 or j < start_frg:
            continue
        for k in range(0, frg_tile, 2):
            if k % freq >= freq - res:
                mask[j * frg_tile + k: j * frg_tile + k + 2] = True
    return mask


# --------------------------------------------------------------------------------------
# 낮은 정밀도 반올림 (P를 bf16/fp16으로 내려 PV에 넣는 경우)
# --------------------------------------------------------------------------------------
def round_bf16(x) -> np.ndarray:
    """float32 -> bf16(가장 가까운 짝수로 반올림) -> float32."""
    x = np.asarray(x, dtype=np.float32)
    b = x.view(np.uint32)
    rounded = (b + np.uint32(0x7FFF) + ((b >> 16) & np.uint32(1))) & np.uint32(0xFFFF0000)
    out = rounded.view(np.float32)
    return np.where(np.isfinite(x), out, x)


def round_fp16(x) -> np.ndarray:
    with np.errstate(over="ignore"):
        return np.asarray(x, dtype=np.float32).astype(np.float16).astype(np.float32)


def _quantize(p, p_dtype):
    if p_dtype is None:
        return p
    if p_dtype == "bf16":
        return round_bf16(p)
    if p_dtype == "fp16":
        return round_fp16(p)
    raise ValueError(p_dtype)


# --------------------------------------------------------------------------------------
# 기준: 전체 softmax attention (float64)
# --------------------------------------------------------------------------------------
def make_mask(nq: int, nk: int, causal: bool = False, mask=None):
    keep = np.ones((nq, nk), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    if causal:
        keep = keep & (np.arange(nk)[None, :] <= np.arange(nq)[:, None])
    return keep


def reference_attention(Q, K, V, causal: bool = False, mask=None):
    """N x N 행렬을 모두 만드는 float64 정답. 전부 가려진 행의 출력은 0(공식 구현의 관례)이고 lse는 -inf."""
    Q, K, V = (np.asarray(a, dtype=np.float64) for a in (Q, K, V))
    d = Q.shape[-1]
    S = np.matmul(Q, np.swapaxes(K, -1, -2)) / math.sqrt(d)
    keep = make_mask(Q.shape[-2], K.shape[-2], causal, mask)
    S = np.where(keep, S, -np.inf)
    m = S.max(axis=-1, keepdims=True)
    m_safe = np.where(np.isfinite(m), m, 0.0)
    P = np.exp(S - m_safe)
    l = P.sum(axis=-1, keepdims=True)
    O = np.matmul(P, V) / np.where(l == 0, 1.0, l)
    with np.errstate(divide="ignore"):
        lse = (m_safe + np.log(l))[..., 0]
    return O, lse


# --------------------------------------------------------------------------------------
# FA-4 순전파 (블록 online softmax + 조건부 재스케일 + exp2 근사 옵션)
# --------------------------------------------------------------------------------------
def flash4_forward(Q, K, V, block_n: int = 128, tau: float = 8.0, causal: bool = False, mask=None,
                   exp2_mode: str = "exact", poly_degree: int = 3, emu_freq: int = 16, emu_res: int = 4,
                   emu_start_frg: int = 1, p_dtype=None, dtype=np.float32, rescale_group: int = 1):
    """블록 단위 온라인 softmax attention. Q:(..., Nq, d), K, V:(..., Nk, d).

    tau          : 재스케일 임계값(log2 단위). tau = 0 이면 "최댓값이 커질 때마다" 재스케일(FA1·FA2와 같은 규칙).
                   식 (6): m_j - m_{j-1} > tau 일 때만 m을 갱신하고 O, l을 e^{m_{j-1} - m_j}배 한다.
    exp2_mode    : "exact"(np.exp2), "poly"(전부 다항식), "mixed"(emulation_mask 위치만 다항식)
    p_dtype      : None, "bf16", "fp16". PV에 들어가는 P만 반올림하고 행 합 l은 반올림 전 값으로 더한다.
    rescale_group: 연속한 행 g개 중 하나라도 재스케일이 필요하면 그룹 전체를 재스케일(논문: 워프 분기를 피하려고).
    반환: O, lse(자연로그), stats(dict: 재스케일 횟수, 블록 수, 관측한 최대 log2 p).
    """
    Q, K, V = (np.asarray(a, dtype=dtype) for a in (Q, K, V))
    *lead, nq, d = Q.shape
    nk = K.shape[-2]
    keep_all = make_mask(nq, nk, causal, mask)
    scale = dtype(LOG2E / math.sqrt(d))
    m = np.full((*lead, nq), -np.inf, dtype=dtype)
    l = np.zeros((*lead, nq), dtype=dtype)
    O = np.zeros((*lead, nq, V.shape[-1]), dtype=dtype)
    n_rescale = 0          # 재스케일을 실제로 수행한 (행, 블록) 쌍 수
    n_row_blocks = 0       # 처리한 (행, 블록) 쌍 수(행이 하나라도 유효한 블록만)
    max_log2_p = -np.inf
    n_blocks = _cdiv(nk, block_n)
    assert nq % rescale_group == 0

    for j0 in range(0, nk, block_n):
        j1 = min(j0 + block_n, nk)
        s = np.matmul(Q, np.swapaxes(K[..., j0:j1, :], -1, -2)) * scale          # log2 영역 점수
        s = np.where(keep_all[:, j0:j1], s, dtype(-np.inf))
        blk_max = s.max(axis=-1)
        m_cand = np.maximum(m, blk_max)
        with np.errstate(invalid="ignore"):
            need = (m_cand - m) > tau                                             # -inf - (-inf) = nan -> False
        if rescale_group > 1:
            g = need.reshape(*lead, nq // rescale_group, rescale_group)
            need = np.broadcast_to(g.any(axis=-1, keepdims=True), g.shape).reshape(*lead, nq)
        # 재스케일하는 행은 m을 true max로, 아니면 이전 값(낡은 최댓값)을 유지한다
        m_new = np.where(need, m_cand, m)
        with np.errstate(invalid="ignore"):
            alpha = np.where(need, np.exp2(m - m_new), dtype(1.0))               # m=-inf이면 exp2(-inf)=0
        alpha = np.where(np.isnan(alpha), dtype(1.0), alpha)
        m_ref = np.where(np.isfinite(m_new), m_new, dtype(0.0))                  # 공식 코드의 row_max_safe
        x = s - m_ref[..., None]                                                  # 낡은 최댓값 기준 지수. <= tau
        valid = np.isfinite(s)
        if valid.any():
            max_log2_p = max(max_log2_p, float(np.max(np.where(valid, x, -np.inf))))
        if exp2_mode == "exact":
            p = np.exp2(x)
        else:
            xs = np.where(valid, x, np.float32(-127.0)).astype(np.float32)        # 마스크된 칸은 -127로 눌러 결과를 0으로
            pe = exp2_poly(xs, poly_degree).astype(dtype)
            if exp2_mode == "mixed":
                em = emulation_mask(j1 - j0, emu_freq, emu_res, emu_start_frg)
                pe = np.where(em, pe, np.exp2(xs).astype(dtype))
            p = np.where(valid, pe, dtype(0.0))
        l = l * alpha + p.sum(axis=-1)
        O = O * alpha[..., None] + np.matmul(_quantize(p, p_dtype).astype(dtype), V[..., j0:j1, :])
        m = m_new
        n_rescale += int(np.count_nonzero(need & np.isfinite(blk_max)))
        n_row_blocks += int(np.count_nonzero(np.isfinite(blk_max)))

    lsafe = np.where(l == 0, dtype(1.0), l)
    O = O / lsafe[..., None]                                                      # 최종 정규화: O / l
    m_f = np.where(np.isfinite(m), m, dtype(0.0))
    with np.errstate(divide="ignore"):
        lse = ((m_f + np.log2(l)) * dtype(LN2)).astype(dtype)                    # 낡은 m으로도 lse가 정확하다
    stats = dict(n_rescale=n_rescale, n_row_blocks=n_row_blocks, n_blocks=n_blocks, max_log2_p=max_log2_p)
    return O, lse, stats


def flash2_style_forward(Q, K, V, block_n: int = 128, causal: bool = False, mask=None, dtype=np.float32):
    """FA1·FA2식 순전파: 블록마다 항상 alpha = 2^(m_old - m_new)를 곱한다(조건 없음). tau = 0 비교용 독립 구현."""
    Q, K, V = (np.asarray(a, dtype=dtype) for a in (Q, K, V))
    *lead, nq, d = Q.shape
    nk = K.shape[-2]
    keep_all = make_mask(nq, nk, causal, mask)
    scale = dtype(LOG2E / math.sqrt(d))
    m = np.full((*lead, nq), -np.inf, dtype=dtype)
    l = np.zeros((*lead, nq), dtype=dtype)
    O = np.zeros((*lead, nq, V.shape[-1]), dtype=dtype)
    for j0 in range(0, nk, block_n):
        j1 = min(j0 + block_n, nk)
        s = np.matmul(Q, np.swapaxes(K[..., j0:j1, :], -1, -2)) * scale
        s = np.where(keep_all[:, j0:j1], s, dtype(-np.inf))
        m_new = np.maximum(m, s.max(axis=-1))
        m_ref = np.where(np.isfinite(m_new), m_new, dtype(0.0))
        with np.errstate(invalid="ignore"):
            alpha = np.exp2(m - m_new)
        alpha = np.where(np.isnan(alpha), dtype(1.0), alpha)
        p = np.exp2(s - m_ref[..., None])
        l = l * alpha + p.sum(axis=-1)
        O = O * alpha[..., None] + np.matmul(p, V[..., j0:j1, :])
        m = m_new
    O = O / np.where(l == 0, dtype(1.0), l)[..., None]
    return O


def hardware_free_bound_fp32(N: int, T: int, vmax: float) -> float:
    """float32에서 합 N개와 재스케일 T번이 쌓는 오차의 거친 상한: 2 (N + T + 8) u max|v|, u = 2^-24. (03 3.3절)"""
    return 2.0 * (N + T + 8) * 2.0 ** -24 * vmax


# --------------------------------------------------------------------------------------
# 2-CTA 역전파의 dQ 분해 (논문 §3.2.3, Figure 3): 대수 항등식과 atomic 원소 수만 확인한다(커널이 아님)
# --------------------------------------------------------------------------------------
def dq_one_cta(dS_tiles, K_tiles):
    """1-CTA: CTA c가 자기 KV 타일 c의 dS_c(M x N)와 K_c(N x d)로 dQ 부분합 (M x d)를 만들어 전역 dQ에 atomic add.
    반환: dQ, atomic으로 더한 원소 수."""
    dQ = np.zeros((dS_tiles[0].shape[0], K_tiles[0].shape[1]))
    n_atomic = 0
    for dS, K in zip(dS_tiles, K_tiles):
        part = dS @ K
        dQ += part                      # 전역 메모리 atomic add
        n_atomic += part.size
    return dQ, n_atomic


def dq_two_cta(dS_tiles, K_tiles):
    """2-CTA: 쌍이 DSMEM으로 dS 절반을 교환해, CTA r이 자기 M/2 행의 전체 축소(2N)를 한 번에 계산하고 한 번만 atomic add.
    dS_r = [dS_0[행 r 절반], dS_1[행 r 절반]] (M/2 x 2N), K = [K_0; K_1] (2N x d)."""
    M = dS_tiles[0].shape[0]
    K = np.concatenate(K_tiles, axis=0)
    dQ = np.zeros((M, K.shape[1]))
    n_atomic = 0
    for r in range(2):
        rows = slice(r * M // 2, (r + 1) * M // 2)
        dS_r = np.concatenate([t[rows] for t in dS_tiles], axis=1)
        part = dS_r @ K
        dQ[rows] += part
        n_atomic += part.size
    return dQ, n_atomic

