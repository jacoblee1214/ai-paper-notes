"""QLoRA 최소 구현의 결정적 성질 확인. 학습·데이터·표본 평균 없음. 시드 고정, float64.

실행: PYTHONDONTWRITEBYTECODE=1 python -m pytest analysis -q -p no:cacheprovider
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from minimal_impl import (LLAMA, NF4_APPENDIX_E, QLoRALinear, block_cell_masses, block_mass_total, cell_masses,
                          constant_bits_per_param, create_dynamic_map, create_normal_map, dequantize_blockwise,
                          double_dequantize, double_quantize, elo_win_prob, entropy_bits, eq4_literal, fp4_e2m1_table,
                          full_finetune_bytes, int4_table, llama_param_count, lloyd_max, lloyd_max_block,
                          lora_param_count, mse_block_absmax, mse_fixed_sigma, quantize_blockwise, storage_bits)

NF4 = create_normal_map()
HALF_GAP_NF4 = float((NF4[1:] - NF4[:-1]).max() / 2)


# ---------------------------------------------------------------- NF4 값표
def test_nf4_matches_paper_appendix_e():
    # 부록 E의 값은 float32로 기록되어 있어 1e-6 안에서 같다
    assert torch.allclose(NF4, torch.tensor(NF4_APPENDIX_E), atol=1e-6)


def test_nf4_structure_zero_and_asymmetry():
    assert len(NF4) == 16 and len(set(NF4.tolist())) == 16
    assert NF4.min() == -1.0 and NF4.max() == 1.0
    assert (NF4 == 0).sum() == 1                       # 0이 정확히 하나, 값표에 있다
    assert (NF4 < 0).sum() == 7 and (NF4 > 0).sum() == 8  # 비대칭: 음수 7, 양수 8 (논문 3절의 2^(k-1), 2^(k-1)+1에서 0 하나 제거)
    assert bool(torch.all(NF4[1:] > NF4[:-1]))


def test_eq4_literal_reading_is_not_the_table():
    """식 (4)를 글자 그대로 읽으면(i = 0..15) 맨 아래가 Q(0) = -inf이고 위쪽 끝은 없으며, 나머지 15개는 0 중심 대칭이다.
    부록 E의 표(음수 7, 양수 8, 양 끝 +-1)와 다르다. 부록 E는 다른 구성(공식 구현)이다."""
    q = eq4_literal(4)
    assert torch.isinf(q[0]) and q[0] < 0 and torch.isfinite(q[1:]).all()
    assert torch.allclose(q[1:], -q[1:].flip(0), atol=1e-12)   # 유한한 15개는 대칭 (양수 7, 0, 음수 7)
    assert (q == 0).sum() == 1
    finite = q[1:] / q[1:].abs().max()                           # [-1, 1]로 정규화해도 부록 E와 다르다
    assert float((finite - NF4[1:]).abs().max()) > 0.05 and float((finite - NF4[:-1]).abs().max()) > 0.05


def test_nf4_levels_are_normal_quantiles_up_to_scale():
    """양수 8개와 음수 7개는 각각 확률 격자의 N(0,1) 분위수를 최대값 ppf(offset)로 나눈 것."""
    off = 0.9677083
    top = norm.ppf(off)
    pos = norm.ppf(np.linspace(off, 0.5, 9)[:-1])
    neg = norm.ppf(np.linspace(off, 0.5, 8)[:-1])
    assert np.allclose(sorted(NF4[NF4 > 0].tolist()), sorted((pos / top).tolist()), atol=1e-12)
    assert np.allclose(sorted((-NF4[NF4 < 0]).tolist()), sorted((neg / top).tolist()), atol=1e-12)


def test_nf4_bins_are_not_exactly_equal_probability():
    """N(0, (1/ppf(offset))^2) 위에서 각 값이 받는 확률. 합은 1이고 1/16 = 0.0625에서 -11% ~ +14% 벗어난다(고정 sigma)."""
    sigma = 1 / norm.ppf(0.9677083)
    m = cell_masses(NF4, sigma)
    assert abs(m.sum() - 1) < 1e-12
    assert m.max() / m.min() > 1.2 and 0.05 < m.min() < m.max() < 0.075
    # 비교: 같은 조건에서 INT4의 확률은 훨씬 불균등
    mi = cell_masses(int4_table(), sigma)
    assert mi.max() / mi.min() > 3


def test_block_normalized_masses_are_far_from_equal_but_nf4_has_highest_entropy():
    """블록 64 absmax 정규화 뒤의 분포에서 NF4의 항목 확률은 1.7%-9.2%로 균등하지 않다. 그래도 엔트로피는 INT4·FP4보다 크다."""
    assert abs(block_mass_total(64) - 1) < 1e-9
    m = block_cell_masses(NF4, 64)
    assert abs(m.sum() - 1) < 1e-9
    assert m.min() < 0.02 and m.max() > 0.09
    e_nf4 = entropy_bits(m)
    e_int4 = entropy_bits(block_cell_masses(int4_table(), 64))
    e_fp4 = entropy_bits(block_cell_masses(fp4_e2m1_table(), 64))
    assert 3.8 < e_nf4 < 4.0 and e_nf4 > e_fp4 > e_int4


# ---------------------------------------------------------------- 닫힌 식 평균제곱오차
def test_mse_closed_form_matches_direct_quadrature():
    """구간별 닫힌 식 평균제곱오차가 촘촘한 구적(사다리꼴, 결정적)과 맞는다."""
    c = NF4.numpy() * 2.8
    x = np.linspace(-9, 9, 2_000_001)
    q = c[np.abs(x[:, None] - c[None, :]).argmin(1)]
    direct = np.trapz((x - q) ** 2 * norm.pdf(x), x)
    assert abs(direct - mse_fixed_sigma(NF4, 2.8)) < 1e-7


def test_lloyd_max_16_level_known_value_and_optimality():
    a, mse = lloyd_max(16)
    assert abs(mse - 0.0095) < 1e-4                 # 정규분포 16준위 최적 평균제곱오차 (Max 1960 표 값 약 0.0095)
    assert np.allclose(a, -a[::-1], atol=1e-9)      # 대칭
    best_nf4 = min(mse_fixed_sigma(NF4, s) for s in np.linspace(2.0, 3.5, 301))
    assert mse < best_nf4 < 1.06 * mse              # NF4는 MSE 최적이 아니다(최적 scale에서도 4% 가량 큼)


def test_nf4_beats_int4_and_fp4_in_blockwise_mse_with_exact_integral():
    """B = 64, 블록이 i.i.d. N(0,1)일 때 원소당 MSE의 정확한 적분. NF4 < FP4 < INT4."""
    mse = {n: mse_block_absmax(c, 64) for n, c in [("nf4", NF4), ("int4", int4_table()), ("fp4", fp4_e2m1_table())]}
    assert mse["nf4"] < mse["fp4"] < mse["int4"]
    assert abs(mse["nf4"] - 0.00846) < 2e-5
    assert 0.70 < mse["nf4"] / mse["int4"] < 0.76


def test_blockwise_mse_grows_with_block_size_and_pinned_lloyd_max_is_better_than_nf4():
    vals = [mse_block_absmax(NF4, b) for b in (16, 64, 256, 1024)]
    assert vals == sorted(vals)
    opt = lloyd_max_block(64)
    assert opt[0] == -1 and opt[-1] == 1 and not (opt == 0).any()   # 최적 값표에는 0이 없다 (0을 정확히 갖는 제약이 비용)
    assert mse_block_absmax(opt, 64) < mse_block_absmax(NF4, 64) < 1.1 * mse_block_absmax(opt, 64)


# ---------------------------------------------------------------- 블록 absmax 양자화 (식 1-2)
def test_zero_is_exactly_represented_and_padding_is_free():
    x = torch.zeros(10)
    idx, absmax, n = quantize_blockwise(x, NF4, 64)
    assert torch.equal(dequantize_blockwise(idx, absmax, NF4, n), x)


def test_blockwise_reconstruction_error_bound():
    """각 원소의 오차 <= (값표 최대 간격 / 2) * 블록 absmax. 최댓값 원소는 정확히 복원."""
    g = torch.Generator().manual_seed(0)
    x = torch.randn(64 * 7, generator=g) * torch.exp(torch.randn(64 * 7, generator=g))   # 무거운 꼬리
    idx, absmax, n = quantize_blockwise(x, NF4, 64)
    xh = dequantize_blockwise(idx, absmax, NF4, n)
    err = (x - xh).reshape(-1, 64).abs()
    assert bool((err <= HALF_GAP_NF4 * absmax[:, None] + 1e-12).all())
    arg = x.reshape(-1, 64).abs().argmax(1)
    assert torch.allclose(err[torch.arange(len(arg)), arg], torch.zeros(len(arg)), atol=1e-12)


def test_bound_is_tight_at_the_widest_gap_midpoint():
    j = int((NF4[1:] - NF4[:-1]).argmax())
    mid = float((NF4[j] + NF4[j + 1]) / 2) + 1e-9   # 가장 넓은 간격의 중점에서 아주 조금 위(가까운 쪽이 위)
    x = torch.tensor([1.0, mid] + [0.0] * 62)
    idx, absmax, n = quantize_blockwise(x, NF4, 64)
    err = abs(float(x[1] - dequantize_blockwise(idx, absmax, NF4, n)[1]))
    assert abs(err - HALF_GAP_NF4) < 1e-6
    assert j == 0   # 가장 넓은 간격은 [-1, -0.696]


def test_outlier_in_block_costs_precision_of_others():
    """한 블록 안의 이상치 하나가 다른 원소의 오차 상한을 absmax에 비례해 키운다 (블록을 작게 쓰는 이유)."""
    base = torch.linspace(-0.5, 0.5, 64)
    big = base.clone()
    big[0] = 50.0
    e = lambda t: float((t - dequantize_blockwise(*quantize_blockwise(t, NF4, 64)[:2], NF4, 64)).abs()[1:].max())
    assert e(big) > 5 * e(base)


def test_quantization_is_idempotent_without_double_quant():
    g = torch.Generator().manual_seed(1)
    x = torch.randn(64 * 5, generator=g)
    idx, absmax, n = quantize_blockwise(x, NF4, 64)
    xh = dequantize_blockwise(idx, absmax, NF4, n)
    idx2, absmax2, _ = quantize_blockwise(xh, NF4, 64)
    assert torch.equal(idx, idx2) and torch.allclose(absmax, absmax2)


# ---------------------------------------------------------------- 이중 양자화와 메모리 산술
def test_double_quantization_overhead_is_0_127_bits():
    assert constant_bits_per_param(64, 256, double_quant=False) == 0.5            # 32/64
    dq = constant_bits_per_param(64, 256, double_quant=True)
    assert dq == 8 / 64 + 32 / (64 * 256) == 0.126953125                          # 논문 0.127
    assert 0.5 - dq == 0.373046875                                                  # 논문 0.373
    assert round(dq, 3) == 0.127 and round(0.5 - dq, 3) == 0.373


def test_65b_saving_is_about_3gb():
    n = llama_param_count(LLAMA["65B"])["total"]
    saved_bytes = n * (0.5 - constant_bits_per_param()) / 8
    assert 3.0e9 < saved_bytes < 3.1e9                                              # 논문 "약 3 GB"


def test_storage_bits_exact_counts_and_asymptote():
    n = 64 * 256 * 40                           # 블록 수가 256의 배수
    assert storage_bits(n, double_quant=False) == 4 * n + 32 * (n // 64)
    nb = n // 64
    assert storage_bits(n, double_quant=True) == 4 * n + 8 * nb + 32 * (nb // 256) + 32
    big = 64 * 256 * 4096
    assert abs(storage_bits(big) / big - (4 + 0.126953125)) < 1e-4
    assert storage_bits(1000) > 4 * 1000        # 채움 포함


def test_block_size_tradeoff_table():
    # B = 32, 64, 128, 256 에서 상수 오버헤드 (DQ 없음 / 있음): 1, 0.5, 0.25, 0.125 대 0.254, 0.127, 0.0635, 0.0317
    assert [constant_bits_per_param(b, double_quant=False) for b in (32, 64, 128, 256)] == [1.0, 0.5, 0.25, 0.125]
    dq = [constant_bits_per_param(b) for b in (32, 64, 128, 256)]
    assert all(abs(d - (8 / b + 32 / (b * 256))) < 1e-15 for d, b in zip(dq, (32, 64, 128, 256)))
    assert dq[1] < 0.128 and dq[0] > 0.25


def test_double_quantization_roundtrip_error_is_small_relative():
    g = torch.Generator().manual_seed(2)
    x = torch.randn(64 * 600, generator=g)
    _, absmax, _ = quantize_blockwise(x, NF4, 64)
    state = double_quantize(absmax)
    ah = double_dequantize(state)
    assert ah.shape == absmax.shape
    rel = ((ah - absmax).abs() / absmax).max()
    assert rel < 0.02                            # absmax는 2.5-4 사이에 몰려 평균을 빼면 8비트로 충분히 정밀
    assert abs(float(state.offset) - float(absmax.mean())) < 1e-12


def test_dynamic_map_properties():
    m = create_dynamic_map()
    assert len(m) == 256 and len(set(m.tolist())) == 256
    assert (m == 0).sum() == 1 and m.max() == 1.0 and m.min() > -1.0   # +1.0은 있고 -1.0은 없다
    assert bool(torch.all(m[1:] > m[:-1]))


# ---------------------------------------------------------------- QLoRA 선형층 (식 5)
def _layer(r=8, seed=0, dq=True):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(64, 48, generator=g) * 0.05
    return w, QLoRALinear(w, r=r, alpha=16, double_quant=dq, generator=g), g


def test_b_zero_init_output_equals_quantized_base_not_pretrained():
    w, layer, g = _layer()
    x = torch.randn(4, 64, generator=g)
    y = layer(x)
    assert torch.allclose(y, x @ layer.dequant_weight(), atol=1e-14)             # 어댑터 항이 정확히 0
    assert float((y - x @ w).abs().max().detach()) > 1e-3                                  # 원래 사전학습 가중치의 출력과는 다르다


def test_forward_equals_eq5_and_direct_computation():
    w, layer, g = _layer()
    with torch.no_grad():
        layer.L2.copy_(torch.randn(8, 48, generator=g) * 0.1)
    x = torch.randn(3, 64, generator=g)
    idx, absmax, n = quantize_blockwise(w, NF4, 64)
    c_hat = double_dequantize(double_quantize(absmax))
    w_hat = dequantize_blockwise(idx, c_hat, NF4, n, w.shape)                      # doubleDequant (식 6)
    y_direct = x @ w_hat + (16 / 8) * x @ layer.L1 @ layer.L2                      # 식 (5)
    assert torch.allclose(layer(x), y_direct, atol=1e-12)


def test_double_dequant_differs_slightly_from_single_dequant():
    w, layer_dq, _ = _layer(dq=True)
    _, layer_sq, _ = _layer(dq=False)
    d = (layer_dq.dequant_weight() - layer_sq.dequant_weight()).abs().max()
    assert 0 < float(d) < 0.02 * float(w.abs().max())


def test_gradients_match_closed_form_and_base_has_no_weight_gradient():
    w, layer, g = _layer()
    with torch.no_grad():
        layer.L2.copy_(torch.randn(8, 48, generator=g) * 0.1)
    x = torch.randn(5, 64, generator=g, requires_grad=True)
    gy = torch.randn(5, 48, generator=g)
    (layer(x) * gy).sum().backward()
    s = 16 / 8
    wd = layer.dequant_weight()
    assert torch.allclose(layer.L2.grad, s * (x.detach() @ layer.L1).T @ gy, atol=1e-12)
    assert torch.allclose(layer.L1.grad, s * x.detach().T @ (gy @ layer.L2.T), atol=1e-12)
    # 입력 기울기는 역양자화된 가중치를 지난다 (본문 3절의 dE/dX = dE/dY * dY/dX 는 dequant 가중치 W^BF16으로 계산)
    assert torch.allclose(x.grad, gy @ (wd + s * layer.L1 @ layer.L2).T, atol=1e-12)
    assert all(not p.requires_grad for p in layer.buffers()) and len(list(layer.parameters())) == 2


def test_first_step_gradient_of_L1_is_zero_when_L2_is_zero():
    """L2 = 0 초기화에서는 첫 스텝에 L1의 기울기가 정확히 0이고 L2만 갱신된다."""
    w, layer, g = _layer()
    x = torch.randn(5, 64, generator=g)
    layer(x).pow(2).sum().backward()
    assert float(layer.L1.grad.abs().max()) == 0.0 and float(layer.L2.grad.abs().max()) > 0


def test_quantization_error_svd_correction_is_eckart_young():
    """LoftQ식(후속 연구) 보정의 정량 확인 없이도, 정규 i.i.d. 가중치의 양자화 오차에서 랭크 r 보정이 줄이는 몫은 상위 r개 특이값의 제곱합이다."""
    w, layer, _ = _layer(dq=False)
    e = w - layer.dequant_weight()
    u, s, vt = torch.linalg.svd(e, full_matrices=False)
    r = 8
    approx = (u[:, :r] * s[:r]) @ vt[:r]
    assert abs(float(((e - approx) ** 2).sum()) - float((s[r:] ** 2).sum())) < 1e-12
    frac = float((s[:r] ** 2).sum() / (s ** 2).sum())
    assert frac < 3 * r / min(e.shape)            # 양자화 오차는 잡음 같아서 랭크 8이 전체 에너지의 일부만 잡는다


def test_bf16_compute_dtype_rounding_is_within_half_ulp():
    w, layer, _ = _layer(dq=True)
    wd = layer.dequant_weight()
    wb = wd.to(torch.bfloat16).to(torch.float64)
    rel = ((wb - wd).abs() / wd.abs().clamp_min(1e-30))[wd != 0]
    assert float(rel.max()) <= 2 ** -8 + 1e-12     # bf16은 가수 8비트(저장 7): 상대 반올림 오차 상한 2^-8


# ---------------------------------------------------------------- 파라미터 수·메모리 산술
def test_llama_param_counts():
    got = {k: llama_param_count(v)["total"] / 1e9 for k, v in LLAMA.items()}
    assert abs(got["7B"] - 6.738) < 0.005 and abs(got["13B"] - 13.016) < 0.005
    assert abs(got["33B"] - 32.529) < 0.005 and abs(got["65B"] - 65.286) < 0.005   # LLaMA 논문의 6.7, 13.0, 32.5, 65.2(B)와 같은 자릿수


def test_780gb_claim_equals_12_bytes_per_param():
    gb = full_finetune_bytes(llama_param_count(LLAMA["65B"])["total"]) / 1e9
    assert abs(gb - 783.4) < 0.5                                                      # 논문 서론 ">780 GB"


def test_lora_parameter_fraction_depends_heavily_on_targets():
    c = LLAMA["7B"]
    n = llama_param_count(c)["total"]
    all64 = lora_param_count(c, 64, "all")
    qv64 = lora_param_count(c, 64, "qv")
    assert all64 == 159_907_840 and abs(all64 / n - 0.0237) < 0.0005                # 부록 B.2 설정(r = 64, 모든 선형층): 약 2.4%
    assert abs(qv64 / n - 0.0050) < 0.0003                                            # 흔한 q, v 설정(r = 64): 0.5%
    assert lora_param_count(c, 8, "qv") / n < 0.001                                   # r = 8, q·v: 0.06%


def test_elo_arithmetic_from_paper_text():
    assert abs(elo_win_prob(100) - 0.640) < 0.001                                     # 본문 "약 65%"
    assert abs((elo_win_prob(10) - 0.5) - 0.0144) < 0.0005                            # "10점 ~ 1.5%"
    assert abs(elo_win_prob(1348 - 1176) - 0.5 - 0.23) < 0.005                        # 본문 "20% 추가"는 약 23%
    assert abs(elo_win_prob(1023 - 1176) - 0.293) < 0.001 and abs(elo_win_prob(1009 - 1176) - 0.276) < 0.001
