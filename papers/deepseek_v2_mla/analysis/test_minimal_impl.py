"""MLA 최소 구현의 성질 시험. 학습 없음, 무작위 초기화, float64, CPU, 시드 고정.

실행: python3 -m pytest analysis/test_minimal_impl.py -q
"""
import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from minimal_impl import (  # noqa: E402
    DEEPSEEK_67B, DEEPSEEK_V2, DEEPSEEK_V2_LITE, MLA, MLAConfig, absorbed_matrix, apply_rope, coupled_rope_scores_direct,
    coupled_rope_scores_single_absorbed, coupled_rope_scores_via_matrices, decode_flops_absorbed, decode_flops_naive,
    deepseek_moe_params, gqa_as_mla, gqa_equivalent_groups, gqa_forward, gqa_kv_elems_dense_llama, kv_gqa, kv_mha, kv_mla,
    kv_mla_expanded, kv_mqa, mla_attention_params, mla_kv_elems_model, rope_matrix,
)

torch.set_default_dtype(torch.float64)

CFGS = [
    MLAConfig(d_model=64, n_heads=4, d_head=16, d_c=24, d_rope=8, d_cq=32),               # V2 형태(질의 압축)
    MLAConfig(d_model=64, n_heads=4, d_head=16, d_c=24, d_rope=8, d_cq=None),             # V2-Lite 형태
    MLAConfig(d_model=48, n_heads=6, d_head=8, d_c=16, d_rope=4, d_cq=20, d_v=12),        # d_v != d_h
    MLAConfig(d_model=64, n_heads=4, d_head=16, d_c=24, d_rope=0, d_cq=32),               # RoPE 경로 없음
    MLAConfig(d_model=128, n_heads=8, d_head=32, d_c=64, d_rope=16, d_cq=96),             # 더 큰 크기
]


def inputs(cfg, B=2, N=23, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, N, cfg.d_model, generator=g), torch.arange(N)


# ---------------------------------------------------------------------------
# 0. 독립 참조: 식 (7)-(19)를 토큰·head 루프로 (naive 구현 자체의 검증)
# ---------------------------------------------------------------------------
def reference_loop(m: MLA, h, pos):
    cfg = m.cfg
    B, N, _ = h.shape
    H, dh, dr, dv = cfg.n_heads, cfg.d_head, cfg.d_rope, cfg.dv
    out = torch.zeros(B, N, cfg.d_model)
    for b in range(B):
        c_kv = h[b] @ m.w_dkv.T
        if m.latent_norm:
            c_kv = c_kv * torch.rsqrt(c_kv.pow(2).mean(-1, keepdim=True) + 1e-6) * m.gamma_kv
        k_c = (c_kv @ m.w_uk.T).view(N, H, dh)
        v_c = (c_kv @ m.w_uv.T).view(N, H, dv)
        if dr:
            k_r = apply_rope(h[b] @ m.w_kr.T, pos, m.rope_base)
        if cfg.d_cq is not None:
            c_q = h[b] @ m.w_dq.T
            if m.latent_norm:
                c_q = c_q * torch.rsqrt(c_q.pow(2).mean(-1, keepdim=True) + 1e-6) * m.gamma_q
        else:
            c_q = h[b]
        q_c = (c_q @ m.w_uq.T).view(N, H, dh)
        q_r = apply_rope((c_q @ m.w_qr.T).view(N, H, dr).transpose(0, 1), pos, m.rope_base).transpose(0, 1) if dr else None
        for t in range(N):
            heads = []
            for i in range(H):
                q = q_c[t, i] if not dr else torch.cat([q_c[t, i], q_r[t, i]])
                logits = []
                for j in range(t + 1):
                    k = k_c[j, i] if not dr else torch.cat([k_c[j, i], k_r[j]])
                    logits.append(q @ k / math.sqrt(dh + dr))
                a = torch.softmax(torch.stack(logits), 0)
                heads.append(sum(a[j] * v_c[j, i] for j in range(t + 1)))
            out[b, t] = m.w_o @ torch.cat(heads)
    return out


@pytest.mark.parametrize("cfg", CFGS[:3])
@pytest.mark.parametrize("ln", [False, True])
def test_naive_matches_loop_reference(cfg, ln):
    m = MLA(cfg, latent_norm=ln, seed=4)
    h, pos = inputs(cfg, B=2, N=9, seed=5)
    out, _ = m.forward_naive(h, pos)
    assert torch.allclose(out, reference_loop(m, h, pos), atol=1e-11)


# ---------------------------------------------------------------------------
# 1. 흡수형 = 원래형 (요구 시험 1)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("cfg", CFGS)
@pytest.mark.parametrize("ln", [False, True])
@pytest.mark.parametrize("merge", [False, True])
def test_absorbed_equals_naive(cfg, ln, merge):
    m = MLA(cfg, latent_norm=ln, seed=1)
    h, pos = inputs(cfg, seed=2)
    a, ca = m.forward_naive(h, pos)
    b, cb = m.forward_absorbed(h, pos, merge=merge)
    assert torch.allclose(a, b, atol=1e-11, rtol=1e-10)
    assert torch.equal(ca["c_kv"], cb["c_kv"])           # 같은 캐시를 쓴다


def test_absorbed_equals_naive_long_sequence():
    """길이 512, d_model 256 (맥 구현 모드 상한)에서도 같다."""
    cfg = MLAConfig(d_model=256, n_heads=8, d_head=32, d_c=64, d_rope=16, d_cq=96)
    m = MLA(cfg, latent_norm=True, seed=7)
    h, pos = inputs(cfg, B=1, N=512, seed=8)
    a, _ = m.forward_naive(h, pos)
    b, _ = m.forward_absorbed(h, pos)
    assert (a - b).abs().max().item() < 1e-10


def test_absorbed_weight_shapes_and_sizes():
    cfg = CFGS[0]
    m = MLA(cfg)
    w_qabs, w_oabs = m.absorbed_weights()
    assert w_qabs.shape == (cfg.n_heads, cfg.d_c, cfg.dq_in)
    assert w_oabs.shape == (cfg.n_heads, cfg.d_model, cfg.d_c)


def test_gradient_agrees_between_forms():
    """autograd로 입력 기울기를 한 번 계산해 두 경로를 맞춘다(가중치 갱신 없음)."""
    cfg = CFGS[0]
    m = MLA(cfg, latent_norm=True, seed=3)
    h, pos = inputs(cfg, B=1, N=15, seed=4)
    g = torch.Generator().manual_seed(9)
    w = torch.randn(1, 15, cfg.d_model, generator=g)
    grads = []
    for fn in (m.forward_naive, m.forward_absorbed):
        x = h.clone().requires_grad_(True)
        (fn(x, pos)[0] * w).sum().backward()
        grads.append(x.grad)
    assert torch.allclose(grads[0], grads[1], atol=1e-10)


# ---------------------------------------------------------------------------
# 2. 캐시: 증분 디코딩 = 전체 계산, 캐시는 d_c + d_r 원소
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("form", ["forward_naive", "forward_absorbed"])
@pytest.mark.parametrize("cfg", CFGS[:2])
def test_incremental_decode_equals_full(form, cfg):
    m = MLA(cfg, latent_norm=True, seed=5)
    h, pos = inputs(cfg, B=2, N=14, seed=6)
    fn = getattr(m, form)
    full, _ = fn(h, pos)
    out, cache = fn(h[:, :9], pos[:9])                         # prefill 9개
    outs = [out]
    for t in range(9, 14):                                     # 한 토큰씩
        o, cache = fn(h[:, t:t + 1], pos[t:t + 1], cache)
        outs.append(o)
    assert torch.allclose(torch.cat(outs, 1), full, atol=1e-11)


def test_cache_has_dc_plus_dr_elements_per_token_and_no_head_axis():
    cfg = CFGS[0]
    m = MLA(cfg)
    h, pos = inputs(cfg, B=3, N=17)
    _, cache = m.forward_absorbed(h, pos)
    assert cache["c_kv"].shape == (3, 17, cfg.d_c)
    assert cache["k_r"].shape == (3, 17, cfg.d_rope)
    per_token = cache["c_kv"].shape[-1] + cache["k_r"].shape[-1]
    assert per_token == kv_mla(cfg.d_c, cfg.d_rope)
    # head 수를 바꿔도 캐시 크기는 같다(잠재 벡터와 분리 키는 head 공유)
    big = MLAConfig(d_model=64, n_heads=16, d_head=4, d_c=24, d_rope=8, d_cq=32)
    _, c2 = MLA(big).forward_absorbed(h, pos)
    assert c2["c_kv"].shape == cache["c_kv"].shape and c2["k_r"].shape == cache["k_r"].shape


def test_cache_has_no_dependence_on_query_side():
    """캐시는 h에서만 정해진다: 질의 가중치를 바꿔도 캐시는 같다."""
    cfg = CFGS[0]
    m1, m2 = MLA(cfg, seed=1), MLA(cfg, seed=1)
    with torch.no_grad():
        m2.w_uq.mul_(3.0)
        m2.w_dq.add_(0.1)
    h, pos = inputs(cfg)
    _, a = m1.forward_absorbed(h, pos)
    _, b = m2.forward_absorbed(h, pos)
    assert torch.equal(a["c_kv"], b["c_kv"]) and torch.equal(a["k_r"], b["k_r"])


# ---------------------------------------------------------------------------
# 3. 분리 RoPE: 위치 이동 성질 (요구 시험 3)
# ---------------------------------------------------------------------------
def test_rope_matrix_matches_apply_and_composes():
    dim = 12
    x = torch.randn(5, dim, generator=torch.Generator().manual_seed(0))
    pos = torch.arange(5)
    rot = torch.stack([rope_matrix(float(p), dim) @ x[i] for i, p in enumerate(pos)])
    assert torch.allclose(apply_rope(x, pos), rot, atol=1e-12)
    a, b = 7.0, 19.0
    assert torch.allclose(rope_matrix(a, dim).T @ rope_matrix(b, dim), rope_matrix(b - a, dim), atol=1e-12)


@pytest.mark.parametrize("shift", [1, 37, 1000])
@pytest.mark.parametrize("form", ["forward_naive", "forward_absorbed"])
def test_output_invariant_to_global_position_shift(form, shift):
    """content 경로는 위치를 모르고 RoPE 경로는 상대 위치만 쓰므로, 모든 위치를 같은 만큼 옮겨도 출력이 같다."""
    cfg = CFGS[0]
    m = MLA(cfg, seed=2)
    h, pos = inputs(cfg, N=20, seed=3)
    a, _ = getattr(m, form)(h, pos)
    b, _ = getattr(m, form)(h, pos + shift)
    assert torch.allclose(a, b, atol=1e-9)


def test_rope_part_score_depends_only_on_relative_position():
    dr = 8
    g = torch.Generator().manual_seed(1)
    q, k = torch.randn(1, dr, generator=g), torch.randn(1, dr, generator=g)
    scores = []
    for t, j in [(5, 2), (105, 102), (3005, 3002)]:             # 모두 t - j = 3
        scores.append((apply_rope(q, torch.tensor([t])) @ apply_rope(k, torch.tensor([j])).T).item())
    assert max(scores) - min(scores) < 1e-9
    other = (apply_rope(q, torch.tensor([5])) @ apply_rope(k, torch.tensor([1])).T).item()   # t - j = 4
    assert abs(other - scores[0]) > 1e-3


def test_position_shift_breaks_if_rope_removed_from_shared_key_only_partially():
    """대조: 질의 쪽만 위치를 옮기면(상대 위치가 바뀌면) 출력이 달라진다. 위 불변성이 자명하지 않다는 확인."""
    cfg = CFGS[0]
    m = MLA(cfg, seed=2)
    h, pos = inputs(cfg, N=12, seed=3)
    _, _, q_r, _, k_r = m._project(h, pos)
    _, _, q_r2, _, _ = m._project(h, pos + 5)
    s1 = q_r @ k_r[:, None].transpose(-1, -2)
    s2 = q_r2 @ k_r[:, None].transpose(-1, -2)
    assert (s1 - s2).abs().max().item() > 1e-3


# ---------------------------------------------------------------------------
# 4. RoPE를 압축 경로(k^C)에 넣으면 흡수가 성립하지 않는다 (요구 시험 4)
# ---------------------------------------------------------------------------
def make_family(dh=8, dq=20, dc=14, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(dh, dq, generator=g) / math.sqrt(dq), torch.randn(dh, dc, generator=g) / math.sqrt(dc)


def test_coupled_rope_score_needs_position_dependent_matrix():
    w_uq_h, w_uk_h = make_family()
    g = torch.Generator().manual_seed(3)
    c_q, c_kv = torch.randn(10, 20, generator=g), torch.randn(10, 14, generator=g)
    pos = torch.arange(10)
    direct = coupled_rope_scores_direct(c_q, c_kv, w_uq_h, w_uk_h, pos, pos)
    via = coupled_rope_scores_via_matrices(c_q, c_kv, w_uq_h, w_uk_h, pos, pos)
    assert torch.allclose(direct, via, atol=1e-11)                 # 쌍마다 M_{j-t}를 쓰면 정확하다
    single = coupled_rope_scores_single_absorbed(c_q, c_kv, w_uq_h, w_uk_h)
    rel = (single - direct).norm() / direct.norm()
    assert rel > 0.1                                               # 흡수 행렬 하나(M_0)는 크게 틀린다


def test_single_absorbed_matrix_is_exact_only_at_zero_offset():
    w_uq_h, w_uk_h = make_family()
    g = torch.Generator().manual_seed(4)
    c_q, c_kv = torch.randn(6, 20, generator=g), torch.randn(6, 14, generator=g)
    pos = torch.arange(6)
    direct = coupled_rope_scores_direct(c_q, c_kv, w_uq_h, w_uk_h, pos, pos)
    single = coupled_rope_scores_single_absorbed(c_q, c_kv, w_uq_h, w_uk_h)
    assert torch.allclose(direct.diagonal(), single.diagonal(), atol=1e-11)   # 같은 위치(delta = 0)에서만 같다
    off = ~torch.eye(6, dtype=torch.bool)
    assert (direct - single)[off].abs().max().item() > 1e-2


def rank_of_family(w_uq_h, w_uk_h, deltas, base):
    stack = torch.stack([absorbed_matrix(w_uq_h, w_uk_h, float(d), base).flatten() for d in deltas])
    s = torch.linalg.svdvals(stack)
    return int((s > s[0] * 1e-9).sum()), s


def test_family_of_absorbed_matrices_has_rank_dh_with_rope():
    """M_delta = W^UQ^T R(delta) W^UK 는 cos, sin(theta_f delta)의 선형결합이라 delta를 훑은 행렬 모음의 계수가 정확히 d_h다.
    RoPE가 없으면(R = I) 모음은 한 행렬이라 계수 1."""
    dh = 8
    w_uq_h, w_uk_h = make_family(dh=dh)
    r, _ = rank_of_family(w_uq_h, w_uk_h, range(0, 48), base=30.0)
    assert r == dh
    none = torch.stack([(w_uq_h.T @ w_uk_h).flatten()] * 48)
    s = torch.linalg.svdvals(none)
    assert int((s > s[0] * 1e-9).sum()) == 1


@pytest.mark.parametrize("dh", [4, 6, 10])
def test_family_rank_equals_head_dim(dh):
    w_uq_h, w_uk_h = make_family(dh=dh, seed=dh)
    r, _ = rank_of_family(w_uq_h, w_uk_h, range(0, 60), base=25.0)
    assert r == dh


def test_decoupled_design_has_no_position_inside_latent_path():
    """분리 설계에서는 점수의 content 부분이 위치와 무관하다: 위치를 바꿔도 q_lat . c_j가 변하지 않는다."""
    cfg = CFGS[0]
    m = MLA(cfg, seed=2)
    h, pos = inputs(cfg, N=10, seed=3)
    _, q_c1, _, c1, _ = m._project(h, pos)
    _, q_c2, _, c2, _ = m._project(h, pos + 123)
    assert torch.equal(q_c1, q_c2) and torch.equal(c1, c2)


# ---------------------------------------------------------------------------
# 5. 저랭크 구조와 GQA 포함 관계
# ---------------------------------------------------------------------------
def test_stacked_keys_have_rank_at_most_dc():
    """k^C = W^UK c^KV 이므로 모든 head의 키를 쌓은 (n_h d_h) 차원 벡터들은 d_c 차원 부분공간에 있다."""
    cfg = MLAConfig(d_model=64, n_heads=8, d_head=16, d_c=20, d_rope=0)   # n_h d_h = 128 > d_c
    m = MLA(cfg)
    h, _ = inputs(cfg, B=1, N=100)
    _, _, _, c_kv, _ = m._project(h, torch.arange(100))
    keys = c_kv[0] @ m.w_uk.T
    assert keys.shape[-1] == 128
    s = torch.linalg.svdvals(keys)
    assert int((s > s[0] * 1e-9).sum()) == cfg.d_c


@pytest.mark.parametrize("H,G", [(4, 4), (4, 2), (4, 1), (6, 3), (8, 2)])
def test_gqa_is_special_case_of_mla_with_same_cache_size(H, G):
    """GQA(MHA, MQA 포함)는 d_c = 2 G d_h, W^UK, W^UV = 0/1 선택행렬인 MLA다. 캐시 원소 수도 같다(2 G d_h)."""
    d, dh, N = 48, 8, 17
    g = torch.Generator().manual_seed(H * 10 + G)
    w_q, w_o = torch.randn(H * dh, d, generator=g) / 7, torch.randn(d, H * dh, generator=g) / 7
    w_k, w_v = torch.randn(G * dh, d, generator=g) / 7, torch.randn(G * dh, d, generator=g) / 7
    h = torch.randn(2, N, d, generator=g)
    ref = gqa_forward(h, w_q, w_k, w_v, w_o, H, G, dh)
    m = gqa_as_mla(w_q, w_k, w_v, w_o, H, G, dh, d)
    out, cache = m.forward_naive(h, torch.arange(N))
    out_abs, _ = m.forward_absorbed(h, torch.arange(N))
    assert torch.allclose(out, ref, atol=1e-11)
    assert torch.allclose(out_abs, ref, atol=1e-11)
    assert cache["c_kv"].shape[-1] == kv_gqa(G, dh)


def test_generic_mla_heads_do_not_share_keys_but_gqa_group_heads_do():
    d, H, G, dh = 48, 4, 2, 8
    g = torch.Generator().manual_seed(0)
    w = lambda o, i: torch.randn(o, i, generator=g) / 7
    m = gqa_as_mla(w(H * dh, d), w(G * dh, d), w(G * dh, d), w(d, H * dh), H, G, dh, d)
    h = torch.randn(1, 6, d, generator=g)
    k = (m._project(h, torch.arange(6))[3] @ m.w_uk.T).view(1, 6, H, dh)
    assert torch.equal(k[:, :, 0], k[:, :, 1]) and not torch.equal(k[:, :, 1], k[:, :, 2])   # 그룹 안은 같은 키
    gen = MLA(MLAConfig(d_model=d, n_heads=H, d_head=dh, d_c=2 * G * dh, d_rope=0))
    kg = (gen._project(h, torch.arange(6))[3] @ gen.w_uk.T).view(1, 6, H, dh)
    assert not torch.allclose(kg[:, :, 0], kg[:, :, 1])                                       # 일반 MLA는 head마다 다른 키


# ---------------------------------------------------------------------------
# 6. KV 캐시 산술 (논문 Table 1, Table 9, 그림 1(b), 요구 시험 2)
# ---------------------------------------------------------------------------
def test_table1_v2_values_and_gqa_2_25_groups():
    nh, dh, dc, dr = 128, 128, 512, 64
    assert dc == 4 * dh and dr == dh // 2
    assert kv_mla(dc, dr) == 576 == 4.5 * dh                      # Table 1의 "9/2 d_h"
    assert kv_mha(nh, dh) == 32768
    assert gqa_equivalent_groups(dc, dr, dh) == 2.25               # "GQA 2.25그룹 상당"
    assert kv_gqa(2.25, dh) == kv_mla(dc, dr)
    assert kv_mqa(dh) == 256 and kv_mla(dc, dr) / kv_mqa(dh) == 2.25   # MQA의 2.25배


def test_v2_per_token_cache_and_ratio_to_mha():
    L = DEEPSEEK_V2["num_hidden_layers"]
    assert mla_kv_elems_model(DEEPSEEK_V2) == 34560 == 576 * L
    mha = kv_mha(128, 128) * L
    assert mha == 1_966_080
    assert mla_kv_elems_model(DEEPSEEK_V2) / mha == pytest.approx(0.017578125)   # 1.76%, 즉 MHA 대비 56.9분의 1


def test_93_3_percent_is_mla_times_kv_quantization_not_mla_alone():
    """Fig 1(b), 초록의 'KV 캐시 93.3% 감소'. 67B(GQA 8그룹, BF16 가정) 대비 원소 수는 82.2%만 줄고,
    3.2.3절의 KV 6비트 양자화(평균)를 곱해야 93.3%가 나온다."""
    v2 = mla_kv_elems_model(DEEPSEEK_V2)
    b67 = gqa_kv_elems_dense_llama(DEEPSEEK_67B)
    assert b67 == 194_560
    elems = v2 / b67
    assert round(100 * (1 - elems), 1) == 82.2
    with_quant = elems * 6 / 16
    assert round(100 * (1 - with_quant), 1) == 93.3
    assert abs(100 * (1 - with_quant) - 93.3) < 0.05


def test_table9_kv_cache_columns():
    # 작은 MoE(V2-Lite 형태, 27층, 16 head x 128)
    small_mha = kv_mha(16, 128) * 27
    small_mla = kv_mla(512, 64) * 27
    assert round(small_mha / 1000, 1) == 110.6 and round(small_mla / 1000, 1) == 15.6
    assert round(100 * small_mla / small_mha) == 14
    # 큰 MoE(60층, MLA는 V2와 같은 576): MHA는 n_h d_h = 7168이어야 860.2K가 된다
    large_mla = kv_mla(512, 64) * 60
    large_mha = 2 * 7168 * 60
    assert round(large_mla / 1000, 1) == 34.6 and round(large_mha / 1000, 1) == 860.2
    assert round(100 * large_mla / large_mha) == 4


def test_hf_reference_cache_is_expanded_not_latent():
    """공식 HF 참조 구현(modeling_deepseek.py)은 past_key_value.update에 head별로 펼친 k, v를 넣는다(정적 대조).
    그 크기는 토큰·층당 128 x (128 + 64) + 128 x 128 = 40,960이고 MLA 잠재 캐시(576)의 71배, MHA(32,768)보다 크다."""
    e = kv_mla_expanded(128, 128, 64, 128)
    assert e == 40960
    assert e / kv_mla(512, 64) == pytest.approx(71.11, abs=0.01)
    assert e > kv_mha(128, 128)


# ---------------------------------------------------------------------------
# 7. 디코딩 연산량과 읽는 양
# ---------------------------------------------------------------------------
V2_ATTN = MLAConfig(d_model=5120, n_heads=128, d_head=128, d_c=512, d_rope=64, d_cq=1536)


def test_absorbed_decode_core_flops_per_cached_token():
    L = 4096
    per_tok = 2 * 128 * (512 + 64) + 2 * 128 * 512                    # 점수 + 값 합
    assert per_tok == 278_528
    base = decode_flops_absorbed(V2_ATTN, L)
    assert base == L * per_tok + 2 * 128 * 128 * 512 + 2 * 128 * 128 * 512   # 길이와 무관한 두 항
    expanded = 2 * 128 * (128 + 64) + 2 * 128 * 128                    # 펼친 K, V 위의 핵심 연산
    assert expanded == 81_920
    assert per_tok / expanded == pytest.approx(3.4, abs=0.01)


def test_naive_recompute_costs_two_orders_more_than_absorbed():
    L = 4096
    r = decode_flops_naive(V2_ATTN, L, recompute=True) / decode_flops_absorbed(V2_ATTN, L)
    assert 100 < r < 130                                                # 약 120배: 길이 L 전체의 식 (10), (11) 재계산
    assert decode_flops_naive(V2_ATTN, L, recompute=False) < decode_flops_absorbed(V2_ATTN, L)


def test_absorbed_arithmetic_intensity_exceeds_mha_by_head_sharing():
    """흡수형은 head 128개가 캐시 한 벡터(576원소)를 공유해 읽기 한 원소당 FLOPs가 크다. MHA 디코딩은 원소당 약 2 FLOPs."""
    per_tok = 2 * 128 * (512 + 64) + 2 * 128 * 512
    assert per_tok / 576 == pytest.approx(483.6, abs=0.1)
    mha_per_elem = (2 * 128 * 128 * 2) / (2 * 128 * 128)               # 키·값 원소 하나당 곱셈-덧셈 1회 = 2 FLOPs
    assert mha_per_elem == 2.0


# ---------------------------------------------------------------------------
# 8. 파라미터 산술: 236B, 21B (요구 시험 5의 일부)
# ---------------------------------------------------------------------------
def test_v2_total_params_equals_hf_safetensors_total_exactly():
    p = deepseek_moe_params(DEEPSEEK_V2)
    assert p["total"] == 235_741_434_880
    assert 2 * p["total"] == 471_482_869_760                           # HF model.safetensors.index.json metadata.total_size (BF16)
    assert round(p["total"] / 1e9) == 236


def test_v2_active_params_round_to_21b():
    p = deepseek_moe_params(DEEPSEEK_V2)
    assert round(p["active_both_emb"] / 1e9) == 21 and round(p["active_lm_head_only"] / 1e9) == 21
    assert round(p["active_no_emb"] / 1e9) == 20
    assert p["active_lm_head_only"] == 20_851_512_320


def test_lite_params_match_paper_and_hf():
    p = deepseek_moe_params(DEEPSEEK_V2_LITE)
    assert p["total"] == 15_706_484_224 and 2 * p["total"] == 31_412_968_448
    assert round(p["total"] / 1e9, 1) == 15.7
    assert abs(p["active_lm_head_only"] / 1e9 - 2.4) < 0.06           # 논문 2.4B, 우리 2.45B(lm_head만)


def test_mla_attention_params_vs_mha():
    a = mla_attention_params(DEEPSEEK_V2)
    assert a["total"] == 149_227_520
    mha = 4 * 128 * 128 * 5120
    assert mha == 335_544_320
    assert a["total"] / mha == pytest.approx(0.4447, abs=1e-4)


def test_merging_absorbed_weights_inflates_parameters():
    """W^UK를 W^UQ에, W^UV를 W^O에 '합쳐' 저장하면 가중치가 늘어난다(V2 수치). 곱셈 순서만 바꾸면 늘지 않는다."""
    nh, dh, dc, dq, d = 128, 128, 512, 1536, 5120
    merged_q = nh * dc * dq
    separate_q = nh * dh * dq + nh * dh * dc
    merged_o = nh * d * dc
    separate_o = nh * dh * d + nh * dh * dc
    assert (merged_q, separate_q) == (100_663_296, 33_554_432)
    assert (merged_o, separate_o) == (335_544_320, 92_274_688)
    assert merged_q / separate_q == 3.0 and merged_o / separate_o == pytest.approx(3.636, abs=0.001)
    cfg = MLAConfig(d_model=64, n_heads=4, d_head=16, d_c=24, d_rope=8, d_cq=32)   # 작은 모듈에서도 같은 식
    wq, wo = MLA(cfg).absorbed_weights()
    assert wq.numel() == 4 * 24 * 32 and wo.numel() == 4 * 64 * 24


def test_param_count_of_module_matches_formula():
    cfg = MLAConfig(d_model=64, n_heads=4, d_head=16, d_c=24, d_rope=8, d_cq=32)
    m = MLA(cfg, latent_norm=True)
    n = sum(p.numel() for p in m.parameters())
    d, H, dh, dr, dc, dq = 64, 4, 16, 8, 24, 32
    formula = (d * dq + dq) + dq * H * (dh + dr) + d * (dc + dr) + dc + dc * H * (dh + dh) + H * dh * d
    assert n == formula


# ---------------------------------------------------------------------------
# 9. 보고된 비용 수치
# ---------------------------------------------------------------------------
def test_training_cost_saving_and_throughput_ratio():
    assert round(100 * (1 - 172.8 / 300.6), 1) == 42.5
    assert 50_000 / 5.76 == pytest.approx(8680.6, abs=0.1)            # 67B의 최대 처리량으로 역산한 값(tokens/s)


def test_dense_67b_params_formula_and_activation_ratio():
    """DeepSeek 67B의 파라미터(Llama 구조)를 구성에서 세고 V2 활성 파라미터와 비교한다."""
    c = DEEPSEEK_67B
    d, L, inter, V = c["hidden_size"], c["num_hidden_layers"], c["intermediate_size"], c["vocab_size"]
    kv = 2 * c["num_key_value_heads"] * c["head_dim"] * d
    att = d * d + kv + d * d
    total = 2 * V * d + d + L * (att + 3 * d * inter + 2 * d)
    assert round(total / 1e9) == 67
    ratio = total / deepseek_moe_params(DEEPSEEK_V2)["active_lm_head_only"]
    assert ratio == pytest.approx(3.2, abs=0.1)                         # 활성 파라미터 3.2배 적음, 학습 비용은 42.5%만 절감


# ---------------------------------------------------------------------------
# 05 A1, A2, R3: 모델별 디코딩 표, 손익분기 일반식, 저정밀 수치 차이
# ---------------------------------------------------------------------------
def test_break_even_closed_form_and_independence_of_head_count():
    from minimal_impl import (absorbed_pair_flops, break_even_limit, break_even_queries, expanded_pair_flops,
                              lift_flops_per_query, pair_gap, restore_flops_per_key)
    for n_h in (16, 64, 128):
        R = restore_flops_per_key(n_h, 512, 128, 128)
        assert R == lift_flops_per_query(n_h, 512, 128, 128)                    # 복원 비용 = 질의당 상승 + 하강
        gap = pair_gap(n_h, 512, 128, 64, 128)
        assert gap == absorbed_pair_flops(n_h, 512, 64) - expanded_pair_flops(n_h, 128, 64, 128) == 2 * n_h * (2 * 512 - 256)
        assert R / gap == pytest.approx(break_even_limit(512, 128, 128))        # n_h가 상쇄된다
    assert break_even_limit(512, 128, 128) == pytest.approx(170.667, abs=1e-3)  # 03 §4.5의 171
    qs = [break_even_queries(128, 512, 128, 64, 128, K) for K in (16, 64, 512, 4096, 10 ** 9)]
    assert qs == sorted(qs) and qs[-1] == pytest.approx(170.667, abs=1e-2)
    assert break_even_queries(128, 512, 128, 64, 128, 512) == pytest.approx(128.0)


def test_causal_prefill_expanded_is_cheaper_at_every_length():
    """질의당 상승·하강 비용이 키당 복원 비용과 같아 상쇄되므로 흡수형 − 펼친형 = (쌍 수) x (쌍당 차이) > 0."""
    from minimal_impl import pair_gap, prefill_flops
    for N in (1, 2, 64, 341, 342, 4096):
        a = prefill_flops(128, 512, 128, 64, 128, N, "absorbed")
        e = prefill_flops(128, 512, 128, 64, 128, N, "expanded")
        assert a - e == N * (N + 1) // 2 * pair_gap(128, 512, 128, 64, 128) > 0


def test_decode_tables_for_hf_models():
    from minimal_impl import HF_GQA_MODELS, HF_MLA_MODELS, decode_table_gqa, decode_table_mla
    v3, k2, v2 = (decode_table_mla(HF_MLA_MODELS[n], 131072) for n in ("DeepSeek-V3", "Kimi-K2", "DeepSeek-V2"))
    assert v3["kv_bytes_per_token_latent"] == 61 * 576 * 2 == 70_272
    assert v2["kv_bytes_per_token_latent"] == 69_120                           # 03 §6.2의 67.5 KiB
    assert v3["flops_per_byte_absorbed"] == pytest.approx(2 * k2["flops_per_byte_absorbed"], rel=1e-9)   # head 128 대 64
    g = decode_table_gqa(HF_GQA_MODELS["DeepSeek-LLM-67B"], 131072)
    assert g["kv_bytes_per_token"] == 389_120                                  # 03 §6.2
    assert g["kv_bytes_per_token"] / v2["kv_bytes_per_token_latent"] == pytest.approx(5.63, abs=0.01)
    # 다운로드한 config.json(data/는 gitignore)이 있으면 표의 값과 같아야 한다
    import extend_checks
    assert extend_checks.verify(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")) == []


def test_low_precision_absorbed_is_as_accurate_as_naive():
    """R3의 축소판: bf16에서 흡수형 오차가 원래형의 0.7–1.4배 이내이고 float32는 1e-5 이하(기준은 float64 원래형)."""
    from precision_check import one
    f32 = one(0, 64, 1.0, torch.float32)
    assert max(f32["naive"], f32["absorbed"], f32["absorbed_merged"]) < 1e-5
    b16 = one(0, 64, 1.0, torch.bfloat16)
    assert 0.7 < b16["absorbed"] / b16["naive"] < 1.4
    assert b16["naive"] < 0.05 and b16["absorbed_merged"] < 0.05
