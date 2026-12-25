"""minimal_impl.py의 결정적 성질 확인. 학습 없음, 사전학습 가중치 없음, 옵티마이저 없음.
무작위 초기화는 고정 시드의 작은 모듈(d=32, 4헤드, LM 4층, 잠재 R=6)이고 입력도 고정 시드의 정해진 텐서다."""
import math
import os
import sys

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import minimal_impl as mi  # noqa: E402

torch.set_num_threads(1)
torch.set_default_dtype(mi.DT)

V, BOS, IMG, EOC = 40, 0, 1, 2
D, H, R, DVIS, NL = 32, 4, 6, 20, 4


def make(every=1, seed=0, mask_mode="last", gates=None, **rs_kw):
    torch.manual_seed(seed)
    lm = mi.ToyLM(V, D, NL, H).double()
    rs = mi.PerceiverResampler(DVIS, D, R, 2, H, max_frames=8, **rs_kw).double()
    fl = mi.Flamingo(lm, rs, every, D, H, IMG, mask_mode).double()
    if gates is not None:  # None이면 논문대로 0으로 초기화된 게이트를 그대로 둔다
        set_gates(fl, gates)
    return fl


def set_gates(fl, a):
    """게이트 값을 직접 지정한다(optimizer 갱신이 아니라 시험용 설정)."""
    with torch.no_grad():
        for g in fl.xdense.values():
            g.alpha_xattn.fill_(a)
            g.alpha_dense.fill_(a)


def seq(spec):
    """spec: 'T'는 텍스트 토큰, 'I'는 <image> 태그. 텍스트 토큰 값은 위치에 따라 3.. 로 정해진다."""
    return torch.tensor([IMG if c == "I" else 3 + (i * 7) % (V - 3) for i, c in enumerate(spec)])


TOK = torch.stack([seq("TTITTTTITTTITTTT"), seq("TITTTTTTITTTTTTT")])  # (2, 16), 이미지 3개와 2개
B, L = TOK.shape
N = 3
GEN = torch.Generator().manual_seed(123)
FEATS = torch.randn(B, N, 2, 9, DVIS, generator=GEN)  # (B, N, T=2, S=9, d_vis)
VALID = torch.tensor([[True, True, True], [True, True, False]])


def perturb(feats, n):
    f = feats.clone()
    f[:, n] = f[:, n] + torch.randn(f[:, n].shape, generator=torch.Generator().manual_seed(7))
    return f


def close(a, b, tol=1e-12):
    return float((a - b).abs().max().detach()) < tol


# ================================================================ MHA
def test_mha_matches_torch_sdpa_with_causal_mask():
    torch.manual_seed(1)
    m = mi.MHA(D, D, D, H).double()
    x = torch.randn(2, 7, D)
    causal = torch.tril(torch.ones(7, 7, dtype=torch.bool))[None].expand(2, -1, -1)
    q = m.q(x).view(2, 7, H, -1).transpose(1, 2)
    k = m.k(x).view(2, 7, H, -1).transpose(1, 2)
    v = m.v(x).view(2, 7, H, -1).transpose(1, 2)
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=causal[:, None])
    ref = m.o(ref.transpose(1, 2).reshape(2, 7, D))
    assert close(m(x, x, causal), ref, 1e-12)


def test_mha_rows_without_visible_keys_are_zero_not_nan():
    torch.manual_seed(1)
    m = mi.MHA(D, DVIS, D, H).double()
    q, kv = torch.randn(1, 4, D), torch.randn(1, 5, DVIS)
    mask = torch.ones(1, 4, 5, dtype=torch.bool)
    mask[0, 1] = False
    out, a = m(q, kv, mask, return_attn=True)
    assert torch.isfinite(out).all()
    assert float(out[0, 1].abs().max()) == 0.0 and float(a[0, :, 1].abs().max()) == 0.0
    assert close(a[0, :, 0].sum(-1), torch.ones(H), 1e-12)


# ================================================================ Perceiver Resampler
RS = make().resampler


@pytest.mark.parametrize("T,S", [(1, 4), (1, 100), (3, 7), (8, 50)])
def test_resampler_output_token_count_is_fixed(T, S):
    out = RS(torch.randn(2, T, S, DVIS))
    assert out.shape == (2, R, D)


def test_resampler_kv_is_features_concat_latents():
    shapes = []
    h = RS.layers[0]["attn"].register_forward_hook(lambda m, a, o: shapes.append(a[1].shape[1]))
    RS(torch.randn(1, 3, 5, DVIS))
    h.remove()
    assert shapes == [3 * 5 + R]
    rs2 = make(kv_include_latents=False).resampler
    shapes.clear()
    h = rs2.layers[0]["attn"].register_forward_hook(lambda m, a, o: shapes.append(a[1].shape[1]))
    rs2(torch.randn(1, 3, 5, DVIS))
    h.remove()
    assert shapes == [3 * 5]


def test_resampler_has_no_spatial_position_information():
    x = torch.randn(2, 3, 11, DVIS)
    ref = RS(x)
    for seed in range(3):
        g = torch.Generator().manual_seed(seed)
        y = torch.stack([x[:, t, torch.randperm(11, generator=g)] for t in range(3)], 1)  # 프레임마다 다른 순열
        assert close(RS(y), ref, 1e-11)


def test_resampler_frame_order_matters_only_through_time_embeddings():
    x = torch.randn(1, 3, 6, DVIS)
    sw = x[:, [1, 0, 2]]
    assert not close(RS(sw), RS(x), 1e-6)  # 시간 임베딩이 있으면 프레임 순서가 구분된다
    rs0 = make().resampler
    with torch.no_grad():
        rs0.time_emb.zero_()
    assert close(rs0(sw), rs0(x), 1e-11)  # 시간 임베딩이 0이면 순서 정보가 없다


def test_resampler_padding_patches_are_ignored():
    x = torch.randn(2, 2, 7, DVIS)
    pad = torch.cat([x, 100 * torch.randn(2, 2, 5, DVIS)], 2)
    pm = torch.cat([torch.ones(2, 2, 7), torch.zeros(2, 2, 5)], 2).bool()
    assert close(RS(pad, pm), RS(x), 1e-11)
    allmask = torch.zeros(2, 2, 7, dtype=torch.bool)
    a, b = RS(x, allmask), RS(5 * x + 3, allmask)  # 가릴 것이 전부면 입력이 무엇이든 같다
    assert torch.isfinite(a).all() and close(a, b, 1e-12)


# ================================================================ phi와 이미지별 마스크
def test_phi_matches_figure7():
    # <BOS> Cute pics of my pets ! <EOC> <image> My puppy sitting in the grass . <EOC> <image> My cat ... <EOC>
    t = torch.tensor([[BOS, 5, 6, 7, 8, 9, 10, EOC, IMG, 11, 12, 13, 14, 15, 16, 17, EOC, IMG, 11, 18, 19, 20, EOC]])
    phi = mi.phi_from_tokens(t, IMG)[0].tolist()
    assert phi == [0] * 8 + [1] * 9 + [2] * 6


def test_mask_shows_exactly_one_image_block():
    phi = mi.phi_from_tokens(TOK, IMG)
    m = mi.image_causal_mask(phi, N, R)
    assert m.shape == (B, L, N * R)
    cnt = m.sum(-1)
    assert torch.equal(cnt, R * (phi > 0).long())
    for b in range(B):
        for l in range(L):
            if phi[b, l] > 0:
                j = int(phi[b, l]) - 1
                assert m[b, l, j * R:(j + 1) * R].all() and int(m[b, l].sum()) == R


def test_attended_keys_per_token_do_not_grow_with_number_of_images():
    for n in (1, 5, 32):
        t = seq("TT" + "ITT" * n)[None]
        phi = mi.phi_from_tokens(t, IMG)
        m = mi.image_causal_mask(phi, n, R)
        assert set(m.sum(-1).flatten().tolist()) == {0, R}
        assert int(m.sum()) == mi.attended_pairs(phi, R, "last") == R * (t.shape[1] - 2)
        ma = mi.image_causal_mask(phi, n, R, "all")
        assert int(ma.sum()) == mi.attended_pairs(phi, R, "all") == R * int(phi.sum())
        assert bool((m <= ma).all())  # last는 all의 부분집합


def test_mask_excludes_padded_images():
    phi = mi.phi_from_tokens(TOK, IMG)
    m = mi.image_causal_mask(phi, N, R, media_valid=VALID)
    assert not bool(m[1, :, 2 * R:].any())  # 둘째 표본의 셋째(없는) 이미지는 아무도 못 봄


# ================================================================ GATED XATTN-DENSE
def test_gates_start_at_zero():
    fl = make()
    for g in fl.xdense.values():
        assert float(g.alpha_xattn) == 0.0 and float(g.alpha_dense) == 0.0


def test_single_layer_with_zero_gates_is_exact_identity():
    g = mi.GatedXAttnDense(D, D, H).double()
    y = torch.randn(2, 9, D)
    vis = torch.randn(2, 12, D)
    mask = torch.rand(2, 9, 12, generator=GEN) > 0.5
    assert torch.equal(g(y, vis, mask), y)


def test_zero_gates_make_flamingo_equal_frozen_lm_exactly():
    fl = make(every=1)
    base = fl.lm(TOK)
    assert torch.equal(fl(TOK, FEATS, media_valid=VALID), base)
    assert torch.equal(fl(TOK, 50 * FEATS + 3, media_valid=VALID), base)  # 이미지가 무엇이든 같다
    for every in (2, 4):
        f = make(every=every)
        assert torch.equal(f(TOK, FEATS), f.lm(TOK))


def test_nonzero_gate_changes_output_and_deviation_is_first_order_in_gate():
    fl = make()
    base = fl.lm(TOK)

    def dev(a):
        set_gates(fl, a)
        return float((fl(TOK, FEATS, media_valid=VALID) - base).abs().max())

    d3, d4 = dev(1e-3), dev(1e-4)
    assert d4 > 0 and 9.5 < d3 / d4 < 10.5  # tanh(a) ~ a 이므로 편차가 a에 비례
    assert dev(20.0) > 1e-2  # 게이트가 열려 있으면 LM과 같지 않다(게이트가 항등을 보장하는 원인)


def test_gate_sign_flips_the_xattn_contribution():
    g = mi.GatedXAttnDense(D, D, H).double()
    y, vis = torch.randn(1, 5, D), torch.randn(1, 8, D)
    mask = torch.ones(1, 5, 8, dtype=torch.bool)
    with torch.no_grad():
        g.alpha_xattn.fill_(0.8)
        plus = g(y, vis, mask) - y
        g.alpha_xattn.fill_(-0.8)
        minus = g(y, vis, mask) - y
    assert close(plus, -minus, 1e-12) and float(plus.abs().max()) > 1e-3


def test_gate_bounds_the_contribution_by_tanh():
    g = mi.GatedXAttnDense(D, D, H).double()
    y, vis = torch.randn(1, 5, D), torch.randn(1, 8, D)
    mask = torch.ones(1, 5, 8, dtype=torch.bool)
    with torch.no_grad():
        g.alpha_dense.fill_(0.0)
        g.alpha_xattn.fill_(1.0)
        full = g(y, vis, mask) - y
        g.alpha_xattn.fill_(0.5)
        half = g(y, vis, mask) - y
    assert close(half, full * math.tanh(0.5) / math.tanh(1.0), 1e-12)


def test_rows_before_the_first_image_get_no_visual_input_in_a_layer():
    g = mi.GatedXAttnDense(D, D, H).double()
    with torch.no_grad():
        g.alpha_xattn.fill_(0.9)  # 교차 어텐션만 켠다
    phi = mi.phi_from_tokens(TOK, IMG)
    y = torch.randn(B, L, D)
    vis = torch.randn(B, N * R, D)
    out = g(y, vis, mi.image_causal_mask(phi, N, R))
    assert torch.equal(out[phi == 0], y[phi == 0])
    assert float((out[phi > 0] - y[phi > 0]).abs().max()) > 1e-3


def test_layer_output_at_a_token_depends_only_on_its_own_image():
    g = mi.GatedXAttnDense(D, D, H).double()
    with torch.no_grad():
        g.alpha_xattn.fill_(0.9)
        g.alpha_dense.fill_(0.4)
    phi = mi.phi_from_tokens(TOK, IMG)
    mask = mi.image_causal_mask(phi, N, R)
    y = torch.randn(B, L, D)
    vis = torch.randn(B, N * R, D)
    base = g(y, vis, mask)
    for k in range(N):
        v2 = vis.clone()
        v2[:, k * R:(k + 1) * R] += torch.randn(B, R, D)
        out = g(y, v2, mask)
        other = phi != (k + 1)
        assert torch.equal(out[other], base[other])  # 다른 이미지를 보는 행은 비트까지 같다
        assert float((out[~other] - base[~other]).abs().max()) > 1e-4


def test_masked_batched_xattn_equals_per_token_slicing():
    g = mi.GatedXAttnDense(D, D, H).double()
    phi = mi.phi_from_tokens(TOK, IMG)
    y = torch.randn(B, L, D)
    vis = torch.randn(B, N * R, D)
    a = g.xattn(g.ln_q(y), vis, mi.image_causal_mask(phi, N, R))
    ref = torch.zeros_like(a)
    for b in range(B):
        for l in range(L):
            p = int(phi[b, l])
            if p > 0:
                ref[b, l] = g.xattn(g.ln_q(y[b:b + 1, l:l + 1]), vis[b:b + 1, (p - 1) * R:p * R])[0, 0]
    assert close(a, ref, 1e-12)


# ================================================================ 전체 모델: 인과성, 이미지 수, 배치
def test_logits_before_the_first_image_do_not_depend_on_images():
    fl = make(gates=0.7)
    a = fl(TOK, FEATS, media_valid=VALID)
    b = fl(TOK, 9 * FEATS - 1, media_valid=VALID)
    for bi in range(B):
        first = int((TOK[bi] == IMG).nonzero()[0])
        assert close(a[bi, :first], b[bi, :first], 1e-12)
        assert not close(a[bi, first:], b[bi, first:], 1e-6)


def test_image_k_cannot_influence_tokens_before_its_tag():
    fl = make(gates=0.7)
    base = fl(TOK, FEATS, media_valid=VALID)
    for k in (0, 1):
        out = fl(TOK, perturb(FEATS, k), media_valid=VALID)
        for bi in range(B):
            tag = int((TOK[bi] == IMG).nonzero()[k])
            assert close(out[bi, :tag], base[bi, :tag], 1e-12)
            assert not close(out[bi, tag:], base[bi, tag:], 1e-6)


def test_earlier_images_still_reach_later_tokens_through_lm_self_attention():
    fl = make(gates=0.7)
    base = fl(TOK, FEATS, media_valid=VALID)
    out = fl(TOK, perturb(FEATS, 0), media_valid=VALID)
    phi = mi.phi_from_tokens(TOK, IMG)
    late = (phi[0] == 3).nonzero().flatten()  # 첫 표본에서 이미지 3 구간
    assert float((out[0, late] - base[0, late]).abs().max()) > 1e-7
    # 같은 위치의 교차 어텐션 층 출력은 이미지 0에 의존하지 않는다(위의 층 단위 시험)


def test_prefix_logits_do_not_depend_on_later_images_or_their_count():
    fl = make(gates=0.7)
    full = seq("TTITTTTITTTITTTT")[None]  # 이미지 3개
    cut = int((full[0] == IMG).nonzero()[2])  # 셋째 태그 위치
    short = full[:, :cut]  # 이미지 2개짜리 접두
    f3 = FEATS[:1]
    la = fl(full, f3)[:, :cut]
    lb = fl(short, f3[:, :2])
    assert close(la, lb, 1e-12)


def test_any_number_of_images_runs_with_the_same_weights():
    fl = make(gates=0.5)
    for n in (1, 5, 12):
        t = seq("TT" + "ITT" * n)[None]
        f = torch.randn(1, n, 2, 9, DVIS, generator=GEN)
        out = fl(t, f)
        assert out.shape == (1, t.shape[1], V) and torch.isfinite(out).all()


def test_batch_with_padded_images_equals_running_each_sample_alone():
    fl = make(gates=0.6)
    batch = fl(TOK, FEATS, media_valid=VALID)
    alone0 = fl(TOK[0:1], FEATS[0:1])
    alone1 = fl(TOK[1:2], FEATS[1:2, :2])
    assert close(batch[0], alone0[0], 1e-12) and close(batch[1], alone1[0], 1e-12)


def test_images_are_resampled_independently():
    fl = make()
    v = fl.visual_tokens(FEATS)
    v2 = fl.visual_tokens(perturb(FEATS, 1))
    assert torch.equal(v[:, :R], v2[:, :R]) and torch.equal(v[:, 2 * R:], v2[:, 2 * R:])
    assert not close(v[:, R:2 * R], v2[:, R:2 * R], 1e-6)


def test_all_previous_mask_differs_from_last_mask():
    a = make(gates=0.7, mask_mode="last")(TOK, FEATS, media_valid=VALID)
    b = make(gates=0.7, mask_mode="all")(TOK, FEATS, media_valid=VALID)
    assert close(a[0, :3], b[0, :3], 1e-12)  # 첫 이미지 앞 구간은 같다
    assert not close(a, b, 1e-6)


# ================================================================ 기울기와 파라미터
def _loss(fl):
    logits = fl(TOK, FEATS, media_valid=VALID)
    tgt = torch.roll(TOK, -1, 1)
    return F.cross_entropy(logits[:, :-1].reshape(-1, V), tgt[:, :-1].reshape(-1))


def test_at_zero_gates_only_the_gates_receive_gradient():
    fl = make()
    snap = {k: v.clone() for k, v in fl.lm.state_dict().items()}
    _loss(fl).backward()
    for i, g in fl.xdense.items():
        assert abs(float(g.alpha_xattn.grad)) > 1e-8 and abs(float(g.alpha_dense.grad)) > 1e-8
        for n, p in g.named_parameters():
            if not n.startswith("alpha"):
                assert float(p.grad.abs().max()) == 0.0, n
    for n, p in fl.resampler.named_parameters():
        assert float(p.grad.abs().max()) == 0.0, n  # 게이트가 열리기 전에는 시각 경로가 끊겨 있다
    assert all(p.grad is None for p in fl.lm.parameters())
    assert all(torch.equal(v, fl.lm.state_dict()[k]) for k, v in snap.items())  # 갱신 없음


def test_gate_gradient_equals_central_finite_difference():
    fl = make(gates=0.3)
    set_gates(fl, 0.3)
    g0 = fl.xdense["0"]
    _loss(fl).backward()
    for name in ("alpha_xattn", "alpha_dense"):
        p = getattr(g0, name)
        auto = float(p.grad)
        eps = 1e-6
        with torch.no_grad():
            p.add_(eps)
            lp = float(_loss(fl))
            p.sub_(2 * eps)
            lm_ = float(_loss(fl))
            p.add_(eps)
        assert abs(auto - (lp - lm_) / (2 * eps)) < 1e-6 * max(1.0, abs(auto)) * 10


def test_trainable_parameters_are_resampler_plus_gated_layers_only():
    fl = make(every=2)
    trainable = mi.count_params(fl, True)
    assert trainable == mi.count_params(fl.resampler) + mi.count_params(fl.xdense)
    assert mi.count_params(fl.lm, True) == 0 and mi.count_params(fl.lm) > 0
    assert mi.count_params(fl) == mi.count_params(fl.lm) + trainable


def test_gated_layer_parameter_count_matches_closed_form():
    for d, dv, hh, m in [(32, 32, 4, 4), (32, 20, 4, 4), (64, 24, 8, 2)]:
        g = mi.GatedXAttnDense(d, dv, hh, m)
        assert mi.count_params(g) == mi.xattn_dense_param_count(d, dv, m)


@pytest.mark.parametrize("L_lm,every,expected", [(24, 1, 24), (40, 4, 10), (80, 7, 12), (8, 2, 4), (8, 3, 3)])
def test_number_of_inserted_layers_is_ceil_layers_over_every(L_lm, every, expected):
    assert len(range(0, L_lm, every)) == expected == math.ceil(L_lm / every)  # 표 4: 24, 10, 12


def test_insert_positions_start_at_the_first_block():
    fl = make(every=2)
    assert fl.insert_at == [0, 2] and list(fl.xdense.keys()) == ["0", "2"]
