"""MAR + Diffusion Loss 최소 구현의 결정적 성질 확인. 학습·가중치·데이터 없음, 표본 평균 없음. 실행: pytest mar/analysis -q"""
import copy
import math

import numpy as np
import pytest
import torch

import minimal_impl as M

torch.set_num_threads(1)
B, L, C, D, BUF = 2, 16, 8, 32, 4


def mk(seed=0):
    return M.TinyMAR(seq_len=L, token_dim=C, d=D, buffer=BUF, seed=seed)


def data(seed=1, n_masked=11):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, L, C, generator=g, dtype=M.DTYPE)
    cls = torch.randn(B, D, generator=g, dtype=M.DTYPE)
    order = M.sample_orders(B, L, g)
    mask = M.mask_from_order(order, n_masked, L)
    return x, cls, order, mask


@pytest.fixture(scope="module")
def head():
    return M.SimpleMLPAdaLN(C, 24, D, 2, zero_init=False, seed=3)


BETAS = M.cosine_betas()
ABAR = M.alphas_cumprod(BETAS)


# ---------------------------------------------------------------- 확산 일정과 표집식
def test_cosine_schedule():
    assert ABAR[0] == pytest.approx(1 - BETAS[0]) and ABAR[0] > 0.99995
    assert ABAR[-1] < 1e-8                       # 끝에서 신호가 거의 없다
    assert BETAS[-1] == 0.999                    # 마지막 beta는 0.999로 잘림
    assert np.all(np.diff(ABAR) < 0)


def test_space_timesteps_matches_official_rule():
    st = M.space_timesteps(1000, 100)
    assert len(st) == 100 and st[0] == 0 and st[-1] == 999
    assert set(np.diff(st)) <= {10, 11} and sum(np.diff(st)) == 999
    b2 = M.respaced_betas(ABAR, st)
    assert np.allclose(M.alphas_cumprod(b2), ABAR[st], rtol=1e-12)


def test_paper_sampler_mean_equals_posterior_mean_form():
    g = torch.Generator().manual_seed(0)
    for t in [0, 1, 17, 500, 998, 999]:
        x = torch.randn(5, dtype=M.DTYPE, generator=g)
        e = torch.randn(5, dtype=M.DTYPE, generator=g)
        assert torch.allclose(M.ancestral_mean(x, e, t, BETAS), M.paper_step_mean(x, e, t, BETAS), atol=1e-9)


# ---------------------------------------------------------------- 가우스 토큰의 닫힌 식 (식 1)
@pytest.mark.parametrize("abar", [0.02, 0.3, 0.9])
@pytest.mark.parametrize("mu,var", [(0.0, 1.0), (1.5, 0.04), (-2.0, 4.0)])
def test_eps_star_attains_min_loss(abar, mu, var):
    f = lambda xt: M.eps_star(xt, abar, mu, var)
    assert M.quad_loss(f, abar, mu, var) == pytest.approx(M.min_eps_loss(abar, var), rel=1e-12)


def test_any_other_predictor_costs_exactly_its_squared_deviation():
    abar, mu, var = 0.4, 0.7, 1.7
    f = lambda xt: M.eps_star(xt, abar, mu, var) + 0.3 * xt
    ext2 = abar * (var + mu**2) + 1 - abar        # E[x_t^2]
    extra = M.quad_loss(f, abar, mu, var) - M.min_eps_loss(abar, var)
    assert extra == pytest.approx(0.09 * ext2, rel=1e-10)


@pytest.mark.parametrize("abar", [0.05, 0.5, 0.95])
def test_wrong_mean_excess_loss_closed_form(abar):
    mu, var, mu_w = 0.3, 0.8, 1.1
    f = lambda xt: M.eps_star(xt, abar, mu_w, var)
    extra = M.quad_loss(f, abar, mu, var) - M.min_eps_loss(abar, var)
    assert extra == pytest.approx(M.excess_loss_mean_error(abar, var, mu_w - mu), rel=1e-9)
    # 평균이 맞으면 초과가 0이고 어느 쪽으로 틀려도 늘어난다(진짜 평균이 최소점)
    assert M.excess_loss_mean_error(abar, var, 0.0) == 0
    assert M.excess_loss_mean_error(abar, var, 0.2) == M.excess_loss_mean_error(abar, var, -0.2) > 0


def test_ancestral_chain_with_optimal_variance_is_exact_for_any_step_count():
    st = M.space_timesteps(1000, 100)
    b100 = M.respaced_betas(ABAR, st)
    for var0 in [1.0, 0.01, 4.0]:
        for b in (BETAS, b100):
            m, v = M.chain_variance(var0, b, 1.0, mu=2.0, var_mode="optimal")
            assert v / var0 == pytest.approx(1.0, abs=5e-3)
            assert m == pytest.approx(2.0, abs=1e-3)


def test_fixed_posterior_variance_underdisperses_more_with_fewer_steps():
    st = M.space_timesteps(1000, 100)
    b100 = M.respaced_betas(ABAR, st)
    r1000 = M.chain_variance(1.0, BETAS, 1.0)[1]
    r100 = M.chain_variance(1.0, b100, 1.0)[1]
    assert r1000 > 0.99 and r100 < 0.97 and r100 < r1000     # 공식 코드가 분산을 학습하는 이유와 이어짐


@pytest.mark.parametrize("tau", [0.8, 0.9, 0.95])
def test_noise_temperature_scales_variance_by_tau_squared_not_tau(tau):
    st = M.space_timesteps(1000, 100)
    for b in (BETAS, M.respaced_betas(ABAR, st)):
        r = M.chain_variance(1.0, b, tau, var_mode="optimal")[1]
        assert r == pytest.approx(tau**2, abs=3e-3)
        assert abs(r - tau) > 0.04 or tau == 0.95              # 밀도의 1/tau제곱(분산 tau^2), 1/tau승(분산 tau)이 아니다
    assert abs(M.chain_variance(1.0, BETAS, 0.9, var_mode="optimal")[1] - 0.9) > 0.08


# ---------------------------------------------------------------- 토큰별 확산 손실 (식 1, 알고리즘 1)
def rand_batch(seed=5):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(B, L, D, generator=g, dtype=M.DTYPE)
    x = torch.randn(B, L, C, generator=g, dtype=M.DTYPE)
    t = torch.randint(0, 1000, (B, L), generator=g)
    noise = torch.randn(B, L, C, generator=g, dtype=M.DTYPE)
    return z, x, t, noise


def test_official_zero_init_gives_no_gradient_to_z_and_unit_loss():
    h0 = M.SimpleMLPAdaLN(C, 24, D, 2, zero_init=True)
    z, x, t, noise = rand_batch()
    z.requires_grad_(True)
    pt = M.per_token_loss(h0, z, x, t, noise, ABAR)
    assert torch.allclose(pt, (noise**2).mean(-1))        # 출력 0이면 손실은 잡음의 제곱 평균
    M.diffusion_loss(pt, torch.ones(B, L, dtype=M.DTYPE)).backward()
    assert z.grad.abs().max() == 0                         # 첫 스텝에서는 트랜스포머로 기울기가 가지 않는다
    assert h0.fin_lin.weight.grad.abs().max() > 0          # 마지막 층만 받는다


def test_randomized_zero_layers_restore_gradient_to_z():
    h0 = M.SimpleMLPAdaLN(C, 24, D, 2, zero_init=True)
    M.randomize_zero_layers(h0)
    z, x, t, noise = rand_batch()
    z.requires_grad_(True)
    M.diffusion_loss(M.per_token_loss(h0, z, x, t, noise, ABAR), torch.ones(B, L, dtype=M.DTYPE)).backward()
    assert z.grad.abs().max() > 1e-6


def test_token_losses_are_independent_given_z(head):
    z, x, t, noise = rand_batch()
    full = M.per_token_loss(head, z, x, t, noise, ABAR)
    for b, i in [(0, 0), (1, 7), (0, 15)]:
        one = M.per_token_loss(head, z[b:b + 1, i:i + 1], x[b:b + 1, i:i + 1], t[b:b + 1, i:i + 1],
                               noise[b:b + 1, i:i + 1], ABAR)
        assert torch.allclose(full[b, i], one[0, 0], atol=1e-12)
    # 다른 토큰의 x, t, 잡음을 바꿔도 이 토큰 손실은 그대로
    x2, t2, n2 = x.clone(), t.clone(), noise.clone()
    x2[:, 1:] += 5.0; t2[:, 1:] = 3; n2[:, 1:] *= -1
    assert torch.allclose(full[:, 0], M.per_token_loss(head, z, x2, t2, n2, ABAR)[:, 0], atol=1e-12)


def test_loss_is_mean_over_masked_tokens_only(head):
    z, x, t, noise = rand_batch()
    mask = torch.zeros(B, L, dtype=M.DTYPE); mask[:, 3:12] = 1
    pt = M.per_token_loss(head, z, x, t, noise, ABAR)
    assert M.diffusion_loss(pt, mask).item() == pytest.approx(pt[:, 3:12].mean().item(), rel=1e-12)
    pt2 = pt.clone(); pt2[:, :3] += 1e6                    # 마스크 밖 손실은 영향이 없다
    assert M.diffusion_loss(pt2, mask).item() == pytest.approx(M.diffusion_loss(pt, mask).item(), rel=1e-12)
    zz = z.clone().requires_grad_(True)
    M.diffusion_loss(M.per_token_loss(head, zz, x, t, noise, ABAR), mask).backward()
    assert zz.grad[:, :3].abs().max() == 0 and zz.grad[:, 12:].abs().max() == 0 and zz.grad[:, 3:12].abs().max() > 0


def test_repeated_timestep_copies_average_the_loss(head):
    """diffusion_batch_mul=4: 같은 z에 t·잡음을 4번 뽑아 평균. 반복 배치의 손실 = 네 손실의 평균."""
    z, x, _, _ = rand_batch()
    mask = torch.ones(B, L, dtype=M.DTYPE)
    ls, zs, xs, ts, ns = [], [], [], [], []
    for r in range(4):
        _, _, t, n = rand_batch(seed=10 + r)
        ls.append(M.diffusion_loss(M.per_token_loss(head, z, x, t, n, ABAR), mask))
        zs.append(z); xs.append(x); ts.append(t); ns.append(n)
    big = M.diffusion_loss(M.per_token_loss(head, torch.cat(zs), torch.cat(xs), torch.cat(ts), torch.cat(ns), ABAR),
                           torch.ones(4 * B, L, dtype=M.DTYPE))
    assert big.item() == pytest.approx(torch.stack(ls).mean().item(), rel=1e-12)


def test_cfg_combination(head):
    z, x, t, _ = rand_batch()
    xt, tt = x.reshape(-1, C), t.reshape(-1)
    zc, zu = z.reshape(-1, D), torch.roll(z, 1, 0).reshape(-1, D)
    ec, eu = head(xt, tt, zc)[:, :C], head(xt, tt, zu)[:, :C]
    assert torch.allclose(M.eps_with_cfg(head, xt, tt, zc, zu, 1.0), ec)
    assert torch.allclose(M.eps_with_cfg(head, xt, tt, zc, zu, 0.0), eu)
    assert torch.allclose(M.eps_with_cfg(head, xt, tt, zc, zu, 2.5), eu + 2.5 * (ec - eu))


# ---------------------------------------------------------------- 마스킹 자기회귀의 정보 흐름
def test_masked_token_values_do_not_leak_into_z():
    m = mk(); x, cls, _, mask = data()
    z = m(x, mask, cls)
    x2 = x.clone()
    x2[mask.bool()] = 100.0 * torch.randn(int(mask.sum()), C, dtype=M.DTYPE)
    assert torch.equal(z, m(x2, mask, cls))               # 완전히 같다(마스크된 값은 계산에 들어가지 않음)


def test_known_token_reaches_masked_and_other_known_positions():
    m = mk(); x, cls, _, mask = data()
    z = m(x, mask, cls)
    i = int((mask[0] == 0).nonzero()[0])
    x2 = x.clone(); x2[0, i] += 1.0
    dz = (m(x2, mask, cls) - z)[0].abs().amax(-1)
    known_other = [j for j in range(L) if mask[0, j] == 0 and j != i]
    masked = [j for j in range(L) if mask[0, j] == 1]
    assert dz[masked].min() > 1e-6 and dz[known_other].min() > 1e-6 and dz[i] > 1e-6   # 양방향: 모두에게 퍼진다
    assert torch.equal((m(x2, mask, cls) - z)[1], torch.zeros(L, D, dtype=M.DTYPE))   # 다른 샘플은 그대로


def test_all_masked_means_z_depends_only_on_class_and_position():
    m = mk(); x, cls, _, _ = data()
    ones = torch.ones(B, L, dtype=M.DTYPE)
    z = m(x, ones, cls)
    assert torch.equal(z, m(torch.randn_like(x), ones, cls))
    assert not torch.allclose(z, m(x, ones, torch.randn_like(cls)))
    assert (z[:, 0] - z[:, 1]).abs().max() > 1e-6          # 위치 임베딩이 위치를 구분한다


def test_class_embedding_changes_z_everywhere():
    m = mk(); x, cls, _, mask = data()
    fake = m.fake_latent.expand(B, D)
    assert (m(x, mask, cls) - m(x, mask, fake)).abs().amax(-1).min() > 1e-6


def test_position_permutation_equivariance_so_generation_order_is_only_a_set():
    m = mk(); x, cls, _, mask = data()
    z = m(x, mask, cls)
    perm = torch.randperm(L, generator=torch.Generator().manual_seed(9))
    m2 = copy.deepcopy(m)
    for p in (m2.enc_pos, m2.dec_pos):
        p.data[:, BUF:] = p.data[:, BUF:][:, perm]
    m2.diff_pos.data = m2.diff_pos.data[:, perm]
    z2 = m2(x[:, perm], mask[:, perm], cls)
    assert torch.allclose(z2, z[:, perm], atol=1e-10)


def test_causal_ar_z_only_sees_previous_tokens():
    ar = M.TinyCausalAR(seq_len=L, token_dim=C, d=D); x, cls, _, _ = data()
    h = ar.states(x, cls)
    x2 = x.clone(); x2[:, 5] += 3.0
    dh = (ar.states(x2, cls) - h).abs().amax(-1)
    assert dh[:, :6].max() == 0 and dh[:, 6:].min() > 1e-6   # z_i는 x_<i만 본다


def test_kv_cache_valid_for_causal_but_not_for_bidirectional_encoder():
    ar = M.TinyCausalAR(seq_len=L, token_dim=C, d=D); x, cls, _, _ = data()
    x2 = x.clone(); x2[:, 9:] = torch.randn_like(x2[:, 9:])
    assert torch.equal(ar.states(x, cls)[:, :10], ar.states(x2, cls)[:, :10])   # 앞 10개 상태는 뒤가 바뀌어도 같음
    m = mk(); order = torch.arange(L).expand(B, -1)
    mask_a = M.mask_from_order(torch.flip(order, [1]), 10, L)   # 뒤 10개가 마스크
    mask_b = M.mask_from_order(torch.flip(order, [1]), 9, L)    # 토큰 하나 더 공개
    ha, _ = m.encode(x, mask_a, cls)
    hb, _ = m.encode(x, mask_b, cls)
    assert hb.shape[1] == ha.shape[1] + 1
    assert (ha - hb[:, :ha.shape[1]]).abs().max() > 1e-6              # 이미 계산한 상태가 달라진다 -> 캐시 불가


def test_continuous_values_flow_end_to_end_and_masked_inputs_get_zero_gradient():
    m = mk(); h = M.SimpleMLPAdaLN(C, 24, D, 2, zero_init=False, seed=4)
    x, cls, _, mask = data()
    g = torch.Generator().manual_seed(2)
    t = torch.randint(0, 1000, (B, L), generator=g); noise = torch.randn(B, L, C, generator=g, dtype=M.DTYPE)
    target = torch.randn(B, L, C, generator=g, dtype=M.DTYPE)
    xin = x.clone().requires_grad_(True)
    loss = M.diffusion_loss(M.per_token_loss(h, m(xin, mask, cls), target, t, noise, ABAR), mask)
    loss.backward()
    gm = xin.grad[mask.bool()]
    gk = xin.grad[~mask.bool()]
    assert gm.abs().max() == 0 and gk.abs().max() > 1e-8   # 손실 -> 헤드 -> z -> 알려진 토큰으로만 기울기가 흐른다
    # 미분 가능성: 방향 미분(autograd)과 유한 차분이 일치한다
    v = torch.randn_like(x) * (1 - mask)[..., None]
    eps = 1e-6
    f = lambda xx: M.diffusion_loss(M.per_token_loss(h, m(xx, mask, cls), target, t, noise, ABAR), mask)
    fd = (f(x + eps * v) - f(x - eps * v)) / (2 * eps)
    assert fd.item() == pytest.approx((xin.grad * v).sum().item(), rel=1e-5, abs=1e-9)


def test_vector_quantization_would_cut_that_path():
    """대비: 가장 가까운 코드로 바꾸면 작은 변화에서 출력이 정확히 같아 기울기가 0이다(연속 토큰은 그렇지 않다)."""
    m = mk(); x, cls, _, mask = data()
    book = torch.randn(32, C, generator=torch.Generator().manual_seed(1), dtype=M.DTYPE)
    q = lambda v: book[torch.cdist(v.reshape(-1, C), book).argmin(-1)].reshape(v.shape)
    dx = 1e-7 * torch.randn_like(x)
    assert torch.equal(m(q(x), mask, cls), m(q(x + dx), mask, cls))
    assert (m(x + dx, mask, cls) - m(x, mask, cls)).abs().max() > 0


# ---------------------------------------------------------------- 마스크 비율과 생성 순서 스케줄
def test_mask_from_order_nested_and_counted():
    g = torch.Generator().manual_seed(0)
    order = M.sample_orders(3, L, g)
    a, b = M.mask_from_order(order, 9, L), M.mask_from_order(order, 13, L)
    assert (a.sum(-1) == 9).all() and (b.sum(-1) == 13).all() and ((a <= b).all())


def test_train_mask_ratio_mean_is_truncated_normal_not_uniform():
    mean = M.train_mask_ratio_mean(0.7)
    assert mean == pytest.approx(0.8670, abs=1e-3) and mean > 0.85   # 균등 [0.7, 1.0]의 평균 0.85와 다르다


def test_schedule_covers_every_position_exactly_once():
    for seq_len, T in [(256, 64), (256, 8), (256, 256), (16, 5)]:
        sch = M.mask_schedule(seq_len, T)
        assert sum(n for _, _, n in sch) == seq_len
        g = torch.Generator().manual_seed(seq_len + T)
        order = torch.randperm(seq_len, generator=g)
        seen = torch.zeros(seq_len, dtype=torch.int64)
        for masked, mask_len, n_pred in sch:
            prev = set(order[:masked].tolist())
            nxt = set(order[:mask_len].tolist()) if n_pred != masked else set()
            assert nxt <= prev                                # 마스크 집합이 줄어들기만 한다(중첩)
            for p in prev - nxt:
                seen[p] += 1
        assert (seen == 1).all()


def test_schedule_one_token_per_step_at_start_and_when_steps_equal_length():
    n = [x[2] for x in M.mask_schedule(256, 64)]
    assert n[:12] == [1] * 12 and sum(1 for v in n if v == 1) == 13 and max(n) == 7 and min(n) >= 1
    assert all(v == 1 for _, _, v in M.mask_schedule(256, 256))     # 256스텝 = 무작위 순서 한 토큰 AR
    assert all(v >= 1 for _, _, v in M.mask_schedule(256, 8))


def test_cfg_linear_schedule():
    vals = [M.cfg_linear(3.0, 256, ml) for _, ml, _ in M.mask_schedule(256, 64)]
    assert vals[0] == pytest.approx(1 + 2 / 256) and all(a <= b + 1e-12 for a, b in zip(vals, vals[1:]))
    assert max(vals) <= 3.0 and all(M.cfg_linear(1.0, 256, ml) == 1.0 for ml in (1, 100, 255))


# ---------------------------------------------------------------- 파라미터·FLOPs 산술
def count(mod):
    return sum(p.numel() for p in mod.parameters())


def test_param_formulas_match_modules():
    assert count(M.Block(48, 4)) == M.block_params(48)
    assert count(M.SimpleMLPAdaLN(16, 64, 40, 3)) == M.head_params(16, 64, 40, 3)
    m = mk()
    p = M.mar_params(D, 2, 2, seq_len=L, buf=BUF, C=C, class_num=10, mlp_depth=2, mlp_width=24)
    assert count(m) == p["transformer"]


def test_table3_and_table4_sizes():
    sizes = {n: M.mar_params(d, e, e, mlp_depth=dep, mlp_width=w)["total"] / 1e6
             for n, (d, e, w, dep) in {"B": (768, 12, 1024, 6), "L": (1024, 16, 1280, 8), "H": (1280, 20, 1536, 12)}.items()}
    for n, ref in {"B": 208, "L": 479, "H": 943}.items():
        assert abs(sizes[n] - ref) < 1.0, (n, sizes[n])
    heads = [M.head_params(16, w, 1024, 3) / 1e6 for w in (256, 512, 1024, 1536)]
    for h, ref in zip(heads, (2, 6, 21, 45)):
        assert ref - 1 < h <= ref                            # 논문 표는 올림으로 적힘
    L_tr = M.mar_params(1024, 16, 16)["transformer"] / 1e6
    assert abs(L_tr - 407) < 1.5 and heads[2] / L_tr == pytest.approx(0.05, abs=0.002)   # "약 5% 추가"


def test_sampling_flops_head_share_and_ar_comparison():
    f = M.sampling_flops(1024, 16, 16, 1024, 3)
    share = f["head"] / (f["head"] + f["transformer"])
    assert 0.06 < share < 0.09 and f["tokens"] == 256         # 논문의 "약 10% 실행 시간"과 같은 자릿수
    ratio = f["transformer"] / 2 / M.ar_kv_flops(1024, 32)
    assert 55 < ratio < 70                                   # MAR 64스텝은 AR+KV보다 FLOPs가 약 60배, 순차 스텝은 1/4
    wide = M.sampling_flops(1024, 16, 16, 1536, 3)
    grow = (wide["head"] + wide["transformer"]) / (f["head"] + f["transformer"]) - 1
    assert 0.05 < grow < 0.12                                # 너비 1024->1536의 FLOPs 증가 약 8-9% (표 3의 시간 증가는 약 1%)
