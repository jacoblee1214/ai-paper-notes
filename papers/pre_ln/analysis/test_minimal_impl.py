"""minimal_impl.py 검증. 학습 없음: 초기화 시점 순전파와 역전파 한 번. 실행: python3 -m pytest analysis -q (약 20초)."""
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import minimal_impl as M

torch.set_num_threads(1)


def last_w2(d, L, arch, seeds=6, **kw):
    return np.array([M.measure(M.init_model(d, L, seed=s, **kw), arch, seed=s)["grad"]["w2"][-1] for s in range(seeds)])


def mean_profile(d, L, arch, p, seeds=6, **kw):
    return np.mean([M.measure(M.init_model(d, L, seed=s, **kw), arch, seed=s, params=(p,))["grad"][p]
                    for s in range(seeds)], axis=0)


# ------------------------------------------------------------- 구현이 표 1과 같은가

@pytest.mark.parametrize("paper", [True, False])
def test_layers_match_table1_step_by_step(paper):
    m = M.init_model(32, 1, seed=3, paper=paper)
    lay = m.layers[0]
    x = torch.randn(2, 5, 32, generator=torch.Generator().manual_seed(1))
    ln = lambda v: F.layer_norm(v, (32,), eps=M.LN_EPS)
    with torch.no_grad():
        # Post-LN: x2 = x + Att(x); x3 = LN(x2); x4 = FFN(x3); x5 = x3 + x4; out = LN(x5)
        x2 = x + M.attention(x, lay, m.heads); x3 = ln(x2)
        x5 = x3 + torch.relu(x3 @ lay.w1) @ lay.w2
        out, x5_got = M.post_ln_layer(x, lay, m.heads)
        assert torch.allclose(out, ln(x5), atol=1e-6) and torch.allclose(x5_got, x5, atol=1e-6)
        # Pre-LN: x1 = LN(x); x3 = x + Att(x1); x4 = LN(x3); x5 = FFN(x4); out = x3 + x5
        x1 = ln(x); x3 = x + M.attention(x1, lay, m.heads)
        want = x3 + torch.relu(ln(x3) @ lay.w1) @ lay.w2
        got, _ = M.pre_ln_layer(x, lay, m.heads)
        assert torch.allclose(got, want, atol=1e-6)


def test_paper_setting_attention_is_uniform_mean():
    m = M.init_model(16, 1, seed=0, paper=True)
    lay = m.layers[0]
    assert float(lay.wq.detach().abs().sum()) == 0 and float(lay.wk.detach().abs().sum()) == 0 and lay.wo is None
    x = torch.randn(2, 7, 16)
    with torch.no_grad():
        got = M.attention(x, lay, 1)
    want = (x @ lay.wv).mean(1, keepdim=True).expand_as(x)
    assert torch.allclose(got, want, atol=1e-6)


def test_xavier_init_std_and_shapes():
    m = M.init_model(64, 1, seed=0, paper=False)
    lay = m.layers[0]
    assert lay.w1.shape == (64, 256) and lay.w2.shape == (256, 64)
    assert abs(float(lay.w1.detach().std()) / math.sqrt(2 / (64 + 256)) - 1) < 0.05
    mp = M.init_model(64, 1, seed=0, paper=True)
    assert mp.layers[0].w1.shape == (64, 64)
    assert abs(float(mp.layers[0].wv.detach().std()) / math.sqrt(1 / 64) - 1) < 0.05    # 2/(d+d) = 1/d


def test_final_ln_output_is_normalized_for_pre():
    m = M.init_model(64, 4, seed=0)
    x0, _ = M.make_batch(m)
    with torch.no_grad():
        h, _, _ = M.forward(m, x0, "pre")
    assert float(h.mean(-1).abs().max()) < 1e-5
    assert abs(float(h.pow(2).sum(-1).mean()) / 64 - 1) < 1e-3


def test_measure_does_not_update_parameters():
    m = M.init_model(32, 3, seed=0)
    before = [l.w2.detach().clone() for l in m.layers]
    M.measure(m, "post"); M.measure(m, "pre")
    assert all(torch.equal(b, l.w2.detach()) for b, l in zip(before, m.layers))
    assert all(l.w2.grad is None for l in m.layers)


def test_seed_is_deterministic():
    a = M.measure(M.init_model(32, 4, seed=5), "pre", seed=5)["grad"]["w2"]
    b = M.measure(M.init_model(32, 4, seed=5), "pre", seed=5)["grad"]["w2"]
    assert np.array_equal(a, b)


def test_loglog_slope_recovers_power_law():
    xs = [2, 4, 8, 16]
    s, _ = M.loglog_slope(xs, [3 * x ** -0.5 for x in xs])
    assert abs(s + 0.5) < 1e-9


# ------------------------------------------------------------- 보조정리 1, 3

def test_lemma1_relu_gaussian_norm():
    for sigma, d in [(1.0, 64), (2.0, 128)]:
        est = M.relu_gaussian_sq_norm(sigma, d, 20000)
        assert abs(est / (sigma ** 2 * d / 2) - 1) < 0.01


@pytest.mark.parametrize("d,scale,shift", [(16, 1.0, 0.0), (64, 3.0, 0.0), (64, 0.3, 2.0)])
def test_lemma3_ln_jacobian_spectral_norm_closed_form(d, scale, shift):
    x = torch.randn(d, generator=torch.Generator().manual_seed(d), dtype=torch.float64) * scale + shift
    spec, closed, _ = M.ln_jacobian_spectral_norm(x)
    assert spec == pytest.approx(closed, rel=1e-9)               # 고윳값이 0 또는 1이라 sqrt(d)/||x - mean||


def test_lemma3_rmsnorm_jacobian_is_exactly_sqrt_d_over_norm():
    # 재중심화가 없는 RMSNorm에서는 O(sqrt(d)/||x||)가 평균이 큰 입력에서도 정확한 식이다(J = sqrt(d)/||x|| (I - x x^T/||x||^2))
    d = 64
    x = torch.randn(d, generator=torch.Generator().manual_seed(7), dtype=torch.float64) * 0.3 + 2.0
    J = torch.autograd.functional.jacobian(lambda v: v / v.pow(2).mean().sqrt(), x)
    assert float(torch.linalg.matrix_norm(J, ord=2)) == pytest.approx(math.sqrt(d) / float(x.norm()), rel=1e-9)


def test_lemma3_jacobian_scales_inversely_with_norm():
    x = torch.randn(64, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    s1, _, _ = M.ln_jacobian_spectral_norm(x)
    s3, _, _ = M.ln_jacobian_spectral_norm(3 * x)
    assert s3 == pytest.approx(s1 / 3, rel=1e-9)


# ------------------------------------------------------------- 보조정리 2

def test_lemma2_post_ln_x5_norm_is_three_halves_d():
    vals = []
    for s in range(6):
        r = M.measure(M.init_model(128, 6, seed=s), "post", seed=s)
        vals.append(r["sq_x5"].mean())
        assert np.allclose(r["sq_in"][1:], 1.0, atol=1e-3)       # LN 출력의 노름^2/d는 정확히 1
    assert abs(np.mean(vals) - 1.5) < 0.06


def test_lemma2_pre_ln_bounds_hold_every_layer():
    sq = np.mean([M.measure(M.init_model(128, 16, seed=s), "pre", seed=s)["sq_in"] for s in range(6)], axis=0)
    assert sq[0] == pytest.approx(1.0, abs=0.05)
    assert all(1 + l / 2 <= sq[l] <= 1 + 1.5 * l for l in range(1, 17))
    assert sq[-1] > 4 * sq[4]                                    # 층 수에 따라 거의 선형 증가


def test_lemma2_layer1_increment_is_half_plus_attention_term():
    # 첫 층 증가량 = FFN d/2 + attention 출력 노름. 위치가 독립이면 attention 출력은 d/n이다. n=1이면 d.
    def inc(n, B):
        v = []
        for s in range(8):
            r = M.measure(M.init_model(128, 1, seed=s), "pre", seed=s, n=n, batch=B)
            v.append(r["sq_in"][1] - r["sq_in"][0])
        return np.mean(v)
    assert abs(inc(1, 4) - 1.5) < 0.1
    assert abs(inc(256, 1) - (0.5 + 1 / 256)) < 0.05


# ------------------------------------------------------------- 정리 1

def test_theorem1_post_ln_gradient_independent_of_depth():
    Ls = [4, 8, 16, 32]
    g = [last_w2(64, L, "post").mean() for L in Ls]
    slope, _ = M.loglog_slope(Ls, g)
    assert abs(slope) < 0.15


def test_theorem1_pre_ln_gradient_decays_like_inverse_sqrt_depth():
    Ls = [4, 8, 16, 32, 48]
    g = [last_w2(64, L, "pre").mean() for L in Ls]
    slope, _ = M.loglog_slope(Ls, g)
    assert -0.62 < slope < -0.40
    assert g[-1] < 0.5 * g[0]


def test_theorem1_mechanism_pre_gradient_times_final_norm_is_constant():
    # 기울기 x 마지막 LN 입력의 노름이 L에 따라 거의 일정(보조정리 3의 1/||x||)
    prod = []
    for L in [4, 8, 16, 32]:
        rs = [M.measure(M.init_model(64, L, seed=s), "pre", seed=s) for s in range(6)]
        prod.append(np.mean([r["grad"]["w2"][-1] * math.sqrt(r["sq_final"]) for r in rs]))
    assert np.std(prod) / np.mean(prod) < 0.12


def test_theorem1_width_dependence_is_below_the_bound():
    ds = [32, 64, 128]
    for arch in ("post", "pre"):
        s, _ = M.loglog_slope(ds, [last_w2(d, 12, arch).mean() for d in ds])
        assert 0.35 < s < 0.75                                   # 상한 d sqrt(ln d)의 국소 기울기는 약 1.1


def test_pre_ln_without_final_ln_gradient_does_not_decay():
    Ls = [8, 16, 32]
    g = [last_w2(64, L, "pre", final_ln=False).mean() for L in Ls]
    slope, _ = M.loglog_slope(Ls, g)
    assert slope > 0.0


def test_realistic_setting_keeps_the_depth_contrast():
    Ls = [4, 8, 16]
    post = [last_w2(64, L, "post", paper=False, seeds=4).mean() for L in Ls]
    pre = [last_w2(64, L, "pre", paper=False, seeds=4).mean() for L in Ls]
    assert abs(M.loglog_slope(Ls, post)[0]) < 0.2
    assert M.loglog_slope(Ls, pre)[0] < -0.35


# ------------------------------------------------------------- 층별 (연장 이론, 그림 3a,b)

def test_layerwise_w1_post_grows_toward_output_pre_does_not():
    post = mean_profile(128, 6, "post", "w1"); pre = mean_profile(128, 6, "pre", "w1")
    assert post[-1] / post[0] > 1.5
    assert pre[-1] / pre[0] < 1.0


def test_layerwise_w2_post_is_not_larger_near_output_in_this_toy():
    # 논문 그림 3(b)은 Post-LN의 W^2 기울기가 층 번호에 따라 커진다고 보이지만, 이 토이에서는 거의 평평하다(0.85)
    post = mean_profile(128, 6, "post", "w2")
    assert 0.7 < post[-1] / post[0] < 1.2


def test_layerwise_w2_pre_decreases_with_layer_index_in_this_toy():
    pre = mean_profile(128, 6, "pre", "w2")
    assert pre[-1] / pre[0] < 0.6                                # 논문은 "거의 같다"고 서술


# ------------------------------------------------------------- 저장된 결과와의 일치

def test_results_json_matches_headline_numbers():
    p = Path(__file__).with_name("results.json")
    if not p.exists():
        pytest.skip("run_checks.py를 먼저 실행")
    r = json.loads(p.read_text())
    assert -0.56 < r["theorem1_depth"]["pre"]["slope_all"]["slope"] < -0.44
    assert abs(r["theorem1_depth"]["post"]["slope_all"]["slope"]) < 0.1
    assert r["lemma2"]["pre"]["bounds_hold_all_l"]
