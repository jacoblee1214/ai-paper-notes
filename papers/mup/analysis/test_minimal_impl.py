"""minimal_impl.py 검산. 학습 없이 초기화 시점 순전파·역전파와 갱신 최대 4스텝만 쓴다.

실행: python -m pytest analysis -q   (CPU, 스레드 1, 1 GB 미만)
"""
import itertools
import math

import numpy as np
import pytest
import sympy as sp
import torch

import minimal_impl as M

NS = [64, 128, 256, 512, 1024]
NS_TF = [64, 128, 256]
ETA = {"adam": 0.01, "sgd": 0.02}


# ---------------------------------------------------------------- 규칙 (표 3, 8, 9)
def test_eq4_mlp_rules_at_base_width():
    """식 (4): n = 256, n0 = 64, ñ = 4. 입력 층 SGD lr = η ñ, 은닉 = η, 출력 = η/ñ, W3 분산 = 1/(n ñ)."""
    n, n0, d = 256, 64, 32
    r1 = M.rule("T3", "input", "sgd", d, n, d, n0)
    r2 = M.rule("T3", "hidden", "sgd", n, n, n0, n0)
    r3 = M.rule("T3", "output", "sgd", n, 16, n0, 16)
    assert (r1.C, r2.C, r3.C) == (4, 1, 0.25)
    assert r1.B2 == 1 / d and r2.B2 == 1 / n and r3.B2 == pytest.approx(1 / (n * 4))


@pytest.mark.parametrize("kind,opt", itertools.product(M.KINDS, M.OPTS))
def test_t3_equals_sp_at_base_width(kind, opt):
    fi, fo = {"input": (32, 64), "hidden": (64, 64), "output": (64, 16)}[kind]
    bi, bo = fi, fo
    r, s = M.rule("T3", kind, opt, fi, fo, bi, bo), M.rule("SP", kind, opt, fi, fo)
    assert (r.A, r.B2, r.C) == pytest.approx((s.A, s.B2, s.C))


@pytest.mark.parametrize("kind,opt", itertools.product(M.KINDS, M.OPTS))
def test_table8_is_lemma_j1_of_table3(kind, opt):
    """표 8 = 표 3에 θ = 1/fan_in (출력) 보조정리 J.1을 적용한 것. 기준 폭이 있어도 성립."""
    fi, fo = {"input": (32, 256), "hidden": (256, 256), "output": (256, 16)}[kind]
    bi, bo = {"input": (32, 64), "hidden": (64, 64), "output": (64, 16)}[kind]
    theta = bi / fi if kind == "output" else 1.0
    got = M.lemma_j1(M.rule("T3", kind, opt, fi, fo, bi, bo), theta, opt)
    want = M.rule("T8", kind, opt, fi, fo, bi, bo)
    assert (got.A, got.B2, got.C) == pytest.approx((want.A, want.B2, want.C))


@pytest.mark.parametrize("kind,opt", itertools.product(M.KINDS, M.OPTS))
def test_table9_is_lemma_j1_of_table3_up_to_finite_fan_in(kind, opt):
    """표 9(원문 그대로, n0 = 1)는 표 3에 θ = 1/sqrt(fan_in) (출력), sqrt(fan_out) (입력)을 적용한 것.
    입력 가중치의 초기화 분산만 유한 상수 fan_in배 다르다: 표 9는 1/fan_out, 정확한 유도는 1/(fan_in fan_out)."""
    n, d = 256, 32
    fi, fo = {"input": (d, n), "hidden": (n, n), "output": (n, 16)}[kind]
    theta = {"input": math.sqrt(fo), "hidden": 1.0, "output": 1 / math.sqrt(fi)}[kind]
    got = M.lemma_j1(M.rule("T3", kind, opt, fi, fo), theta, opt)
    want = M.rule("T9", kind, opt, fi, fo)
    assert got.A == pytest.approx(want.A) and got.C == pytest.approx(want.C)
    assert want.B2 == pytest.approx(got.B2 * (d if kind == "input" else 1))


def test_lemma_j1_keeps_effective_scales():
    """A*sqrt(B2)(초기 유효 크기)가 보존되고, 갱신 유효 크기 A^2 C (SGD), A C (Adam)도 보존된다."""
    r = M.Rule(1.7, 0.3, 0.9)
    for theta in (0.2, 3.0):
        s, a = M.lemma_j1(r, theta, "sgd"), M.lemma_j1(r, theta, "adam")
        assert s.A * math.sqrt(s.B2) == pytest.approx(r.A * math.sqrt(r.B2))
        assert s.A ** 2 * s.C == pytest.approx(r.A ** 2 * r.C)
        assert a.A * a.C == pytest.approx(r.A * r.C)


# ---------------------------------------------------------------- 지수 대수 (sympy)
def test_table_exponents_satisfy_mup_invariants():
    """표 3, 8, 9의 지수가 층마다 a+b, 2a+c (SGD), a+c (Adam) 불변량을 만족한다."""
    inv = M.mup_invariants()
    for table in ("T3", "T8", "T9"):
        for kind in M.KINDS:
            a, b, c = M.abc_exponents(table, kind, "sgd")
            assert a + b == inv[kind]["a+b"] and 2 * a + c == inv[kind]["2a+c (SGD)"], (table, kind)
            a, b, c = M.abc_exponents(table, kind, "adam")
            assert a + b == inv[kind]["a+b"] and a + c == inv[kind]["a+c (Adam)"], (table, kind)


def test_sp_violates_exactly_where_paper_says():
    """SP의 Adam: 은닉·출력 갱신이 폭 n배 과대(지수 +1). SP의 SGD: 입력 갱신이 n^(1/2)배 과소."""
    inv = M.mup_invariants()
    adam = {k: sp.Rational(inv[k]["a+c (Adam)"]) - (lambda a, b, c: a + c)(*M.abc_exponents("SP", k, "adam")) for k in M.KINDS}
    assert adam == {"input": 0, "hidden": 1, "output": 1}  # 필요한 a+c에서 SP의 a+c를 뺀 값 = 과대 지수
    p = M.predict_exponents("SP", "sgd")
    assert p["update"]["input"] == -sp.Rational(1, 2) and p["update"]["hidden"] == -sp.Rational(1, 2)


def test_predicted_first_step_exponents():
    for opt in M.OPTS:
        p = M.predict_exponents("T3", opt)
        assert (p["d_h1"], p["d_h2"], p["d_f"]) == (0, 0, 0) and p["init_f"] == -sp.Rational(1, 2)
    p = M.predict_exponents("SP", "adam")
    assert (p["d_h1"], p["d_h2"], p["d_f"], p["init_f"]) == (0, 1, 1, 0)
    p = M.predict_exponents("SP", "sgd")
    assert (p["d_h1"], p["d_h2"], p["d_f"]) == (-sp.Rational(1, 2), sp.Rational(1, 2), 1)


def test_sgd_and_adam_mup_share_effective_exponents_but_not_the_limit():
    """muP의 SGD와 Adam은 층마다 같은 초기 크기·갱신 크기 지수(0, -1/2, -1 / 0, -1, -1)를 준다.
    같은 함수 극한인지는 이 토이로 판별할 수 없다(학습률 눈금이 다르므로 값은 자명하게 다르다). 이론상 다른 이유는 갱신의 모양(SGD 텐서곱, Adam 비선형 텐서곱)."""
    ps, pa = M.predict_exponents("T3", "sgd"), M.predict_exponents("T3", "adam")
    assert ps["e0"] == pa["e0"] and ps["update"] == pa["update"]
    ds = M.coord_trace(M._mlp_setup, 256, 64, "T3", "sgd", ETA["sgd"], steps=1)[1]["f"][0]
    da = M.coord_trace(M._mlp_setup, 256, 64, "T3", "adam", ETA["adam"], steps=1)[1]["f"][0]
    assert abs(ds - da) / max(ds, da) > 0.05


# ---------------------------------------------------------------- 표끼리 같은 함수 (보조정리 J.1의 수치 확인)
def _traj(setup, table, opt, n, steps=3, **kw):
    P, R, fwd, loss = setup(n, 1, table, opt, 0, **kw)
    st, outs = {}, []
    for _ in range(steps):
        out = fwd()
        outs.append({k: v.detach().clone() for k, v in out.items()})
        update(P, R, torch.autograd.grad(loss(out), list(P.values())), opt, ETA[opt], st)
    outs.append({k: v.detach() for k, v in fwd().items()})
    return outs


update = M.update


@pytest.mark.parametrize("opt", M.OPTS)
def test_mlp_trajectories_same_across_tables(opt):
    """표 3과 표 8의 MLP는 f_t가 같다 (float64, 3스텝). 표 9는 아래 θ 족 시험이 맡는다(입력 init 인수 때문)."""
    ref = _traj(M._mlp_setup, "T3", opt, 48)
    got = _traj(M._mlp_setup, "T8", opt, 48)
    for a, b in zip(ref, got):
        for k in a:
            assert torch.allclose(a[k], b[k], rtol=1e-8, atol=1e-10), k


@pytest.mark.parametrize("opt", M.OPTS)
def test_transformer_trajectories_same_across_tables(opt):
    ref = _traj(M._tf_setup, "T3", opt, 32)
    got = _traj(M._tf_setup, "T8", opt, 32)
    for a, b in zip(ref, got):
        for k in a:
            assert torch.allclose(a[k], b[k], rtol=1e-7, atol=1e-9), k


@pytest.mark.parametrize("opt", M.OPTS)
def test_lemma_j1_theta_family_gives_same_mlp_function(opt):
    """T3에 임의의 θ를 적용한 규칙 집합으로 만든 MLP는 t = 0..3에서 같은 함수다 (표 9의 입력 init 인수 포함)."""
    n = 48
    specs = M.mlp_specs(n, 1)

    def run(theta_of):
        P, R = M.make_params(specs, "T3", opt)
        g = torch.Generator().manual_seed(12345)
        x = torch.randn(16, 32, generator=g, dtype=torch.float64)
        y = torch.randn(16, 16, generator=g, dtype=torch.float64)
        # 같은 z에서 시작: w = sqrt(B2') z, 다른 규칙 r' = lemma_j1(r, theta)
        for s in specs:
            r0 = R[s.name]
            r1 = M.lemma_j1(r0, theta_of(s), opt)
            R[s.name] = r1
            with torch.no_grad():
                P[s.name].mul_(math.sqrt(float(r1.B2) / float(r0.B2)))
        st, fs = {}, []
        for _ in range(4):
            out = M.mlp_forward(P, R, x)
            fs.append(out["f"].detach().clone())
            loss = 0.5 * ((out["f"] - y) ** 2).sum(-1).mean()
            M.update(P, R, torch.autograd.grad(loss, list(P.values())), opt, ETA[opt], st)
        return fs

    base = run(lambda s: 1.0)
    other = run(lambda s: {"input": 3.0, "hidden": 0.25, "output": 1 / 7.0}[s.kind])
    for a, b in zip(base, other):
        assert torch.allclose(a, b, rtol=1e-8, atol=1e-10)


# ---------------------------------------------------------------- 초기화 시점 순전파 (MLP)
def _slopes(setup, ns, n0, table, opt, name, which, step=0):
    ys = []
    for n in ns:
        init, delta = M.coord_trace(setup, n, n0, table, opt, ETA[opt], steps=step + 1 if which == "delta" else 1)
        ys.append(init[name] if which == "init" else delta[name][step])
    return M.slope(ns, ys)


def test_mlp_init_activations_width_independent_in_sp_and_mup():
    for table in ("SP", "T3"):
        assert abs(_slopes(M._mlp_setup, NS, 64, table, "adam", "h1", "init")) < 0.05
        assert abs(_slopes(M._mlp_setup, NS, 64, table, "adam", "h2", "init")) < 0.05


def test_mlp_init_output_sp_order_one_mup_shrinks_like_inv_sqrt_width():
    """주의: 초기 출력은 SP에서 폭에 무관(Θ(1)), muP에서 n^(-1/2)로 줄어든다(W3 분산 1/n^2). 반대가 아니다."""
    assert abs(_slopes(M._mlp_setup, NS, 64, "SP", "adam", "f", "init")) < 0.1
    assert _slopes(M._mlp_setup, NS, 64, "T3", "adam", "f", "init") == pytest.approx(-0.5, abs=0.1)


def test_mlp_init_backward_gradient_sizes_match_exponent_prediction():
    """유효 가중치 기울기 RMS의 폭 지수: SP (-1/2, -1/2, 0), muP (-1, -1, 0)."""
    for table in ("SP", "T3"):
        pred = M.predict_exponents(table, "sgd")["grad"]
        for name, kind in (("W1", "input"), ("W2", "hidden"), ("W3", "output")):
            s = M.slope(NS, [M.init_grad_rms(n, 64, table)[name] for n in NS])
            assert s == pytest.approx(float(pred[kind]), abs=0.15), (table, name)


# ---------------------------------------------------------------- 한 스텝 뒤 변화 Δf (MLP)
def test_mlp_one_adam_step_mup_flat_sp_blows_up():
    for name in ("h1", "h2", "f"):
        assert abs(_slopes(M._mlp_setup, NS, 64, "T3", "adam", name, "delta")) < 0.2, name
    assert abs(_slopes(M._mlp_setup, NS, 64, "SP", "adam", "h1", "delta")) < 0.15
    assert _slopes(M._mlp_setup, NS, 64, "SP", "adam", "h2", "delta") > 0.7
    assert _slopes(M._mlp_setup, NS, 64, "SP", "adam", "f", "delta") > 0.9


def test_mlp_one_sgd_step_mup_flat_sp_grows():
    for name in ("h1", "h2", "f"):
        assert abs(_slopes(M._mlp_setup, NS, 64, "T3", "sgd", name, "delta")) < 0.3, name
    assert _slopes(M._mlp_setup, NS, 64, "SP", "sgd", "h1", "delta") < -0.3  # 입력 층은 과소 갱신
    assert _slopes(M._mlp_setup, NS, 64, "SP", "sgd", "h2", "delta") > 0.2
    assert _slopes(M._mlp_setup, NS, 64, "SP", "sgd", "f", "delta") > 0.7


@pytest.mark.parametrize("opt", M.OPTS)
def test_mlp_one_step_matches_first_order_exponent_prediction(opt):
    """sympy 지수 예측(자기 갱신 항만)과 측정 기울기의 차이가 0.5 이내. SP의 f는 예측보다 더 가파르다."""
    for table in ("SP", "T3"):
        pred = M.predict_exponents(table, opt)
        for name, key in (("h1", "d_h1"), ("h2", "d_h2"), ("f", "d_f")):
            s = _slopes(M._mlp_setup, NS, 64, table, opt, name, "delta")
            assert abs(s - float(pred[key])) < 0.5, (table, opt, name, s, pred[key])


def test_mup_equals_sp_at_base_width():
    """n = n0에서 muP와 SP는 같은 네트워크: 한 스텝 뒤 Δ가 같다(식 4의 설계)."""
    for opt in M.OPTS:
        a = M.coord_trace(M._mlp_setup, 64, 64, "SP", opt, ETA[opt], steps=2)
        b = M.coord_trace(M._mlp_setup, 64, 64, "T3", opt, ETA[opt], steps=2)
        for k in a[1]:
            assert a[1][k] == pytest.approx(b[1][k], rel=1e-9)


# ---------------------------------------------------------------- Transformer 블록
def test_transformer_init_attention_logits_shrink_in_mup_only():
    """1/d 배율은 초기화 시점 q, k가 독립이라 로짓이 n^(-1/2)로 준다(SP의 1/sqrt(d)는 폭 무관)."""
    assert abs(_slopes(M._tf_setup, NS_TF, 64, "SP", "adam", "att", "init")) < 0.1
    assert _slopes(M._tf_setup, NS_TF, 64, "T3", "adam", "att", "init") == pytest.approx(-0.5, abs=0.1)


def test_transformer_one_adam_step_fig5_pattern():
    """그림 5의 패턴: SP에서 로짓과 어텐션 로짓은 폭에 따라 커지고 단어 임베딩 변화는 폭에 무관.
    muP에서는 셋 다 폭에 따라 커지지 않는다(어텐션 로짓은 완만히 줄어듦)."""
    sl = lambda t, k: _slopes(M._tf_setup, NS_TF, 64, t, "adam", k, "delta")
    assert sl("SP", "att") > 0.8 and sl("SP", "logits") > 0.3
    assert abs(sl("SP", "emb")) < 0.1 and abs(sl("T3", "emb")) < 0.1
    assert sl("T3", "att") < 0.1 and abs(sl("T3", "logits")) < 0.3


# ---------------------------------------------------------------- 어텐션 1/d
@pytest.mark.parametrize("d", [64, 256, 1024])
def test_attention_scale_correlated_qk(d):
    """q, k가 상관되면 q.k = Θ(d): 1/d는 폭에 무관한 값(약 1), 1/sqrt(d)는 sqrt(d)배로 커진다."""
    s = M.qk_scale_stats(d, correlated=True)
    assert s["inv_d"] == pytest.approx(1.0, rel=0.08)
    assert s["inv_sqrt_d"] == pytest.approx(math.sqrt(d), rel=0.08)


def test_attention_scale_independent_qk_shrinks():
    s = [M.qk_scale_stats(d, correlated=False)["inv_d"] for d in (64, 256, 1024)]
    assert M.slope([64, 256, 1024], s) == pytest.approx(-0.5, abs=0.05)
    s2 = [M.qk_scale_stats(d, correlated=False)["inv_sqrt_d"] for d in (64, 256, 1024)]
    assert M.slope([64, 256, 1024], s2) == pytest.approx(0.0, abs=0.05)


# ---------------------------------------------------------------- Adam의 ε (부록 B.3)
def test_adam_eps_must_scale_with_fan_in():
    """첫 스텝 Adam 갱신은 g/(|g|+ε). muP에서 은닉 기울기가 ~1/n이라, ε을 고정하면 폭이 클수록 갱신이 줄고
    ε을 1/fan_in로 줄이면(부록 B.3, √ 바깥) 폭에 무관하다."""
    eps0, ratios_fixed, ratios_scaled = 3e-3, [], []
    for n in (64, 256, 1024):
        P, R, fwd, loss = M._mlp_setup(n, 64, "T3", "adam", 0)
        g = torch.autograd.grad(loss(fwd()), [P["W2"]])[0].abs()
        ratios_fixed.append(float((g / (g + eps0)).median()))
        ratios_scaled.append(float((g / (g + eps0 * 64 / n)).median()))
    assert ratios_fixed[0] > 1.5 * ratios_fixed[-1]
    assert max(ratios_scaled) / min(ratios_scaled) < 1.3


# ---------------------------------------------------------------- 2절 primer (CLT)
def test_primer_optimal_alpha_converges_in_sqrt_n_parametrization():
    """c = alpha/sqrt(n)로 매개변수화하면 최적 alpha_n이 가우시안 극한 sqrt(3)로 수렴한다(f = exp(-(x-2)^2/2)).
    c 자체의 최적값 c*_n = alpha_n/sqrt(n)은 폭마다 다르다(전이가 안 되는 매개변수화)."""
    a = {n: M.clt_primer(n) for n in (4, 64, 1024)}
    assert abs(a[1024] - math.sqrt(3)) < 0.01 and abs(a[64] - math.sqrt(3)) < 0.03
    c = {n: a[n] / math.sqrt(n) for n in a}
    assert c[4] / c[1024] > 10


# ---------------------------------------------------------------- 튜닝 비용 산술
def test_gpt3_tuning_cost_is_6_5_percent():
    """부록 F.4: s = 40M, S = 6.7B, (4B 토큰 x 350회) + (16B x 117회), T = 300B -> 논문 '약 0.07'(7%). 계산값 0.0651."""
    r = M.tuning_cost_ratio(40e6, 6.7e9, [(4e9, 350), (16e9, 117)], 300e9)
    assert r == pytest.approx(0.0651, abs=5e-4)


def test_bert_tuning_cost_about_one_bert_large():
    """부록 F.3: BERT-prototype 13M, 256회 x 1e5스텝. BERT-large(350M, 1e6스텝) 대비 0.95(파라미터 비),
    표 6의 모델 속도 22배를 쓰면 1.16. 둘 다 본문의 'roughly the same as 1 BERT-large'."""
    by_params = M.tuning_cost_ratio(13e6, 350e6, [(1e5, 256)], 1e6)
    by_speedup = 256 * 1e5 / (22 * 1e6)
    assert by_params == pytest.approx(0.951, abs=2e-3) and by_speedup == pytest.approx(1.164, abs=2e-3)
    assert 4 * 10 == 40 and 22 * 10 == 220  # 표 6의 전체 속도 = 모델 속도 x 스텝 비 10
