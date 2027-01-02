"""minimal_impl.py 성질 시험. 실행: python -m pytest analysis/test_minimal_impl.py -q  (CPU, 수 초, 학습 없음)"""
import importlib.util
import itertools
import math
import sys
from pathlib import Path

import pytest
import torch

import minimal_impl as mi

torch.set_num_threads(1)


def layer(d=32, e=16, Nr=8, Ks=1, K=2, seed=0, **kw):
    return mi.DeepSeekMoELayer(d, e, Nr, Ks, K, seed=seed, **kw)


def xin(G=2, T=24, d=32, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(G, T, d, generator=g)


# ---- 1. 조합 수 ---------------------------------------------------------------------------


def test_paper_combination_numbers():
    assert mi.n_combinations(16, 2) == 120
    assert mi.n_combinations_fine(16, 2, 4) == 4_426_165_368  # C(64, 8): 3.1절
    assert mi.n_combinations_fine(16, 2, 1) == 120


def test_combinations_against_enumeration():
    assert mi.n_combinations(6, 2) == len(list(itertools.combinations(range(6), 2)))
    assert mi.n_combinations_fine(3, 1, 2) == len(list(itertools.combinations(range(6), 2)))


def test_shared_isolation_shrinks_combinations_by_k_over_n():
    """C(mN-1, mK-1) = C(mN, mK) x mK/(mN). 공유 전문가 하나를 떼면 조합 수가 8분의 1로 준다(N=16, K=2, m=4)."""
    full = mi.n_combinations_fine(16, 2, 4)
    shared = mi.n_combinations_fine(16, 2, 4, Ks=1)
    assert shared == math.comb(63, 7)
    assert shared * 64 == full * 8
    assert full / shared == 8.0


# ---- 2. 세분화는 파라미터와 계산을 유지한다 -----------------------------------------------------------


def _spec(n_routed, top_k, e, n_shared=0):
    return mi.Spec(layers=4, d=256, vocab=1000, d_attn=256, dense_first=0, n_shared=n_shared, n_routed=n_routed, top_k=top_k,
                   expert_inter=e)


@pytest.mark.parametrize("m", [1, 2, 4, 8])
def test_segmentation_keeps_expert_params_and_active_expert_params(m):
    base = _spec(16, 2, 512)
    fine = _spec(16 * m, 2 * m, 512 // m)
    gate_diff = base.moe_layers * (fine.n_routed - base.n_routed) * fine.d
    assert mi.total_params(fine) - gate_diff == pytest.approx(mi.total_params(base), abs=0)
    assert mi.active_params(fine) - gate_diff == pytest.approx(mi.active_params(base), abs=0)
    # 식 (6): 게이트 행렬만 m배로 는다. 라우터 FLOPs도 m배
    assert fine.n_routed * fine.d == m * base.n_routed * base.d


def test_executed_expert_flops_equal_across_segmentation():
    """실제로 고른 (토큰, 전문가) 수 x 전문가 크기로 센 FFN 곱셈-덧셈: 표준 N=8, K=2, e=32 대 세분 m=4 (32개, 8개 활성, e=8)."""
    x = xin(G=1, T=64)
    a, b = layer(e=32, Nr=8, Ks=0, K=2), layer(e=8, Nr=32, Ks=0, K=8)
    ma = a.route(x)["mask"].sum().item() * 3 * 32 * 32
    mb = b.route(x)["mask"].sum().item() * 3 * 32 * 8
    assert ma == mb == 64 * 2 * 3 * 32 * 32


def test_split_ffn_sum_equals_original():
    torch.manual_seed(0)
    wg, wu, wd = torch.randn(16, 24, dtype=torch.float64), torch.randn(16, 24, dtype=torch.float64), torch.randn(24, 16, dtype=torch.float64)
    x = torch.randn(5, 16, dtype=torch.float64)
    parts = mi.split_ffn(wg, wu, wd, 4)
    assert all(p[0].shape == (16, 6) and p[2].shape == (6, 16) for p in parts)
    total = sum(mi.gated_ffn(x, *p) for p in parts)
    assert torch.allclose(total, mi.gated_ffn(x, wg, wu, wd), atol=1e-12)


def test_standard_topk_moe_is_special_case_of_fine_grained():
    """표준 MoE(N=6, K=2)의 각 전문가를 m=3조각으로 나누고 라우터 행을 부모별로 복제하면 세분 층(18개 중 6개)의 출력 x m이
    표준 출력과 같다: 자식 점수 = 부모 점수 / m이고 같은 부모의 자식 셋이 함께 뽑히기 때문이다. 즉 세분화는 표준 MoE를 포함한다."""
    N, K, m, d, e = 6, 2, 3, 32, 18
    std = layer(d=d, e=e, Nr=N, Ks=0, K=K, seed=3)
    fine = layer(d=d, e=e // m, Nr=N * m, Ks=0, K=K * m, seed=4)
    with torch.no_grad():
        fine.centroids.copy_(std.centroids.repeat_interleave(m, dim=0))
        for p in range(N):
            parts = mi.split_ffn(std.r_gate[p], std.r_up[p], std.r_down[p], m)
            for j, (g, u, dn) in enumerate(parts):
                fine.r_gate[p * m + j], fine.r_up[p * m + j], fine.r_down[p * m + j] = g, u, dn
    x = xin(G=2, T=20, d=d)
    y_std, _ = std(x)
    y_fine, info = fine(x)
    assert torch.allclose(m * y_fine, y_std, atol=1e-5, rtol=1e-4)
    assert torch.allclose(info["gate"].sum(-1), std.route(x)["gate"].sum(-1), atol=1e-5)  # 게이트 합은 같다(자식 m개 x s/m)


# ---- 3. 라우터 -----------------------------------------------------------------------------


def test_topk_route_matches_sort_and_ties_go_to_low_index():
    s = torch.softmax(torch.randn(2, 10, 8, generator=torch.Generator().manual_seed(0)), -1)
    r = mi.topk_route(s, 3)
    ref = torch.topk(s, 3, dim=-1).indices
    assert torch.equal(r["index"], ref)
    assert torch.equal(r["mask"].sum(-1), torch.full((2, 10), 3.0))
    tie = torch.full((1, 2, 5), 0.2)
    r2 = mi.topk_route(tie, 2)
    assert r2["index"][0, 0].tolist() == [0, 1]


def test_gates_are_not_renormalized_by_default():
    L = layer(Nr=16, K=4, Ks=0)
    r = L.route(xin())
    assert (r["gate"].sum(-1) < 1).all()
    r2 = mi.topk_route(r["scores"], 4, norm_topk=True)
    assert torch.allclose(r2["gate"].sum(-1), torch.ones(2, 24), atol=1e-6)


def test_routed_out_matches_tokenwise_reference():
    L = layer(Nr=8, K=3, Ks=0)
    x = xin(G=2, T=10)
    r = L.route(x)
    assert torch.allclose(L.routed_out(x, r), L.routed_out_reference(x, r), atol=1e-5)


# ---- 4. m = 1, 공유 전문가 없음이면 Switch 분석의 표준 top-1 MoE ---------------------------------------------


def test_m1_no_shared_k1_equals_switch_reference():
    L = layer(Nr=8, Ks=0, K=1)
    x = xin(G=2, T=40)
    r = L.route(x)
    sw = mi.switch_route_top1(r["scores"], capacity=40)  # 용량이 토큰 수와 같으면 버림 없음
    assert sw["keep"].all()
    assert torch.equal(r["index"][..., 0], sw["index"])
    assert torch.allclose(r["gate"][..., 0], sw["gate"])
    assert torch.equal(r["mask"], sw["mask"])
    y, _ = L(x)
    ref = torch.zeros_like(y)
    for g in range(2):
        for t in range(40):
            i = int(sw["index"][g, t])
            ref[g, t] = sw["gate"][g, t] * L.routed_expert(i, x[g, t])
    assert torch.allclose(y, ref, atol=1e-5)
    # 균형 손실: DeepSeekMoE 식(alpha sum f P, f = N'/(K'T) x 개수)이 Switch 분석의 alpha N sum f P와 K' = 1에서 같다
    a = mi.expert_balance_loss(r["scores"], r["mask"], 1, alpha=0.01)
    b = mi.switch_load_balance_loss(r["scores"], r["mask"], alpha=0.01)
    assert torch.allclose(a, b, atol=1e-8)


def test_cross_check_against_real_switch_folder_if_present():
    path = Path(__file__).resolve().parents[2] / "switch_transformers" / "analysis" / "minimal_impl.py"
    if not path.exists():
        pytest.skip("`switch_transformers/` 폴더가 없는 환경(게시본)")
    spec = importlib.util.spec_from_file_location("switch_minimal_impl", path)
    sw = importlib.util.module_from_spec(spec)
    sys.modules["switch_minimal_impl"] = sw  # dataclass가 모듈 이름을 찾는다
    spec.loader.exec_module(sw)
    probs = torch.softmax(torch.randn(3, 64, 16, generator=torch.Generator().manual_seed(5)), -1)
    r75, ours = sw.route_top1(probs, 8), mi.switch_route_top1(probs, 8)
    assert all(torch.equal(r75[k], ours[k]) for k in ("index", "keep", "position", "mask"))
    assert torch.allclose(sw.load_balance_loss(probs, r75["mask"], 0.01), mi.expert_balance_loss(probs, ours["mask"], 1, 0.01))


# ---- 5. 공유 전문가 격리 ------------------------------------------------------------------------


def test_shared_output_does_not_depend_on_router():
    L = layer(Ks=2)
    x = xin()
    before = L.shared_out(x).clone()
    with torch.no_grad():
        L.centroids.copy_(torch.randn_like(L.centroids))
    assert torch.equal(L.shared_out(x), before)
    y, info = L(x)
    assert torch.allclose(y, L.routed_out(x, info) + before, atol=1e-6)


def test_shared_experts_are_unweighted_and_always_on():
    L = layer(Ks=2, K=2)
    x = xin()
    with torch.no_grad():
        L.r_down.zero_()
    y, _ = L(x)
    assert torch.allclose(y, L.shared_out(x))  # 라우팅 전문가 출력이 0이면 공유 전문가의 합(게이트 1)뿐
    with torch.no_grad():
        for p in (L.s_gate, L.s_up, L.s_down):
            p.zero_()
    assert torch.equal(L.shared_out(x), torch.zeros_like(x))


def test_fused_shared_mlp_equals_separate_experts():
    """공개 HF 코드는 공유 전문가 2개를 중간 차원 2e인 MLP 하나로 합쳐 계산한다. 게이트 FFN은 은닉 유닛별로 분리되므로 같은 값이다."""
    L = layer(Ks=3, d=32, e=16)
    x = xin()
    assert torch.allclose(L.shared_out(x), L.shared_out_fused(x), atol=1e-5)


def test_gradient_reaches_shared_from_every_token_but_routed_only_if_selected():
    L = layer(Nr=16, Ks=1, K=1, e=8)
    x = xin(G=1, T=6)  # 토큰 6개, 라우팅 전문가는 토큰마다 1개 -> 최대 6개만 선택
    y, info = L(x)
    y.pow(2).sum().backward()
    assert L.s_down.grad.abs().sum() > 0
    chosen = set(info["index"].reshape(-1).tolist())
    for i in range(16):
        g = L.r_down.grad[i].abs().sum().item()
        assert (g > 0) == (i in chosen)


# ---- 6. 균형 손실 (식 12-14) -------------------------------------------------------------------


def balanced_mask(N, K, T):
    """토큰 t가 전문가 t, t+1, ..., t+K-1 (mod N)을 고른다. T가 N의 배수이면 모든 전문가가 정확히 같은 횟수 선택."""
    mask = torch.zeros(1, T, N)
    for t in range(T):
        for j in range(K):
            mask[0, t, (t + j) % N] = 1.0
    return mask


def test_expert_load_sums_to_n_prime_and_is_one_when_balanced():
    mask = balanced_mask(8, 3, 16)
    f = mi.expert_load(mask, 3)
    assert torch.allclose(f, torch.ones(1, 8))
    random_mask = mi.topk_route(torch.softmax(torch.randn(2, 30, 8), -1), 3)["mask"]
    assert torch.allclose(mi.expert_load(random_mask, 3).sum(-1), torch.full((2,), 8.0))


@pytest.mark.parametrize("N,K", [(8, 1), (8, 3), (64, 8)])
def test_balance_loss_uniform_equals_alpha(N, K):
    mask = balanced_mask(N, K, N * 2)
    scores = torch.full((1, N * 2, N), 1.0 / N)
    assert mi.expert_balance_loss(scores, mask, K, alpha=0.01).item() == pytest.approx(0.01, rel=1e-6)


def test_balance_loss_collapse_equals_n_over_k():
    """모든 토큰이 같은 K'개를 고르고 확률 질량도 그 K'개에 몰리면 f = N'/K'(선택된 K'개), P = 1/K' -> 합 = N'/K'. K' = 1이면 Switch 분석의 N."""
    N, K, T = 16, 4, 32
    scores = torch.zeros(1, T, N)
    scores[..., :K] = 1.0 / K
    r = mi.topk_route(scores, K)
    assert mi.expert_balance_loss(scores, r["mask"], K).item() == pytest.approx(N / K)


def test_balance_loss_gradient_closed_form():
    G, T, N, K = 3, 40, 12, 3
    logits = torch.randn(G, T, N, dtype=torch.float64, generator=torch.Generator().manual_seed(2), requires_grad=True)
    s = torch.softmax(logits, -1)
    mask = mi.topk_route(s.detach(), K)["mask"]
    L = mi.expert_balance_loss(s, mask, K, alpha=0.7)
    L.backward()
    closed = mi.expert_balance_grad_logits(s.detach(), mask, K, alpha=0.7)
    assert torch.allclose(logits.grad, closed, atol=1e-14)
    assert torch.allclose(closed.sum(-1), torch.zeros(G, T, dtype=torch.float64), atol=1e-15)  # 토큰 안에서 합이 0


def test_gradient_is_zero_when_load_is_uniform():
    mask = balanced_mask(8, 2, 16)
    s = torch.softmax(torch.randn(1, 16, 8, generator=torch.Generator().manual_seed(0)), -1)  # P는 균등이 아니어도
    assert torch.allclose(mi.expert_balance_grad_logits(s, mask, 2), torch.zeros_like(s), atol=1e-7)


def test_gradient_pushes_overloaded_expert_down():
    s = torch.softmax(torch.randn(1, 64, 8, generator=torch.Generator().manual_seed(1)), -1)
    mask = mi.topk_route(s, 2)["mask"]
    f = mi.expert_load(mask, 2)[0]
    g = mi.expert_balance_grad_logits(s, mask, 2)[0]
    k = int(f.argmax())
    assert f[k] > 1 and g[:, k].sum() > 0  # 경사하강이 z[:, k]를 내린다


def test_calibrated_router_has_loss_at_least_one():
    """P = f/N'(선택 빈도와 평균 확률이 같은 보정된 라우터)이면 sum f P = sum f^2 / N' >= 1 (sum f = N'에 코시-슈바르츠)."""
    g = torch.Generator().manual_seed(0)
    for _ in range(20):
        f = torch.rand(1, 16, generator=g) + 0.01
        f = f / f.sum() * 16
        P = f / 16
        assert (f * P).sum().item() >= 1.0 - 1e-6


def test_switch_n2_witness_below_one_reproduced():
    """Switch 분석에서 찾은 N=2 반례(0.875)가 DeepSeekMoE의 정규화에서도 그대로다(K'=1)."""
    s = torch.tensor([[[0.5, 0.5]] * 3 + [[0.0, 1.0]]])
    r = mi.topk_route(s, 1)
    assert r["index"][0, :, 0].tolist() == [0, 0, 0, 1]  # 동률은 낮은 인덱스
    assert mi.expert_balance_loss(s, r["mask"], 1).item() == pytest.approx(0.875)


@pytest.mark.parametrize("N,K", [(4, 2), (16, 4), (64, 8), (128, 12)])
def test_hub_construction_gives_loss_far_below_one_for_k_above_one(N, K):
    """K' - 1개 '허브' 전문가를 모든 토큰이 고르고(f = N'/K'), 나머지 한 자리는 토큰마다 허브 밖 N'-K'+1개 중 하나를 확률 거의 1로 고른다.
    허브의 확률은 고른 전문가보다 훨씬 작지만 고르지 않은 전문가보다는 커서 top-K'에 들어간다. 손실 -> N'/(K'(N'-K'+1)) < 1."""
    n_other = N - (K - 1)
    T = n_other * 3
    logits = torch.zeros(1, T, N)
    logits[..., : K - 1] = 0.5  # 허브
    for t in range(T):
        logits[0, t, (K - 1) + (t % n_other)] = 30.0
    s = torch.softmax(logits.double(), -1)
    r = mi.topk_route(s, K)
    assert r["mask"][..., : K - 1].all()
    loss = mi.expert_balance_loss(s, r["mask"], K).item()
    assert loss == pytest.approx(N / (K * (N - K + 1)), abs=1e-3)
    assert loss < 1


# ---- 7. 장치 단위 균형 손실 (식 15-17) ---------------------------------------------------------------


def test_device_loss_uniform_is_alpha():
    mask = balanced_mask(8, 2, 16)
    s = torch.full((1, 16, 8), 1 / 8)
    assert mi.device_balance_loss(s, mask, 2, 4, alpha=0.05).item() == pytest.approx(0.05)


def test_device_loss_with_one_expert_per_device_equals_expert_loss():
    s = torch.softmax(torch.randn(2, 30, 8, generator=torch.Generator().manual_seed(3)), -1)
    mask = mi.topk_route(s, 2)["mask"]
    assert torch.allclose(mi.device_balance_loss(s, mask, 2, 8, 0.3), mi.expert_balance_loss(s, mask, 2, 0.3))


def test_device_loss_with_single_device_is_constant():
    for seed in range(3):
        s = torch.softmax(3 * torch.randn(2, 30, 8, generator=torch.Generator().manual_seed(seed)), -1)
        mask = mi.topk_route(s, 2)["mask"]
        assert mi.device_balance_loss(s, mask, 2, 1, 0.3).item() == pytest.approx(0.3)


def test_device_loss_ignores_imbalance_inside_a_device():
    """전문가 (0,1)이 장치 0, (2,3)이 장치 1. 토큰이 전문가 0 또는 2만 쓰면 전문가 단위는 치우쳤지만 장치 단위는 완벽히 균형."""
    T = 8
    s = torch.zeros(1, T, 4)
    s[0, : T // 2, 0] = 1.0
    s[0, T // 2:, 2] = 1.0
    mask = mi.topk_route(s, 1)["mask"]
    assert mi.expert_balance_loss(s, mask, 1).item() == pytest.approx(2.0)
    assert mi.device_balance_loss(s, mask, 1, 2).item() == pytest.approx(1.0)
    assert mi.device_tokens(mask, 2).tolist() == [[4.0, 4.0]]


def test_device_loss_is_not_larger_than_expert_loss_when_calibrated():
    """P = f/N'이면 expert = sum f^2 / N', device = sum f'^2 / D (f' = 그룹 평균)이고 옌센 부등식으로 device <= expert."""
    g = torch.Generator().manual_seed(0)
    for _ in range(10):
        f = torch.rand(1, 16, generator=g) + 0.05
        f = f / f.sum() * 16
        exp = (f * (f / 16)).sum()
        fg = f.view(1, 4, 4).mean(-1)
        dev = (fg * (fg * 4 / 16)).sum()  # P'_i = 그룹 안 P의 합 = 4 f'_i / 16
        assert dev <= exp + 1e-7 and dev >= 1 - 1e-6


# ---- 8. 닫힌 식 산술 --------------------------------------------------------------------------


def _val(rel, n_sh, n_r, k, dense_mult=0):
    if dense_mult:
        return mi.Spec(9, 1280, 8192, 1280, mats=2, dense_inter=5120 * dense_mult, dense_all=True)
    return mi.Spec(9, 1280, 8192, 1280, mats=2, n_shared=n_sh, n_routed=n_r, top_k=k, expert_inter=5120 * rel)


def test_validation_model_params_and_flops_match_table1_and_table9():
    rows = {  # 이름: (Spec, 표의 FLOPs/2K 토큰 [T])
        "dense": (_val(1, 0, 0, 0, 1), 2.9), "switch": (_val(1, 0, 16, 1), 2.9), "gshard": (_val(1, 0, 16, 2), 4.3),
        "gshard1.5": (_val(1.5, 0, 16, 2), 5.8), "deepseekmoe": (_val(0.25, 1, 63, 7), 4.3), "dense16": (_val(1, 0, 0, 0, 16), 24.6),
    }
    for name, (s, t) in rows.items():
        assert mi.train_flops(s, 2048) / 1e12 == pytest.approx(t, rel=0.012), name
    assert mi.total_params(_val(0.25, 1, 63, 7)) / 1e9 == pytest.approx(2.0, rel=0.02)
    assert mi.total_params(_val(1, 0, 16, 2)) == pytest.approx(mi.total_params(_val(0.25, 1, 63, 7)), rel=1e-3)  # 총 파라미터 같음
    assert mi.active_params(_val(0.25, 1, 63, 7)) / 1e9 == pytest.approx(0.3, abs=0.02)
    assert mi.active_params(_val(1, 0, 16, 1)) / 1e9 == pytest.approx(0.2, abs=0.01)


S16B = mi.Spec(28, 2048, 102400, 2048, dense_inter=10944, dense_first=1, n_shared=2, n_routed=64, top_k=6, expert_inter=1408)
S145B = mi.Spec(62, 4096, 102400, 4096, dense_inter=21888, dense_first=1, n_shared=4, n_routed=128, top_k=12, expert_inter=1408)


def test_16b_total_params_match_hf_safetensors_exactly():
    """HF deepseek-moe-16b-base의 safetensors 파라미터 합 16,375,728,128 = 우리 계산 + RMSNorm 가중치((2 x 28 + 1) x 2048)."""
    assert mi.total_params(S16B) + (2 * 28 + 1) * 2048 == 16_375_728_128
    assert mi.total_params(S16B) / 1e9 == pytest.approx(16.4, abs=0.05)
    assert mi.active_params(S16B) / 1e9 == pytest.approx(2.8, abs=0.05)


def test_145b_params_match_paper():
    assert mi.total_params(S145B) / 1e9 == pytest.approx(144.6, abs=0.05)
    assert mi.active_params(S145B) / 1e9 == pytest.approx(22.2, abs=0.05)


def test_paper_flops_formula_reproduces_every_table_entry():
    f = mi.paper_flops_per_token
    assert f(28, 2048, 102400, 4096, 2.0) * 4096 / 1e12 == pytest.approx(74.4, abs=0.05)  # 16B
    assert f(30, 4096, 102400, 4096, 1.0) * 4096 / 1e12 == pytest.approx(183.5, abs=0.05)  # DeepSeek 7B
    assert f(32, 4096, 32000, 4096, 1.0) * 4096 / 1e12 == pytest.approx(187.9, abs=0.05)  # LLaMA2 7B
    assert f(95, 8192, 102400, 4096, 1.0) * 4096 / 1e12 == pytest.approx(2057.5, abs=0.5)  # DeepSeek 67B
    assert f(62, 4096, 102400, 4096, 2.0) * 4096 / 1e12 == pytest.approx(572.7, abs=0.5)  # GShard 137B
    assert f(62, 4096, 102400, 4096, 2.0, align=1408 / (10944 / 8)) * 4096 / 1e12 == pytest.approx(585.6, abs=1.0)  # 145B
    assert f(62, 4096, 102400, 4096, 1.0, align=1408 / (10944 / 8)) * 4096 / 1e12 == pytest.approx(374.6, abs=1.0)  # 142B


def test_flops_ratio_claims():
    assert 74.4 / 187.9 == pytest.approx(0.396, abs=5e-4)
    assert 74.4 / 183.5 == pytest.approx(0.405, abs=5e-4)
    assert 585.6 / 2057.5 == pytest.approx(0.285, abs=5e-4)
    assert 374.6 / 2057.5 == pytest.approx(0.182, abs=5e-4)
    assert 16.4 / 6.7 == pytest.approx(2.45, abs=0.01)


def test_expected_devices_touched_matches_enumeration():
    N, K, D = 6, 2, 3
    groups = [set(range(i * 2, i * 2 + 2)) for i in range(D)]
    combos = list(itertools.combinations(range(N), K))
    exact = sum(sum(bool(set(c) & g) for g in groups) for c in combos) / len(combos)
    assert mi.expected_devices_touched(N, K, D) == pytest.approx(exact)
    assert mi.expected_devices_touched(16, 2, 8) < mi.expected_devices_touched(64, 8, 8) < 8.0
    assert mi.expected_devices_touched(64, 1, 8) == pytest.approx(1.0)


def test_expected_drop_topk_matches_enumeration_and_is_invariant_to_segmentation():
    N, K, T, C = 4, 2, 3, 2
    combos = list(itertools.combinations(range(N), K))
    exact = 0.0
    for assign in itertools.product(combos, repeat=T):
        counts = [sum(e in a for a in assign) for e in range(N)]
        exact += sum(max(0, c - C) for c in counts) / (T * K) / len(combos) ** T
    assert mi.expected_drop_fraction_topk(T, N, K, C) == pytest.approx(exact, abs=1e-12)
    # 균형이 완벽한 무작위 배정에서는 K'/N'와 용량이 같으면 세분화가 버림을 바꾸지 않는다
    a = mi.expected_drop_fraction_topk(512, 16, 2, 80)
    b = mi.expected_drop_fraction_topk(512, 64, 8, 80)
    assert a == pytest.approx(b, abs=1e-12) and a > 0


def test_table1_humaneval_and_mbpp_entries_are_integer_counts():
    """표 1의 HumanEval(164문항)과 MBPP(500문항) 수치가 정수 개수/문항 수와 한 자리까지 일치: 문항 수 가정의 근거."""
    he = [0.0, 1.2, 2.4, 3.7, 4.9]
    mbpp = [0.2, 0.6, 0.4, 0.2, 2.2]
    for v in he:
        k = round(v * 164 / 100)
        assert round(100 * k / 164, 1) == v
    for v in mbpp:
        k = round(v * 500 / 100)
        assert round(100 * k / 500, 1) == v


# ---- 8. 장치 통신 모형 확장과 허브 곡면 (R2, R3) ---------------------------------------------------


def test_conditional_poisson_matches_enumeration_and_uniform_weights():
    w = [1.0, 2.0, 0.5, 3.0, 1.5]
    k = 2
    combos = list(itertools.combinations(range(len(w)), k))
    prob = [math.prod(w[i] for i in c) for c in combos]
    z = sum(prob)
    pi = [sum(p for c, p in zip(combos, prob) if i in c) / z for i in range(len(w))]
    got = mi.conditional_poisson_inclusion(w, k)
    assert got == pytest.approx(pi, abs=1e-12) and sum(got) == pytest.approx(k)
    dev = [0, 0, 1, 1, 2]
    exact = sum(p * len({dev[i] for i in c}) for c, p in zip(combos, prob)) / z
    assert mi.expected_devices_touched_weighted(w, k, dev) == pytest.approx(exact, abs=1e-12)
    # 가중치가 같으면 균등 부분집합의 닫힌 식과 일치
    assert mi.expected_devices_touched_weighted([1.0] * 16, 6, [i // 2 for i in range(16)]) == pytest.approx(
        mi.expected_devices_touched(16, 6, 8), abs=1e-12
    )


def test_device_limited_dp_matches_permutation_enumeration():
    # N' = 6, D = 3 (장치당 2), K' = 3, M = 2: 모든 점수 순서(720가지)를 열거
    N, D, K, M = 6, 3, 3, 2
    dev = [i // 2 for i in range(N)]
    touched = retained = p_all = 0.0
    perms = list(itertools.permutations(range(N)))  # 점수 순위: perm[0]이 가장 높은 전문가
    for perm in perms:
        best: dict[int, int] = {}
        for rank, e in enumerate(perm):
            best.setdefault(dev[e], rank)  # 장치의 최고 순위
        chosen_devs = set(sorted(best, key=best.get)[:M])
        pool = [e for e in perm if dev[e] in chosen_devs][:K]
        touched += len({dev[e] for e in pool})
        top = perm[:K]
        r = sum(dev[e] in chosen_devs for e in top)
        retained += r / K
        p_all += r == K
    got = mi.device_limited_touched(N, K, D, M)
    assert got["touched"] == pytest.approx(touched / len(perms), abs=1e-12)
    assert got["retained"] == pytest.approx(retained / len(perms), abs=1e-12)
    assert got["p_all_retained"] == pytest.approx(p_all / len(perms), abs=1e-12)


def test_device_limited_limits():
    for N, K, D in [(16, 2, 8), (64, 6, 8), (160, 6, 8)]:
        full = mi.device_limited_touched(N, K, D, D)
        assert full["touched"] == pytest.approx(mi.expected_devices_touched(N, K, D), abs=1e-12)
        assert full["retained"] == pytest.approx(1.0) and full["p_all_retained"] == pytest.approx(1.0)
        assert mi.device_limited_touched(N, K, D, 1)["touched"] == pytest.approx(1.0)
        vals = [mi.device_limited_touched(N, K, D, M)["touched"] for M in range(1, D + 1)]
        assert all(a <= b + 1e-12 for a, b in zip(vals, vals[1:]))
        assert all(v <= M + 1e-12 for M, v in zip(range(1, D + 1), vals))


def _hub_scores(N, K, h, T, eps, delta):
    """허브 h개(확률 eps)를 모든 토큰이 고르고, 나머지 K - h 자리는 남은 N - h개 중 순환 구간으로 대칭으로 고르는 점수 [1, T, N]."""
    M = N - h
    s = torch.full((1, T, N), 0.0, dtype=torch.float64)
    s[..., :h] = eps
    for t in range(T):
        chosen = [h + (t + j) % M for j in range(K - h)]
        rest = 1.0 - h * eps - (M - (K - h)) * delta
        for j in range(h, N):
            s[0, t, j] = delta
        for j in chosen:
            s[0, t, j] = rest / (K - h)
    return s


@pytest.mark.parametrize("N,K,h", [(8, 3, 2), (8, 3, 1), (12, 4, 3), (12, 4, 2)])
def test_hub_closed_form_loss_and_bias_gradients(N, K, h):
    eps, delta = 0.004, 0.0005
    M = N - h
    T = 6 * M
    s = _hub_scores(N, K, h, T, eps, delta)
    assert torch.allclose(s.sum(-1), torch.ones(1, T, dtype=torch.float64))
    r = mi.topk_route(s, K)
    assert r["mask"][..., :h].all()  # 허브는 모든 토큰의 선택에 들어 있음
    loss = mi.expert_balance_loss(s, r["mask"], K).item()
    assert loss == pytest.approx(mi.hub_config_loss(N, K, h, eps), rel=1e-12)
    # 로짓 편향의 기울기: s = softmax(z + b)일 때 b에 대한 autograd (f는 상수)
    z = torch.log(s).clone()
    b = torch.zeros(N, dtype=torch.float64, requires_grad=True)
    p = torch.softmax(z + b, dim=-1)
    f = mi.expert_load(r["mask"], K)
    L = (f * p.mean(dim=1)).sum()
    L.backward()
    g = mi.hub_bias_grads(N, K, h, eps)
    assert b.grad[0].item() == pytest.approx(g["hub"], rel=1e-9)
    assert b.grad[h].item() == pytest.approx(g["non_hub"], rel=1e-9)
    assert g["hub"] > 0 > g["non_hub"]


def test_loss_is_mean_of_selected_expert_mean_scores():
    """L = alpha (N'/K') mean_t sum_{i in S_t} P_i: 손실은 고른 전문가들의 배치 평균 점수 합이라, 평균 점수가 낮은 전문가를 고를수록 낮다."""
    g = torch.Generator().manual_seed(3)
    s = torch.softmax(torch.randn(2, 40, 12, generator=g, dtype=torch.float64) * 2, dim=-1)
    r = mi.topk_route(s, 3)
    P = s.mean(dim=1)
    direct = (12 / 3) * torch.stack([(r["mask"][b] * P[b]).sum(-1).mean() for b in range(2)]).mean()
    assert mi.expert_balance_loss(s, r["mask"], 3).item() == pytest.approx(direct.item(), rel=1e-12)


def test_hub_swap_cost_sign_is_eps_versus_one_over_n_prime():
    """토큰 하나가 허브 자리를 비허브 u로 바꾸면 손실이 alpha N'/(K'T) (P_u - P_hub)만큼 변한다. 부호는 eps < 1/N'이면 양수."""
    N, K, h = 12, 4, 3
    M = N - h
    for eps, expect_positive in [(0.5 / N, True), (1.5 / N, False)]:
        P_u = (1 - h * eps) / M
        assert (P_u - eps > 0) == expect_positive
    assert mi.hub_config_loss(64, 6, 5, 0.0) == pytest.approx(64 / (6 * 59))
    assert mi.hub_escape_steps(64, 6, 5, 3.0, 10.0) > mi.hub_escape_steps(64, 6, 5, 3.0, 8.0) > 0
