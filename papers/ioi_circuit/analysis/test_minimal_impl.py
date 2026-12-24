"""minimal_impl.py의 결정적 성질 확인. 난수 표집 없음(고정 시드 모형 하나), 학습 없음, 사전학습 가중치 없음."""
import itertools
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import minimal_impl as mi  # noqa: E402

torch.set_num_threads(1)

G, TO = 6, 7  # "gave", "to"
# [S1, IO, gave, S2, to] -> IO를 예측. 이름은 0..5.
SI = [(0, 1), (2, 3), (4, 5), (1, 2)]  # (S, IO)
X_ORIG = torch.tensor([[s, io, G, s, TO] for s, io in SI])
IO = torch.tensor([io for _, io in SI])
S = torch.tensor([s for s, _ in SI])
# pABC에 해당: 세 이름이 모두 다르고 원래 이름과도 다르게 바꾼 입력
ABC = [(3, 4, 5), (4, 5, 0), (5, 0, 1), (3, 0, 4)]
X_NEW = torch.tensor([[a, b, G, c, TO] for a, b, c in ABC])

MODEL = mi.AttnOnly(n_layers=2, n_heads=3, d_model=32, d_head=8, vocab=8, max_len=8, seed=0)
HEADS = MODEL.heads
L0, L1 = [h for h in HEADS if h[0] == 0], [h for h in HEADS if h[0] == 1]
BASE, _ = MODEL.forward(X_ORIG)
TOL = 1e-11


def close(a, b, tol=TOL):
    return float((a - b).abs().max()) < tol


# ---------------------------------------------------------------- 모형 자체
def test_forward_is_causal():
    x2 = X_ORIG.clone()
    x2[:, -1] = 0  # 마지막 토큰만 바꿈
    l2, _ = MODEL.forward(x2)
    assert close(l2[:, :-1], BASE[:, :-1], 1e-13)
    assert not close(l2[:, -1], BASE[:, -1], 1e-6)


def test_logits_are_unembedding_of_residual_sum():
    _, c = MODEL.forward(X_ORIG)
    emb = MODEL.W_E[X_ORIG] + MODEL.W_pos[:5]
    total = emb + sum(c.z[h] for h in HEADS)
    assert close(total, c.final, 1e-12)
    assert close(total @ MODEL.W_U, BASE, 1e-12)


def test_attention_patterns_are_causal_distributions():
    _, c = MODEL.forward(X_ORIG)
    for h in HEADS:
        A = c.pattern[h]
        assert close(A.sum(-1), torch.ones(4, 5, dtype=mi.DT), 1e-12)
        assert float(torch.triu(A, diagonal=1).abs().max()) == 0.0


# ---------------------------------------------------------------- 성질 1: 같은 입력으로 패칭하면 그대로
@pytest.mark.parametrize("sender", HEADS)
def test_identical_patch_leaves_output_unchanged(sender):
    assert close(mi.activation_patch(MODEL, X_ORIG, X_ORIG, sender), BASE)
    recv = mi.all_receivers(MODEL, sender)
    assert close(mi.path_patch_edges(MODEL, X_ORIG, X_ORIG, sender, recv), BASE)
    assert close(mi.path_patch_alg1(MODEL, X_ORIG, X_ORIG, sender, ["final"]), BASE)


def test_distinct_input_actually_changes_output():
    for sender in HEADS:
        out = mi.activation_patch(MODEL, X_ORIG, X_NEW, sender)
        assert not close(out, BASE, 1e-6), sender


# ---------------------------------------------------------------- 성질 2: 모든 경로를 패칭하면 전체 활성 패칭
@pytest.mark.parametrize("sender", HEADS)
def test_all_edges_equal_activation_patch(sender):
    recv = mi.all_receivers(MODEL, sender)
    a = mi.activation_patch(MODEL, X_ORIG, X_NEW, sender)
    p = mi.path_patch_edges(MODEL, X_ORIG, X_NEW, sender, recv)
    assert close(a, p)


@pytest.mark.parametrize("sender", HEADS)
def test_all_edges_equal_activation_patch_at_one_position(sender):
    recv = mi.all_receivers(MODEL, sender)
    a = mi.activation_patch(MODEL, X_ORIG, X_NEW, sender, positions=[3])
    p = mi.path_patch_edges(MODEL, X_ORIG, X_NEW, sender, recv, positions=[3])
    assert close(a, p)


@pytest.mark.parametrize("sender", L1)
def test_last_layer_sender_has_only_the_direct_path(sender):
    assert mi.all_receivers(MODEL, sender) == ["final"]
    a = mi.activation_patch(MODEL, X_ORIG, X_NEW, sender)
    p = mi.path_patch_edges(MODEL, X_ORIG, X_NEW, sender, ["final"])
    assert close(a, p)


def test_no_receivers_gives_no_effect():
    for sender in HEADS:
        assert close(mi.path_patch_edges(MODEL, X_ORIG, X_NEW, sender, []), BASE)


# ---------------------------------------------------------------- 닫힌 식
@pytest.mark.parametrize("sender", HEADS)
def test_direct_effect_closed_form(sender):
    p = mi.path_patch_edges(MODEL, X_ORIG, X_NEW, sender, ["final"])
    assert close(p - BASE, mi.direct_effect_closed_form(MODEL, X_ORIG, X_NEW, sender))


def test_direct_effect_is_position_local():
    """final 간선은 위치마다 독립이므로 위치 p만 패칭하면 로짓 변화는 p에서만 0이 아니다."""
    sender = L1[0]
    p = mi.path_patch_edges(MODEL, X_ORIG, X_NEW, sender, ["final"], positions=[1])
    d = (p - BASE).abs().amax(dim=(0, 2))
    assert float(d[1]) > 1e-6
    assert float(d[[0, 2, 3, 4]].max()) == 0.0


def test_direct_effect_on_logit_diff_matches_unembedding_difference():
    sender = L1[1]
    p = mi.path_patch_edges(MODEL, X_ORIG, X_NEW, sender, ["final"])
    ld = mi.logit_diff(p, IO, S) - mi.logit_diff(BASE, IO, S)
    _, co = MODEL.forward(X_ORIG)
    _, cn = MODEL.forward(X_NEW)
    d = (cn.z[sender] - co.z[sender])[:, -1, :]
    expected = ((d @ MODEL.W_U)[torch.arange(4), IO] - (d @ MODEL.W_U)[torch.arange(4), S])
    assert close(ld, expected)


@pytest.mark.parametrize("sender", L0)
@pytest.mark.parametrize("recv", L1)
def test_v_edge_closed_form_with_frozen_patterns(sender, recv):
    p = mi.path_patch_edges(MODEL, X_ORIG, X_NEW, sender, [("v",) + recv], freeze_patterns=True)
    assert close(p - BASE, mi.v_edge_closed_form(MODEL, X_ORIG, X_NEW, sender, recv))


# ---------------------------------------------------------------- 성질 3: 주의 패턴을 고정하면 경로 효과가 더해진다
@pytest.mark.parametrize("sender", L0)
def test_frozen_patterns_make_edge_effects_additive(sender):
    kw = dict(freeze_patterns=True)
    total = mi.activation_patch(MODEL, X_ORIG, X_NEW, sender, freeze_patterns=True) - BASE
    parts = mi.path_patch_edges(MODEL, X_ORIG, X_NEW, sender, ["final"], **kw) - BASE
    for r in L1:
        parts = parts + (mi.path_patch_edges(MODEL, X_ORIG, X_NEW, sender, [("v",) + r], **kw) - BASE)
    assert close(total, parts)


@pytest.mark.parametrize("sender", L0)
def test_frozen_patterns_make_q_and_k_edges_inert(sender):
    for kind, r in itertools.product("qk", L1):
        out = mi.path_patch_edges(MODEL, X_ORIG, X_NEW, sender, [(kind,) + r], freeze_patterns=True)
        assert close(out, BASE, 1e-13)


@pytest.mark.parametrize("sender", L0)
def test_frozen_patterns_additivity_holds_for_any_split_of_receivers(sender):
    recv = mi.all_receivers(MODEL, sender)
    total = mi.path_patch_edges(MODEL, X_ORIG, X_NEW, sender, recv, freeze_patterns=True) - BASE
    for r in range(1, len(recv)):
        for part in itertools.islice(itertools.combinations(recv, r), 0, None, 37):
            rest = [e for e in recv if e not in part]
            a = mi.path_patch_edges(MODEL, X_ORIG, X_NEW, sender, list(part), freeze_patterns=True) - BASE
            b = mi.path_patch_edges(MODEL, X_ORIG, X_NEW, sender, rest, freeze_patterns=True) - BASE
            assert close(total, a + b)


def test_without_frozen_patterns_effects_are_not_additive():
    """음성 대조: 주의 패턴이 소프트맥스로 q, k에 비선형으로 의존하므로 간선 효과의 합은 전체와 다르다."""
    gaps = []
    for sender in L0:
        total = mi.activation_patch(MODEL, X_ORIG, X_NEW, sender) - BASE
        parts = mi.path_patch_edges(MODEL, X_ORIG, X_NEW, sender, ["final"]) - BASE
        for r in L1:
            for kind in "qkv":
                parts = parts + (mi.path_patch_edges(MODEL, X_ORIG, X_NEW, sender, [(kind,) + r]) - BASE)
        gaps.append(float((total - parts).abs().max()))
    assert min(gaps) > 1e-4


# ---------------------------------------------------------------- 알고리즘 1 줄 그대로 판 대조
@pytest.mark.parametrize("sender", L0)
def test_alg1_equals_edge_version_for_final_only(sender):
    a = mi.path_patch_alg1(MODEL, X_ORIG, X_NEW, sender, ["final"])
    b = mi.path_patch_edges(MODEL, X_ORIG, X_NEW, sender, ["final"])
    assert close(a, b)


@pytest.mark.parametrize("sender", L0)
@pytest.mark.parametrize("kind", ["q", "k", "v"])
def test_alg1_equals_edge_version_for_head_inputs(sender, kind):
    for r in itertools.chain([[(kind,) + h] for h in L1], [[(kind,) + h for h in L1]]):
        a = mi.path_patch_alg1(MODEL, X_ORIG, X_NEW, sender, r)
        b = mi.path_patch_edges(MODEL, X_ORIG, X_NEW, sender, r)
        assert close(a, b)


def test_alg1_equals_edge_version_for_mixed_qkv_of_later_heads():
    sender = L0[0]
    r = [("q",) + L1[0], ("k",) + L1[1], ("v",) + L1[2]]
    assert close(mi.path_patch_alg1(MODEL, X_ORIG, X_NEW, sender, r),
                 mi.path_patch_edges(MODEL, X_ORIG, X_NEW, sender, r))


def test_alg1_with_final_and_head_inputs_drops_the_downstream_path():
    """final과 q/k/v를 한 R에 섞으면 알고리즘 1은 final을 저장값으로 덮어써서 q/k/v를 거친 길이 끊긴다.
    간선 판은 전체 활성 패칭과 같고 알고리즘 1 줄 그대로 판은 다르다. 논문은 R을 섞지 않으므로 논문 결과와는 무관."""
    sender = L0[0]
    recv = mi.all_receivers(MODEL, sender)
    full = mi.activation_patch(MODEL, X_ORIG, X_NEW, sender)
    assert close(mi.path_patch_edges(MODEL, X_ORIG, X_NEW, sender, recv), full)
    literal = mi.path_patch_alg1(MODEL, X_ORIG, X_NEW, sender, recv)
    assert not close(literal, full, 1e-6)
    # 덮어쓴 final은 직접 효과만 담는다: 로짓 변화 = delta W_U
    assert close(literal - BASE, mi.direct_effect_closed_form(MODEL, X_ORIG, X_NEW, sender))


# ---------------------------------------------------------------- 노크아웃과 세 기준
def _F(mode="mean"):
    return mi.make_F(MODEL, X_ORIG, IO, S, ref_x=X_NEW, mode=mode)


def test_F_of_full_model_is_unablated_logit_diff():
    F = _F()
    full = float(mi.logit_diff(BASE, IO, S).mean())
    assert abs(F(HEADS) - full) < 1e-12


def test_mean_ablating_with_the_input_itself_is_identity():
    """참조 입력 = 평가 입력(배치 1)이면 평균 ablation은 아무것도 바꾸지 않는다."""
    x, io, s = X_ORIG[:1], IO[:1], S[:1]
    F = mi.make_F(MODEL, x, io, s, ref_x=x, mode="mean")
    full = F(HEADS)
    for K in mi.subsets(HEADS):
        assert abs(F(K) - full) < 1e-12


def test_zero_ablating_all_heads_gives_embedding_only_logits():
    F = _F("zero")
    emb = (MODEL.W_E[X_ORIG] + MODEL.W_pos[:5]) @ MODEL.W_U
    expected = float(mi.logit_diff(emb, IO, S).mean())
    assert abs(F([]) - expected) < 1e-12


def test_criteria_vanish_for_the_full_model():
    F = _F()
    M = frozenset(HEADS)
    assert mi.faithfulness_gap(F, M, M) == 0.0
    best, _ = mi.max_incompleteness(F, M, M)
    assert best == 0.0


def test_dead_head_has_zero_minimality_score():
    """W_O = 0인 헤드는 어떤 K에서도 최소성 점수가 0이다. 최소성은 쓸모없는 노드를 잡아낸다."""
    m = mi.AttnOnly(seed=0)
    m.W_O[1, 2] = 0
    F = mi.make_F(m, X_ORIG, IO, S, ref_x=X_NEW)
    C = frozenset(m.heads)
    assert mi.best_minimality(F, C, (1, 2)) < 1e-12
    assert mi.best_minimality(F, C, (1, 0)) > 1e-3


def incompleteness_is_one(F, M, C, K):
    return mi.incompleteness(F, M, C, K) == 1.0


def test_or_of_serial_circuits_example():
    """4.1절 예. C1만으로 충실(틈 0)하지만 K = C1에서 불완전(점수 1). C1 u C2는 완전하고 최소다."""
    F, M, c1, c2 = mi.or_of_serial_circuits()
    assert mi.faithfulness_gap(F, M, c1) == 0.0
    assert mi.incompleteness(F, M, c1, c1) == 1.0
    best, argk = mi.max_incompleteness(F, M, c1)
    assert best == 1.0 and incompleteness_is_one(F, M, c1, argk)
    assert mi.max_incompleteness(F, M, M)[0] == 0.0
    for v in M:
        assert mi.best_minimality(F, M, v) == 1.0


def test_or_example_circuit_c1_is_minimal_but_incomplete():
    F, M, c1, _ = mi.or_of_serial_circuits()
    for v in c1:
        assert mi.best_minimality(F, c1, v) == 1.0


def test_exhaustive_incompleteness_dominates_any_sampled_K():
    F = _F()
    M = frozenset(HEADS)
    C = frozenset(HEADS[:4])
    best, _ = mi.max_incompleteness(F, M, C)
    sampled = [mi.incompleteness(F, M, C, K) for K in list(mi.subsets(C))[::3]]
    assert best >= max(sampled) - 1e-15
    assert len(list(mi.subsets(C))) == 2 ** 4


def test_faithfulness_is_the_empty_K_case_of_incompleteness():
    """K = 빈 집합의 불완전성 점수는 충실도 틈과 같고, 전수 검사한 불완전성 최댓값은 그보다 작을 수 없다."""
    F = _F()
    M = frozenset(HEADS)
    rows = []
    for C in mi.subsets(HEADS):
        if len(C) in (0, len(HEADS)):
            continue
        rows.append((mi.faithfulness_gap(F, M, C), mi.max_incompleteness(F, M, C)[0], C))
    gap_min = min(rows)
    # 충실도는 K = 빈 집합인 특수한 경우이므로 불완전성 최댓값 >= 충실도 틈
    assert gap_min[1] >= gap_min[0] - 1e-15
    for gap, _, C in rows[:10]:
        assert abs(mi.incompleteness(F, M, C, frozenset()) - gap) < 1e-15
