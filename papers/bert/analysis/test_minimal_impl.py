"""minimal_impl.py 검증. 학습 없음: 무작위 초기화 작은 모델의 순전파와 autograd.grad 한 번, 닫힌 식, 산술.
실행: python3 -m pytest analysis -q"""
import math
import random

import pytest
import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

import minimal_impl as M

torch.set_num_threads(1)

SMALL = M.BertConfig(vocab=101, hidden=64, layers=2, heads=4, ffn=256, max_pos=64)
PAD, CLS, SEP, MASK = 0, 1, 2, 3


def batch(B=3, S=12, seed=0, lens=None, c=SMALL):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(4, c.vocab, (B, S), generator=g)
    ids[:, 0] = CLS
    seg = (torch.arange(S)[None] >= S // 2).long().expand(B, S).clone()
    pad = torch.ones(B, S, dtype=torch.long)
    for b, n in enumerate(lens or [S] * B):
        ids[b, n:] = PAD
        pad[b, n:] = 0
        seg[b, n:] = 0
    return ids, seg, pad


@pytest.fixture(scope="module")
def model():
    return M.BertForPreTraining(SMALL, seed=1).eval()


# ----------------------------------------------------------- 구조: 임베딩, Post-LN, 풀러, 헤드

def test_embedding_is_sum_of_three_tables(model):
    ids, seg, _ = batch()
    e = model.embed(ids, seg)
    manual = model.word(ids) + model.pos(torch.arange(ids.shape[1]))[None] + model.seg(seg)
    assert torch.allclose(e, manual, atol=1e-7)


def test_segment_embedding_changes_output(model):
    ids, seg, pad = batch()
    h0 = model.encode(ids, seg, pad)
    h1 = model.encode(ids, torch.zeros_like(seg), pad)
    assert (h0 - h1).abs().max() > 1e-3


def test_post_ln_layer_matches_manual_steps(model):
    lay = model.encoder[0]
    x = torch.randn(2, 7, SMALL.hidden, generator=torch.Generator().manual_seed(3))
    bias = M.attention_bias(torch.ones(2, 7))
    with torch.no_grad():
        B, S, H = x.shape
        sp = lambda t: t.view(B, S, 4, 16).transpose(1, 2)
        p = (sp(lay.q(x)) @ sp(lay.k(x)).transpose(-1, -2) / 4.0).softmax(-1)   # sqrt(16) = 4
        x1 = F.layer_norm(x + lay.o((p @ sp(lay.v(x))).transpose(1, 2).reshape(B, S, H)), (H,), lay.ln1.weight, lay.ln1.bias, M.LN_EPS)
        x2 = F.layer_norm(x1 + lay.f2(M.gelu_tanh(lay.f1(x1))), (H,), lay.ln2.weight, lay.ln2.bias, M.LN_EPS)
        assert torch.allclose(lay(x, bias), x2, atol=1e-6)


def test_layer_output_is_layernormed():
    """Post-LN이라 각 층의 출력은 (감마 = 1, 베타 = 0이면) 토큰마다 평균 0, 분산 1(eps만큼 작음)이다."""
    m = M.BertForPreTraining(SMALL, seed=2).eval()
    ids, seg, pad = batch()
    h = m.encode(ids, seg, pad)
    assert h.mean(-1).abs().max() < 1e-5
    assert (h.var(-1, unbiased=False) - 1).abs().max() < 1e-3


def test_pooler_is_tanh_of_cls(model):
    ids, seg, pad = batch()
    out = model(ids, seg, pad)
    with torch.no_grad():
        assert torch.allclose(out["pooled"], torch.tanh(model.pooler(out["hidden"][:, 0])), atol=1e-7)
    assert out["pooled"].abs().max() <= 1


def test_gelu_tanh_close_to_erf_gelu():
    x = torch.linspace(-8, 8, 20001, dtype=torch.float64)
    assert (M.gelu_tanh(x) - F.gelu(x)).abs().max() < 1e-3


# ----------------------------------------------------------- 가중치 공유

def test_mlm_decoder_uses_input_embedding_weights(model):
    ids, seg, pad = batch()
    h = model.encode(ids, seg, pad)[0, :4]
    with torch.no_grad():
        want = model.mlm_ln(M.gelu_tanh(model.mlm_dense(h))) @ model.word.weight.T + model.mlm_bias
        assert torch.allclose(model.mlm_head(h), want, atol=1e-6)
    names = [n for n, _ in model.named_parameters()]
    assert not any("decoder" in n for n in names)          # 별도의 디코더 가중치가 없다


def test_tied_embedding_gets_gradient_for_absent_tokens():
    """입력에 없는 토큰의 임베딩 행도 MLM 손실의 기울기를 받는다(소프트맥스 정규화 항). 공유가 아니면 0이다."""
    m = M.BertForPreTraining(SMALL, seed=4)
    ids, seg, pad = batch(B=2, S=10, seed=5)
    labels = torch.full_like(ids, -100)
    labels[:, 3] = ids[:, 3]
    inp = ids.clone()
    inp[:, 3] = MASK
    loss = m(inp, seg, pad, mlm_labels=labels)["mlm_loss"]
    g, = torch.autograd.grad(loss, m.word.weight)
    absent = torch.tensor([t for t in range(SMALL.vocab) if t not in set(inp.flatten().tolist())])
    assert len(absent) > 20
    assert (g[absent].abs().sum(-1) > 0).all()
    # 입력 쪽만 보면 그 행의 기울기는 0이다: 디코더를 분리(detach)한 손실과 비교
    h = m.encode(inp, seg, pad)[labels != -100]
    z = m.mlm_ln(M.gelu_tanh(m.mlm_dense(h))) @ m.word.weight.detach().T + m.mlm_bias
    g2, = torch.autograd.grad(F.cross_entropy(z, labels[labels != -100]), m.word.weight)
    assert g2[absent].abs().sum() == 0


# ----------------------------------------------------------- 어텐션 마스크: 양방향 대 인과

def test_bidirectional_attention_sees_the_future_causal_does_not(model):
    ids, seg, pad = batch(B=1, S=10)
    ids2 = ids.clone()
    ids2[0, 8] = 4 + (ids2[0, 8] - 3) % (SMALL.vocab - 4)
    with torch.no_grad():
        d_bi = (model.encode(ids, seg, pad) - model.encode(ids2, seg, pad)).abs().amax(-1)[0]
        d_ca = (model.encode(ids, seg, pad, causal=True) - model.encode(ids2, seg, pad, causal=True)).abs().amax(-1)[0]
    assert (d_bi[:8] > 1e-4).all()           # 양방향: 8번 이전 위치도 바뀐다
    assert d_ca[:8].max() < 1e-6             # 인과: 8번 이전은 불변
    assert d_ca[8:].min() > 1e-4


def test_cls_at_position_zero_is_blind_under_causal_mask(model):
    """GPT식 인과 마스크에서는 첫 위치의 [CLS]가 뒤 토큰을 못 본다: 풀러 입력이 입력 문장과 무관하다."""
    ids, seg, pad = batch(B=2, S=10)
    ids_b = ids.clone()
    ids_b[:, 1:] = torch.randint(4, SMALL.vocab, ids_b[:, 1:].shape, generator=torch.Generator().manual_seed(9))
    with torch.no_grad():
        c = model.encode(ids, seg, pad, causal=True)[:, 0]
        c2 = model.encode(ids_b, seg, pad, causal=True)[:, 0]
        b = model.encode(ids, seg, pad)[:, 0]
        b2 = model.encode(ids_b, seg, pad)[:, 0]
    assert (c - c2).abs().max() < 1e-6
    assert (b - b2).abs().max() > 1e-3


def test_padding_only_mask_and_padding_invariance(model):
    ids, seg, pad = batch(B=2, S=16, lens=[10, 16])
    bias = M.attention_bias(pad)
    assert bias[0, 0, 0, :10].abs().max() == 0 and (bias[0, 0, 0, 10:] == M.NEG).all()   # 패딩 키만 가림
    with torch.no_grad():
        full = model.encode(ids, seg, pad)[0, :10]
        short = model.encode(ids[:1, :10], seg[:1, :10], pad[:1, :10])[0]
        ids_alt = ids.clone()
        ids_alt[0, 10:] = 7                                  # 패딩 자리의 id를 바꿔도
        alt = model.encode(ids_alt, seg, pad)[0, :10]
    assert torch.allclose(full, short, atol=1e-5)
    assert torch.allclose(full, alt, atol=1e-6)
    assert model.encoder[0].last_probs is not None


def test_attention_rows_sum_to_one_and_padded_keys_get_zero(model):
    ids, seg, pad = batch(B=1, S=12, lens=[8])
    with torch.no_grad():
        model.encode(ids, seg, pad)
    p = model.encoder[0].last_probs
    assert torch.allclose(p.sum(-1), torch.ones_like(p.sum(-1)), atol=1e-5)
    assert p[..., 8:].max() < 1e-30


def test_masked_position_output_independent_of_original_token(model):
    """'자기 자신을 본다'는 문제: 마스킹하지 않으면 위치 i의 출력이 입력 토큰 i에 의존하고, [MASK]로 가리면 원래 토큰과 무관하다."""
    ids, seg, pad = batch(B=1, S=10)
    a, b = ids.clone(), ids.clone()
    b[0, 4] = 50 if ids[0, 4] != 50 else 51
    with torch.no_grad():
        assert (model.encode(a, seg, pad)[0, 4] - model.encode(b, seg, pad)[0, 4]).abs().max() > 1e-3
        a[0, 4] = b[0, 4] = MASK
        assert (model.encode(a, seg, pad)[0, 4] - model.encode(b, seg, pad)[0, 4]).abs().max() == 0


# ----------------------------------------------------------- MLM 손실: 선택된 위치에서만

def test_mlm_loss_only_at_selected_positions():
    m = M.BertForPreTraining(SMALL, seed=6)
    ids, seg, pad = batch(B=3, S=14, seed=7)
    labels = torch.full_like(ids, -100)
    labels[0, 3], labels[1, 5], labels[1, 9] = ids[0, 3], ids[1, 5], ids[1, 9]
    out = m(ids, seg, pad, mlm_labels=labels, full_logits=True)
    assert out["mlm_logits_selected"].shape[0] == 3
    # 전체 위치 로짓에 ignore_index 교차 엔트로피를 한 것과 같다
    ref = F.cross_entropy(out["mlm_logits_full"].reshape(-1, SMALL.vocab), labels.reshape(-1), ignore_index=-100)
    assert torch.allclose(out["mlm_loss"], ref, atol=1e-6)
    # 선택되지 않은 위치의 은닉 상태는 MLM 헤드 기울기를 직접 받지 않는다: 헤드 입력 기울기가 선택 위치에서만 0이 아니다
    h = out["hidden"].detach().requires_grad_(True)
    sel = labels != -100
    loss = F.cross_entropy(m.mlm_head(h[sel]), labels[sel])
    g, = torch.autograd.grad(loss, h)
    assert g[~sel].abs().max() == 0 and g[sel].abs().sum(-1).min() > 0


def test_loss_at_init_is_log_vocab_and_log2():
    m = M.BertForPreTraining(SMALL, seed=8)
    ids, seg, pad = batch(B=4, S=32, seed=9)
    labels = torch.where(torch.rand(ids.shape, generator=torch.Generator().manual_seed(1)) < 0.15, ids, torch.tensor(-100))
    out = m(ids, seg, pad, mlm_labels=labels, nsp_labels=torch.tensor([0, 1, 0, 1]))
    assert abs(out["mlm_loss"].item() - math.log(SMALL.vocab)) < 0.1
    assert abs(out["nsp_loss"].item() - math.log(2)) < 0.1


# ----------------------------------------------------------- 마스킹 절차의 기대 비율

def _masking_stats(seed=0, n=400_000, vocab=50):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(5, vocab, (n // 500, 500), generator=g)
    special = torch.zeros_like(ids, dtype=torch.bool)
    special[:, 0] = special[:, -1] = True
    inp, lab = M.mask_tokens_bernoulli(ids, special, vocab, MASK, g)
    sel = lab != -100
    return ids, inp, lab, sel, special


def test_masking_fractions_match_15_80_10_10():
    ids, inp, lab, sel, special = _masking_stats()
    N, k = (~special).sum().item(), sel.sum().item()
    assert abs(k / N - 0.15) < 4 * math.sqrt(0.15 * 0.85 / N)                  # 선택 15%
    ismask = (inp == MASK) & sel
    isrand = sel & (inp != MASK) & (inp != ids)
    iskeep = sel & (inp == ids)                                               # 그대로 + (무작위인데 우연히 같은 것)
    # 무작위 치환은 어휘 전체(특수 토큰 포함)에서 뽑으므로 우연히 [MASK](id 3)나 원래 토큰이 나올 수 있다: 각각 1/V
    assert abs(ismask.sum().item() / k - (0.8 + 0.1 / 50)) < 4 * math.sqrt(0.8 * 0.2 / k)   # 그중 [MASK] 80%
    assert abs(isrand.sum().item() / k - 0.1 * (1 - 2 / 50)) < 4 * math.sqrt(0.09 / k)
    assert abs(iskeep.sum().item() / k - (0.1 + 0.1 / 50)) < 4 * math.sqrt(0.1 * 0.9 / k)


def test_masking_never_touches_special_or_unselected_positions():
    ids, inp, lab, sel, special = _masking_stats(seed=1, n=50_000)
    assert (inp[special] == ids[special]).all() and (lab[special] == -100).all()
    assert (inp[~sel] == ids[~sel]).all()
    assert (lab[sel] == ids[sel]).all()                                       # 라벨은 항상 원래 토큰


def test_random_replacement_can_pick_the_original_token():
    """무작위 치환은 전체 어휘에서 뽑으므로 원래 토큰이 다시 나올 수 있다: 치환 시도 중 1/V."""
    g = torch.Generator().manual_seed(11)
    V, n = 20, 600_000
    ids = torch.randint(5, V, (n // 100, 100), generator=g)
    inp, lab = M.mask_tokens_bernoulli(ids, torch.zeros_like(ids, dtype=torch.bool), V, MASK, g)
    sel = lab != -100
    same_label = ((inp == ids) & sel).sum().item() / sel.sum().item()
    assert abs(same_label - (0.1 + 0.1 / V)) < 0.004


def test_closed_form_posteriors():
    cf = M.masking_closed_form(0.15, vocab=30522)
    assert math.isclose(cf["P(selected | input != MASK)"], 0.03 / 0.88, rel_tol=1e-12)
    assert math.isclose(cf["P(corrupted by random | input != MASK)"], 0.015 / 0.88, rel_tol=1e-12)
    ids, inp, lab, sel, special = _masking_stats(seed=2, n=1_000_000, vocab=50)
    vis = (inp != MASK) & ~special
    emp = (sel & vis).sum().item() / vis.sum().item()
    assert abs(emp - 0.03 / 0.88) < 0.002


def test_official_masking_picks_exact_count_not_bernoulli():
    rng = random.Random(0)
    toks = [CLS] + list(range(5, 5 + 126)) + [SEP]                            # 길이 128 -> round(19.2) = 19
    counts = set()
    for _ in range(200):
        out, lab = M.mask_tokens_official(toks, {CLS, SEP, PAD}, 1000, MASK, rng)
        counts.add(sum(l != -100 for l in lab))
        assert lab[0] == lab[-1] == -100
    assert counts == {19}                                                     # 분산 0(Bernoulli면 sd 약 4)
    toks512 = [CLS] + list(range(5, 5 + 510)) + [SEP]
    _, lab = M.mask_tokens_official(toks512, {CLS, SEP}, 1000, MASK, rng, max_pred=80)
    assert sum(l != -100 for l in lab) == 77                                  # round(76.8)
    _, lab = M.mask_tokens_official(toks512, {CLS, SEP}, 1000, MASK, rng)
    assert sum(l != -100 for l in lab) == 20                                  # 기본 max_predictions_per_seq = 20
    _, lab = M.mask_tokens_official([CLS, 9, SEP], {CLS, SEP}, 1000, MASK, rng)
    assert sum(l != -100 for l in lab) == 1                                   # 최소 1개


def test_official_masking_80_10_10():
    rng = random.Random(3)
    toks = [CLS] + list(range(5, 5 + 126)) + [SEP]
    n = m = r = k = 0
    for _ in range(4000):
        out, lab = M.mask_tokens_official(toks, {CLS, SEP}, 10**6, MASK, rng)
        for o, t, l in zip(out, toks, lab):
            if l == -100:
                continue
            n += 1
            m += o == MASK
            k += o == t
            r += (o != MASK) and (o != t)
    assert abs(m / n - 0.8) < 0.005 and abs(r / n - 0.1) < 0.004 and abs(k / n - 0.1) < 0.004


# ----------------------------------------------------------- 파라미터 수와 FLOPs

def test_param_count_formula_matches_instantiated_model():
    for c in (SMALL, M.BertConfig(60, 32, 3, 2, 96, 20), M.BertConfig(200, 48, 1, 6, 192, 33)):
        m = M.BertForPreTraining(c)
        got = sum(p.numel() for p in m.parameters())                          # parameters()는 공유 가중치를 한 번만 센다
        assert got == M.count_params(c)["total"]
        assert M.count_params(c, tie=False)["total"] - got == c.vocab * c.hidden


def test_param_count_public_configs():
    """공개 config.json 값. HF transformers의 BertForPreTraining/BertModel을 meta 장치에서 센 값과 같다(run_checks.py)."""
    assert M.count_params(M.BASE)["total"] == 110_106_428
    assert M.count_params(M.BASE, heads=False)["total"] == 109_482_240
    assert M.count_params(M.LARGE)["total"] == 336_226_108
    assert M.count_params(M.LARGE, heads=False)["total"] == 335_141_888
    # 논문의 110M / 340M: 반올림과의 차이
    assert abs(M.count_params(M.BASE)["total"] / 110e6 - 1) < 0.002
    assert abs(M.count_params(M.LARGE)["total"] / 340e6 - 1) > 0.01


def test_flops_formula_matches_torch_counter():
    c = M.BertConfig(vocab=101, hidden=64, layers=2, heads=4, ffn=256, max_pos=64)
    m = M.BertForPreTraining(c).eval()
    for S in (16, 48):
        ids, seg, pad = batch(B=2, S=S)
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            m.encode(ids, seg, pad)
        want = M.flops_forward_per_token(c, S)["encoder"] * 2 * S
        assert fc.get_total_flops() == want


def test_pretraining_token_count_and_epoch_arithmetic():
    all512 = 256 * 1_000_000 * 512
    assert all512 == 131_072_000_000                                          # 논문의 "128,000 tokens/batch"는 이 값의 반올림
    mixed = M.pretrain_tokens()
    assert math.isclose(mixed, 256 * 1_000_000 * (0.9 * 128 + 0.1 * 512), rel_tol=1e-12)
    assert math.isclose(mixed, 42.6e9, rel_tol=1e-3)
    assert abs(mixed / all512 - 0.325) < 1e-9                                 # 128/512 혼합이면 토큰 수는 32.5%
    assert abs(all512 / 3.3e9 - 40) < 1                                       # "약 40 에폭"은 전부 512로 센 값
    assert mixed / 3.3e9 < 13                                                 # 혼합이면 단어 기준 12.9 에폭 이하
