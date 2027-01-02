"""minimal_impl.py의 성질 테스트. 학습 없이 무작위 초기화한 작은 모듈과 닫힌 식 산술만 쓴다."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, str(Path(__file__).parent))
import minimal_impl as M  # noqa: E402

torch.set_default_dtype(torch.float64)
BLOCKS = ["adaln_zero", "adaln", "in_context", "cross_attn"]


def small(block="adaln_zero", **kw):
    base = dict(input_size=8, patch=2, in_ch=4, d=32, depth=3, heads=4, num_classes=5, block=block)
    base.update(kw)
    return M.Cfg(**base)


def rand_inputs(cfg, n=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, cfg.in_ch, cfg.input_size, cfg.input_size, generator=g)
    t = torch.tensor([3.0, 500.0][:n])
    y = torch.randint(0, cfg.num_classes, (n,), generator=g)
    return x, t, y


def randomize(model, seed=1, std=0.2):
    """모든 파라미터를 무작위로 채운다(0 초기화 해제)."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * std)
    return model


# ---------------------------------------------------------------- 패치화
@pytest.mark.parametrize("p", [2, 4, 8])
def test_patchify_roundtrip_and_count(p):
    x = torch.randn(2, 4, 32, 32)
    tok = M.patchify(x, p)
    assert tok.shape == (2, M.num_tokens(32, p), p * p * 4)
    assert torch.equal(M.unpatchify(tok, p, 4), x)


def test_token_counts_quadruple_when_patch_halves():
    assert [M.num_tokens(32, p) for p in (8, 4, 2)] == [16, 64, 256]
    assert M.num_tokens(64, 2) == 1024  # 512x512 모델
    assert M.num_tokens(64, 2) == 4 * M.num_tokens(64, 4)


def test_linear_patch_embed_equals_strided_conv():
    p, C, d = 4, 4, 16
    conv = nn.Conv2d(C, d, kernel_size=p, stride=p)
    lin = nn.Linear(p * p * C, d)
    with torch.no_grad():
        # 합성곱 가중치 (d, C, p, q)를 (d, p, q, C)로 재배열하면 patchify의 (p, q, c) 순서와 맞는다
        lin.weight.copy_(conv.weight.permute(0, 2, 3, 1).reshape(d, -1))
        lin.bias.copy_(conv.bias)
    x = torch.randn(2, C, 16, 16)
    a = lin(M.patchify(x, p))
    b = conv(x).flatten(2).transpose(1, 2)
    assert torch.allclose(a, b, atol=1e-12)


def test_sincos_pos_embed_properties():
    e = M.sincos_2d(32, 4)
    assert e.shape == (16, 32)
    assert torch.allclose((e ** 2).sum(1), torch.full((16,), 32 / 2))  # 주파수마다 sin^2 + cos^2 = 1
    assert len({tuple(r.tolist()) for r in e}) == 16  # 위치마다 다름
    # 앞 절반은 열 좌표에만, 뒤 절반은 행 좌표에만 의존한다
    grid = e.reshape(4, 4, 32)
    assert torch.allclose(grid[0, :, :16], grid[3, :, :16])
    assert torch.allclose(grid[:, 0, 16:], grid[:, 3, 16:])


# ---------------------------------------------------------------- adaLN-Zero 항등성
@pytest.mark.parametrize("d,heads,T", [(32, 4, 16), (64, 8, 9)])
def test_adaln_zero_block_is_identity_at_init(d, heads, T):
    blk = M.AdaLNBlock(d, heads, zero=True)
    # 어텐션과 MLP 가중치는 무작위(0이 아님)로 둔다
    for m in (blk.attn, blk.mlp):
        randomize(m, seed=3)
    x, c = torch.randn(3, T, d), torch.randn(3, d)
    assert torch.equal(blk(x, c), x)  # 정확히 같다(게이트 0이라 0 * 유한값)


def test_vanilla_adaln_and_other_blocks_are_not_identity():
    d, heads, T = 32, 4, 16
    x, c = torch.randn(2, T, d), torch.randn(2, d)
    blk = M.AdaLNBlock(d, heads, zero=False)
    randomize(blk, seed=5)
    assert (blk(x, c) - x).abs().max() > 1e-3
    assert (M.InContextBlock(d, heads)(x) - x).abs().max() > 1e-3
    assert (M.CrossAttnBlock(d, heads)(x, torch.randn(2, 2, d)) - x).abs().max() > 1e-3


def test_adaln_zero_depth_is_irrelevant_at_init():
    """논문 초기화(최종 선형만 0)에서는 모든 블록이 항등이라 출력이 깊이와 무관하다."""
    for depth in (0, 1, 5):
        torch.manual_seed(0)
        m = M.DiT(small(depth=depth, zero_final_linear=False))
        if depth == 0:
            ref_embed = {k: v.clone() for k, v in m.state_dict().items() if not k.startswith("blocks")}
        else:
            m.load_state_dict({**m.state_dict(), **ref_embed}, strict=True)
        x, t, y = rand_inputs(m.cfg)
        out = m(x, t, y)
        if depth == 0:
            out0 = out
        else:
            assert torch.allclose(out, out0, atol=1e-12)


def test_official_init_outputs_exactly_zero():
    """공식 코드는 최종 변조 MLP까지 0으로 두므로 처음 출력이 정확히 0이다."""
    m = M.DiT(small(zero_final_adaln=True))
    x, t, y = rand_inputs(m.cfg)
    assert torch.count_nonzero(m(x, t, y)) == 0


def test_paper_init_output_is_zero_only_through_final_linear():
    m = M.DiT(small())  # 최종 선형 0, 최종 변조 MLP는 무작위
    x, t, y = rand_inputs(m.cfg)
    assert torch.count_nonzero(m(x, t, y)) == 0  # 선형이 0이라 여전히 0
    nn.init.normal_(m.final.linear.weight, std=0.1)
    assert (m(x, t, y)).abs().max() > 1e-3


# ---------------------------------------------------------------- 초기화 시점의 기울기(갱신 없음)
def grads(model):
    x, t, y = rand_inputs(model.cfg)
    target = torch.randn(2, model.out_ch, model.cfg.input_size, model.cfg.input_size,
                         generator=torch.Generator().manual_seed(9))
    model.zero_grad()
    (model(x, t, y) * target).sum().backward()
    return {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


@pytest.mark.parametrize("zero_final_adaln", [False, True])
def test_gradients_at_init_reach_only_final_linear(zero_final_adaln):
    """논문 초기화(최종 선형만 0)와 공식 초기화(최종 변조도 0) 모두 첫 기울기는 최종 선형에만 간다."""
    g = grads(M.DiT(small(zero_final_adaln=zero_final_adaln)))
    nonzero = {n for n, v in g.items() if v.abs().max() > 0}
    assert nonzero == {"final.linear.weight", "final.linear.bias"}


def test_gradients_with_nonzero_final_linear_reach_gates_not_attention():
    """최종 선형이 0이 아니라면(한 스텝 뒤의 상태를 흉내) 기울기는 게이트에만 먼저 닿는다."""
    m = M.DiT(small(zero_final_linear=False))
    g = grads(m)
    d = m.cfg.d
    for i in range(m.cfg.depth):
        # 게이트가 0이라 어텐션·MLP 가중치의 기울기는 정확히 0
        assert g[f"blocks.{i}.attn.q.weight"].abs().max() == 0
        assert g[f"blocks.{i}.mlp.fc1.weight"].abs().max() == 0
        w = g[f"blocks.{i}.mod.1.weight"]  # (6d, d): 행 순서 = shift1, scale1, gate1, shift2, scale2, gate2
        chunks = w.chunk(6, dim=0)
        for k in (0, 1, 3, 4):
            assert chunks[k].abs().max() == 0, "shift/scale 행은 게이트가 0이라 기울기 0"
        assert chunks[2].abs().max() > 0 and chunks[5].abs().max() > 0  # 게이트 행만 기울기가 있다


# ---------------------------------------------------------------- 조건 주입 방식별 차이
@pytest.mark.parametrize("block", BLOCKS)
def test_image_token_permutation_equivariance(block):
    """위치 임베딩을 빼면 네 블록 모두 이미지 토큰 순열에 등변이다."""
    d, heads, T = 32, 4, 12
    torch.manual_seed(2)
    x, c = torch.randn(2, T, d), torch.randn(2, d)
    seq = torch.randn(2, 2, d)
    perm = torch.randperm(T)
    if block in ("adaln_zero", "adaln"):
        blk = randomize(M.AdaLNBlock(d, heads, zero=block == "adaln_zero"), seed=4)
        f = lambda z: blk(z, c)
    elif block == "in_context":
        blk = randomize(M.InContextBlock(d, heads), seed=4)
        f = lambda z: blk(torch.cat([z, seq], 1))[:, :T]
    else:
        blk = randomize(M.CrossAttnBlock(d, heads), seed=4)
        f = lambda z: blk(z, seq)
    assert torch.allclose(f(x)[:, perm], f(x[:, perm]), atol=1e-10)


def test_condition_path_differs_by_mechanism():
    """어텐션 출력 사영을 0으로 막았을 때 조건이 이미지 토큰에 닿는 방식이 갈린다."""
    d, heads, T = 32, 4, 10
    x = torch.randn(2, T, d)
    c1, c2 = torch.randn(2, d), torch.randn(2, d)

    # adaLN: 변조가 MLP 앞 정규화에 직접 들어가므로 어텐션이 막혀도 c가 출력을 바꾼다
    blk = randomize(M.AdaLNBlock(d, heads, zero=False), seed=6)
    nn.init.zeros_(blk.attn.proj.weight)
    nn.init.zeros_(blk.attn.proj.bias)
    assert (blk(x, c1) - blk(x, c2)).abs().max() > 1e-3

    # in-context: 조건은 토큰이라 어텐션을 거쳐야만 이미지 토큰에 닿는다. 막으면 영향이 없다
    blk = randomize(M.InContextBlock(d, heads), seed=6)
    nn.init.zeros_(blk.attn.proj.weight)
    nn.init.zeros_(blk.attn.proj.bias)
    s1, s2 = torch.randn(2, 2, d), torch.randn(2, 2, d)
    o1 = blk(torch.cat([x, s1], 1))[:, :T]
    o2 = blk(torch.cat([x, s2], 1))[:, :T]
    assert torch.allclose(o1, o2, atol=1e-12)

    # cross-attention: 교차 어텐션 출력 사영을 막으면 영향이 없다
    blk = randomize(M.CrossAttnBlock(d, heads), seed=6)
    nn.init.zeros_(blk.cross.proj.weight)
    nn.init.zeros_(blk.cross.proj.bias)
    assert torch.allclose(blk(x, s1), blk(x, s2), atol=1e-12)


def test_adaln_applies_same_affine_map_to_every_token():
    """adaLN 변조는 (shift, scale)이 토큰과 무관해서, 같은 정규화 값을 가진 두 토큰은 같은 값을 얻는다."""
    d = 16
    norm = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
    tok = torch.randn(1, 1, d)
    x = torch.cat([tok, tok * 3.0 + 1.5], dim=1)  # 정규화 뒤 같아지는 두 토큰(양의 배율과 이동)
    sh, sc = torch.randn(1, d), torch.randn(1, d)
    out = M.modulate(norm(x), sh, sc)
    assert torch.allclose(out[:, 0], out[:, 1], atol=1e-5)


# ---------------------------------------------------------------- 파라미터 수와 MAC 산술
@pytest.mark.parametrize("block", BLOCKS)
@pytest.mark.parametrize("learn_sigma", [True, False])
def test_params_closed_form_matches_module(block, learn_sigma):
    cfg = small(block=block, learn_sigma=learn_sigma)
    model = M.DiT(cfg)
    counted = sum(p.numel() for p in model.parameters())
    assert counted == M.params_closed(cfg.d, cfg.depth, cfg.patch, C=cfg.in_ch,
                                      num_classes=cfg.num_classes, block=block, learn_sigma=learn_sigma,
                                      input_size=cfg.input_size)


@pytest.mark.parametrize("block", BLOCKS)
@pytest.mark.parametrize("patch", [2, 4])
def test_macs_closed_form_matches_flop_counter(block, patch):
    cfg = small(block=block, patch=patch, input_size=16)
    model = randomize(M.DiT(cfg))
    x, t, y = rand_inputs(cfg, n=1)
    with FlopCounterMode(display=False) as fc:
        model(x, t, y)
    macs = fc.get_total_flops() / 2  # FlopCounter는 곱셈-덧셈 한 쌍을 2로 센다
    want = M.macs_closed(cfg.d, cfg.depth, patch, C=cfg.in_ch, input_size=cfg.input_size, block=block)
    assert macs == want


def test_table4_params_round_to_paper_values():
    for name, (g, pm, fid) in M.TABLE4.items():
        s, p = name.split("/")
        assert round(M.params_m(s, int(p))) == pm, name


def test_table4_gflops_within_one_percent_and_paper_gflops_are_macs():
    for name, (g, pm, fid) in M.TABLE4.items():
        s, p = name.split("/")
        mine = M.gmacs(s, int(p))
        assert abs(mine - g) / g < 0.01, (name, mine, g)
    # 곱셈-덧셈을 2로 세면(FLOPs) 논문 값의 두 배가 되어 표와 맞지 않는다
    assert abs(2 * M.gmacs("XL", 2) - 118.64) > 100


def test_table1_gflops_at_p4():
    want = {"S": 1.4, "B": 5.6, "L": 19.7, "XL": 29.1}
    for s, g in want.items():
        assert abs(M.gmacs(s, 4) - g) < 0.06  # 표 4의 29.05가 표 1에서 29.1로 반올림됨


def test_block_variant_gflops_and_params_for_xl2():
    want = {"in_context": (119.37, 449), "cross_attn": (137.62, 598), "adaln": (118.56, 600),
            "adaln_zero": (118.64, 675)}
    for b, (g, pm) in want.items():
        assert abs(M.gmacs("XL", 2, block=b) - g) / g < 0.001, b
        assert round(M.params_m("XL", 2, block=b)) == pm, b
    overhead = M.gmacs("XL", 2, block="cross_attn") / M.gmacs("XL", 2) - 1
    assert 0.14 < overhead < 0.17  # "roughly a 15% overhead"


def test_512_model_flops_and_gflops_ratio_across_patch_sizes():
    assert abs(M.gmacs("XL", 2, input_size=64) - 524.6) / 524.6 < 0.001
    r84 = M.gmacs("XL", 4) / M.gmacs("XL", 8)
    r42 = M.gmacs("XL", 2) / M.gmacs("XL", 4)
    # p를 반으로 줄이면 "적어도 4배"라고 했지만, 샘플당 한 번 드는 변조 비용 때문에 XL에서 8 -> 4는 4배 미만이다
    assert r84 < 4 < r42


def test_sampling_compute_claim_of_section_5_2():
    l2 = 80.71 * 1000 / 1000  # Tflops
    xl2 = 118.64 * 128 / 1000
    assert round(l2, 1) == 80.7 and round(xl2, 1) == 15.2
    assert 5.2 < l2 / xl2 < 5.4


def test_unet_gflop_table6_sums():
    assert 110 + 632 == 742 and 307 + 2506 == 2813


# ---------------------------------------------------------------- 분류기 없는 유도
def test_cfg_combine_properties():
    out = torch.randn(4, 8, 4, 4)  # 앞 2개 조건부, 뒤 2개 무조건부
    cond, uncond = out[:2, :3], out[2:, :3]
    assert torch.allclose(M.cfg_combine(out, 1.0)[:2, :3], cond)  # s = 1은 조건부 그대로
    assert torch.allclose(M.cfg_combine(out, 0.0)[:2, :3], uncond)  # s = 0은 무조건부
    g = M.cfg_combine(out, 1.5)
    assert torch.allclose(g[:2, :3], g[2:, :3])  # 두 절반이 같다
    assert torch.allclose(g[:2, :3], uncond + 1.5 * (cond - uncond))
    assert torch.equal(g[:, 3:], out[:, 3:])  # 나머지 채널은 유도하지 않는다
    g4 = M.cfg_combine(out, 1.5, guided_channels=4)
    assert not torch.equal(g4[:, 3], out[:, 3])


# ---------------------------------------------------------------- Gflops와 FID의 상관(표 4, 12개 모델)
def _table4_arrays():
    g = np.array([v[0] for v in M.TABLE4.values()])
    f = np.array([v[2] for v in M.TABLE4.values()])
    pm = np.array([v[1] for v in M.TABLE4.values()], dtype=float)
    return g, f, pm


def test_correlation_of_log_gflops_and_fid_matches_figure8():
    g, f, pm = _table4_arrays()
    r_log = np.corrcoef(np.log10(g), f)[0, 1]
    r_lin = np.corrcoef(g, f)[0, 1]
    r_par = np.corrcoef(pm, f)[0, 1]
    assert round(r_log, 2) == -0.93  # 그림 8의 "Correlation: -0.93"
    assert -0.75 < r_lin < -0.70 and -0.45 < r_par < -0.40
