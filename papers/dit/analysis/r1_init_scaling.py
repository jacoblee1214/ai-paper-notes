"""R1 (2027-01-02): 초기화 시점의 순전파 활성 크기와 역전파 기울기 크기를 깊이·폭별로 잰다. 갱신 없음, 학습 없음.

무작위 가중치(float32, 선형 층 Xavier 균등, 편향 0, 시드 3개)의 작은 DiT(입력 16x16x4, 패치 2 = 토큰 64개, 배치 2)에서
  adaln_zero      : 게이트 alpha를 회귀하는 변조 MLP를 0으로(논문의 adaLN-Zero, 블록이 항등)
  adaln           : 변조 MLP를 Xavier로 둔 adaLN(게이트 없음, 논문의 adaLN 변형 쪽)
  adaln_zero_mod  : 게이트 없이 변조 MLP만 0으로 둔 adaLN. 04 C3이 "논문에 없다"고 적은 분리 실험의 초기화 시점 대응물(shift = scale = 0이라 블록은 항등이 아님)
세 변형의 ① 블록 출력 잔차 흐름의 RMS, ② 스칼라 손실 L = mean(out * target)의 기울기를 블록 출력마다 잰 RMS(마지막 블록 출력 대비),
③ 블록 파라미터 기울기 노름을 깊이 4-24, 폭 64-256에서 비교한다. 최종 선형 층은 0이 아닌 Xavier로 둔다(0이면 기울기가 최종 층에만 흘러 블록 안이 0이 됨, `03` §1.2).
실행: OMP_NUM_THREADS=1 ... tools/memguard.sh 1024 python r1_init_scaling.py"""
import gc
import json
import sys
import time
from pathlib import Path

import torch

import minimal_impl as M

HERE = Path(__file__).parent
VARIANTS = ("adaln_zero", "adaln", "adaln_zero_mod")
SEEDS = (0, 1, 2)
DEPTHS = (4, 8, 12, 16, 24)
WIDTHS = (64, 128, 256)


def build(variant: str, d: int, depth: int, seed: int) -> M.DiT:
    torch.manual_seed(seed)
    block = "adaln_zero" if variant == "adaln_zero" else "adaln"
    m = M.DiT(M.Cfg(input_size=16, patch=2, in_ch=4, d=d, depth=depth, heads=max(2, d // 32), num_classes=10,
                    block=block, zero_final_linear=False))
    for mod in m.modules():
        if isinstance(mod, torch.nn.Linear):
            torch.nn.init.xavier_uniform_(mod.weight)
            torch.nn.init.zeros_(mod.bias)
    if variant in ("adaln_zero", "adaln_zero_mod"):
        for b in m.blocks:
            torch.nn.init.zeros_(b.mod[-1].weight)
            torch.nn.init.zeros_(b.mod[-1].bias)
    return m


def measure(m: M.DiT, seed: int) -> dict:
    g = torch.Generator().manual_seed(1000 + seed)
    x = torch.randn(2, 4, 16, 16, generator=g)
    t, y = torch.tensor([10.0, 700.0]), torch.tensor([1, 2])
    h = m.x_embed(M.patchify(x, 2)) + m.pos
    te, ye = m.embed_cond(t, y)
    c = te + ye
    hs = [h]
    for b in m.blocks:
        hs.append(b(hs[-1], c))
    for hh in hs:
        hh.retain_grad()
    out = M.unpatchify(m.final(hs[-1], c), 2, m.out_ch)
    tgt = torch.randn(out.shape, generator=g)
    (out * tgt).mean().backward()
    rms = lambda z: float(z.detach().pow(2).mean().sqrt())
    fwd = [rms(hh) for hh in hs]
    bwd = [rms(hh.grad) for hh in hs]
    pg = [float(sum(p.grad.pow(2).sum() for p in b.parameters() if p.grad is not None).sqrt()) for b in m.blocks]
    return {"fwd_rms": fwd, "bwd_rms": bwd, "block_param_grad_norm": pg, "out_rms": rms(out)}


def main():
    names = sys.argv[1:] or list(VARIANTS)   # 변형마다 따로 실행해도 됨(결과 json에 키를 더함, 메모리 1 GB 한도 때문)
    out = HERE / "r1_init_scaling_results.json"
    res = json.loads(out.read_text()) if out.exists() else {}
    res["settings"] = {"tokens": 64, "batch": 2, "seeds": list(SEEDS), "init": "Xavier 균등, 편향 0, 최종 선형도 Xavier", "loss": "mean(out * target)"}
    t0 = time.time()
    for v in names:
        res[v] = {}
        for d in WIDTHS:
            for depth in DEPTHS:
                runs = []
                for s in SEEDS:
                    runs.append(measure(build(v, d, depth, s), s))
                    gc.collect()
                fw = [r["fwd_rms"][-1] / r["fwd_rms"][0] for r in runs]
                bw = [r["bwd_rms"][0] / r["bwd_rms"][-1] for r in runs]
                pg = [r["block_param_grad_norm"][0] / r["block_param_grad_norm"][-1] for r in runs]
                pgm = [sum(r["block_param_grad_norm"]) / depth for r in runs]
                mean = lambda a: sum(a) / len(a)
                res[v][f"d{d}_N{depth}"] = {
                    "fwd_growth_last_over_first": {"mean": mean(fw), "min": min(fw), "max": max(fw)},
                    "bwd_first_over_last": {"mean": mean(bw), "min": min(bw), "max": max(bw)},
                    "block_param_grad_first_over_last": {"mean": mean(pg), "min": min(pg), "max": max(pg)},
                    "block_param_grad_mean_per_block": mean(pgm),
                    "out_rms": mean([r["out_rms"] for r in runs]),
                    "seed0_fwd_rms": runs[0]["fwd_rms"], "seed0_bwd_rms": runs[0]["bwd_rms"],
                }
        print(v, round(time.time() - t0, 1), "s", flush=True)
        out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
