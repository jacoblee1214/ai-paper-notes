"""05 R3: 흡수형과 원래형 MLA의 저정밀 수치 차이를 무작위 소형 가중치로 잰다(CPU, 학습·가중치 갱신 없음).

기준(참)은 float64로 계산한 원래형이다. 같은 가중치·입력(저정밀로 반올림한 값을 float64로 올린 것)을 쓰므로
오차는 "계산 경로의 반올림"만 잰다. 비교하는 경로: 원래형(식 10, 11로 복원), 흡수형(W^UK, W^UV를 질의·출력 쪽으로),
흡수형 + 합친 가중치(W^UK^T W^UQ, W^O W^UV를 저정밀로 반올림해 저장). FP8과 큰 d는 이 맥에서 하지 않는다.
시드 세 개(고정)의 최댓값과 중앙값을 낸다. `python3 precision_check.py`는 precision_results.json을 쓴다.
"""
import json
import statistics
from pathlib import Path

import torch

from minimal_impl import MLA, MLAConfig

torch.set_num_threads(1)
# V2의 비율(d_c = 4 d_h, d_rope = d_h / 2, d_cq = 3 d_c)을 1/4로 줄인 소형. d_model 256, 8 head.
CFG = MLAConfig(d_model=256, n_heads=8, d_head=32, d_c=128, d_rope=16, d_cq=384)
NS = (64, 256, 512)
SCALES = (1.0, 4.0)   # 점수 배율(소프트맥스를 뾰족하게 해 반올림에 민감하게 만든다)
SEEDS = (0, 1, 2)


def to_dtype(m64, dtype):
    m = MLA(m64.cfg, latent_norm=m64.latent_norm, scale_mult=m64.scale_mult, seed=0, dtype=torch.float64)
    m.load_state_dict(m64.state_dict())
    return m.to(dtype)


def rel(a, ref):
    return float((a.detach().double() - ref).norm() / ref.norm())


def one(seed, N, scale, dtype):
    g = torch.Generator().manual_seed(1000 + seed)
    m64 = MLA(CFG, latent_norm=True, scale_mult=scale, seed=seed, dtype=torch.float64)
    h64 = torch.randn(1, N, CFG.d_model, generator=g, dtype=torch.float64)
    pos = torch.arange(N)
    m = to_dtype(m64, dtype)                    # 가중치를 dtype으로 반올림
    h = h64.to(dtype)
    m64.load_state_dict({k: v.to(dtype).double() for k, v in m.state_dict().items()})  # 참: 반올림된 가중치를 float64로
    with torch.no_grad():
        ref, _ = m64.forward_naive(h.double(), pos)
        y_n, _ = m.forward_naive(h, pos)
        y_a, _ = m.forward_absorbed(h, pos)
        y_m, _ = m.forward_absorbed(h, pos, merge=True)
    return dict(naive=rel(y_n, ref), absorbed=rel(y_a, ref), absorbed_merged=rel(y_m, ref),
                naive_vs_absorbed=float((y_n.double() - y_a.double()).norm() / ref.norm()))


def main():
    out = {"config": dict(d_model=CFG.d_model, n_heads=CFG.n_heads, d_head=CFG.d_head, d_c=CFG.d_c, d_rope=CFG.d_rope, d_cq=CFG.d_cq),
           "rows": []}
    for dtype in (torch.float32, torch.bfloat16):
        for scale in SCALES:
            for N in NS:
                runs = [one(s, N, scale, dtype) for s in SEEDS]
                row = dict(dtype=str(dtype).split(".")[1], scale=scale, N=N)
                for k in runs[0]:
                    vals = [r[k] for r in runs]
                    row[k] = dict(median=statistics.median(vals), max=max(vals))
                out["rows"].append(row)
                print(f"{row['dtype']:9s} scale={scale} N={N:4d}  naive={row['naive']['max']:.2e}  absorbed={row['absorbed']['max']:.2e}  "
                      f"merged={row['absorbed_merged']['max']:.2e}  n-vs-a={row['naive_vs_absorbed']['max']:.2e}")
    Path(__file__).with_name("precision_results.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
