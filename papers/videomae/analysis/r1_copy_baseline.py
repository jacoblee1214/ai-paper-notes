"""R1: "같은 위치 복사 기준선" 지표. 합성 영상에서 가린 큐브를 같은 공간 위치의 보이는 큐브(시간으로 가장 가까운 것)로 대신했을 때의
정규화 MSE를 마스킹 방식(튜브, 무작위, 프레임)과 비율별로 계산한다. 모델·학습·무작위 표집 없음. 기댓값은 닫힌 식(분수)과 전수 열거로 정확히 센다.

합성 영상: 16 x 224 x 224 RGB. 결정적 무늬 F(x, y, c)(주파수 0.04-0.6 rad/화소의 사인 합, 파장 10-160 화소라 16 화소 큐브 안에 질감이 있고 1 화소 이동은 거의 같은 무늬). 화면의 왼쪽 s 비율은 정지 배경
(F 그대로), 나머지는 같은 무늬가 가로로 v 화소/프레임 평행이동한다(F(x - v t, y)). 정지 비율 s ∈ {0, .25, .5, .75, 1}, 속도 v ∈ {1, 4, 16}.
큐브: 시간 2 x 16 x 16(논문 토큰), 시간 칸 T' = 8, 위치 S = 196. 목표는 공식 코드와 같이 큐브·채널별로 정규화한 픽셀(`minimal_impl.normalized_target`).
복사 기준선의 비용:
  c(t, s, pos) = 큐브 (t, pos)와 (s, pos)의 정규화 목표 사이 평균 제곱 차이
  c0(t, pos)   = 정규화 목표를 0으로 예측한 MSE(보이는 짝이 없을 때의 대체값, 정규화 때문에 약 1)
마스크가 주는 보이는 짝 가운데 시간으로 가장 가까운 칸의 비용을 쓰고(같은 거리에 둘이 보이면 평균), 짝이 없으면 c0.
  무작위(전체에서 M개): 가린 토큰 하나의 주변 마스크 분포는 비복원 추출이라 P(집합 A가 보임, B가 가림) = (N-M)_a (M-1)_b / (N-1)_(a+b) (내림 곱)
  프레임(n칸 가림): 가능한 마스크를 모두 열거. 튜브: 같은 위치의 모든 시간 칸이 같이 가려지므로 짝이 없고 비용은 c0.
실행: python r1_copy_baseline.py -> r1_copy_baseline_results.json
"""
import itertools
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

OUT = Path(__file__).with_name("r1_copy_baseline_results.json")
T, H, W, C, TUB, P = 16, 224, 224, 3, 2, 16
Tp, S = T // TUB, (H // P) * (W // P)  # 8, 196


def pattern(x, y, c):
    f = np.zeros_like(x, dtype=np.float64)
    for k, (fx, fy, ph) in enumerate([(0.25, 0.10, 0.0), (0.15, 0.30, 1.3), (0.50, 0.20, 2.1), (0.08, 0.04, 0.4), (0.60, 0.35, 0.9)]):
        f += np.sin(fx * x + fy * y + ph + 0.7 * c * (k + 1))
    return f


def video(static_frac, v):
    t = np.arange(T)[:, None, None]
    y, x = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij")
    out = np.zeros((C, T, H, W))
    static = (x < static_frac * W)[None]
    for c in range(C):
        moving = pattern(x[None] - v * t, y[None], c)
        still = pattern(x[None] + 0 * t, y[None], c)
        out[c] = np.where(static, still, moving)
    return out


def targets(vid):
    """[C, T, H, W] -> 정규화 목표 [Tp, S, D] (공식 normalized_target과 같은 정의, 큐브·채널별 표본 표준편차 + 1e-6)."""
    x = vid.reshape(C, Tp, TUB, H // P, P, W // P, P)
    x = x.transpose(1, 3, 5, 2, 4, 6, 0).reshape(Tp, S, TUB * P * P, C)  # t' h' w' tub p p C
    x = (x - x.mean(-2, keepdims=True)) / (x.var(-2, ddof=1, keepdims=True) ** 0.5 + 1e-6)
    return x.reshape(Tp, S, -1)


def costs(tg):
    D = tg.shape[-1]
    sq = (tg ** 2).sum(-1)                                        # [Tp, S]
    dot = np.einsum("tpd,spd->tsp", tg, tg)
    c = (sq[:, None, :] + sq[None, :, :] - 2 * dot) / D           # [Tp, Tp, S]
    c0 = sq / D                                                   # [Tp, S]
    return c, c0


def ff(n, k):
    r = Fraction(1)
    for i in range(k):
        r *= n - i
    return r


def groups(t):
    """시간 거리별 후보 집합(가까운 것부터)."""
    out = []
    for d in range(1, Tp):
        g = [s for s in (t - d, t + d) if 0 <= s < Tp]
        if g:
            out.append(g)
    return out


def random_mask_expected(c, c0, N, M):
    """가린 큐브 하나당 복사 비용의 기댓값(위치 평균 포함)과 짝이 있을 확률. 정확한 분수 확률을 쓴다."""
    tot_cost, tot_has = 0.0, 0.0
    for t in range(Tp):
        gs = groups(t)
        masked_before = 0  # 지금까지의 더 가까운 거리 집합에서 모두 가려진 칸 수
        p_none_yet = Fraction(1)
        cost_t = np.zeros(S)
        p_has = Fraction(0)
        for g in gs:
            # 이 거리 집합에서 보이는 부분집합별 확률(앞 집합은 모두 가려짐)
            for r in range(1, len(g) + 1):
                for vis in itertools.combinations(g, r):
                    a, b = len(vis), len(g) - len(vis) + masked_before
                    prob = ff(N - M, a) * ff(M - 1, b) / ff(N - 1, a + b)
                    cost_t += float(prob) * np.mean([c[t, s] for s in vis], axis=0)
                    p_has += prob
            masked_before += len(g)
        p_none = 1 - p_has
        cost_t += float(p_none) * c0[t]
        tot_cost += cost_t.mean()
        tot_has += float(p_has)
    return tot_cost / Tp, tot_has / Tp


def frame_mask_expected(c, c0, n_masked_frames):
    tot_cost, tot_has, cnt = 0.0, 0.0, 0
    for masked in itertools.combinations(range(Tp), n_masked_frames):
        vis = set(range(Tp)) - set(masked)
        for t in masked:
            for g in groups(t):
                v = [s for s in g if s in vis]
                if v:
                    tot_cost += np.mean([c[t, s].mean() for s in v])
                    tot_has += 1
                    break
            else:
                tot_cost += c0[t].mean()
            cnt += 1
    return tot_cost / cnt, tot_has / cnt


N = Tp * S
res = {"setup": dict(T=T, size=[H, W], tubelet=TUB, patch=P, T_prime=Tp, S=S), "rows": []}
for s_frac in (0.0, 0.25, 0.5, 0.75, 1.0):
    for v in (1, 4, 16):
        c, c0 = costs(targets(video(s_frac, v)))
        row = dict(static_fraction=s_frac, speed_px_per_frame=v, zero_prediction_mse=float(c0.mean()))
        row["tube(any ratio)"] = dict(copy_mse=float(c0.mean()), has_partner=0.0)
        for ratio in (0.75, 0.9, 0.95):
            M = int(ratio * N)
            e, h = random_mask_expected(c, c0, N, M)
            row[f"random {ratio}"] = dict(copy_mse=e, has_partner=h)
        for nf, label in ((6, "frame 0.75"), (7, "frame 0.875")):
            e, h = frame_mask_expected(c, c0, nf)
            row[label] = dict(copy_mse=e, has_partner=h)
        res["rows"].append(row)
# 비교 기준: 큐브 안의 같은 위치 복사가 가능한 상한 하한 — 완전 정지 영상(s=1)에서 복사 비용은 0이어야 한다
res["sanity"] = {"fully_static_random_90_copy_mse": next(r for r in res["rows"] if r["static_fraction"] == 1.0 and r["speed_px_per_frame"] == 1)["random 0.9"]["copy_mse"]}
OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False))
print("sanity (s=1, 90% random):", res["sanity"])
for r in res["rows"]:
    if r["speed_px_per_frame"] in (1, 16):
        print(f"s={r['static_fraction']:.2f} v={r['speed_px_per_frame']:2d}  zero={r['zero_prediction_mse']:.3f}  " + "  ".join(f"{k}: {r[k]['copy_mse']:.3f}({r[k]['has_partner']:.2f})" for k in ("random 0.75", "random 0.9", "random 0.95", "frame 0.875", "tube(any ratio)")))
