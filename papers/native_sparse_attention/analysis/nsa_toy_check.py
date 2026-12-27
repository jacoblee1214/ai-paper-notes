"""작은 무작위 텐서(길이 256, 차원 16, 시드 고정, numpy, CPU)로 NSA 구조의 결정적 성질을 확인한다. 학습·추론 없음.

확인하는 것
  T1 선택 가지를 gather로 계산한 값 = 같은 블록을 마스크로 연 밀집 attention 값 (식 11-12가 정의하는 희소 패턴)
  T2 선택 블록 수 n이 블록 수 이상이면 선택 가지 = 전체 causal attention
  T3 인과성: 미래 토큰(키·값)을 바꿔도 위치 t의 출력이 변하지 않는다 (세 가지 모두)
  T4 식 10(그룹 안 헤드 점수 합)이 그룹 전체가 같은 블록을 읽게 한다. 헤드별로 따로 고르면 그룹이 읽는 블록 합집합이 커진다(무작위 입력이라 헤드가 독립이므로 크기는 학습된 모델과 무관)
  T5 질의당 읽는 토큰 수가 식(압축 + n*l' + w)과 같다
압축 함수는 학습 MLP가 아니라 평균 풀링이다(공개 구현 fla-org의 방식. 논문의 MLP 아님). l = l' = d로 둔다(식 9 불필요).

실행: python3 -I analysis/nsa_toy_check.py   (결과는 analysis/nsa_toy_results.json)
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
rng = np.random.default_rng(0)
T, DK, DV, HQ, G = 256, 16, 16, 8, 2  # 질의 헤드 8, KV 그룹 2(그룹당 4헤드)
BL, NSEL, WIN = 16, 4, 32  # l = l' = d = 16, 선택 블록 4개, 윈도 32
NB = T // BL
q = rng.standard_normal((T, HQ, DK))
k = rng.standard_normal((T, G, DK))
v = rng.standard_normal((T, G, DV))
gate = 1 / (1 + np.exp(-rng.standard_normal((T, HQ, 3))))
HG = HQ // G


def softmax(x):
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


def cmp_kv(k, v, t):
    """위치 t가 볼 수 있는 완성된 압축 블록(평균 풀링)"""
    nc = (t + 1) // BL  # 완성된 블록 수
    if nc == 0:
        return None, None
    kc = k[: nc * BL].reshape(nc, BL, G, DK).mean(1)
    vc = v[: nc * BL].reshape(nc, BL, G, DV).mean(1)
    return kc, vc


def select_blocks(q, k, t, per_head=False):
    """식 8, 10, 11: 압축 attention 점수로 블록 순위. 현재 블록은 항상 포함(fla 방식). 반환: 그룹별(또는 헤드별) 블록 인덱스"""
    kc, _ = cmp_kv(k, v, t)
    cur = t // BL
    out = {}
    nunit = HQ if per_head else G
    for u in range(nunit):
        if kc is None:
            out[u] = [cur]
            continue
        if per_head:
            heads = [u]
        else:
            heads = list(range(u * HG, (u + 1) * HG))
        score = np.zeros(kc.shape[0])
        for h in heads:
            gi = h // HG
            p = softmax(kc[:, gi] @ q[t, h] / np.sqrt(DK))
            score += p
        order = list(np.argsort(-score))
        pick = [cur] + [int(c) for c in order if c != cur][: NSEL - 1]
        out[u] = sorted(pick)
    return out


def branch_slc(q, k, v, t, h, blocks):
    gi = h // HG
    idx = np.concatenate([np.arange(b * BL, min((b + 1) * BL, t + 1)) for b in blocks])
    s = k[idx, gi] @ q[t, h] / np.sqrt(DK)
    return softmax(s) @ v[idx, gi]


def branch_slc_dense(q, k, v, t, h, blocks):
    gi = h // HG
    s = k[: t + 1, gi] @ q[t, h] / np.sqrt(DK)
    mask = np.full(t + 1, -np.inf)
    for b in blocks:
        mask[b * BL: min((b + 1) * BL, t + 1)] = 0.0
    return softmax(s + mask) @ v[: t + 1, gi]


def branch_cmp(q, k, v, t, h):
    kc, vc = cmp_kv(k, v, t)
    if kc is None:
        return np.zeros(DV)
    gi = h // HG
    return softmax(kc[:, gi] @ q[t, h] / np.sqrt(DK)) @ vc[:, gi]


def branch_win(q, k, v, t, h):
    gi = h // HG
    lo = max(0, t - WIN + 1)
    return softmax(k[lo: t + 1, gi] @ q[t, h] / np.sqrt(DK)) @ v[lo: t + 1, gi]


def nsa_out(q, k, v, t, h, nsel=NSEL):
    blocks = select_blocks(q, k, t)[h // HG]
    return gate[t, h, 0] * branch_cmp(q, k, v, t, h) + gate[t, h, 1] * branch_slc(q, k, v, t, h, blocks) + gate[t, h, 2] * branch_win(q, k, v, t, h)


R = {}
# T1
err = 0.0
for t in range(0, T, 7):
    sel = select_blocks(q, k, t)
    for h in range(HQ):
        b = sel[h // HG]
        err = max(err, float(np.abs(branch_slc(q, k, v, t, h, b) - branch_slc_dense(q, k, v, t, h, b)).max()))
R["T1_gather_vs_masked_dense_max_abs_err"] = err
# T2
err = 0.0
for t in range(0, T, 11):
    allb = list(range(t // BL + 1))
    for h in range(HQ):
        gi = h // HG
        dense = softmax(k[: t + 1, gi] @ q[t, h] / np.sqrt(DK)) @ v[: t + 1, gi]
        err = max(err, float(np.abs(branch_slc(q, k, v, t, h, allb) - dense).max()))
R["T2_all_blocks_equals_full_attention_max_abs_err"] = err
# T3
t0 = 100
base = np.array([[nsa_out(q, k, v, t0, h)] for h in range(HQ)])
k2, v2 = k.copy(), v.copy()
k2[t0 + 1:] = rng.standard_normal(k2[t0 + 1:].shape)
v2[t0 + 1:] = rng.standard_normal(v2[t0 + 1:].shape)
new = np.array([[nsa_out(q, k2, v2, t0, h)] for h in range(HQ)])
R["T3_future_perturbation_max_abs_change"] = float(np.abs(base - new).max())
# 대조: 과거 토큰을 바꾸면 변한다(검사가 의미 있는지)
k3 = k.copy()
k3[40] += 1.0
R["T3_control_past_perturbation_max_abs_change"] = float(np.abs(base - np.array([[nsa_out(q, k3, v, t0, h)] for h in range(HQ)])).max())
# T4: 그룹 합 방식이면 그룹당 블록 NSEL개, 헤드별이면 합집합
ratio = []
for t in range(BL * (NSEL + 2), T, 5):
    shared = select_blocks(q, k, t)
    per = select_blocks(q, k, t, per_head=True)
    for gi in range(G):
        union = set()
        for h in range(gi * HG, (gi + 1) * HG):
            union |= set(per[h])
        ratio.append(len(union) / len(shared[gi]))
R["T4_group_shared_blocks_per_group"] = NSEL
R["T4_per_head_union_blocks_mean_over_shared"] = round(float(np.mean(ratio)), 3)
R["T4_per_head_union_blocks_max_over_shared"] = round(float(np.max(ratio)), 3)
# T5
t = 255
parts = [(t + 1) // BL, min(NSEL * BL, t + 1), min(WIN, t + 1)]
R["T5_tokens_read_at_t255_cmp_slc_win_total"] = parts + [sum(parts)]
(ROOT / "analysis" / "nsa_toy_results.json").write_text(json.dumps(R, indent=1))
print(json.dumps(R, indent=1))
