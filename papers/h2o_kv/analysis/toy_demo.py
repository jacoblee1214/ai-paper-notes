"""H2O 최소 구현으로 보는 토이 수치(무작위 초기화, 학습 없음, 시드 고정). 몬테카를로가 아니라 고정 입력 한 벌의 결정적 계산이다.
무작위 초기화 모델의 어텐션은 학습된 LLM과 다르므로 숫자 자체는 어떤 LLM에도 일반화하지 않는다. 구현의 동작을 보이는 용도다.
실행: python toy_demo.py  (1초 미만) -> toy_results.json
"""
import json
from pathlib import Path

import torch

import minimal_impl as M

torch.set_num_threads(1)
OUT = Path(__file__).with_name("toy_results.json")
T, P = 96, 24


def make(seed=0, qk=3.0, B=2, layers=2):
    model = M.TinyDecoder(n_layers=layers, d=32, heads=4, ff=64, seed=seed, qk_scale=qk)
    g = torch.Generator().manual_seed(1)
    return model, torch.randn(B, T, 32, generator=g, dtype=M.DTYPE)


def rel_err(model, x, budget, r, mode):
    y, caches, hist = M.cached_forward(model, x, P, lambda: M.CompactCache(budget, r, mode), record=True)
    d = M.dense_forward(model, x)
    e = ((y[:, P:] - d[:, P:]).norm(dim=-1) / d[:, P:].norm(dim=-1)).mean().item()
    return e, caches, hist


def jaccard(a, b):
    a, b = set(a.tolist()), set(b.tolist())
    return len(a & b) / len(a | b)


res = {"T": T, "P": P, "note": "무작위 초기화 d=32, 4 헤드, 2층, float64, 배치 2. 상대 오차 = 디코딩 위치에서 ||y - y_dense|| / ||y_dense||의 평균"}

# a. 예산별·정책별 출력 오차 (qk_scale 별)
tab = {}
for qk in (1.0, 3.0, 6.0):
    model, x = make(qk=qk)
    rows = {}
    for frac in (0.125, 0.25, 0.5):
        k = int(frac * T)
        hh = k // 2
        rows[f"{frac}"] = {
            "budget": k,
            "H2O_accum": rel_err(model, x, k, k - hh, "accum")[0],
            "H2O_instant": rel_err(model, x, k, k - hh, "instant")[0],
            "H2O_mean": rel_err(model, x, k, k - hh, "mean")[0],
            "Local(recent only)": rel_err(model, x, k, k, "accum")[0],
            "HH only (r=0)": rel_err(model, x, k, 0, "accum")[0],
        }
    tab[f"qk_scale={qk}"] = rows
res["error_by_budget"] = tab

# b-e. 한 모델(qk=3) 자세히
model, x = make(qk=3.0)
k, r = 24, 12
e, caches, hist = rel_err(model, x, k, r, "accum")
res["detail_budget"] = {"k": k, "r": r}
# 새 토큰이 곧바로 버려지는 스텝 비율 (r=0, 알고리즘 1 글자 그대로, 첫 층의 모든 헤드)
for mode in ("accum", "instant", "mean"):
    _, _, h = rel_err(model, x, k, 0, mode)
    self_ev = []
    for i, layers in enumerate(h):
        t = P + i
        pos = layers[0]
        self_ev.append((pos[..., -1] != t).float().mean().item())
    res.setdefault("r0_new_token_evicted_fraction", {})[mode] = sum(self_ev) / len(self_ev)

# 점수 정의별 남은 집합의 겹침 (마지막 스텝, 첫 층, 헤드 0, 배치 0)
sets = {}
for mode in M.MODES:
    _, c, _ = rel_err(model, x, k, r, mode)
    sets[mode] = c[0].positions()[0, 0]
res["final_positions_layer0_head0"] = {m: s.tolist() for m, s in sets.items()}
res["jaccard_accum_instant"] = jaccard(sets["accum"], sets["instant"])
res["jaccard_accum_mean"] = jaccard(sets["accum"], sets["mean"])

# 헤드 사이 겹침 (첫 층, 마지막 스텝)
pos = caches[0].positions()[0]
H = pos.shape[0]
res["mean_pairwise_jaccard_between_heads_layer0"] = sum(jaccard(pos[a], pos[b]) for a in range(H) for b in range(a + 1, H)) / (H * (H - 1) / 2)

# prefill 한 번에 고르기 대 스텝마다 고르기 (첫 층, 같은 최종 길이 48)
L_, k2, r2 = 48, 24, 12
xs = x[:, :L_]
_, cA, _ = M.cached_forward(model, xs, L_, lambda: M.CompactCache(k2, r2, "accum"))
_, cB, _ = M.cached_forward(model, xs, 12, lambda: M.CompactCache(k2, r2, "accum"))
res["prefill_oneshot_vs_incremental_jaccard_layer0"] = sum(
    jaccard(cA[0].positions()[0, h], cB[0].positions()[0, h]) for h in range(4)) / 4

# 누적 점수가 앞 토큰에 치우치는 정도: 균등 어텐션 닫힌 식 vs 학습 없는 모델의 열 합
pos_ = torch.arange(T)
q, kk, _ = model.qkv(0, M.ln(x), pos_)
col = M._causal_probs(q, kk).sum(2)[0].mean(0)       # 헤드 평균 열 합
uni = torch.tensor([sum(1.0 / (i + 1) for i in range(j, T)) for j in range(T)], dtype=M.DTYPE)
res["colsum_vs_uniform_closed_form_corr"] = torch.corrcoef(torch.stack([col, uni]))[0, 1].item()

OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False))
print(json.dumps(res, indent=1, ensure_ascii=False))
