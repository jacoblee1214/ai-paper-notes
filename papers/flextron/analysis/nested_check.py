"""Flextron 구조 검산: 파라미터 수, 그림 14의 탐색 구조, 라우터 크기, 중첩 슬라이싱 항등식(numpy, 학습 없음).

1. 비임베딩 파라미터 공식이 논문 값(GPT3-2B 1.2B, GPT3-8B 6.4B, Llama2-7B 6.5B)과 맞는지
2. 부록 그림 14의 층별 (헤드 수, MLP 확장 배수)로 하위 구조의 파라미터를 세어 표 1·2의 3.4B, 4.1B와 비교
3. 선형 지연 모형(5.1절의 층당 ms)으로 그림 14 구조의 지연 비율을 가늠
4. 동적 라우터(식 11)와 정적 라우터의 파라미터 수
5. 식 1·2의 대각 마스크가 슬라이싱과 같고, 중요도 순 재배열이 전체 모델의 함수를 바꾸지 않음을 작은 차원에서 확인

그림 14 값은 PDF 15쪽의 숫자를 좌표로 읽어 옮긴 것이다(analysis/fig14_arch.json).
실행: python3 analysis/nested_check.py -> analysis/nested_check_results.json
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "nested_check_results.json"
res = {}

# 1. 파라미터 공식. GPT-3형 층: MHA 4*h*H*L = 4h^2, MLP 2*h*(4h) = 8h^2. Llama2형: MHA 4h^2, MLP 3*h*11008 (SwiGLU)
def gpt3_nonemb(layers, h):
    return layers * (4 * h * h + 8 * h * h)

def llama_nonemb(layers, h, ffn):
    return layers * (4 * h * h + 3 * h * ffn)

res["nonembedding_params"] = {
    "GPT3-2B (24층, h=2048)": {"computed_B": round(gpt3_nonemb(24, 2048) / 1e9, 3), "paper_B": 1.2},
    "GPT3-8B (32층, h=4096)": {"computed_B": round(gpt3_nonemb(32, 4096) / 1e9, 3), "paper_B": 6.4},
    "Llama2-7B (32층, h=4096, ffn=11008)": {"computed_B": round(llama_nonemb(32, 4096, 11008) / 1e9, 3), "paper_B": 6.5},
}

# 2. 그림 14 구조의 파라미터. 헤드 수 d, MLP 확장 e(1..4, 4가 전체)
arch = json.loads((HERE / "fig14_arch.json").read_text())

def arch_params(h, n_heads, heads, exps):
    H = h // n_heads
    mha = sum(4 * h * H * d for d in heads)
    mlp = sum(2 * h * (e * h) for e in exps)
    return mha, mlp

cfg = {"2B50": (2048, 16, 24), "2B70": (2048, 16, 24), "8B50": (4096, 32, 32), "8B70": (4096, 32, 32)}
lat_mha, lat_mlp = 3.830, 3.016  # 5.1절: GPT3-2B 층당 ms(전체 층)
arch_res = {}
for k, (h, nh, nl) in cfg.items():
    heads, exps = arch[k]["heads"], arch[k]["exp"]
    assert len(heads) == nl and len(exps) == nl
    mha, mlp = arch_params(h, nh, heads, exps)
    full = gpt3_nonemb(nl, h)
    entry = {"params_B": round((mha + mlp) / 1e9, 3), "full_B": round(full / 1e9, 3),
             "param_ratio": round((mha + mlp) / full, 3),
             "mha_share_of_subnet": round(mha / (mha + mlp), 3),
             "mean_heads_frac": round(sum(heads) / (nh * nl), 3), "mean_mlp_frac": round(sum(exps) / (4 * nl), 3)}
    # 선형 지연 모형(가정): 층 지연 = MHA ms * 헤드 비율 + MLP ms * 폭 비율. 2B 값을 8B에도 비율만 적용
    lat = sum(lat_mha * d / nh + lat_mlp * e / 4 for d, e in zip(heads, exps))
    lat_full = nl * (lat_mha + lat_mlp)
    entry["linear_latency_ratio_assumed"] = round(lat / lat_full, 3)
    # 지연 비율을 MHA, MLP가 같은 단가라고 둔 경우
    entry["equal_unit_latency_ratio"] = round((sum(heads) / nh + sum(exps) / 4) / (2 * nl), 3)
    arch_res[k] = entry
arch_res["_table1_2_reference_GPT3-8B"] = {"0.5x": {"static_B": 3.4, "dynamic_B": 3.3, "table2": "3.4B/5.48s"},
                                           "0.7x": {"static_B": 4.1, "dynamic_B": 4.3, "table2": "4.1B/8.02s"}}
res["fig14_architectures"] = arch_res

# 4. 라우터 크기. 가정: MHA와 MLP마다 라우터 하나, U=128(3.2절), 후보 K=4, 정적은 스칼라 T를 K개 로짓으로
def router_params(h, layers, U=128, K=4, per_layer_routers=2):
    dyn = per_layer_routers * layers * (h * U + U + U * K + K)   # 식 11: h -> U, 합, U -> K
    sta = per_layer_routers * layers * (1 * U + U * K + K)         # T -> U -> K (식 9, 형태는 가정)
    return dyn, sta

for name, h, L in [("GPT3-8B", 4096, 32), ("Llama2-7B", 4096, 32), ("GPT3-2B", 2048, 24)]:
    d, s = router_params(h, L)
    full = gpt3_nonemb(L, h) if "GPT3" in name else llama_nonemb(L, h, 11008)
    res.setdefault("router_params_assumed", {})[name] = {"dynamic_M": round(d / 1e6, 2), "static_M": round(s / 1e6, 3),
                                                          "dynamic_share_of_backbone_pct": round(100 * d / full, 3)}

# 5. 중첩 슬라이싱 항등식(float64, 작은 차원)
rng = np.random.default_rng(0)
C, D, H, L_, B_ = 16, 64, 4, 8, 5   # 임베딩 C, MLP 최대 폭 D, 헤드 크기 H, 헤드 수 L_, 토큰 수 B_
X = rng.standard_normal((B_, C))
W1 = rng.standard_normal((D, C)) * np.exp(rng.standard_normal((D, 1)))  # 뉴런마다 크기가 다르게
W2 = rng.standard_normal((C, D))
gelu = lambda x: 0.5 * x * (1 + np.tanh(0.79788456 * (x + 0.044715 * x ** 3)))

def mlp_full(x, w1, w2):
    return gelu(x @ w1.T) @ w2.T

def mlp_slice(x, w1, w2, d):                    # 슬라이싱 W1[:d], W2[:, :d]
    return gelu(x @ w1[:d].T) @ w2[:, :d].T

errs = []
for d in (16, 32, 48, 64):
    a = gelu(X @ (np.diag([1.0] * d + [0.0] * (D - d)) @ W1).T) @ W2.T
    b = mlp_slice(X, W1, W2, d)
    errs.append(float(np.abs(a - b).max()))
res["identity_mlp_mask_equals_slice_max_abs_err"] = errs

# 중요도(식 4: 첫 투영 활성의 L1 합)로 정렬하면 전체 출력은 그대로, 앞쪽 절반의 오차는 줄어든다
imp = np.abs(X @ W1.T).sum(0)
perm = np.argsort(-imp)
W1p, W2p = W1[perm], W2[:, perm]
res["identity_permutation_full_output_max_abs_err"] = float(np.abs(mlp_full(X, W1, W2) - mlp_full(X, W1p, W2p)).max())
ref = mlp_full(X, W1, W2)
rel = lambda y: float(np.linalg.norm(y - ref) / np.linalg.norm(ref))
res["half_width_relative_error"] = {"unsorted": round(rel(mlp_slice(X, W1, W2, D // 2)), 4),
                                    "sorted_by_importance": round(rel(mlp_slice(X, W1p, W2p, D // 2)), 4),
                                    "note": "무작위 가중치 장난감이라 크기만 보는 것이 아니라 표 5의 방향(정렬이 앞쪽 절반의 오차를 줄임)만 확인한다."}

# 헤드: 식 2. 헤드 d개만 쓰는 것은 연결 뒤 대각 마스크와 같고 W_O의 앞 d*H 행만 쓴다
Wq = rng.standard_normal((L_, C, H)); Wk = rng.standard_normal((L_, C, H)); Wv = rng.standard_normal((L_, C, H))
Wo = rng.standard_normal((L_ * H, C))
mask_causal = np.tril(np.ones((B_, B_)))

def head(i, x):
    q, k, v = x @ Wq[i], x @ Wk[i], x @ Wv[i]
    s = q @ k.T / np.sqrt(H)
    s = np.where(mask_causal > 0, s, -1e30)
    a = np.exp(s - s.max(1, keepdims=True)); a /= a.sum(1, keepdims=True)
    return a @ v

def mha_slice(x, heads_idx):
    cat = np.concatenate([head(i, x) for i in heads_idx], axis=1)
    rows = np.concatenate([np.arange(i * H, (i + 1) * H) for i in heads_idx])
    return cat @ Wo[rows]

def mha_mask(x, d):
    cat = np.concatenate([head(i, x) for i in range(L_)], axis=1)
    m = np.concatenate([np.ones(H) * (i < d) for i in range(L_)])
    return (cat * m) @ Wo

res["identity_mha_mask_equals_slice_max_abs_err"] = [float(np.abs(mha_mask(X, d) - mha_slice(X, list(range(d)))).max()) for d in (1, 2, 3, 4)]
order = [3, 1, 0, 2]   # 헤드 재배열: 전체 헤드를 쓰면 같은 출력
res["identity_head_permutation_full_output_max_abs_err"] = float(
    np.abs(mha_slice(X, [0, 1, 2, 3]) - mha_slice(X, order)).max())
# 4개 헤드만 있는 이 장난감 대신 L_=8로 확인
res["identity_head_permutation_full_L8_max_abs_err"] = float(
    np.abs(mha_slice(X, list(range(L_))) - mha_slice(X, list(rng.permutation(L_)))).max())

OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(res, ensure_ascii=False, indent=1))
