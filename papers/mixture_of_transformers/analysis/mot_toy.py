"""MoT 한 층의 결정적 항등식 검산 (PyTorch, CPU, float64, 학습·추론 없음, 시드 고정).

논문의 식 (2)(알고리즘 1)을 작은 무작위 텐서로 구현해 다음을 확인한다. 차원 64, 길이 96, 모달리티 3개, 1초 미만.
  T1. 모달리티별로 묶어 계산한 결과(알고리즘 1) = 토큰마다 해당 모달리티 가중치로 계산한 결과(식 2 그대로)
  T2. 세 모달리티의 가중치를 같은 값으로 복사하면 MoT 층 = 밀집 층
  T3. 모든 토큰이 한 모달리티이면 MoT 층 = 그 모달리티 가중치의 밀집 층
  T4. 모달리티 B의 FFN 가중치를 바꿔도 같은 층에서 다른 모달리티의 출력은 그대로(FFN은 토큰별), 2층에서는 전역 attention 때문에 바뀜
  T5. 모달리티 B의 attention 투영을 바꾸면 인과 마스크 아래에서 B 토큰이 처음 나오기 전 위치의 출력은 그대로, 이후 다른 모달리티 토큰의 출력은 바뀜
  T6. 토큰당 행렬곱 FLOPs를 형상으로 세면 모달리티 비율과 무관하게 밀집과 같다
  T7. 층당 파라미터: MoT(K) = K x 밀집, 식 (§6.1의 7(K-1)D^2 계열)과 일치
결과는 mot_toy_results.json. 실행(저장소 루트): tools/memguard.sh 1024 <torch가 있는 python> -I analysis/mot_toy.py
"""
import json
from pathlib import Path

import torch

torch.set_num_threads(1)
torch.manual_seed(0)
DT = torch.float64
D, H, T, K, FF = 64, 4, 96, 3, 128
HD = D // H
OUT = Path(__file__).resolve().parent / "mot_toy_results.json"


def rms(x, w, eps=1e-5):
    return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + eps) * w


class Weights:
    """한 모달리티의 비임베딩 파라미터: Wq, Wk, Wv, Wo, SwiGLU(w1, w3, w2), 정규화 두 개."""

    def __init__(self, g):
        r = lambda *s: torch.randn(*s, dtype=DT, generator=g) * (s[0] ** -0.5)
        self.wq, self.wk, self.wv, self.wo = r(D, D), r(D, D), r(D, D), r(D, D)
        self.w1, self.w3, self.w2 = r(D, FF), r(D, FF), r(FF, D)
        self.na = torch.ones(D, dtype=DT) + 0.1 * torch.randn(D, dtype=DT, generator=g)
        self.nf = torch.ones(D, dtype=DT) + 0.1 * torch.randn(D, dtype=DT, generator=g)

    def copy(self):
        w = Weights.__new__(Weights)
        for k, v in self.__dict__.items():
            setattr(w, k, v.clone())
        return w

    def nparams(self):
        return sum(v.numel() for v in self.__dict__.values())


def attention(q, k, v):
    """전역 인과 self-attention. q, k, v: [T, D]."""
    n = q.shape[0]
    qh, kh, vh = (t.reshape(n, H, HD).transpose(0, 1) for t in (q, k, v))
    s = qh @ kh.transpose(-1, -2) / HD ** 0.5
    mask = torch.triu(torch.ones(n, n, dtype=torch.bool), 1)
    s = s.masked_fill(mask, float("-inf"))
    return (torch.softmax(s, -1) @ vh).transpose(0, 1).reshape(n, D)


def ffn(w, h):
    return (torch.nn.functional.silu(h @ w.w1) * (h @ w.w3)) @ w.w2


flop_count = {"gemm": 0}


def mm(a, b):
    flop_count["gemm"] += 2 * a.shape[0] * a.shape[1] * b.shape[1]
    return a @ b


def layer_grouped(x, mod, ws):
    """알고리즘 1: 모달리티별로 묶어 투영하고, 순서를 복원해 전역 attention, 다시 묶어 Wo, 정규화, FFN."""
    q, k, v = torch.empty_like(x), torch.empty_like(x), torch.empty_like(x)
    for m, w in enumerate(ws):
        idx = (mod == m).nonzero(as_tuple=True)[0]
        if len(idx) == 0:
            continue
        xm = x[idx]
        q[idx], k[idx], v[idx] = mm(xm, w.wq), mm(xm, w.wk), mm(xm, w.wv)
    a = attention(q, k, v)
    y = torch.empty_like(x)
    for m, w in enumerate(ws):
        idx = (mod == m).nonzero(as_tuple=True)[0]
        if len(idx) == 0:
            continue
        o = mm(a[idx], w.wo)
        h = x[idx] + rms(o, w.na)
        f = mm(torch.nn.functional.silu(mm(h, w.w1)) * mm(h, w.w3), w.w2)
        y[idx] = h + rms(f, w.nf)
    return y


def layer_tokenwise(x, mod, ws):
    """식 (2)를 그대로: 토큰 i마다 mod[i]의 가중치를 골라 계산(느리지만 기준)."""
    n = x.shape[0]
    q = torch.stack([x[i] @ ws[mod[i]].wq for i in range(n)])
    k = torch.stack([x[i] @ ws[mod[i]].wk for i in range(n)])
    v = torch.stack([x[i] @ ws[mod[i]].wv for i in range(n)])
    a = attention(q, k, v)
    ys = []
    for i in range(n):
        w = ws[mod[i]]
        h = x[i] + rms(a[i] @ w.wo, w.na)
        ys.append(h + rms(ffn(w, h), w.nf))
    return torch.stack(ys)


def err(a, b):
    return float((a - b).abs().max())


g = torch.Generator().manual_seed(1)
ws = [Weights(g) for _ in range(K)]
x = torch.randn(T, D, dtype=DT, generator=g)
mod = torch.randint(0, K, (T,), generator=g)
res = {"setup": {"D": D, "heads": H, "T": T, "K": K, "ffn_hidden": FF, "dtype": "float64", "seed": 1,
                 "tokens_per_modality": [int((mod == m).sum()) for m in range(K)]}}

# T1
y1, y2 = layer_grouped(x, mod, ws), layer_tokenwise(x, mod, ws)
res["T1_grouped_equals_tokenwise_maxerr"] = err(y1, y2)

# T2
same = [ws[0].copy() for _ in range(K)]
res["T2_identical_weights_equals_dense_maxerr"] = err(layer_grouped(x, mod, same), layer_grouped(x, torch.zeros_like(mod), [ws[0]]))

# T3
res["T3_single_modality_equals_dense_maxerr"] = err(layer_grouped(x, torch.full_like(mod, 2), ws), layer_grouped(x, torch.zeros_like(mod), [ws[2]]))

# T4: FFN 가중치 교란
ws_pert = [w.copy() for w in ws]
ws_pert[1].w2 = ws_pert[1].w2 + 0.5
ya, yb = layer_grouped(x, mod, ws), layer_grouped(x, mod, ws_pert)
other = mod != 1
res["T4_ffn_perturb_1layer_other_modalities_maxchange"] = err(ya[other], yb[other])
res["T4_ffn_perturb_1layer_modality1_maxchange"] = err(ya[~other], yb[~other])
y2a = layer_grouped(ya, mod, ws)
y2b = layer_grouped(yb, mod, ws_pert)
later = other.clone()
first_b = int((mod == 1).nonzero()[0])
later[:first_b] = False
res["T4_ffn_perturb_2layers_other_modalities_after_first_b_maxchange"] = err(y2a[later], y2b[later])

# T5: attention 투영 교란(Wk), 인과성
ws_pert2 = [w.copy() for w in ws]
ws_pert2[1].wk = ws_pert2[1].wk + 0.5
yc = layer_grouped(x, mod, ws_pert2)
res["T5_first_modality1_position"] = first_b
res["T5_positions_before_first_B_maxchange"] = err(ya[:first_b], yc[:first_b]) if first_b > 0 else 0.0
after_other = (mod != 1) & (torch.arange(T) > first_b)
res["T5_other_modality_tokens_after_first_B_maxchange"] = err(ya[after_other], yc[after_other])

# T6: 형상으로 센 행렬곱 FLOPs (attention 점수 제외: 같은 식이라 모달리티와 무관)
counts = {}
for label, m_ in {"균등 3모달리티": mod, "한 모달리티 100%": torch.zeros_like(mod),
                  "치우침 90/5/5": (torch.rand(T, generator=g) > 0.9).long() * (1 + (torch.rand(T, generator=g) > 0.5).long())}.items():
    flop_count["gemm"] = 0
    layer_grouped(x, m_, ws)
    counts[label] = flop_count["gemm"]
flop_count["gemm"] = 0
layer_grouped(x, torch.zeros_like(mod), [ws[0]])
dense_flops = flop_count["gemm"]
analytic = 2 * T * (4 * D * D + 3 * D * FF)
res["T6_gemm_flops"] = {"counted_by_shapes": counts, "dense": dense_flops, "analytic_2T(4D^2+3DF)": analytic,
                        "all_equal": all(v == dense_flops == analytic for v in counts.values())}

# T7: 파라미터 수
dense_p = ws[0].nparams()
mot_p = sum(w.nparams() for w in ws)
mat_dense = 4 * D * D + 3 * D * FF
res["T7_params"] = {"dense_layer": dense_p, "MoT_K3_layer": mot_p, "ratio": mot_p / dense_p,
                    "matrix_params_dense": mat_dense, "norm_params_dense": 2 * D,
                    "added_by_MoT_K3_over_matrix_params": (K - 1) * mat_dense,
                    "paper_7(K-1)D^2_when_F=D": 7 * (K - 1) * D * D, "formula_with_this_F_(4D^2+3DF)(K-1)": (K - 1) * mat_dense,
                    "ok": mot_p == K * dense_p}

res["all_pass_tol_1e-12"] = bool(
    res["T1_grouped_equals_tokenwise_maxerr"] < 1e-12 and res["T2_identical_weights_equals_dense_maxerr"] < 1e-12 and
    res["T3_single_modality_equals_dense_maxerr"] < 1e-12 and res["T4_ffn_perturb_1layer_other_modalities_maxchange"] == 0.0 and
    res["T4_ffn_perturb_2layers_other_modalities_after_first_b_maxchange"] > 1e-6 and
    res["T5_positions_before_first_B_maxchange"] == 0.0 and res["T5_other_modality_tokens_after_first_B_maxchange"] > 1e-6 and
    res["T6_gemm_flops"]["all_equal"] and res["T7_params"]["ok"])
OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(res, ensure_ascii=False, indent=1))
