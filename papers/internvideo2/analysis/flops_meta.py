"""R8: InternVideo2의 ViT-6B·ViT-1B 구조를 meta 장치(메모리 없음) torch 모듈로 만들어 FlopCounterMode로 순전파 FLOPs를 세고,
03 2절의 산술(2PN + 4LN²d)과 대조한다. 가중치·입력 모두 meta 텐서라 계산도 메모리 할당도 없다.
구조는 공식 코드(`models/backbones/internvideo2/internvideo2.py`, 6B: dim 3200, 48층, 헤드 25, MLP 4배, qk 정규화, LayerScale)를 정적으로 읽고 옮긴 것이다.
FlopCounterMode의 FLOPs는 곱셈-덧셈 1쌍 = 2 FLOPs다. 결과: flops_meta_results.json
"""
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode

OUT = Path(__file__).with_name("flops_meta_results.json")


class Block(nn.Module):
    def __init__(self, d, heads, mlp):
        super().__init__()
        self.h = heads
        self.n1 = nn.LayerNorm(d); self.n2 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False); self.proj = nn.Linear(d, d)
        self.qn = nn.LayerNorm(d); self.kn = nn.LayerNorm(d)  # qk 정규화(RMSNorm 자리, 세는 연산 아님)
        self.fc1 = nn.Linear(d, mlp); self.fc2 = nn.Linear(mlp, d)

    def forward(self, x):
        B, N, C = x.shape
        q, k, v = self.qkv(self.n1(x)).reshape(B, N, 3, self.h, C // self.h).permute(2, 0, 3, 1, 4)
        a = (q @ k.transpose(-2, -1)).softmax(-1)
        x = x + self.proj((a @ v).transpose(1, 2).reshape(B, N, C))
        return x + self.fc2(torch.nn.functional.gelu(self.fc1(self.n2(x))))


class ViT(nn.Module):
    def __init__(self, d, depth, heads, mlp):
        super().__init__()
        self.patch = nn.Linear(3 * 14 * 14, d)  # Conv3d(1x14x14)와 같은 토큰당 MAC
        self.blocks = nn.ModuleList(Block(d, heads, mlp) for _ in range(depth))

    def forward(self, x, n_tokens):
        return None


def flops(d, depth, heads, mlp, N, with_patch=True):
    with torch.device("meta"):
        m = ViT(d, depth, heads, mlp)
        x = torch.empty(1, N, d)
        p = torch.empty(1, N, 3 * 14 * 14)
    fc = FlopCounterMode(display=False)
    with fc:
        if with_patch:
            m.patch(p)
        for b in m.blocks:
            x = b(x)
    n_params = sum(t.numel() for t in m.parameters())
    return fc.get_total_flops(), n_params


def formula(P, L, d, N):
    return 2 * P * N + 4 * L * N * N * d


res = {"counter": "torch.utils.flop_counter.FlopCounterMode on meta tensors (선형·행렬곱만 셈, 정규화·softmax·GELU 제외)"}
cfgs = {"ViT-6B": (3200, 48, 25, 12800), "ViT-1B_VideoMAEv2-g": (1408, 40, 16, 6144)}
rows = {}
for name, (d, L, h, mlp) in cfgs.items():
    P_nopatch = L * (4 * d * d + 2 * d * mlp)
    for tag, N in (("student_416+1", 417), ("per_frame_teacher_257", 257), ("full_2048", 2048)):
        f, n_par = flops(d, L, h, mlp, N)
        f0, _ = flops(d, L, h, mlp, N, with_patch=False)
        form = formula(P_nopatch, L, d, N)
        rows[f"{name}/{tag}"] = {"N": N, "counter_flops_G": round(f / 1e9, 2), "counter_without_patch_G": round(f0 / 1e9, 2),
                                 "formula_03_G": round(form / 1e9, 2), "ratio_counter_over_formula": round(f0 / form, 4)}
    rows[f"{name}/params_meta_B"] = round(n_par / 1e9, 3)
res["rows"] = rows
# 1단계 표본당 합계 재구성: 학생(4배: 전방 + 후방 2 + 재계산 1), 교사 6B 8프레임 x 257, 교사 1B급 2048 토큰
st = flops(3200, 48, 25, 12800, 417)[0]
t6 = 8 * flops(3200, 48, 25, 12800, 257)[0]
t1 = flops(1408, 40, 16, 6144, 2048)[0]
res["stage1_per_sample_TFLOP"] = {"student_train_4x": round(4 * st / 1e12, 2), "teacher_InternViT6B": round(t6 / 1e12, 2),
                                  "teacher_VideoMAEv2g": round(t1 / 1e12, 2), "total": round((4 * st + t6 + t1) / 1e12, 2),
                                  "03_values": {"student": 20.1, "teacher6B": 24.6, "teacherMAE": 5.1, "total": 49.8}}
OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False))
print(json.dumps(res, indent=1, ensure_ascii=False))
