"""R6: 무작위 가중치 소형 PyTorch 모듈로 tapir_checks.py의 파라미터 수·MAC 산술을 교차 검산한다.
공식 코드 실행이 아니라 이 분석이 읽은 공개 구조(ResNet-18형 V2 블록 + 인스턴스 정규화, 12블록 깊이별 합성곱 믹서,
비용 볼륨 머리)를 nn 모듈로 다시 짠 것이다. 파라미터는 numel() 합, MAC는 torch FlopCounterMode(FLOPs/2).
학습된 가중치도 학습 입력도 없고, 모듈은 무작위 초기화 텐서 한 번씩만 통과한다(추론이 아님).
실행: tools/memguard.sh 1024 (venv python) torch_crosscheck.py, 스레드 1."""
import json, os
import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode

torch.set_num_threads(1)
torch.manual_seed(0)
HERE = os.path.dirname(os.path.abspath(__file__))
hand = json.load(open(os.path.join(HERE, "tapir_checks_results.json")))
HP = hand["params"]["pyramid_level=0 (공개 config·Colab: 점수 지도 2개 = stride 4, 8)"]
HC = hand["compute"]


class BlockV2(nn.Module):
    def __init__(self, cin, c, stride, proj):
        super().__init__()
        self.n0 = nn.InstanceNorm2d(cin, affine=True)
        self.c0 = nn.Conv2d(cin, c, 3, stride, 1, bias=False)
        self.n1 = nn.InstanceNorm2d(c, affine=True)
        self.c1 = nn.Conv2d(c, c, 3, 1, 1, bias=False)
        self.sc = nn.Conv2d(cin, c, 1, stride, 0, bias=False) if proj else None

    def forward(self, x):
        h = torch.relu(self.n0(x))
        s = self.sc(h) if self.sc is not None else x
        h = self.c0(h)
        h = self.c1(torch.relu(self.n1(h)))
        return h + s


class ResNet(nn.Module):
    def __init__(self, chs=(64, 128, 256, 256), strides=(1, 2, 2, 1)):
        super().__init__()
        self.conv = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        blocks, cin = [], 64
        for c, s in zip(chs, strides):
            blocks += [BlockV2(cin, c, s, True), BlockV2(c, c, 1, False)]
            cin = c
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x):
        return self.blocks(self.conv(x))


class MixerBlock(nn.Module):
    def __init__(self, d=512, k=3):
        super().__init__()
        self.ln1 = nn.LayerNorm(d, bias=False)
        self.dw1 = nn.Conv1d(d, 4 * d, k, padding=1, groups=d)         # 채널 배수 4
        self.dw2 = nn.Conv1d(4 * d, 4 * d, k, padding=1, groups=4 * d)  # 채널 배수 1
        self.ln2 = nn.LayerNorm(d, bias=False)
        self.up = nn.Linear(d, 4 * d)
        self.down = nn.Linear(4 * d, d)

    def forward(self, x):  # x: (B, T, d)
        h = self.ln1(x).transpose(1, 2)
        h = self.dw2(torch.nn.functional.gelu(self.dw1(h))).transpose(1, 2)   # (B, T, 4d)
        B, T, D4 = h.shape
        h = h.view(B, T, -1, 4).sum(-1)                                        # 채널 4개씩 합(원 코드의 0::4+1::4+...)
        x = x + h
        return x + self.down(torch.nn.functional.gelu(self.up(self.ln2(x))))


class Mixer(nn.Module):
    def __init__(self, in_dim=486, d=512, out_dim=388, blocks=12):
        super().__init__()
        self.inp = nn.Linear(in_dim, d)
        self.blocks = nn.Sequential(*[MixerBlock(d) for _ in range(blocks)])
        self.ln = nn.LayerNorm(d, bias=False)
        self.out = nn.Linear(d, out_dim)

    def forward(self, x):
        return self.out(self.ln(self.blocks(self.inp(x))))


class Heads(nn.Module):  # 비용 볼륨 머리
    def __init__(self):
        super().__init__()
        self.h1 = nn.Conv2d(1, 16, 3, 1, 1)
        self.h2 = nn.Conv2d(16, 1, 3, 1, 1)
        self.h3 = nn.Conv2d(16, 32, 3, 2, 1)
        self.h4 = nn.Linear(32, 16)
        self.occ = nn.Linear(16, 2)


def macs(fn):
    with FlopCounterMode(display=False) as fc:
        with torch.no_grad():
            fn()
    return fc.get_total_flops() / 2


res, mix, heads = ResNet(), Mixer(), Heads()
n = lambda m: sum(p.numel() for p in m.parameters())
P = {"resnet": n(res), "mixer": n(mix), "mixer_per_block": n(mix.blocks[0]), "heads": n(heads)}
P["total"] = P["resnet"] + P["mixer"] + P["heads"]

T = 24
x_img = torch.randn(1, 3, 256, 256)
bb = macs(lambda: res(x_img))
# 정제 한 번(질의 1개, 프레임 T개): 믹서 + 점수 지도(7x7 패치 x 특징 128, 256)
q = torch.randn(1, T, 486)
mx = macs(lambda: mix(q)) / T
def score_maps():
    for c in (128, 256):
        f = torch.randn(T, 1, c)
        p = torch.randn(T, c, 49)
        torch.bmm(f, p)
sm = macs(score_maps) / T
refine_iter = mx + sm
# 초기화: 비용 볼륨(질의 특징 256 x 32x32 격자) + 머리
def init_cost():
    torch.mm(torch.randn(1, 256), torch.randn(256, 32 * 32))
def init_heads():
    g = torch.randn(1, 1, 32, 32)
    a = heads.h2(torch.relu(heads.h1(g)))
    heads.h3(torch.relu(torch.randn(1, 16, 32, 32)))
cv = macs(init_cost)
hd = macs(lambda: (heads.h1(torch.randn(1, 1, 32, 32)), heads.h2(torch.randn(1, 16, 32, 32)), heads.h3(torch.randn(1, 16, 32, 32))))
out = {
    "params_torch": P,
    "params_hand": {"resnet": HP["resnet"], "mixer": HP["mixer_total"], "mixer_per_block": HP["mixer_per_block"], "heads": HP["cost_volume_heads"], "total": HP["total"]},
    "params_equal": {k: P[k] == v for k, v in {"resnet": HP["resnet"], "mixer": HP["mixer_total"], "mixer_per_block": HP["mixer_per_block"], "heads": HP["cost_volume_heads"], "total": HP["total"]}.items()},
    "MAC_torch": {"backbone_per_frame": bb, "mixer_per_query_frame_iter": mx, "score_map_per_query_frame_iter": sm,
                  "refine_per_query_frame_iter": refine_iter, "init_cost_volume": cv, "init_heads_convs": hd},
    "MAC_hand": {"backbone_per_frame": HC["backbone_MAC_per_frame_256 (질의 수와 무관)"], "mixer_per_query_frame_iter": HC["mixer_MAC_per_query_frame_per_iter"],
                 "score_map_per_query_frame_iter": HC["score_map_MAC_per_query_frame_per_iter"],
                 "refine_per_query_frame_iter": HC["mixer_MAC_per_query_frame_per_iter"] + HC["score_map_MAC_per_query_frame_per_iter"],
                 "init_cost_volume": HC["init_cost_volume_MAC_per_query_frame"], "init_heads_convs": HC["init_heads_MAC_per_query_frame"]},
}
out["MAC_rel_diff_pct"] = {k: round(100 * (out["MAC_torch"][k] - out["MAC_hand"][k]) / out["MAC_hand"][k], 4) for k in out["MAC_hand"]}
json.dump(out, open(os.path.join(HERE, "torch_crosscheck_results.json"), "w"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
