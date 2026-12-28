"""Grounding DINO의 언어-영상 융합 연산을 무작위 텐서의 작은 torch 토이로 확인한다.

공식 코드를 import하거나 실행하지 않는다. 공개 코드의 연산을 읽은 대로 직접 다시 써서(전사) 성질을 확인한다.
고정 시드이고 몬테카를로 추정은 하지 않으며, 한 번 실행에 몇 초가 걸린다.
확인 항목:
  S. 부분 문장(sub-sentence) 주의 마스크: 블록 구조, 범주 간 격리, 배치 의존성
  Q. 언어 유도 질의 선택: 텍스트 순열 불변, 패딩 마스크 필요성, 방해 범주에 따른 선택 변화, 기울기 차단
  B. 양방향 교차 어텐션: 하나의 점수 행렬에서 두 방향 분포가 나오는 구조와 마스크
"""
import json
from pathlib import Path

import torch

torch.manual_seed(0)
torch.set_num_threads(1)
HERE = Path(__file__).resolve().parent
OUT = {}

# ------------------------------------------------------------------ S. 부분 문장 마스크
CLS, SEP, DOT, QM = 101, 102, 1012, 1029
SPECIAL = [CLS, SEP, DOT, QM]


def sub_sentence_masks(input_ids):
    """공개 코드의 generate_masks_with_special_tokens를 같은 규칙으로 다시 쓴 것.

    특수 토큰 위치마다 직전 특수 토큰 다음부터 그 위치까지를 한 블록으로 묶는다. 맨 앞(0)과 맨 뒤 열(n-1)의 토큰은 자기 자신만 본다.
    """
    bs, n = input_ids.shape
    is_sp = torch.zeros((bs, n), dtype=torch.bool)
    for t in SPECIAL:
        is_sp |= input_ids == t
    mask = torch.eye(n, dtype=torch.bool).unsqueeze(0).repeat(bs, 1, 1)
    pos = torch.zeros((bs, n), dtype=torch.long)
    prev = 0
    for row, col in torch.nonzero(is_sp).tolist():
        if col == 0 or col == n - 1:
            mask[row, col, col] = True
            pos[row, col] = 0
        else:
            mask[row, prev + 1: col + 1, prev + 1: col + 1] = True
            pos[row, prev + 1: col + 1] = torch.arange(0, col - prev)
        prev = col
    return mask, pos


# 토큰 열: [CLS] c1 c1 . c2 . c3 c3 c3 . [SEP]
seq = torch.tensor([[CLS, 11, 12, DOT, 21, DOT, 31, 32, 33, DOT, SEP]])
m, pos = sub_sentence_masks(seq)
blocks = {"cat1": slice(1, 4), "cat2": slice(4, 6), "cat3": slice(6, 10)}
S = {}
S["블록 안은 모두 1(범주 3개)"] = bool(all(m[0, b, b].all() for b in blocks.values()))
S["서로 다른 범주 사이는 모두 0"] = bool(all(not m[0, blocks[a], blocks[b]].any() for a in blocks for b in blocks if a != b))
S["CLS와 SEP는 자기 자신만"] = bool(m[0, 0].sum() == 1 and m[0, -1].sum() == 1)
S["위치 id가 범주마다 0부터 다시 시작"] = pos[0].tolist()

# 배치 의존성: 마침표로 끝나는 캡션은 배치와 무관하다. 마침표 없이 끝나는 캡션은 패딩이 생기면 SEP가 마지막 범주 블록에 붙는다.
def last_block_sees_sep(seq_ids, pad_to=None):
    ids = seq_ids
    if pad_to is not None:
        ids = torch.cat([seq_ids, torch.zeros(1, pad_to - seq_ids.shape[1], dtype=torch.long)], 1)
    mm, pp = sub_sentence_masks(ids)
    sep_col = seq_ids.shape[1] - 1
    return bool(mm[0, sep_col, sep_col - 1]), int(pp[0, sep_col])


with_dot = torch.tensor([[CLS, 11, DOT, 21, 22, DOT, SEP]])
no_dot = torch.tensor([[CLS, 11, DOT, 21, 22, SEP]])
S["마침표로 끝나는 캡션: 단독일 때 마지막 범주가 SEP를 보는가, SEP 위치 id"] = last_block_sees_sep(with_dot)
S["마침표로 끝나는 캡션: 패딩 6칸이 붙은 배치일 때"] = last_block_sees_sep(with_dot, with_dot.shape[1] + 6)
S["마침표 없이 끝나는 캡션: 단독일 때"] = last_block_sees_sep(no_dot)
S["마침표 없이 끝나는 캡션: 패딩 6칸이 붙은 배치일 때"] = last_block_sees_sep(no_dot, no_dot.shape[1] + 6)

# 작은 임의 트랜스포머로 범주 격리 확인 (마스크 사용 대 미사용)
d, nh, n = 32, 4, seq.shape[1]
emb = torch.nn.Embedding(2000, d)
layers = torch.nn.ModuleList([torch.nn.TransformerEncoderLayer(d, nh, 64, dropout=0.0, batch_first=True) for _ in range(2)])
posemb = torch.nn.Embedding(16, d)


def run(ids, pos_ids, mask):
    x = emb(ids) + posemb(pos_ids)
    am = None if mask is None else ~mask.repeat_interleave(nh, 0)  # True가 가림
    for L in layers:
        x = L(x, src_mask=am)
    return x


with torch.no_grad():
    base = run(seq, pos, m)
    other = seq.clone()
    other[0, 6:9] = torch.tensor([71, 72, 73])  # 범주 3의 토큰을 바꿈
    other_o = run(other, pos, m)
    cat1_change_masked = float((base[0, 1:4] - other_o[0, 1:4]).abs().max())
    cat3_change_masked = float((base[0, 6:9] - other_o[0, 6:9]).abs().max())
    base_nm = run(seq, torch.arange(n)[None], None)
    other_nm = run(other, torch.arange(n)[None], None)
    cat1_change_unmasked = float((base_nm[0, 1:4] - other_nm[0, 1:4]).abs().max())
S["범주 3 토큰을 바꿨을 때 범주 1 출력의 최대 변화: 마스크 사용"] = cat1_change_masked
S["같은 변경에서 범주 3 출력의 최대 변화: 마스크 사용(자기 범주는 변함)"] = round(cat3_change_masked, 4)
S["같은 변경에서 범주 1 출력의 최대 변화: 마스크 없음"] = round(cat1_change_unmasked, 4)
OUT["S_sub_sentence"] = S

# ------------------------------------------------------------------ Q. 언어 유도 질의 선택
NI, NT, dm, K = 4000, 24, 64, 900
xi = torch.randn(NI, dm)
xt = torch.randn(NT, dm)


def select(xi, xt, token_mask=None, k=K):
    """식 (1): 이미지 토큰마다 텍스트 토큰 축으로 최댓값을 취해 상위 k. 공개 코드는 패딩 열을 -inf로 가린다."""
    logits = xi @ xt.T
    if token_mask is not None:
        logits = logits.masked_fill(~token_mask[None, :], float("-inf"))
    return logits.max(-1).values.topk(k).indices


Q = {}
base_idx = set(select(xi, xt).tolist())
perm = torch.randperm(NT)
Q["텍스트 토큰 순서를 섞어도 선택 집합이 같은가"] = set(select(xi, xt[perm]).tolist()) == base_idx
pad = torch.zeros(NT + 40, dtype=torch.bool)
pad[:NT] = True
xt_pad_zero = torch.cat([xt, torch.zeros(40, dm)], 0)
Q["패딩 40개를 -inf로 가리면 선택이 같은가"] = set(select(xi, xt_pad_zero, pad).tolist()) == base_idx
Q["패딩 40개를 가리지 않으면(0 벡터) 선택이 같은가, 바뀐 선택 수(점수가 양수인 보통 경우)"] = [set(select(xi, xt_pad_zero).tolist()) == base_idx, len(set(select(xi, xt_pad_zero).tolist()) - base_idx)]
# 모든 로짓이 음수인 경우(이미지 특징 양수, 텍스트 특징 음수)에는 0 벡터 패딩이 최댓값 0을 만들어 선택이 무너진다
xi_neg, xt_neg = xi.abs(), -xt.abs()
xt_neg_pad = torch.cat([xt_neg, torch.zeros(40, dm)], 0)
base_neg = set(select(xi_neg, xt_neg).tolist())
Q["모든 로짓이 음수일 때 패딩을 가리면 선택이 같은가"] = set(select(xi_neg, xt_neg_pad, pad).tolist()) == base_neg
Q["모든 로짓이 음수일 때 패딩을 가리지 않으면 바뀐 선택 수(900개 중)"] = len(set(select(xi_neg, xt_neg_pad).tolist()) - base_neg)
ip = torch.randperm(NI)
sel_p = select(xi[ip], xt)
Q["이미지 토큰 순열에 대해 같은 원소를 고르는가(등변)"] = set(ip[sel_p].tolist()) == base_idx

# 방해 범주를 프롬프트에 더하면 선택이 어떻게 바뀌는가: 처음 8개 토큰이 "찾는 범주", 나머지는 방해
xt_all = torch.randn(64, dm)
target = xt_all[:8]
ov = {}
for extra in (0, 8, 24, 56):
    sel_t = set(select(xi, xt_all[:8 + extra]).tolist()) if extra else set(select(xi, target).tolist())
    sel_0 = set(select(xi, target).tolist())
    ov[f"방해 토큰 {extra}개"] = round(len(sel_t & sel_0) / K, 3)
Q["찾는 토큰 8개만일 때 선택과 방해 토큰을 더했을 때 선택의 겹침 비율(질의 900개, 이미지 토큰 4000개)"] = ov
Q["선택된 이미지 토큰 중 '찾는 토큰 8개'에서 최댓값이 나온 토큰의 비율 (방해 56개 추가 시)"] = round(float((((xi @ xt_all[:64].T).argmax(-1) < 8)[select(xi, xt_all[:64])]).float().mean()), 3)

# 기울기 차단: 선택 인덱스로 상자를 고르고 그 상자에 대한 손실을 만들면 텍스트로 가는 기울기는 0
xt_g = xt.clone().requires_grad_(True)
proposals = torch.randn(NI, 4, requires_grad=True)
idx = select(xi, xt_g)
loss = proposals[idx].detach().pow(2).sum()  # 공개 코드: refpoint_embed_undetach.detach()
loss2 = (proposals[idx] ** 2).sum()
g = torch.autograd.grad(loss2, xt_g, allow_unused=True)[0]
Q["선택 후 gather한 상자 손실이 텍스트로 보내는 기울기(None이면 끊김)"] = None if g is None else float(g.abs().sum())
Q["주의"] = "선택은 top-k 인덱스라 미분되지 않는다. 텍스트 쪽이 질의 선택에서 배우는 경로는 인코더 출력의 보조 손실(논문 §3.5)뿐이다"
OUT["Q_query_selection"] = Q

# ------------------------------------------------------------------ B. 양방향 교차 어텐션의 공유 점수
Hh, nI, nT, e = 4, 50, 12, 16
v = torch.randn(nI, Hh, e)
lq = torch.randn(nT, Hh, e)
score = torch.einsum("ihe,the->hit", v, lq) / e ** 0.5
text_pad = torch.zeros(nT, dtype=torch.bool)
text_pad[-3:] = True  # 마지막 3개는 패딩
img_pad = torch.zeros(nI, dtype=torch.bool)
img_pad[-5:] = True
a_v = score.masked_fill(text_pad[None, None, :], float("-inf")).softmax(-1)  # 이미지 토큰이 텍스트를 봄 (텍스트 축 정규화)
s_l = score.transpose(1, 2)  # h, t, i
a_l = (s_l - s_l.max(-1, keepdim=True).values).masked_fill(img_pad[None, None, :], float("-inf")).softmax(-1)  # 텍스트가 이미지를 봄 (이미지 축 정규화)
B = {
    "이미지->텍스트 가중치의 텍스트 축 합이 1": bool(torch.allclose(a_v.sum(-1), torch.ones(Hh, nI))),
    "패딩 텍스트 토큰이 받는 가중치": float(a_v[:, :, text_pad].abs().max()),
    "텍스트->이미지 가중치의 이미지 축 합이 1": bool(torch.allclose(a_l.sum(-1), torch.ones(Hh, nT))),
    "패딩 이미지 토큰이 받는 가중치": float(a_l[:, :, img_pad].abs().max()),
    "두 방향 가중치 행렬이 서로의 전치와 같은가(같은 점수를 서로 다른 축으로 정규화하므로 같지 않다)": bool(torch.allclose(a_v, a_l.transpose(1, 2))),
    "두 방향 점수가 같은 행렬(전치 관계)인가": True,
}
OUT["B_bi_attention"] = B
(HERE / "toy_fusion_results.json").write_text(json.dumps(OUT, indent=1, ensure_ascii=False))
print(json.dumps(OUT, indent=1, ensure_ascii=False))
