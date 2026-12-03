"""BERT 분석의 수치 확인 모음 -> results.json. 학습 없음. 실행: python3 run_checks.py (수 초, CPU)

1. 표 1(GLUE test) 평균 재계산과 본문 산술
2. test 점수의 표본 오차(평가 세트 크기)
3. 절제 표 5, 6, 8의 차이가 dev 세트 표본 오차 위인지
4. 파라미터 수, FLOPs, 사전학습 토큰·에폭 산술(+ transformers가 있고 config가 있으면 meta 장치 교차 검산)
5. 마스킹 절차의 비율과 사후확률, 어텐션 마스크 의존성(작은 무작위 모델)
"""
import json
import math
import random
from pathlib import Path

import numpy as np
import torch

import minimal_impl as M

torch.set_num_threads(1)
HERE = Path(__file__).resolve().parent
R = {}

# ============================================================ 1. 표 1
T1 = {  # system: (MNLI-m, MNLI-mm, QQP F1, QNLI, SST-2, CoLA MCC, STS-B Spearman, MRPC F1, RTE, Average)
    "Pre-OpenAI SOTA": (80.6, 80.1, 66.1, 82.3, 93.2, 35.0, 81.0, 86.0, 61.7, 74.0),
    "BiLSTM+ELMo+Attn": (76.4, 76.1, 64.8, 79.8, 90.4, 36.0, 73.3, 84.9, 56.8, 71.0),
    "OpenAI GPT": (82.1, 81.4, 70.3, 87.4, 91.3, 45.4, 80.0, 82.3, 56.0, 75.1),
    "BERT-Base": (84.6, 83.4, 71.2, 90.5, 93.5, 52.1, 85.8, 88.9, 66.4, 79.6),
    "BERT-Large": (86.7, 85.9, 72.1, 92.7, 94.9, 60.5, 86.5, 89.3, 70.1, 82.1),
}
avg = {}
for name, v in T1.items():
    m, mm, rest, rep = v[0], v[1], list(v[2:9]), v[9]
    avg[name] = {
        "reported": rep,
        "8 tasks, MNLI = mean(m, mm)": round(np.mean([(m + mm) / 2] + rest), 3),
        "9 numbers equal weight": round(np.mean([m, mm] + rest), 3),
        "8 tasks, MNLI-m only": round(np.mean([m] + rest), 3),
    }
R["glue_avg"] = avg
R["glue_avg_match_rounded"] = {n: {k: bool(round(x, 1) == a["reported"]) for k, x in a.items() if k != "reported"} for n, a in avg.items()}
# WNLI 다수결 65.1을 넣은 9과제 평균(공식 GLUE 점수는 QQP, MRPC를 acc/F1 평균, STS-B를 Pearson/Spearman 평균하므로 표 1로는 복원 불가)
R["glue_with_wnli_majority_65.1_(approx)"] = {n: round((8 * avg[n]["reported"] + 65.1) / 9, 2) for n in ("OpenAI GPT", "BERT-Large")}
R["claimed_vs_computed_differences"] = {
    "abstract GLUE 80.5 - 72.8 (leaderboard, GPT)": round(80.5 - 72.8, 1),
    "abstract MNLI 86.7 - 82.1 (GPT)": round(86.7 - 82.1, 1),
    "text avg base - GPT": round(79.6 - 75.1, 1), "text avg large - GPT": round(82.1 - 75.1, 1),
    "avg base - Pre-OpenAI SOTA": round(79.6 - 74.0, 1), "avg large - Pre-OpenAI SOTA": round(82.1 - 74.0, 1),
    "SQuAD1.1 test ens+TriviaQA 93.2 - nlnet 91.7": round(93.2 - 91.7, 1),
    "SQuAD1.1 test single+TriviaQA 91.8 - QANet ens 90.5": round(91.8 - 90.5, 1),
    "SQuAD1.1 single 91.8 - best ensemble 91.7": round(91.8 - 91.7, 1),
    "SQuAD2.0 test 83.1 - 78.0": round(83.1 - 78.0, 1),
    "SWAG test 86.3 - ESIM+ELMo 59.2": round(86.3 - 59.2, 1), "SWAG test 86.3 - GPT 78.0": round(86.3 - 78.0, 1),
}
R["bert_beats_all_prior_on_every_task"] = {
    b: all(T1[b][i] > max(T1[p][i] for p in ("Pre-OpenAI SOTA", "BiLSTM+ELMo+Attn", "OpenAI GPT")) for i in range(9))
    for b in ("BERT-Base", "BERT-Large")}

# ============================================================ 2. test 표본 오차
# 평가 세트 크기: HF datasets-server 메타데이터(nyu-mll/glue, 2026-12-03). 논문에는 없다.
N_TEST = {"MNLI-m": 9796, "MNLI-mm": 9847, "QQP": 390965, "QNLI": 5463, "SST-2": 1821, "CoLA": 1063, "STS-B": 1379, "MRPC": 1725, "RTE": 3000}
N_DEV = {"MNLI-m": 9815, "MNLI-mm": 9832, "QQP": 40430, "QNLI": 5463, "SST-2": 872, "CoLA": 1043, "STS-B": 1500, "MRPC": 408, "RTE": 277, "SQuAD1.1": 10570}
TASKS = ["MNLI-m", "MNLI-mm", "QQP", "QNLI", "SST-2", "CoLA", "STS-B", "MRPC", "RTE"]


def se_acc(p, n):
    return math.sqrt(p * (1 - p) / n)


def se_test(task, score):
    """점수(%)의 표본 표준오차(%p). 정확도: 이항. F1(QQP, MRPC): 양성 수 n_pos를 유효 표본으로 둔 이항 근사(양성 비율 37%, 68%).
    STS-B Spearman: Bonett-Wright, var(atanh r) = (1 + r^2/2)/(n-3). CoLA MCC: 정규 이론 근사 (1 - r^2)/sqrt(n). 후 셋은 근사."""
    p, n = score / 100, N_TEST[task]
    if task in ("MNLI-m", "MNLI-mm", "QNLI", "SST-2", "RTE"):
        return 100 * se_acc(p, n)
    if task == "QQP":
        return 100 * se_acc(p, 0.37 * n)
    if task == "MRPC":
        return 100 * se_acc(p, 0.68 * n)
    if task == "STS-B":
        return 100 * (1 - p * p) * math.sqrt((1 + p * p / 2) / (n - 3))
    if task == "CoLA":
        return 100 * (1 - p * p) / math.sqrt(n)


se = {}
for sysname in ("OpenAI GPT", "BERT-Base", "BERT-Large"):
    se[sysname] = {t: round(se_test(t, T1[sysname][i]), 2) for i, t in enumerate(TASKS)}
R["glue_test_se_pct"] = se
cmp_rows = {}
for a, b in (("BERT-Base", "OpenAI GPT"), ("BERT-Large", "BERT-Base"), ("BERT-Large", "OpenAI GPT")):
    rows = {}
    for i, t in enumerate(TASKS):
        d = T1[a][i] - T1[b][i]
        s = math.hypot(se[a][t], se[b][t])           # 독립 가정(같은 문항을 평가하므로 짝지은 오차는 이보다 작을 수 있다)
        rows[t] = {"diff": round(d, 1), "se_unpaired": round(s, 2), "z": round(d / s, 2)}
    cmp_rows[f"{a} - {b}"] = rows
R["glue_test_differences"] = cmp_rows
R["glue_test_note"] = ("표본 오차만 본 값이다. 시드·학습률 선택 변동(BERT-Large는 소규모 과제에서 재시작 중 dev 최선을 골랐다, 각주 9)과 "
                       "test 서버 한 번 제출은 포함하지 않는다. QQP, MRPC F1, STS-B, CoLA는 근사식.")

# ============================================================ 3. 절제 표
def z_unpaired(a, b, n):
    d = (a - b) / 100
    s = math.sqrt(se_acc(a / 100, n) ** 2 + se_acc(b / 100, n) ** 2)
    return {"diff": round(100 * d, 2), "se_unpaired": round(100 * s, 2), "z_unpaired": round(d / s, 2)}


def z_paired(a, b, n, disagree):
    """McNemar형: SE(차) = sqrt(d - delta^2)/sqrt(n), d = 두 모델이 다르게 답하는 비율(가정)."""
    delta = (a - b) / 100
    if disagree < abs(delta):
        return None
    s = math.sqrt((disagree - delta ** 2) / n)
    return {"se": round(100 * s, 2), "z": round(delta / s, 2)}


T5 = {  # Dev: MNLI-m, QNLI, MRPC, SST-2 (정확도), SQuAD F1
    "BERT-Base": (84.4, 88.4, 86.7, 92.7, 88.5),
    "No NSP": (83.9, 84.9, 86.5, 92.6, 87.9),
    "LTR & No NSP": (82.1, 84.3, 77.5, 92.1, 77.8),
    "+ BiLSTM": (82.1, 84.1, 75.7, 91.6, 84.9),
}
T5_TASKS = ["MNLI-m", "QNLI", "MRPC", "SST-2", "SQuAD1.1"]
SQUAD_F1_SD = 0.30      # 문항별 F1의 표준편차 가정(0-1 척도). 0.25-0.40 범위에서 결론이 같은지 아래에서 확인한다
t5 = {}
for a, b in (("BERT-Base", "No NSP"), ("No NSP", "LTR & No NSP"), ("LTR & No NSP", "+ BiLSTM")):
    rows = {}
    for i, t in enumerate(T5_TASKS):
        n = N_DEV[t]
        if t == "SQuAD1.1":
            d = T5[a][i] - T5[b][i]
            rows[t] = {"diff": round(d, 2), **{f"z_unpaired_sd{sd}": round(d / (100 * sd * math.sqrt(2 / n)), 2) for sd in (0.25, 0.30, 0.40)}}
        else:
            r = z_unpaired(T5[a][i], T5[b][i], n)
            r["z_paired_disagree5%"] = (z_paired(T5[a][i], T5[b][i], n, 0.05) or {}).get("z")
            r["z_paired_disagree10%"] = (z_paired(T5[a][i], T5[b][i], n, 0.10) or {}).get("z")
            rows[t] = r
    t5[f"{a} -> {b}"] = rows
R["table5"] = t5
R["table5_mde_pct_95"] = {t: round(196 * se_acc(0.85, N_DEV[t]) * math.sqrt(2) / 100 * 100, 2) if t != "SQuAD1.1" else round(1.96 * 100 * SQUAD_F1_SD * math.sqrt(2 / N_DEV[t]), 2)
                          for t in T5_TASKS}

T6 = [  # (L, H, A, ppl, MNLI-m, MRPC, SST-2) 5회 재시작 평균 dev
    (3, 768, 12, 5.84, 77.9, 79.8, 88.4), (6, 768, 3, 5.24, 80.6, 82.2, 90.7), (6, 768, 12, 4.68, 81.9, 84.8, 91.3),
    (12, 768, 12, 3.99, 84.4, 86.7, 92.9), (12, 1024, 16, 3.54, 85.7, 86.9, 93.3), (24, 1024, 16, 3.23, 86.6, 87.8, 93.7)]
t6 = []
for r0, r1 in zip(T6[:-1], T6[1:]):
    row = {"from": r0[:3], "to": r1[:3]}
    for j, t in ((4, "MNLI-m"), (5, "MRPC"), (6, "SST-2")):
        row[t] = z_unpaired(r1[j], r0[j], N_DEV[t])
    t6.append(row)
R["table6_adjacent"] = t6
R["table6_base_to_large"] = {t: z_unpaired(T6[5][j], T6[3][j], N_DEV[t]) for j, t in ((4, "MNLI-m"), (5, "MRPC"), (6, "SST-2"))}
R["table6_ppl_vs_mnli_corr"] = round(float(np.corrcoef([r[3] for r in T6], [r[4] for r in T6])[0, 1]), 4)
R["table6_all_monotone_increasing"] = {t: all(T6[i + 1][j] > T6[i][j] for i in range(5)) for j, t in ((4, "MNLI-m"), (5, "MRPC"), (6, "SST-2"))}

T8 = {"80/10/10 (BERT)": 84.2, "100/0/0": 84.3, "80/0/20": 84.1, "80/20/0": 84.4, "0/20/80": 83.7, "0/0/100": 83.6}
R["table8_mnli_vs_bert"] = {k: z_unpaired(v, 84.2, N_DEV["MNLI-m"]) for k, v in T8.items() if k != "80/10/10 (BERT)"}

# ============================================================ 4. 파라미터, FLOPs
def hf_meta_count(cfg_name):
    try:
        from transformers import BertConfig, BertForPreTraining, BertModel
        path = HERE / "hf_configs" / f"{cfg_name}.json"
        if not path.exists():
            return None
        cfg = BertConfig.from_json_file(str(path))
        with torch.device("meta"):
            a, b = BertForPreTraining(cfg), BertModel(cfg)
        n = lambda m: sum(p.numel() for p in m.parameters())
        return {"BertForPreTraining": n(a), "BertModel": n(b)}
    except Exception as e:  # transformers가 없으면 건너뜀
        return {"skipped": repr(e)[:80]}


par = {}
for name, c in (("base", M.BASE), ("large", M.LARGE)):
    par[name] = {"full(heads, tied)": M.count_params(c), "BertModel(no heads)": M.count_params(c, heads=False)["total"],
                 "untied decoder": M.count_params(c, tie=False)["total"],
                 "paper vocab 30000": M.count_params(M.BertConfig(30000, c.hidden, c.layers, c.heads, c.ffn))["total"],
                 "paper claims": 110e6 if name == "base" else 340e6, "hf_meta": hf_meta_count(name)}
    par[name]["ratio_full_to_paper"] = round(par[name]["full(heads, tied)"]["total"] / par[name]["paper claims"], 4)
    par[name]["non_embedding(encoder)"] = par[name]["full(heads, tied)"]["encoder"]
    par[name]["fp32_params_GB"] = round(4 * par[name]["full(heads, tied)"]["total"] / 1e9, 3)
    par[name]["fp32_adam_training_state_GB(16B/param)"] = round(16 * par[name]["full(heads, tied)"]["total"] / 1e9, 2)
R["params"] = par

fl = {}
for name, c in (("base", M.BASE), ("large", M.LARGE)):
    fl[name] = {}
    for n in (128, 512):
        f = M.flops_forward_per_token(c, n)
        fl[name][f"n={n}"] = {**f, "attention_share_of_encoder": round(f["attention"] / f["encoder"], 4),
                              "encoder_per_sequence_GFLOPs": round(f["encoder"] * n / 1e9, 2)}
    f128 = M.flops_forward_per_token(c, 128)
    fl[name]["mlm_head_vs_encoder_per_token(n=128)"] = round(f128["mlm_per_masked_token"] / f128["encoder"], 4)
R["flops_forward"] = fl

tok_mixed, tok_512 = M.pretrain_tokens(), M.pretrain_tokens(short_frac=0.0)
train = {}
for name, c in (("base", M.BASE), ("large", M.LARGE)):
    def per_tok(n):
        f = M.flops_forward_per_token(c, n)
        return f["encoder"] + 0.15 * f["mlm_per_masked_token"] + f["pooler_per_sequence"] / n   # 순전파, 토큰당
    total = 3 * 256 * 1_000_000 * (0.9 * 128 * per_tok(128) + 0.1 * 512 * per_tok(512))        # 순전파 + 역전파 = 3x
    N = M.count_params(c)["total"]
    train[name] = {"train_FLOPs_matmul_only": total, "PFLOP_days": round(total / 1e15 / 86400, 1),
                   "6*N*D (all params, D = mixed tokens)": 6 * N * tok_mixed,
                   "ratio_ours_to_6ND": round(total / (6 * N * tok_mixed), 3)}

# 가정: TPU v2 칩 1개의 최대 성능 45 TFLOPS(외부 수치, 이 논문에는 없음). 칩 수는 부록 A.2(16칩, 64칩), 학습 시간은 4일.
PEAK = 45e12
for name, chips in (("base", 16), ("large", 64)):
    train[name]["implied_MFU_if_TPUv2_45TFLOPS_and_4days"] = round(train[name]["train_FLOPs_matmul_only"] / (chips * PEAK * 4 * 86400), 3)

# 5.2절: "Vaswani의 가장 큰 Transformer (L=6, H=1024, A=16)는 인코더 100M 파라미터"
Hh, Ff = 1024, 4096
enc_layer = 4 * (Hh * Hh + Hh) + 2 * Hh + (Hh * Ff + Ff) + (Ff * Hh + Hh) + 2 * Hh
dec_layer = enc_layer + 4 * (Hh * Hh + Hh) + 2 * Hh
R["vaswani_big_L6_H1024"] = {"encoder_6_layers": 6 * enc_layer, "decoder_6_layers(+cross attention)": 6 * dec_layer, "paper_says_encoder": 100e6}
R["pretrain_flops"] = train
R["pretrain_tokens"] = {"mixed_128_512 (appendix A.2)": tok_mixed, "all_512 (paper's 128,000 tokens/batch)": tok_512,
                        "words_in_corpus": 3.3e9, "epochs_if_all_512": round(tok_512 / 3.3e9, 1),
                        "epochs_mixed_by_tokens/words (WordPiece > words, so epochs are lower)": round(tok_mixed / 3.3e9, 1)}

# ============================================================ 5. 마스킹, 어텐션 마스크
g = torch.Generator().manual_seed(0)
V = M.BASE.vocab
ids = torch.randint(999, V, (2000, 500), generator=g)
special = torch.zeros_like(ids, dtype=torch.bool)
special[:, 0] = special[:, -1] = True
inp, lab = M.mask_tokens_bernoulli(ids, special, V, 103, g)
sel = lab != -100
nsel = sel.sum().item()
vis = (inp != 103) & ~special
R["masking_empirical_V30522"] = {
    "positions": int((~special).sum()), "selected_frac": round(nsel / (~special).sum().item(), 5),
    "among_selected: MASK": round(((inp == 103) & sel).sum().item() / nsel, 4),
    "among_selected: random(!= original)": round((sel & (inp != 103) & (inp != ids)).sum().item() / nsel, 4),
    "among_selected: unchanged": round((sel & (inp == ids)).sum().item() / nsel, 4),
    "P(selected | input != MASK) empirical": round((sel & vis).sum().item() / vis.sum().item(), 4),
    "closed form": M.masking_closed_form(0.15, V)}
rng = random.Random(0)
toks = [1] + list(range(1000, 1126)) + [2]
cnt = [sum(l != -100 for l in M.mask_tokens_official(toks, {0, 1, 2}, V, 103, rng)[1]) for _ in range(2000)]
bern = (torch.rand(2000, 126, generator=g) < 0.15).sum(1).float()
R["masking_count_len128"] = {"official mean": float(np.mean(cnt)), "official sd": float(np.std(cnt)),
                             "bernoulli mean": round(bern.mean().item(), 2), "bernoulli sd": round(bern.std().item(), 2)}

model = M.BertForPreTraining(M.BertConfig(300, 64, 2, 4, 256, 64), seed=1).eval()
S = 12
x = torch.randint(4, 300, (1, S), generator=g)
x[0, 0] = 1
seg, pad = torch.zeros(1, S, dtype=torch.long), torch.ones(1, S, dtype=torch.long)
dep = {}
for mode in ("bidirectional", "causal"):
    D = np.zeros((S, S))
    with torch.no_grad():
        base_h = model.encode(x, seg, pad, causal=(mode == "causal"))[0]
        for j in range(S):
            y = x.clone()
            y[0, j] = 4 + (y[0, j].item() - 3) % 296
            D[:, j] = (model.encode(y, seg, pad, causal=(mode == "causal"))[0] - base_h).abs().amax(-1).numpy()
    dep[mode] = {"frac_pairs_(i,j)_changed": round(float((D > 1e-6).mean()), 3), "upper_triangle_changed(j>i)": round(float((np.triu(D, 1) > 1e-6).sum() / (S * (S - 1) / 2)), 3)}
R["token_dependence_S12"] = dep
mm = M.BertForPreTraining(M.BertConfig(1000, 128, 2, 4, 512, 128), seed=2)
ids2 = torch.randint(4, 1000, (4, 64), generator=g)
lab2 = torch.where(torch.rand(ids2.shape, generator=g) < 0.15, ids2, torch.tensor(-100))
o = mm(ids2, torch.zeros_like(ids2), torch.ones_like(ids2), mlm_labels=lab2, nsp_labels=torch.tensor([0, 1, 0, 1]))
R["init_loss"] = {"mlm": round(o["mlm_loss"].item(), 4), "ln(V)": round(math.log(1000), 4), "nsp": round(o["nsp_loss"].item(), 4), "ln2": round(math.log(2), 4)}

(HERE / "results.json").write_text(json.dumps(R, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
print(json.dumps({k: R[k] for k in ("glue_avg_match_rounded", "claimed_vs_computed_differences", "params", "pretrain_tokens", "masking_count_len128", "init_loss")},
                 indent=1, ensure_ascii=False, default=float)[:6000])
