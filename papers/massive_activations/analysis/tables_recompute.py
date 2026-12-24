"""Massive Activations in LLMs (arXiv:2402.17762) 표·식 재계산 (결정적, 난수 없음, 1초 미만).

논문과 공식 코드가 모델 출력을 공개하지 않으므로 논문 인쇄 표와 공식 저장소의 상수만 쓴다.
모든 입력 상수에는 출처(표·절·코드 파일)를 주석으로 단다.

실행: OMP_NUM_THREADS=1 python3 -I analysis/tables_recompute.py  -> analysis/tables_recompute_results.json
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

OUT = Path(__file__).resolve().parent / "tables_recompute_results.json"
R = {}


def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


# ---------------------------------------------------------------- 1. 표 1: "massive" 기준과 굵은 글씨
# 표 1(논문 3쪽). 굵은 글씨는 PDF 쪽 이미지를 눈으로 읽은 것(텍스트 추출에는 굵기가 없음).
T1 = {
    "LLaMA2-7B": dict(top=[2622.0, 1547.0, 802.0, 477.3, 156.9, 45.7], names=["top1", "top2", "top3", "top4", "top5", "top10"], median=0.2, bold=[1, 1, 1, 1, 0, 0]),
    "LLaMA2-13B": dict(top=[1264.0, 781.0, 51.0, 50.5, 47.1, 43.5], names=["top1", "top2", "top3", "top4", "top5", "top10"], median=0.4, bold=[1, 1, 0, 0, 0, 0]),
    "Mixtral-8x7B": dict(top=[7100.0, 5296.0, 1014.5, 467.8, 302.8, 182.8], names=["top1", "top2", "top3", "top4", "top5", "top10"], median=0.3, bold=[1, 1, 1, 1, 1, 0]),
}
t1 = {}
for m, d in T1.items():
    rows = []
    for nm, v, b in zip(d["names"], d["top"], d["bold"]):
        ratio = v / d["median"]
        # 중앙값이 소수 첫째 자리로 반올림되어 있으므로 [median-0.05, median+0.05] 범위의 비
        lo, hi = v / (d["median"] + 0.05), v / (d["median"] - 0.05)
        rows.append(dict(cell=nm, value=v, ratio_to_median=round(ratio, 1), ratio_range=[round(lo, 0), round(hi, 0)],
                         gt100=v > 100, ratio_ge_1000=ratio >= 1000, bold_in_paper=bool(b)))
    t1[m] = rows
R["table1_massive_criterion"] = t1
# 본문 3쪽 정의: 크기 > 100 이고 중앙값의 약 1,000배 이상. 굵은 글씨와 (>100 and ratio>=1000)이 어긋나는 칸
mism = []
for m, rows in t1.items():
    for r in rows:
        rule = r["gt100"] and r["ratio_ge_1000"]
        if rule != r["bold_in_paper"]:
            mism.append(dict(model=m, **{k: r[k] for k in ("cell", "value", "ratio_to_median", "ratio_range", "bold_in_paper")}, rule_gt100_and_ratio_ge_1000=rule))
R["table1_bold_vs_strict_rule_mismatch"] = mism
# 가장 큰 활성 대 중앙값 (본문 "약 10,000배", "4 orders")
R["table1_top1_over_median"] = {m: round(d["top"][0] / d["median"], 0) for m, d in T1.items()}
# 활성 개수 비율 (서론 "수천만 개 중 10개 미만"): LLaMA2-7B 은닉 상태 하나 = 시퀀스 4,096 x 4,096 차원
n_act = 4096 * 4096
R["massive_count_fraction_llama2_7b_4096tok"] = dict(total_activations=n_act, max_massive=4, fraction=4 / n_act)

# ---------------------------------------------------------------- 2. 표 2: 변동계수
T2 = {  # (mean, sd) 표 2. 캡션은 "variance", 본문 253쪽은 "standard deviation"
    "LLaMA2-7B": {"top1": (2556.8, 141.0), "top2": (-1507.0, 83.0), "top1pct": (-0.14, 0.6), "top10pct": (0.0, 0.5), "median": (0.2, 0.3)},
    "LLaMA2-13B": {"top1": (-1277.5, 14.6), "top2": (-787.8, 8.0), "top1pct": (0.9, 0.7), "top10pct": (-0.3, 0.8), "median": (-0.3, 0.6)},
}
t2 = {}
for m, d in T2.items():
    t2[m] = {}
    for k, (mu, sd) in d.items():
        cv = abs(sd / mu) if mu != 0 else None
        t2[m][k] = dict(mean=mu, sd=sd, cv_if_sd=None if cv is None else round(cv, 4),
                        cv_if_variance=None if mu == 0 else round(math.sqrt(sd) / abs(mu), 4))
R["table2_cv"] = t2

# ---------------------------------------------------------------- 3. 공식 코드의 평균 대체 상수 대 표 2, 시작 토큰 대 구분자 토큰
# repo/lib/hook.py (커밋 6521c05): llama2_7b 와 llama2_13b 에 하드코딩된 "mean" 상수
HOOK = {
    "llama2_7b": dict(delim={"2533": 2546.8, "1415": -1502.0}, start={"2533": 767.6, "1415": -458.55}),
    "llama2_13b": dict(start={"4743": -1223.5, "2100": -717.95}),
}
h = {}
d7 = HOOK["llama2_7b"]
h["llama2_7b_delim_vs_table2"] = dict(
    feat2533_hook=2546.8, table2_top1=2556.8, diff=2556.8 - 2546.8, z=round((2556.8 - 2546.8) / 141.0, 3),
    feat1415_hook=-1502.0, table2_top2=-1507.0, diff2=-1507.0 + 1502.0, z2=round((-1507.0 + 1502.0) / 83.0, 3))
h["llama2_7b_start_over_delim_ratio"] = dict(
    feat2533=round(d7["delim"]["2533"] / d7["start"]["2533"], 3), feat1415=round(d7["delim"]["1415"] / d7["start"]["1415"], 3))
# 두 토큰의 (2533,1415) 부분 벡터 방향의 코사인
a = np.array([d7["delim"]["2533"], d7["delim"]["1415"]])
b = np.array([d7["start"]["2533"], d7["start"]["1415"]])
h["llama2_7b_cosine_start_vs_delim"] = round(float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))), 5)
# Table 1(LLaMA2-7B)의 상위 4개 값과의 대응: 2622,1547(구분자) / 802,477.3(시작)
h["llama2_7b_table1_top4_vs_hook"] = dict(table1_top1_to_4=[2622.0, 1547.0, 802.0, 477.3],
                                           hook_abs=[2546.8, 1502.0, 767.6, 458.55],
                                           rel_diff=[round(1 - x / y, 4) for x, y in zip([2546.8, 1502.0, 767.6, 458.55], [2622.0, 1547.0, 802.0, 477.3])])
h["llama2_13b"] = dict(hook_4743=-1223.5, table2_top1=-1277.5, sd=14.6, z=round((-1277.5 + 1223.5) / 14.6, 2),
                       hook_2100=-717.95, table2_top2=-787.8, sd2=8.0, z2=round((-787.8 + 717.95) / 8.0, 2),
                       rel_diff=[round(1 - 1223.5 / 1277.5, 4), round(1 - 717.95 / 787.8, 4)])
R["hook_constants_vs_tables"] = h

# ---------------------------------------------------------------- 4. RMSNorm: 거대 활성이 정규화 뒤 두 좌표로 몰린다 (부록 B.2, 식 5)
d_model = 4096
rms_rows = {}
for name, vec in {"delimiter_token": (2546.8, -1502.0), "start_token": (767.6, -458.55)}.items():
    # 나머지 4094 좌표는 크기 중앙값 0.2 ~ 평균제곱 0.3^2 인 보통 값이라고 가정(고정 상수; 표본 추출 아님)
    rest_sq = (d_model - 2) * 0.3 ** 2
    rms = math.sqrt((vec[0] ** 2 + vec[1] ** 2 + rest_sq) / d_model)
    n1, n2 = vec[0] / rms, vec[1] / rms
    rms_rows[name] = dict(rms=round(rms, 2), normalized=[round(n1, 2), round(n2, 2)], energy_share_of_two=round((n1 ** 2 + n2 ** 2) / d_model, 5),
                          rest_normalized=round(0.3 / rms, 4), max_possible_single_coord=math.sqrt(d_model))
R["rmsnorm_concentration"] = rms_rows


# 정규화 뒤 값의 민감도: 두 거대 좌표 (a,b) 중 a 만 상대 ε 변하면 n_a = sqrt(d) a/sqrt(a^2+b^2) 의 상대 변화는 ε b^2/(a^2+b^2), n_b 의 상대 변화는 -ε a^2/(a^2+b^2)
a_, b_ = 2546.8, 1502.0
sens_a = b_ ** 2 / (a_ ** 2 + b_ ** 2)
sens_b = a_ ** 2 / (a_ ** 2 + b_ ** 2)
R["rmsnorm_sensitivity"] = dict(
    note="구분자 토큰의 거대 좌표 하나만 상대 ε 변할 때 정규화 뒤 두 좌표의 상대 변화 계수. 두 좌표가 같은 비율로 변하면(크기만 변하면) 정규화 뒤 두 값은 그대로(나머지 좌표 항 제외)",
    coef_n_a=round(sens_a, 3), coef_n_b=round(-sens_b, 3),
    at_cv_5_51pct=dict(n_a_pct=round(5.51 * sens_a, 2), n_b_pct=round(-5.51 * sens_b, 2)),
    scale_both_by_3_3=dict(n_a=round(math.sqrt(d_model) * a_ / math.hypot(a_, b_), 2), n_b=round(math.sqrt(d_model) * -b_ / math.hypot(a_, b_), 2),
                           note="크기를 3.3배 줄이거나 늘려도 정규화 뒤 두 값은 같고, 나머지 좌표(중앙값 0.2)가 정규화 뒤 차지하는 몫만 3.3배 달라진다"))

# ---------------------------------------------------------------- 5. 식 3: 명시적 k', v' 편향 attention과 softmax-off-by-one (식 6) — 고정 작은 배열 항등식
rng = np.random.RandomState(0)  # 난수 표본이 아니라 고정된 작은 배열을 만들기 위한 시드
T, dk = 5, 4
q = rng.randn(T, dk); K = rng.randn(T, dk); V = rng.randn(T, dk)
kp = rng.randn(1, dk); vp = rng.randn(1, dk)
mask = np.tril(np.ones((T, T), bool))


def softmax(x):
    x = x - x.max(-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(-1, keepdims=True)


# 식 3: Attention(Q,K,V;k',v') = softmax([q k'^T ; q K^T]/sqrt(d)) [v' ; V]
s_all = np.concatenate([(q @ kp.T), (q @ K.T)], 1) / math.sqrt(dk)
m_all = np.concatenate([np.ones((T, 1), bool), mask], 1)
s_all = np.where(m_all, s_all, -np.inf)
out_bias = softmax(s_all) @ np.concatenate([vp, V], 0)
# 같은 값을 분해식으로: o = (e^{s0} v' + Z o_std) / (e^{s0} + Z)
s_std = np.where(mask, (q @ K.T) / math.sqrt(dk), -np.inf)
o_std = softmax(s_std) @ V
s0 = (q @ kp.T)[:, 0] / math.sqrt(dk)
Z = np.exp(np.where(mask, (q @ K.T) / math.sqrt(dk), -np.inf)).sum(1)
decomp = (np.exp(s0)[:, None] * vp + Z[:, None] * o_std) / (np.exp(s0) + Z)[:, None]
R["eq3_decomposition_max_abs_err"] = float(np.abs(out_bias - decomp).max())
# k'=v'=0: softmax-off-by-one  o = Z/(1+Z) o_std (식 6)
s_off = np.concatenate([np.zeros((T, 1)), np.where(mask, (q @ K.T) / math.sqrt(dk), -np.inf)], 1)
out_off = softmax(s_off) @ np.concatenate([np.zeros((1, dk)), V], 0)
R["eq6_off_by_one_max_abs_err"] = float(np.abs(out_off - (Z / (1 + Z))[:, None] * o_std).max())
# 이 식에서 k',v'가 하는 일: 행마다 가중치 p0 = e^{s0}/(e^{s0}+Z) 를 상수 벡터 v' 쪽에 준다 (=입력과 무관한 가산 항)
p0 = np.exp(s0) / (np.exp(s0) + Z)
R["eq3_bias_weight_p0_per_query"] = [round(float(x), 4) for x in p0]

# ---------------------------------------------------------------- 6. 표 3: 평가 표본과 검정력
# 논문은 제로샷 평가 도구, 분할, 지표(acc 또는 acc_norm), 문항 수를 적지 않았다. 아래 문항 수는 이 5개 과제의 표준 분할
# (lm-evaluation-harness 기본: BoolQ val, PIQA val, WinoGrande val, ARC-Easy test, ARC-Challenge test)을 가정한 값이고
# 논문에서 확인한 값이 아니다.
N_TASK = {"BoolQ": 3270, "PIQA": 1838, "WinoGrande": 1267, "ARC-Easy": 2376, "ARC-Challenge": 1172}
CHANCE = {"BoolQ": 0.5, "PIQA": 0.5, "WinoGrande": 0.5, "ARC-Easy": 0.25, "ARC-Challenge": 0.25}
ns = np.array(list(N_TASK.values()), float)
chance_mean = float(np.mean(list(CHANCE.values())))
T3 = {"LLaMA2-7B": dict(orig=68.95, zero=36.75, mean=68.94), "LLaMA2-13B": dict(orig=71.94, zero=37.50, mean=71.92)}
t3 = {}
for m, d in T3.items():
    p = d["orig"] / 100
    se_unpaired_mean5 = math.sqrt(np.sum(p * (1 - p) / ns)) / 5  # 모든 과제 정확도를 평균과 같다고 근사
    se_upper_mean5 = math.sqrt(np.sum(0.25 / ns)) / 5            # p=0.5 상한
    row = dict(orig=d["orig"], zero=d["zero"], mean=d["mean"],
               delta_zero_pp=round(d["zero"] - d["orig"], 2), delta_mean_pp=round(d["mean"] - d["orig"], 2),
               chance_mean_pp=round(chance_mean * 100, 2),
               zero_minus_chance_pp=round(d["zero"] - chance_mean * 100, 2),
               se_unpaired_mean5_pp=round(se_unpaired_mean5 * 100, 3), se_unpaired_mean5_upper_pp=round(se_upper_mean5 * 100, 3),
               z_zero_unpaired=round((d["orig"] - d["zero"]) / (se_unpaired_mean5 * 100 * math.sqrt(2)), 1),
               zero_below_chance_z=round((chance_mean * 100 - d["zero"]) / (se_unpaired_mean5 * 100), 1))
    # 짝지은 차이의 95% 반폭: 불일치 쌍 비율 d_rate 를 가정 (모르는 값이므로 격자로 보고)
    pm = {}
    for dr in (0.0025, 0.005, 0.01, 0.02, 0.05):
        se_diff = math.sqrt(np.sum(dr / ns)) / 5
        pm[f"discord_{dr * 100:g}%"] = round(1.959964 * se_diff * 100, 3)
    row["paired_halfwidth_pp_mean5_by_discordance"] = pm
    t3[m] = row
R["table3_zero_shot"] = t3
R["table3_assumed_task_sizes"] = N_TASK
# 평균 대체의 변화 -0.01 / -0.02 pp 가 합계(5과제 합)로 몇 문항에 해당하나: 반올림 [-0.015,-0.005]
R["table3_mean_replace_item_equivalent"] = dict(
    note="평균 5과제 정확도 변화 0.01pp = 5과제 정확도 합 0.05pp. 가장 작은 과제(ARC-Challenge, 1,172문항)에 전부 몰리면 약 0.6문항, 가장 큰 과제(BoolQ, 3,270문항)면 약 1.6문항",
    arc_c_items=round(0.0005 * 1172, 2), boolq_items=round(0.0005 * 3270, 2))
# 퍼플렉시티: 반올림 해상도와 상대 변화
ppl = {"LLaMA2-7B": {"WikiText": (5.47, 5.47), "C4": (7.85, 7.86), "PG-19": (8.57, 8.59)},
       "LLaMA2-13B": {"WikiText": (4.88, 4.88), "C4": (7.22, 7.22), "PG-19": (7.16, 7.16)}}
pp = {}
for m, d in ppl.items():
    pp[m] = {}
    for ds, (o, mn) in d.items():
        pp[m][ds] = dict(orig=o, mean=mn, rel_change_pct=round((mn / o - 1) * 100, 3), rounding_rel_halfwidth_pct=round(0.005 / o * 100, 3),
                         nll_change_nats=round(math.log(mn / o), 5))
R["table3_ppl_mean_replace"] = pp
# 제로: 13B 의 퍼플렉시티 5729 는 평균 NLL ln(5729)=8.65 nats. LLaMA2-7B 의 inf 는 float32 exp 가 넘치는 평균 NLL > 88.72 nats 이거나 로짓 inf
R["table3_zero_ppl_as_nll"] = dict(llama2_13b_wikitext_nll=round(math.log(5729), 3), llama2_13b_c4_nll=round(math.log(5526), 3), llama2_13b_pg19_nll=round(math.log(4759), 3),
                                   uniform_over_32000_vocab_nll=round(math.log(32000), 3), float32_exp_overflow_nll=round(math.log(np.finfo(np.float32).max), 3))

# ---------------------------------------------------------------- 7. 표 4, 5, 6: ImageNet 정확도 (검증 50,000장 가정)
N_IN = 50000  # 논문에 문항 수가 없고 ImageNet-1k 검증 표준 크기를 가정. 공식 코드 main_vit.py 의 기본 경로가 .../val
vit = {}
for name, accs in {"table4_clip_vitl_zero_shot": dict(orig=75.5, zero=59.8, mean=75.5)}.items():
    vit[name] = {k: dict(acc=v, wilson95=[round(x * 100, 2) for x in wilson(round(v / 100 * N_IN), N_IN)]) for k, v in accs.items()}
    vit[name]["delta_zero_pp"] = round(accs["zero"] - accs["orig"], 1)
    se = math.sqrt(0.755 * 0.245 / N_IN) * 100
    vit[name]["z_zero_unpaired"] = round((accs["orig"] - accs["zero"]) / (se * math.sqrt(2)), 1)
t5 = {"ViT-S": (81.9, 81.7), "ViT-B": (84.8, 85.0), "ViT-L": (86.3, 86.2), "ViT-G": (87.0, 87.0)}
t6 = {"ViT-B": (82.6, 82.6), "ViT-L": (85.5, 85.5), "ViT-H": (86.7, 86.7)}
rows5 = {}
for k, (o, f) in {**{"dinov2reg_" + a: b for a, b in t5.items()}, **{"mae_" + a: b for a, b in t6.items()}}.items():
    p = o / 100
    se_un = math.sqrt(p * (1 - p) / N_IN) * 100
    pm = {f"discord_{dr * 100:g}%": round(1.959964 * math.sqrt(dr / N_IN) * 100, 3) for dr in (0.005, 0.01, 0.02, 0.05)}
    rows5[k] = dict(original=o, fix_reg_mean=f, delta_pp=round(f - o, 2), se_single_pp=round(se_un, 3), paired_halfwidth_pp=pm)
vit["table5_6_register_fix"] = rows5
vit["table5_delta_signs"] = [round(f - o, 2) for o, f in t5.values()]
vit["table5_mean_delta_pp"] = round(float(np.mean([f - o for o, f in t5.values()])), 3)
R["vit_tables"] = vit

# ---------------------------------------------------------------- 8. GPT-2 학습 설정 산술 (그림 9, 10, 부록 B.4 대 공식 config)
tokens_per_iter = 12 * 1024 * 40  # config/train_gpt2_*.py: batch 12 x block 1024 x grad_accum 5*8, train.py 가 GPU 수로 나눠도 총량 불변
iters = 50000
lr_peak, lr_min, warm, decay = 6e-4, 6e-5, 2000, 600000  # train.py 기본값과 config 의 max_iters=lr_decay_iters=600000


def lr_at(it):
    if it < warm:
        return lr_peak * it / warm
    if it > decay:
        return lr_min
    r = (it - warm) / (decay - warm)
    return lr_min + 0.5 * (1 + math.cos(math.pi * r)) * (lr_peak - lr_min)


R["gpt2_training_arithmetic"] = dict(
    tokens_per_iter=tokens_per_iter, tokens_at_50k_iters=tokens_per_iter * iters, paper_says_tokens=2e9,
    ratio_config_over_paper=round(tokens_per_iter * iters / 2e9, 1),
    tokens_per_iter_implied_by_paper=2e9 / iters,
    one_micro_batch_x5_accum_tokens=12 * 1024 * 5, tokens_at_50k_if_accum5=12 * 1024 * 5 * iters,
    lr_at_50k=lr_at(iters), lr_fraction_of_peak=round(lr_at(iters) / lr_peak, 4), scheduled_total_iters=decay,
    fraction_of_schedule_run=round(iters / decay, 4))
R["gpt2_val_metric"] = dict(reported=3.04, as_loss_ppl=round(math.exp(3.04), 2), as_ppl_loss=round(math.log(3.04), 3),
                            note="repo/gpt-2/test.py 와 train.py 는 val loss(교차 엔트로피, nats)를 출력한다. 3.04가 loss이면 ppl 은 약 20.9")
# 평가 토큰 수: eval_iters=500 x batch 8 x 1024 (config/eval_gpt2_*.py)
R["gpt2_eval_tokens"] = 500 * 8 * 1024

# ---------------------------------------------------------------- 9. 그림 10에서 눈금으로 읽은 값 (어림, +-10%)
R["figure10_eyeball_top_magnitudes"] = dict(
    note="그림 10(논문 10쪽)의 축에서 눈으로 읽은 어림값. 정확한 수치는 논문에 없다",
    default=dict(top1_layers5_10=950, top2=380, top3=300),
    sink_token=dict(top1=2200, top2=1900, top3=420),
    attn_bias_layer12=dict(top1=210, top2=200, top3=195),
    paper_threshold_abs=100,
    attn_bias_layer12_over_threshold=True)

OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
print("wrote", OUT)
print(json.dumps({k: R[k] for k in ("table1_bold_vs_strict_rule_mismatch", "hook_constants_vs_tables", "rmsnorm_concentration", "eq3_decomposition_max_abs_err", "eq6_off_by_one_max_abs_err", "gpt2_training_arithmetic")}, indent=1, ensure_ascii=False))
