"""Janus(arXiv:2410.13848) 인쇄된 표 값 재계산과 통계 점검. 표준 라이브러리만 쓴다(1초 이내).

논문 PDF(v1, 유일한 판)의 표 2–5와 본문, 공식 코드 설정(HF config.json, 2 KB), GenEval 프롬프트 메타데이터(공개 jsonl)에서
손으로 옮긴 값이다. 모델 추론·학습·API는 없다. 벤치마크 문항 수는 논문이 적지 않아 공개 표준 분할 크기를 가정했다(NS 딕셔너리).

실행: python3 -I analysis/recompute.py  -> analysis/recompute_results.json
"""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
out = {}


def wilson(p, n, z=1.96):
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def phi(z):  # 표준정규 누적
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def p2(z):  # 양측 p
    return 2 * (1 - phi(abs(z)))


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj = [0.0] * len(ps)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


# ---------------------------------------------------------------- 1. GenEval 표 3의 Overall 재계산
# 열: single, two, counting, colors, position, color_attr, 인쇄된 overall
T3 = {
    "LlamaGen": (0.71, 0.34, 0.21, 0.58, 0.07, 0.04, 0.32),
    "LDM": (0.92, 0.29, 0.23, 0.70, 0.02, 0.05, 0.37),
    "SDv1.5": (0.97, 0.38, 0.35, 0.76, 0.04, 0.06, 0.43),
    "PixArt-a": (0.98, 0.50, 0.44, 0.80, 0.08, 0.07, 0.48),
    "SDv2.1": (0.98, 0.51, 0.44, 0.85, 0.07, 0.17, 0.50),
    "DALL-E 2": (0.94, 0.66, 0.49, 0.77, 0.10, 0.19, 0.52),
    "Emu3-Gen": (0.98, 0.71, 0.34, 0.81, 0.17, 0.21, 0.54),
    "SDXL": (0.98, 0.74, 0.39, 0.85, 0.15, 0.23, 0.55),
    "SEED-X": (0.97, 0.58, 0.26, 0.80, 0.19, 0.14, 0.49),
    "Show-o": (0.95, 0.52, 0.49, 0.82, 0.11, 0.28, 0.53),
    "LWM": (0.93, 0.41, 0.46, 0.79, 0.09, 0.15, 0.47),
    "Janus": (0.97, 0.68, 0.30, 0.84, 0.46, 0.42, 0.61),
}
rows = {}
for k, v in T3.items():
    m = sum(v[:6]) / 6
    rows[k] = {"mean6": round(m, 4), "printed": v[6], "diff": round(m - v[6], 4)}
out["geneval_overall_recompute"] = rows

# GenEval 프롬프트 수(공개 evaluation_metadata.jsonl 553줄의 tag별 개수)와 군집 표준오차
NPROMPT = {"single": 80, "two": 99, "counting": 80, "colors": 94, "position": 100, "color_attr": 100}
ks = list(NPROMPT)


def geneval_se(vals, unit):
    # unit=prompt: 프롬프트를 독립 베르누이로 보는 상한, unit=image: 프롬프트당 이미지 4장이 독립이라는 하한
    var = 0.0
    for k, p in zip(ks, vals[:6]):
        n = NPROMPT[k] * (4 if unit == "image" else 1)
        var += p * (1 - p) / n
    return math.sqrt(var) / 6


ge = {}
for name in ("Show-o", "SDXL", "DALL-E 2", "Emu3-Gen", "SEED-X", "LWM"):
    for unit in ("prompt", "image"):
        sj = geneval_se(T3["Janus"], unit)
        so = geneval_se(T3[name], unit)
        d = sum(T3["Janus"][:6]) / 6 - sum(T3[name][:6]) / 6
        z = d / math.sqrt(sj ** 2 + so ** 2)
        ge[f"Janus_vs_{name}_{unit}"] = {"diff": round(d, 4), "se": round(math.sqrt(sj ** 2 + so ** 2), 4), "z": round(z, 2)}
out["geneval_cluster_z"] = ge
# 하위 항목별 비교(프롬프트를 독립 베르누이로 보는 보수적 z)
catz = {}
for cat_i, cat in enumerate(ks):
    for name in ("Show-o", "SDXL"):
        pj, po = T3["Janus"][cat_i], T3[name][cat_i]
        n = NPROMPT[cat]
        se = math.sqrt(pj * (1 - pj) / n + po * (1 - po) / n)
        catz[f"{cat}_Janus_vs_{name}"] = {"diff": round(pj - po, 2), "se": round(se, 3), "z": round((pj - po) / se, 2)}
out["geneval_category_z_prompt_level"] = catz
out["geneval_cat_n"] = NPROMPT

# ---------------------------------------------------------------- 2. 본문 비율 주장
out["text_claims"] = {
    "MME_P_Showo_to_Janus": {"from": 948.4, "to": 1338.0, "rel_pct": round((1338.0 / 948.4 - 1) * 100, 1), "paper": "41%"},
    "GQA_Showo_to_Janus": {"from": 48.7, "to": 59.1, "rel_pct": round((59.1 / 48.7 - 1) * 100, 1), "abs_pts": round(59.1 - 48.7, 1), "paper": "30% (48.7 -> 59.1)"},
    "VQAv2_Showo_to_Janus": {"from": 59.3, "to": 77.3, "rel_pct": round((77.3 / 59.3 - 1) * 100, 1)},
    "MME_P_vs_Showo512_PRO_table": {"from": 1097.2, "to": 1338.0, "rel_pct": round((1338.0 / 1097.2 - 1) * 100, 1)},
    "GQA_vs_Showo512_PRO_table": {"from": 58.0, "to": 59.1, "abs_pts": round(59.1 - 58.0, 1)},
}

# ---------------------------------------------------------------- 3. 파라미터 산술 (HF config.json)
d, L, ff, V, H = 2048, 24, 5632, 102400, 16
attn = 4 * d * d  # q,k,v,o 무편향(kv 헤드 16 = MHA)
mlp = 3 * d * ff  # gate, up, down
layer = attn + mlp + 2 * d
body = L * layer + d
emb = V * d
llm_tied = body + emb
llm_untied = body + 2 * emb
siglip_layer = 4 * 1024 * 1024 + 4 * 1024 + 2 * 1024 * 4096 + 4096 + 1024 + 4 * 1024  # qkv+o, mlp, 2 LN
siglip = 24 * siglip_layer + 16 * 16 * 3 * 1024 + 1024 + 576 * 1024
und_adapt = 1024 * d + d + d * d + d
gen_adapt = 8 * d + d + d * d + d
gen_embed = 16384 * 8
gen_head = d * d + d + d * 16384 + 16384
out["params"] = {
    "llm_body_nonembedding": body,
    "llm_embedding": emb,
    "llm_total_tied": llm_tied,
    "llm_total_untied": llm_untied,
    "siglip_L16_384_trunk_no_head": siglip,
    "und_adaptor": und_adapt,
    "gen_adaptor": gen_adapt,
    "gen_embed_16384x8": gen_embed,
    "gen_head": gen_head,
    "vq16_decoder_encoder_note": "VQ-16(LlamaGen) 약 72M은 문헌 값이며 이 스크립트에서 계산하지 않음",
    "total_without_vq_untied": llm_untied + siglip + und_adapt + gen_adapt + gen_embed + gen_head,
    "total_without_vq_tied": llm_tied + siglip + und_adapt + gen_adapt + gen_embed + gen_head,
    "image_tokens_und": (384 // 16) ** 2,
    "image_tokens_gen": (384 // 16) ** 2,
}

# ---------------------------------------------------------------- 4. 학습 예산 산술 (표 1)
st = {
    1: dict(steps=10_000, bs=256, ratio=(1, 0, 1)),
    2: dict(steps=180_000, bs=512, ratio=(2, 3, 5)),
    3: dict(steps=24_000, bs=256, ratio=(7, 3, 10)),
}
budget = {}
tot = [0.0, 0.0, 0.0]
for s, c in st.items():
    n = c["steps"] * c["bs"]
    r = c["ratio"]
    parts = [n * x / sum(r) for x in r]
    budget[f"stage{s}"] = {"samples": n, "und": parts[0], "text": parts[1], "gen": parts[2]}
    for i in range(3):
        tot[i] += parts[i]
budget["total"] = {"und": tot[0], "text": tot[1], "gen": tot[2]}
imagenet_stage2 = 120_000 * 512 * 5 / 10  # 첫 120K 스텝은 ImageNet만 (본문 4.2절)
other_stage2 = 60_000 * 512 * 5 / 10
budget["imagenet_gen_samples_stage2"] = imagenet_stage2
budget["imagenet_epochs_stage2_at_1.2M"] = round(imagenet_stage2 / 1.2e6, 1)
budget["stage1_gen_epochs_imagenet_1.2M"] = round(budget["stage1"]["gen"] / 1.2e6, 2)
budget["stage1_und_epochs_sharegpt4v_1.25M"] = round(budget["stage1"]["und"] / 1.25e6, 2)
budget["open_domain_t2i_samples_stage2"] = other_stage2
budget["open_domain_t2i_samples_stage2_plus_3"] = other_stage2 + budget["stage3"]["gen"]
budget["pro_imagenet_step_share_stage2"] = round(120_000 / 180_000, 4)
gpu_h = 16 * 8 * 7 * 24
peak = 16 * 8 * 312e12 * 7 * 86400
tokens_ub = 180_000 * 512 * 4096
flops_ub = 6 * body * tokens_ub
budget["gpu_hours_a100"] = gpu_h
budget["cluster_peak_flops_bf16_312T"] = peak
budget["stage2_tokens_upper_bound_4096_full"] = tokens_ub
budget["stage2_6ND_flops_upper_bound"] = flops_ub
budget["mfu_lower_bound_stage2_only"] = round(flops_ub / peak, 3)
out["train_budget"] = budget

# ---------------------------------------------------------------- 5. 벤치마크 문항 수 가정과 표 2 대 LLaVA-v1.5 7B
NS = {"POPE": 9000, "MMB": 4329, "SEED": 14233, "MMMU": 900, "GQA": 12578, "MMVet": 218, "VQAv2": 107394}
NS_NOTE = {
    "POPE": "3 설정 x 3,000 (공개 분할)",
    "MMB": "MMBench-DEV-EN 4,329 가정(논문에 분할 명시 없음. TEST 6,666이면 SE가 더 작음)",
    "SEED": "SEED-Bench 이미지 14,233 가정",
    "MMMU": "validation 900",
    "GQA": "testdev-balanced 12,578",
    "MMVet": "218 문항, 문항 점수 SD 0.40 가정(GPT-4 판정 잡음은 제외)",
    "VQAv2": "test-dev 107,394 가정(논문은 test라 적음)",
}
J = {"POPE": 87.0, "MMB": 69.4, "SEED": 63.7, "VQAv2": 77.3, "GQA": 59.1, "MMMU": 30.5, "MMVet": 34.3}
LL = {"POPE": 85.9, "MMB": 64.3, "SEED": 58.6, "VQAv2": 78.5, "GQA": 62.0, "MMMU": 35.4, "MMVet": 31.1}
SO = {"POPE": 73.8, "VQAv2": 59.3, "GQA": 48.7, "MMMU": 25.1}  # Show-o 256 px (표 2)
SO512 = {"POPE": 80.0, "GQA": 58.0, "MMMU": 26.7}  # Janus-Pro 보고서 표 3의 Show-o-512
SD_VET = 40.0


def se_diff(bench, a, b, sd_vet=SD_VET):
    n = NS[bench]
    if bench == "MMVet":
        return math.sqrt(2) * sd_vet / math.sqrt(n)
    pa, pb = a / 100, b / 100
    return 100 * math.sqrt(pa * (1 - pa) / n + pb * (1 - pb) / n)


cmp_ll = {}
for b in J:
    d_ = J[b] - LL[b]
    se = se_diff(b, J[b], LL[b])
    z = d_ / se
    cmp_ll[b] = {"janus": J[b], "llava15_7b": LL[b], "diff": round(d_, 1), "se_unpaired": round(se, 2), "z": round(z, 2), "p": round(p2(z), 4)}
# MME-P(1338.0 대 1510.7)는 문항 수를 모르므로 방향만 기록
cmp_ll["MME-P"] = {"janus": 1338.0, "llava15_7b": 1510.7, "diff": -172.7, "note": "점수 합이라 z 없음, 방향만(Janus 낮음)"}
wins = [b for b, v in cmp_ll.items() if v["diff"] > 0]
losses = [b for b, v in cmp_ll.items() if v["diff"] < 0]
out["table2_vs_llava15_7b"] = {"cmp": cmp_ll, "wins": wins, "losses": losses, "ns": NS, "ns_note": NS_NOTE}
sens = {}
for sd in (30.0, 40.0, 45.0):
    se = se_diff("MMVet", 34.3, 31.1, sd)
    sens[str(sd)] = {"se": round(se, 2), "z": round(3.2 / se, 2)}
out["mmvet_sd_sensitivity"] = sens
sens_n = {}
for n in (3000, 4329, 6666):
    pa, pb = 0.694, 0.643
    se = 100 * math.sqrt(pa * (1 - pa) / n + pb * (1 - pb) / n)
    sens_n[str(n)] = {"se": round(se, 2), "z": round(5.1 / se, 2)}
out["mmb_n_sensitivity_vs_llava"] = sens_n

cmp_so = {}
for b in SO:
    for lab, ref in (("256", SO), ("512", SO512)):
        if b in ref:
            d_ = J[b] - ref[b]
            se = se_diff(b, J[b], ref[b])
            cmp_so[f"{b}_vs_Showo{lab}"] = {"diff": round(d_, 1), "se": round(se, 2), "z": round(d_ / se, 2)}
out["table2_vs_showo"] = cmp_so

# ---------------------------------------------------------------- 6. 표 5 절제: 쌍별 차이와 이중 차이
T5 = {
    "A": dict(POPE=60.1, MMB=35.0, SEED=34.9, MMMU=24.7, FID=8.72),
    "B": dict(POPE=82.4, MMB=52.7, SEED=54.9, MMMU=26.6, FID=7.11),
    "C": dict(POPE=83.9, MMB=62.1, SEED=60.8, MMMU=27.5, FID=None),
    "D": dict(POPE=87.0, MMB=69.4, SEED=63.7, MMMU=30.5, FID=8.53),
    "E": dict(POPE=85.9, MMB=70.6, SEED=64.8, MMMU=28.8, FID=None),
    "F": dict(POPE=None, MMB=None, SEED=None, MMMU=None, FID=8.92),
}
out["table5"] = T5
UND = ["POPE", "MMB", "SEED", "MMMU"]


def acc_var(bench, x):
    p = x / 100
    return p * (1 - p) / NS[bench]


pair = {}
for a, b, label in (("D", "E", "분리 인코더: 통합 학습 대 이해 전용 (E-D)"), ("B", "C", "공유 인코더: 통합 학습 대 이해 전용 (C-B)"),
                    ("B", "D", "D-B: 분리 대 공유(통합 학습 같음)"), ("A", "B", "B-A: VQ 대 의미 토크나이저")):
    ent = {}
    for bm in UND:
        d_ = T5[b][bm] - T5[a][bm]
        se = 100 * math.sqrt(acc_var(bm, T5[a][bm]) + acc_var(bm, T5[b][bm]))
        ent[bm] = {"diff": round(d_, 1), "se": round(se, 2), "z": round(d_ / se, 2), "p": round(p2(d_ / se), 4)}
    pair[f"{a}->{b} {label}"] = ent
out["table5_pairwise"] = pair

did = {}
ps = []
for bm in UND:
    gap_shared = T5["C"][bm] - T5["B"][bm]  # 공유 인코더에서 이해 전용이 얼마나 더 나은가
    gap_dec = T5["E"][bm] - T5["D"][bm]  # 분리 인코더에서 같은 격차
    dd = gap_shared - gap_dec
    var = sum(acc_var(bm, T5[k][bm]) for k in "BCDE")
    se = 100 * math.sqrt(var)
    z = dd / se
    did[bm] = {"gap_shared_C_minus_B": round(gap_shared, 1), "gap_decoupled_E_minus_D": round(gap_dec, 1), "did": round(dd, 1),
               "se_unpaired": round(se, 2), "z": round(z, 2), "p": p2(z)}
    ps.append(p2(z))
adj = holm(ps)
for bm, a in zip(UND, adj):
    did[bm]["p_holm"] = a
    did[bm]["p"] = round(did[bm]["p"], 5)
    did[bm]["p_holm"] = round(did[bm]["p_holm"], 5)
out["table5_did"] = did

# 동등성(TOST) 90% CI, 한계 +-2점: D(통합) 대 E(이해 전용)
tost = {}
for bm in UND:
    d_ = T5["D"][bm] - T5["E"][bm]
    se = 100 * math.sqrt(acc_var(bm, T5["D"][bm]) + acc_var(bm, T5["E"][bm]))
    lo, hi = d_ - 1.645 * se, d_ + 1.645 * se
    tost[bm] = {"D_minus_E": round(d_, 1), "ci90": [round(lo, 2), round(hi, 2)], "within_pm2": bool(lo > -2 and hi < 2)}
out["table5_tost_D_vs_E_pm2"] = tost

# 쌍을 맞춘 검정이 가능하다고 가정할 때(불일치 비율 d_rate) 차이의 SE (McNemar, 분류 정확도에 한해)
paired = {}
for bm in ("MMB", "SEED", "POPE"):
    n = NS[bm]
    for dr in (0.10, 0.20, 0.30):
        paired[f"{bm}_discordant{int(dr*100)}"] = round(100 * math.sqrt(dr / n), 2)
out["paired_se_if_discordant_rate"] = paired

# Wilson 구간(참고)
w = {}
for bm in UND:
    for k in "BCDE":
        lo, hi = wilson(T5[k][bm] / 100, NS[bm])
        w[f"{k}_{bm}"] = [round(lo * 100, 1), round(hi * 100, 1)]
out["table5_wilson95"] = w

# ---------------------------------------------------------------- 7. 표 4 FID: 인쇄값 순위만
T4 = {"PixArt-a": 7.32, "Imagen": 7.27, "RAPHAEL": 6.61, "Show-o": 9.24, "Janus": 8.53, "SDv1.5": 9.62, "GigaGAN": 9.09, "LWM": 12.68}
out["table4_fid_rank"] = {
    "janus_better_than": [k for k, v in T4.items() if v > T4["Janus"]],
    "janus_worse_than": [k for k, v in T4.items() if v < T4["Janus"]],
    "janus_minus_showo": round(8.53 - 9.24, 2),
    "mjhq_janus_minus_showo": round(10.10 - 15.18, 2),
    "mjhq_janus_minus_vilau384": round(10.10 - 7.69, 2),
}

# ---------------------------------------------------------------- 8. 표 2 대 Janus-Pro 보고서 표 3(같은 행 대조)
# Janus-Pro 보고서에서 같은 모델의 같은 열을 손으로 옮긴 값. 다른 값만 기록한다.
out["table2_vs_pro_table3_differences"] = [
    {"row": "Emu3-Chat 8B", "col": "MME-P", "janus_paper": None, "pro_report": 1244},
    {"row": "Emu3-Chat 8B", "col": "MM-Vet", "janus_paper": None, "pro_report": 37.2},
    {"row": "Janus", "col": "LLM 크기 표기", "janus_paper": "1.3B", "pro_report": "1.5B"},
    {"row": "Show-o", "col": "행", "janus_paper": "Show-o 1.3B(256px) 한 행", "pro_report": "Show-o-256과 Show-o-512 두 행(512: POPE 80.0, MME 1097.2, GQA 58.0, MMMU 26.7)"},
]

(HERE / "recompute_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote recompute_results.json")
print("geneval overall max |diff|:", max(abs(v["diff"]) for v in rows.values()))
print("params:", {k: v for k, v in out["params"].items() if isinstance(v, int)})
print("budget total:", {k: round(v / 1e6, 2) for k, v in budget["total"].items()})
print("did:", {k: (v["did"], v["z"], v["p_holm"]) for k, v in did.items()})
print("vs llava:", {k: (v["diff"], v.get("z")) for k, v in cmp_ll.items()})
