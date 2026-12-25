"""인쇄 수치(arXiv:2204.14198v2) 재계산: 표 3·10의 Overall 점수, 본문 비율 주장, 표 1 승패 집계, 표 5 파라미터,
토큰·어텐션 쌍 산술, 평가 표본 크기로 본 표본 오차 하한. 결과는 recompute_results.json.
실행: tools/memguard.sh 1024 .venv/bin/python flamingo/analysis/recompute.py  (1초 미만, 신경망 학습 없음)
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

OUT = {}
BENCH = ["COCO", "OKVQA", "VQAv2", "MSVDQA", "VATEX"]
# 표 1의 "Pretrained FT SOTA" 행에서 같은 다섯 벤치마크의 값 (열 순서는 표 1 머리글 순서를 따라 대응시킴)
SOTA = {"COCO": 143.3, "OKVQA": 54.4, "VQAv2": 80.2, "MSVDQA": 47.9, "VATEX": 76.3}

# (이름, COCO, OKVQA, VQAv2, MSVDQA, VATEX, 인쇄된 Overall, 파라미터(B), 스텝 시간(s))
T3 = [
    ("baseline", 86.5, 42.1, 55.8, 36.3, 53.4, 70.7, 3.2, 1.74),
    ("i w/o video-text", 84.2, 43.0, 53.9, 34.5, 46.0, 67.3, 3.2, 1.42),
    ("i w/o image-text", 66.3, 39.2, 51.6, 32.0, 41.6, 60.9, 3.2, 0.95),
    ("i ITP->LAION", 79.5, 41.4, 53.5, 33.9, 47.6, 66.4, 3.2, 1.74),
    ("i w/o M3W", 54.1, 36.5, 52.7, 31.4, 23.5, 53.4, 3.2, 1.02),
    ("ii round robin", 76.1, 39.8, 52.1, 33.2, 40.8, 62.9, 3.2, 1.68),
    ("iii no tanh gating", 78.4, 40.5, 52.9, 35.9, 47.5, 66.5, 3.2, 1.74),
    ("iv vanilla xattn", 80.6, 41.5, 53.4, 32.9, 50.7, 66.9, 2.4, 1.16),
    ("iv grafting", 79.2, 36.1, 50.8, 32.2, 47.8, 63.1, 3.3, 1.74),
    ("v single in middle", 71.5, 38.1, 50.2, 29.1, 42.3, 59.8, 2.0, 0.87),
    ("v every 4th", 82.3, 42.7, 55.1, 34.6, 50.8, 68.8, 2.3, 1.02),
    ("v every 2nd", 83.7, 41.0, 55.8, 34.5, 49.7, 68.2, 2.6, 1.24),
    ("vi MLP", 78.6, 42.2, 54.7, 35.2, 44.7, 66.6, 3.2, 1.85),
    ("vi Transformer", 83.2, 41.7, 55.6, 31.5, 48.3, 66.7, 3.2, 1.81),
    ("vii CLIP ViT-L/14", 76.5, 41.6, 53.4, 33.2, 44.5, 64.9, 3.1, 1.58),
    ("vii NFNet-F0", 73.8, 40.5, 52.8, 31.1, 42.9, 62.7, 2.9, 1.45),
    ("viii LM random init", 74.8, 31.5, 45.6, 26.9, 50.1, 57.8, 3.2, 2.42),
    ("viii LM pretrained, trained", 81.2, 33.7, 47.4, 31.0, 53.9, 62.7, 3.2, 2.42),
]
T10 = [
    ("i resampler small", 81.1, 40.4, 54.1, 36.0, 50.2, 67.9, 3.1, 1.58),
    ("i resampler large", 84.4, 42.2, 54.4, 35.1, 51.4, 69.0, 3.4, 1.87),
    ("ii all previous images", 70.0, 40.9, 52.0, 32.1, 46.8, 63.5, 3.2, 1.74),
    ("iii p_next 0.0", 85.0, 41.6, 55.2, 36.7, 50.6, 69.6, 3.2, 1.74),
    ("iii p_next 1.0", 81.3, 43.3, 55.6, 36.8, 52.7, 70.4, 3.2, 1.74),
    ("iv LM pretrained on C4", 81.3, 34.4, 47.1, 60.6, 53.9, 62.8, 3.2, 1.74),
    ("v vision random init", 74.5, 41.6, 52.7, 31.4, 35.8, 61.4, 3.2, 4.70),
    ("v vision pretrained, trained", 83.5, 40.6, 55.1, 34.6, 50.7, 68.1, 3.2, 4.70),
    ("vi co-train MassiveText, LM random", 69.3, 29.9, 46.1, 28.1, 45.5, 55.9, 3.2, 5.34),
    ("vi co-train MassiveText, LM pretrained", 83.0, 42.5, 53.3, 35.1, 51.1, 68.6, 3.2, 5.34),
    ("vii LAION+CLIP all", 61.4, 37.9, 50.9, 27.9, 29.7, 54.7, 3.1, 0.86),
    ("vii M3W+LAION+VTP, CLIP", 76.3, 41.5, 53.4, 32.5, 46.1, 64.9, 3.1, 1.58),
]


def overall(row):
    return 100 * sum(row[1 + i] / SOTA[b] for i, b in enumerate(BENCH)) / 5


def recompute_overall():
    res = []
    for tbl, rows in (("T3", T3), ("T10", T10)):
        for r in rows:
            o = overall(r)
            res.append(dict(table=tbl, row=r[0], printed=r[6], recomputed=round(o, 2), diff=round(o - r[6], 2)))
    return res


rows = recompute_overall()
OUT["overall_recompute"] = rows
OUT["overall_max_abs_diff_excluding_C4"] = round(max(abs(x["diff"]) for x in rows if "C4" not in x["row"]), 2)
c4 = [r for r in T10 if "C4" in r[0]][0]
c4_alt = list(c4)
c4_alt[4] = 30.6
OUT["T10_C4_row"] = dict(printed_MSVDQA=60.6, printed_overall=c4[6], overall_with_printed=round(overall(c4), 2),
                         overall_if_MSVDQA_were_30_6=round(overall(c4_alt), 2))

# ---- 본문 비율 주장 (Overall 점수 차이, 점 단위. 본문은 "%"라고 쓰지만 점수 차이임)
base = T3[0][6]
get = {r[0]: r[6] for r in T3 + T10}
claims = {
    "w/o M3W (text: >17%)": base - get["i w/o M3W"],
    "w/o image-text pairs (text: 9.8%)": base - get["i w/o image-text"],
    "no tanh gating (text: 4.2%)": base - get["iii no tanh gating"],
    "every 4th (text: 1.9%)": base - get["v every 4th"],
    "NFNet-F6 vs CLIP (text: 5.8%)": base - get["vii CLIP ViT-L/14"],
    "NFNet-F6 vs F0 (text: 8.0%)": base - get["vii NFNet-F0"],
    "LM from scratch (text: -12.9%)": base - get["viii LM random init"],
    "LM pretrained but trained (text: -8.0%)": base - get["viii LM pretrained, trained"],
    "last vs all previous image (text: 7.2%)": base - get["ii all previous images"],
    "LM pretrained on C4 (text: -7.9%)": base - get["iv LM pretrained on C4"],
    "vision from scratch (text: -9.3%)": base - get["v vision random init"],
    "vision pretrained, trained (text: -2.6%)": base - get["v vision pretrained, trained"],
}
OUT["claimed_deltas_recomputed"] = {k: round(v, 1) for k, v in claims.items()}
st = {r[0]: r[8] for r in T3}
OUT["every4th_speedup_claim_66pct"] = dict(
    step_time_ratio=round(st["baseline"] / st["v every 4th"], 3),
    throughput_gain_pct=round(100 * (st["baseline"] / st["v every 4th"] - 1), 1),
    time_reduction_pct=round(100 * (1 - st["v every 4th"] / st["baseline"]), 1),
    note="본문 'accelerates training by 66%'는 어느 쪽과도 맞지 않는다")

# ---- 표본 오차 하한 (검증 질의 표본: COCO 5000, VATEX 1024, QA 1024; 4샷, 1회 실행. 부록 B.1.4)
n_qa = 1024


def se_acc(p, n):  # 이항 근사. VQA 점수는 부드러운 정확도라 실제 분산은 이보다 작을 수 있다(상한 쪽 근사)
    return math.sqrt(p * (1 - p) / n)


p_vqa = {"OKVQA": 42.1, "VQAv2": 55.8, "MSVDQA": 36.3}
terms = {b: 100 * (100 * se_acc(p / 100, n_qa)) / SOTA[b] for b, p in p_vqa.items()}  # Overall 점수 단위의 항별 SE
se_overall_qa_only = math.sqrt(sum(t * t for t in terms.values())) / 5
OUT["sampling_error"] = dict(
    per_term_SE_in_overall_points=({k: round(v, 2) for k, v in terms.items()}),
    SE_overall_from_3_QA_tasks_only=round(se_overall_qa_only, 2),
    note="COCO(5000)·VATEX(1024)의 CIDEr 분산은 논문에 없어 뺐으므로 하한이다. 서포트 예시 표집과 학습 시드의 분산도 없다",
    SE_diff_unpaired=round(se_overall_qa_only * math.sqrt(2), 2),
    SE_diff_if_rho_0_5=round(se_overall_qa_only, 2))
z = []
for tbl, rr in (("T3", T3[1:]), ("T10", T10)):
    for r in rr:
        d = base - r[6]
        z.append(dict(table=tbl, row=r[0], delta=round(d, 1),
                      z_unpaired=round(d / (se_overall_qa_only * math.sqrt(2)), 2),
                      z_rho05=round(d / se_overall_qa_only, 2)))
OUT["ablation_z_lower_bound_SE"] = z

# ---- 표 1: Flamingo-80B가 미세조정 SOTA를 넘는 과제 수
cols = ["OKVQA", "VQAv2", "COCO", "MSVDQA", "VATEX", "VizWiz", "Flickr30K", "MSRVTTQA", "iVQA", "YouCook2", "STAR",
        "VisDial", "TextVQA", "NextQA", "HatefulMemes"]
ft = [54.4, 80.2, 143.3, 47.9, 76.3, 57.2, 67.4, 46.8, 35.4, 138.7, 36.7, 75.2, 54.7, 25.2, 79.1]
ft_n = [10, 444, 500, 27, 500, 20, 30, 130, 6, 10, 46, 123, 20, 38, 9]  # 천 단위
f32 = [57.8, 67.6, 113.8, 52.3, 65.1, 49.8, 75.4, 31.0, 45.3, 86.8, 42.2, 55.6, 37.9, 33.5, 70.0]
f4 = [57.4, 63.1, 103.2, 41.7, 56.0, 39.6, 75.1, 23.9, 44.1, 74.5, 42.4, 55.6, 36.5, 30.8, 68.6]
win32 = [c for c, a, b in zip(cols, f32, ft) if a > b]
win4 = [c for c, a, b in zip(cols, f4, ft) if a > b]
OUT["table1_80B_beats_FT_SOTA"] = dict(
    shots32=win32, n32=len(win32), shots4=win4, n4=len(win4),
    margins32={c: round(a - b, 1) for c, a, b in zip(cols, f32, ft) if a > b},
    caption_says="seven tasks (표 1 캡션), 본문·초록·그림 2는 six",
    ft_data_ratio={c: round(1000 * n / 32) for c, a, b, n in zip(cols, f32, ft, ft_n) if a > b},
    note="표 2는 '미세조정을 한 9개 과제 = SOTA를 못 넘은 과제'라고 쓰며 이는 15 - 6 = 9로 six와 맞는다")

# 4샷 -> 32샷에서 오히려 낮아지는 과제 (표 1)
shots = {
    "3B": ([43.3, 53.2, 85.0, 33.0, 50.0, 34.0, 72.0, 14.9, 35.7, 64.6, 41.3, 47.3, 32.7, 22.4, 53.6],
           [45.9, 57.1, 99.0, 42.6, 59.2, 45.5, 71.2, 25.6, 37.7, 76.7, 41.6, 47.3, 30.6, 26.1, 56.3]),
    "9B": ([49.3, 56.3, 93.1, 36.2, 51.7, 34.9, 72.6, 18.2, 37.7, 70.8, 42.8, 50.4, 33.6, 24.7, 62.7],
           [51.0, 60.4, 106.3, 47.2, 57.4, 44.0, 72.8, 29.4, 40.7, 77.3, 41.2, 50.4, 32.6, 28.4, 63.5]),
    "80B": (f4, f32)}
OUT["table1_32shot_below_4shot"] = {k: [c for c, a, b in zip(cols, v[0], v[1]) if b < a] for k, v in shots.items()}
fs_sota = dict(OKVQA=43.3, VQAv2=38.2, COCO=32.2, MSVDQA=35.2, MSRVTTQA=19.2, iVQA=12.2, STAR=39.4, VisDial=11.6,
               HatefulMemes=66.1)
OUT["table1_80B_4shot_vs_prior_fewshot_SOTA"] = {
    c: dict(flamingo4=f4[cols.index(c)], prior=v, win=f4[cols.index(c)] > v) for c, v in fs_sota.items()}

# ---- 표 5 파라미터 산술
RES_D, RES_L, RES_DVIS = 1536, 6, None
cfg = {"3B": dict(D=2048, L_xattn=24, table_xattn=1.2, text_xattn=1.4, lm=1.4, total=3.2),
       "9B": dict(D=4096, L_xattn=10, table_xattn=1.6, text_xattn=1.8, lm=7.1, total=9.3),
       "80B": dict(D=8192, L_xattn=12, table_xattn=10.0, text_xattn=10.0, lm=70.0, total=80.0)}
p5 = {}
for k, c in cfg.items():
    D, Lx = c["D"], c["L_xattn"]
    ffw = 2 * 4 * D * D
    attn_dv1536 = 2 * D * D + 2 * 1536 * D  # q,o: D x D, k,v: 1536 -> D
    attn_dvD = 4 * D * D
    p5[k] = dict(
        n_layers=Lx,
        xattn_dense_B_if_visual_dim_1536=round(Lx * (ffw + attn_dv1536) / 1e9, 2),
        xattn_dense_B_if_visual_dim_eq_D=round(Lx * (ffw + attn_dvD) / 1e9, 2),
        table5_xattn_B=c["table_xattn"], text_B11_xattn_B=c["text_xattn"],
        table5_sum_B=round(c["lm"] + 0.435 + c["table_xattn"] + 0.194, 2), table5_total_B=c["total"],
        frozen_fraction=round((c["lm"] + 0.435) / c["total"], 3))
# 리샘플러(6층, D=1536, FFW 4D): 어텐션 q,k,v,o + FFW
res_layer = 4 * RES_D ** 2 + 2 * 4 * RES_D ** 2
p5["resampler_194M"] = dict(closed_form_M=round(RES_L * res_layer / 1e6, 1), table5_M=194,
                            note="입력 투영·LayerNorm·잠재·시간 임베딩을 빼면 약 170M. 논문에서 정해지지 않은 부분이 약 24M")
OUT["table5_params"] = p5

# ---- 토큰 수와 어텐션 쌍 산술
S_img = (320 // 32) ** 2  # [가정] NFNet 최종 단계 stride 32 (논문에 명시되지 않음). 320x320 입력(B.1.2)
OUT["token_compression"] = {f"T={t}": dict(features=t * S_img, resampler_tokens=64, ratio=round(t * S_img / 64, 2))
                            for t in (1, 8, 30)}
OUT["token_compression"]["assumption"] = "S = (320/32)^2 = 100, NFNet stride 32는 논문에 없는 가정"

import torch  # noqa: E402
import minimal_impl as mi  # noqa: E402

pairs = {}
for n in (1, 2, 5, 8, 32):
    t = torch.tensor([[1 if c == "I" else 3 for c in "TT" + "ITTT" * n]])
    phi = mi.phi_from_tokens(t, 1)
    last, allp = mi.attended_pairs(phi, 64, "last"), mi.attended_pairs(phi, 64, "all")
    pairs[f"N={n}"] = dict(last=last, all=allp, ratio=round(allp / last, 3), closed_form_ratio=(n + 1) / 2)
OUT["xattn_pairs_last_vs_all_R64_4_text_tokens_per_image"] = pairs
json.dump(OUT, open(os.path.join(HERE, "recompute_results.json"), "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: OUT[k] for k in ("overall_max_abs_diff_excluding_C4", "T10_C4_row", "claimed_deltas_recomputed",
                                      "every4th_speedup_claim_66pct", "table1_80B_beats_FT_SOTA")},
                 ensure_ascii=False, indent=1))
