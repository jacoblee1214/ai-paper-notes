"""InternVideo2 (arXiv:2403.15377) 표 재계산과 계산량 산술.

표준 라이브러리만 쓰고 몇 ms 안에 끝납니다. 결과는 internvideo2_checks_results.json에 씁니다.
논문 수치는 모두 논문 v4 본문의 인쇄값이고, 평가 표본 수는 NOTE 열에 출처 수준을 적었습니다.
"""
import json
import math
import os

OUT = {}
HERE = os.path.dirname(os.path.abspath(__file__))


def se_p(p, n):
    return math.sqrt(p * (1 - p) / n)


def z_unpaired(p1, p2, n):
    """두 정확도(0-1)의 차이를 독립 표본으로 볼 때의 z. 짝 자료면 이보다 작은 SE이므로 보수적이 아니라 느슨한 쪽."""
    se = math.sqrt(se_p(p1, n) ** 2 + se_p(p2, n) ** 2)
    return (p1 - p2) / se, se


# ---------------------------------------------------------------- 1. 파라미터와 토큰
def vit_params(d, depth, mlp):
    per = 4 * d * d + 2 * d * mlp  # qkv+proj, fc1+fc2 (편향·LN 제외)
    return depth * per


P6 = vit_params(3200, 48, 12800)
P6 += 3 * 14 * 14 * 3200  # 패치 임베딩
P1 = vit_params(1408, 40, 6144)
PMAE_G = vit_params(1408, 40, 6144)  # VideoMAEv2-g, 1B급
OUT["params"] = {"vit6b": P6, "vit1b": P1, "ratio_6b_over_1b": P6 / P1}

# 한 프레임 224/14 = 16x16 = 256 토큰, 8프레임 = 2048, 마스크 80%는 프레임마다
per_frame = 256
vis_per_frame = per_frame - int(per_frame * 0.8)  # 코드: N_vis = N - int(N*mask_ratio)
frames = 8
N_full = frames * per_frame
N_vis = frames * vis_per_frame
OUT["tokens"] = {"per_frame": per_frame, "visible_per_frame": vis_per_frame,
                 "full": N_full, "visible": N_vis}


def fwd_flops(P, L, d, N):
    return 2 * P * N + 4 * L * N * N * d  # 행렬곱 2PN + 어텐션 QK, AV


A100_PEAK = 312e12  # bf16 dense
s1_student_fwd = fwd_flops(P6, 48, 3200, N_vis + 1)
s1_student_train = 4 * s1_student_fwd  # 순전파 + 역전파 2 + 재계산 1 (checkpoint_num=48)
s1_clip_teacher = frames * fwd_flops(P6, 48, 3200, per_frame + 1)  # InternViT-6B는 프레임별
s1_mae_teacher = fwd_flops(PMAE_G, 40, 1408, N_full)  # 튜블릿 2로 16프레임 -> 8x256 토큰
s1_total = s1_student_train + s1_clip_teacher + s1_mae_teacher
epochs, videos = 301, 658e3 + 169e3 + 106e3 + 15e3 + 207e3 + 844e3
s1_samples = epochs * videos
s1_gpuh = 256 * 18 * 24
s1_flops_total = s1_total * s1_samples
s1_per_gpu = s1_flops_total / (s1_gpuh * 3600)
OUT["stage1"] = {
    "student_train_flops_per_sample": s1_student_train,
    "clip_teacher_flops_per_sample": s1_clip_teacher,
    "mae_teacher_flops_per_sample": s1_mae_teacher,
    "total_flops_per_sample": s1_total,
    "teacher_share": (s1_clip_teacher + s1_mae_teacher) / s1_total,
    "samples_seen": s1_samples,
    "gpu_hours": s1_gpuh,
    "implied_flops_per_gpu": s1_per_gpu,
    "implied_mfu_vs_312T": s1_per_gpu / A100_PEAK,
    "total_pflops_days": s1_flops_total / (1e15 * 86400),
    "note": "에폭 301은 공식 저장소 6B_pt.sh와 MODEL_ZOO(K-Mash-2M 300e), 논문 본문에는 없음",
}
# 민감도: 학생이 16프레임을 받았다면(스크립트 인자 num_frames=16이지만 td_ratio=2로 8프레임이 됨)
s1_alt = (4 * fwd_flops(P6, 48, 3200, 2 * N_vis + 1)
          + 2 * frames * fwd_flops(P6, 48, 3200, per_frame + 1) + s1_mae_teacher)
OUT["stage1"]["sensitivity_if_student_16_frames_mfu"] = s1_alt * s1_samples / (s1_gpuh * 3600) / A100_PEAK

# ---------------------------------------------------------------- 2. 2단계
s2_gpuh = 256 * 14 * 24
f4 = 4  # 공식 예시 설정 num_frames=4
vid_vis = f4 * vis_per_frame
img_vis = per_frame - int(per_frame * 0.5)
c_vid = 4 * fwd_flops(P6, 48, 3200, vid_vis + 1)
c_img = 4 * fwd_flops(P6, 48, 3200, img_vis + 1)
# 논문 표 1·서술: 영상 50M(WebVid+InternVid) + 50M(InternVid2 영상-오디오-음성), 이미지 300M
n_vid, n_img, ep = 100e6, 300e6, 5
s2_flops = ep * (n_vid * c_vid + n_img * c_img)
s2_per_gpu = s2_flops / (s2_gpuh * 3600)
# 마스크 없는 사후 사전학습: 동결 인코더 순전파만, 75.5M(영상+오디오-영상 50M+이미지 25M 중 비율은 불명)
post_n = 25e6 + 0.5e6 + 50e6
post_flops = post_n * fwd_flops(P6, 48, 3200, f4 * per_frame + 1)
OUT["stage2"] = {
    "gpu_hours": s2_gpuh,
    "cost_per_video_sample_f4": c_vid,
    "cost_per_image_sample": c_img,
    "assumed_epochs": ep,
    "total_pflops_days_masked_phase": s2_flops / (1e15 * 86400),
    "implied_mfu_masked_phase": s2_per_gpu / A100_PEAK,
    "post_pretrain_forward_pflops_days": post_flops / (1e15 * 86400),
    "implied_mfu_if_frames_8": 2 * s2_per_gpu / A100_PEAK,
    "note": "num_frames=4, 에폭 5, 영상 마스크 0.8, 이미지 마스크 0.5는 공식 저장소 예시 설정(pretrain_example_data_1B). 논문 본문에는 없음",
}

# ---------------------------------------------------------------- 3. 3단계
s3_gpuh = 64 * 3 * 24
enc1 = fwd_flops(P1, 40, 1408, N_full + 1)
llm = 2 * 7e9 * 400  # 7B LLM, 질의 토큰+텍스트 약 400 가정
s3_cost = 3 * (enc1 + llm)
cap = s3_gpuh * 3600 * 0.3 * A100_PEAK
OUT["stage3"] = {
    "gpu_hours": s3_gpuh,
    "cost_per_sample_flops_assumed": s3_cost,
    "samples_capacity_at_30pct_mfu": cap / s3_cost,
    "epochs_over_2_1M_capacity": cap / s3_cost / 2.1e6,
    "note": "README에 따르면 3단계 채팅 모델의 비전 인코더는 1B(8B = 1B 인코더 + 7B LLM). 계산량은 자료 수를 가르지 못함",
}
tot = s1_gpuh + s2_gpuh + s3_gpuh
OUT["gpu_hours"] = {"stage1": s1_gpuh, "stage2": s2_gpuh, "stage3": s3_gpuh, "total": tot,
                    "share": [s1_gpuh / tot, s2_gpuh / tot, s3_gpuh / tot]}

# ---------------------------------------------------------------- 4. 자료 수 정합
OUT["data_counts"] = {
    "abstract_sum_M": 2 + 50 + 50 + 300,
    "table21_kmash_1_1M_K": 658 + 169 + 106 + 15 + 152 + 0,
    "table21_kmash_2M_K": 658 + 169 + 106 + 15 + 207 + 844,
    "table1_videotext_M_if_webvid2m_250k": 0.25 + 9.7 + 40,
    "table1_videotext_M_if_webvid2m_2_5M": 2.5 + 9.7 + 40,
    "internvid2_claims_M": {"intro_and_table1": 50, "sec4_2": 100, "appendix_B_top": 60},
    "laion_claims_M": {"table1_and_intro": 300, "appendix_B_top_of_2B": 158},
    "stage2_1B_data": "IV-25.5M = 사후 사전학습 영상·이미지 25M + 오디오 0.5M (표 3, MODEL_ZOO)",
    "stage2_6B_data": "IV-400M (표 3, MODEL_ZOO); 1B 대 6B 비교는 자료가 약 16배 다름",
    "ratio_400_over_25_5": 400 / 25.5,
}

# ---------------------------------------------------------------- 5. 표 재계산
T = {}
# 표 16: 평균 열
t16 = [
    ("ViT-L CLIP-L K710", [90.3, 90.4, 83.2, 48.0, 74.7], 77.3),
    ("ViT-L CLIP-L K-Mash1.1M", [90.5, 90.4, 83.4, 48.1, 74.7], 77.4),
    ("ViT-1B IVL K710", [90.9, 91.0, 84.7, 49.8, 75.9], 78.5),
    ("ViT-1B IVL K-Mash1.1M", [91.4, 91.5, 85.1, 50.5, 76.5], 79.0),
    ("ViT-1B IVL+MAE K-Mash1.1M", [91.3, 91.4, 85.0, 50.8, 77.1], 79.1),
    ("ViT-1B IVL K-Mash2M", [91.3, 91.5, 85.1, 50.6, 76.6], 79.0),
    ("ViT-6B IVL+MAE K-Mash2M", [91.9, 91.7, 85.7, 51.0, 77.5], 79.6),
]
T["table16_avg"] = [{"row": n, "recomputed": round(sum(v) / 5, 2), "printed": p,
                     "match": abs(sum(v) / 5 - p) < 0.051} for n, v, p in t16]

# 표 15
ar_ft_1b = [91.6, 77.1, 50.9]
ar_ft_6b = [92.1, 77.4, 51.2]
ar_zs_1b = [73.1, 61.5, 31.6]  # 표 6 K400 top-1, 표 5 SSv2-MC, MiT
ar_zs_6b = [72.7, 63.5, 32.9]
vr_1b = [51.9, 32.0, 57.0, 58.1, 60.4, 70.4]
vr_6b = [55.9, 33.8, 57.9, 59.3, 63.2, 71.5]
avg = lambda v: sum(v) / len(v)
T["table15"] = {
    "AR_finetune_1b": [round(avg(ar_ft_1b), 2), 73.2], "AR_finetune_6b": [round(avg(ar_ft_6b), 2), 73.6],
    "AR_zeroshot_1b": [round(avg(ar_zs_1b), 2), 55.5], "AR_zeroshot_6b": [round(avg(ar_zs_6b), 2), 56.9],
    "AR_zeroshot_gain": [round(avg(ar_zs_6b) - avg(ar_zs_1b), 2), 1.4],
    "VR_t2v_1b": [round(avg(vr_1b), 2), 55.0], "VR_t2v_6b": [round(avg(vr_6b), 2), 56.9],
    "VR_gain": [round(avg(vr_6b) - avg(vr_1b), 2), 1.9],
    "note": "각 쌍은 [재계산, 인쇄값]. 제로샷 행동 인식 평균은 표 5·6에서 재현되지 않음(정의 불명)",
}

# 표 24 8프레임 행이 표 9와 같은가
t9_1b = [(51.9, 50.9), (32.0, 27.3), (57.0, 54.3), (58.1, 83.3), (60.4, 54.8), (70.4, 85.4)]
t24_1b8 = [(51.9, 50.9), (32.0, 27.3), (57.0, 54.3), (58.1, 83.3), (60.4, 54.8), (70.4, 85.4)]
t9_6b = [(55.9, 53.7), (33.8, 30.1), (57.9, 57.1), (59.3, 83.1), (63.2, 56.5), (71.5, 85.3)]
t24_6b8 = [(55.9, 53.7), (33.8, 30.1), (57.9, 57.1), (59.3, 83.1), (63.2, 56.5), (71.5, 85.3)]
T["table24_vs_9_consistent"] = (t9_1b == t24_1b8) and (t9_6b == t24_6b8)

# 표 7 대 표 23: 1B 값이 층 스윕의 최댓값 안에 있는가, 마지막 층 대비 선택 이득
sweep = {
    "THUMOS14": {"1B": [67.9, 68.4, 69.0, 69.3, 69.9, 69.6, 69.5], "6B": [70.3, 71.0, 71.3, 71.4, 71.8, 72.0, 71.9], "t7": (69.8, 72.0)},
    "ActivityNet": {"1B": [39.0, 39.3, 39.7, 39.6, 39.7, 39.6, 40.0], "6B": [40.7, 40.5, 40.5, 41.1, 40.9, 41.2, 41.1], "t7": (40.4, 41.2)},
    "HACS": {"1B": [39.5, 41.0, 41.2, 41.3, 41.4, 40.7, 40.6], "6B": [42.1, 42.7, 42.7, 43.1, 43.1, 43.3, 42.8], "t7": (42.4, 43.3)},
    "FineAction": {"1B": [25.4, 26.2, 27.0, 27.1, 27.2, 27.0, 26.9], "6B": [25.3, 26.4, 26.6, 27.1, 27.7, 27.7, 27.7], "t7": (27.2, 27.7)},
}
T["table7_vs_23"] = {}
for k, v in sweep.items():
    T["table7_vs_23"][k] = {
        "1B_table7": v["t7"][0], "1B_sweep_max": max(v["1B"]), "1B_excess_over_sweep_max": round(v["t7"][0] - max(v["1B"]), 2),
        "6B_table7": v["t7"][1], "6B_sweep_max": max(v["6B"]),
        "6B_last_layer": v["6B"][0], "6B_gain_best_over_last": round(max(v["6B"]) - v["6B"][0], 2),
        "gain_6B_over_1B_at_best_layers": round(max(v["6B"]) - max(v["1B"]), 2),
        "gain_6B_over_1B_at_last_layer": round(v["6B"][0] - v["1B"][0], 2),
    }

# ---------------------------------------------------------------- 6. 표본 오차
N = {  # (표본 수, 출처 수준)
    "K400_val": (20000, "Kinetics-700 논문 표 1의 클래스당 검증 50개 x 400 (명목 상한, 실제는 조금 적음)"),
    "K600_val": (30000, "같은 표, 600 x 50 (명목)"),
    "K700_val": (35000, "같은 표, 700 x 50 (명목)"),
    "SSv2_val": (24777, "기억 기반(문서 미확인)"),
    "MSRVTT_1kA": (1000, "표준 1k-A 분할, 기억 기반"),
    "LSMDC": (1000, "표준 평가 분할, 기억 기반"),
    "DiDeMo": (1004, "기억 기반"),
    "MSVD": (670, "기억 기반"),
    "ANet_val1": (4917, "기억 기반"),
    "VATEX": (1500, "기억 기반"),
    "MVBench": (4000, "MVBench 논문 v4: 시간 과제마다 200문항, 20과제 (과제 수는 기억 기반)"),
    "EgoSchema_full": (5000, "약 5천 문항(대략값, 240번 폴더에서 확인 예정)"),
    "EgoSchema_subset": (500, "공개 500문항 부분집합, 기억 기반"),
    "NExTQA_val": (5000, "기억 기반"),
    "ESC50": (2000, "5겹 교차 검증 전체 2,000 클립, 기억 기반"),
    "MSRVTT_MC": (2990, "기억 기반"),
}
OUT["sample_sizes"] = {k: {"n": v[0], "source": v[1]} for k, v in N.items()}


def zrow(name, a, b, n, label):
    z, se = z_unpaired(a / 100, b / 100, n)
    return {"cmp": name, "a": a, "b": b, "n": n, "diff_pt": round(a - b, 2), "se_unpaired_pt": round(100 * se, 2),
            "z_unpaired": round(z, 2), "label": label}


Z = []
Z.append(zrow("표2 K400 6B16f 대 1B16f", 92.1, 91.6, N["K400_val"][0], "미세조정, 단일 실행"))
Z.append(zrow("표2 SSv2 6B8f 대 MVD-H", 77.5, 77.3, N["SSv2_val"][0], "미세조정"))
Z.append(zrow("표2 SSv2 6B8f 대 1B8f", 77.5, 77.1, N["SSv2_val"][0], "미세조정"))
Z.append(zrow("표3 K400 6B 대 CoCa-g", 88.8, 88.0, N["K400_val"][0], "주의 탐침"))
Z.append(zrow("표3 K700 6B 대 CoCa-g(뒤)", 81.0, 81.1, N["K700_val"][0], "주의 탐침, 6B가 낮음"))
Z.append(zrow("표3 SSv2 6B 대 VideoPrism-g(뒤)", 67.7, 68.5, N["SSv2_val"][0], "서술은 '앞서거나 비슷'"))
Z.append(zrow("표3 SSv2 6B 대 V-JEPA-H(뒤)", 67.7, 72.2, N["SSv2_val"][0], "서술은 '앞서거나 비슷'"))
Z.append(zrow("표6 K400 제로샷 6B 대 1B", 72.7, 73.1, N["K400_val"][0], "6B가 낮음"))
Z.append(zrow("표6 K400 제로샷 6B 대 VideoPrism-g(뒤)", 72.7, 76.4, N["K400_val"][0], "저자 인정"))
for ds, a, b in [("MSRVTT_1kA", 55.9, 51.9), ("LSMDC", 33.8, 32.0), ("DiDeMo", 57.9, 57.0),
                 ("MSVD", 59.3, 58.1), ("ANet_val1", 63.2, 60.4), ("VATEX", 71.5, 70.4)]:
    Z.append(zrow(f"표9 {ds} T2V 6B 대 1B", a, b, N[ds][0], "자료 25.5M 대 400M가 다름"))
Z.append(zrow("표17 MSR-VTT 오디오 포함 대 기준", 27.8, 24.7, 1000, "ViT-B, 단일 실행"))
Z.append(zrow("표17 오디오 단독 대 기준", 24.0, 24.7, 1000, "ViT-B"))
Z.append(zrow("표18 캡션 융합 대 영상 캡션", 27.1, 24.7, 1000, "ViT-B"))
Z.append(zrow("표18 AutoShot+전체 대 SceneDet+전체", 34.8, 27.1, 1000, "분할만 바뀐 비교"))
Z.append(zrow("표19 EgoSchema-full 질문 주입 없음 대 있음", 55.8, 52.9, N["EgoSchema_full"][0], "독립 가정, 짝이면 SE 작음"))
Z.append(zrow("표19 EgoSchema-subset", 66.4, 65.8, N["EgoSchema_subset"][0], ""))
Z.append(zrow("표19 MVBench", 60.4, 59.9, N["MVBench"][0], ""))
Z.append(zrow("표19 NExT-QA", 79.0, 78.6, N["NExTQA_val"][0], "질문 주입이 앞섬(학습 자료에 포함)"))
Z.append(zrow("표13 ESC-50 대 BEATs", 98.6, 98.1, N["ESC50"][0], ""))
Z.append(zrow("표25 MSR-VTT MC 대 InternVideo", 94.4, 93.4, N["MSRVTT_MC"][0], "미세조정 회색 표기가 본문에 없음"))
Z.append(zrow("표14 MVBench HD-F16 대 HD", 67.2, 65.4, N["MVBench"][0], "16프레임 학습 포함"))
Z.append(zrow("표14 MVBench s3-1B Mistral 대 VideoChat2 UMT-L Vicuna", 60.3, 51.1, N["MVBench"][0], "인코더, LLM, 자료가 함께 바뀜"))
Z.append(zrow("표14 MVBench s3-1B Mistral 대 VideoChat2 UMT-L Mistral(MVBench 논문 표 2)", 60.3, 60.4, N["MVBench"][0], "같은 LLM이면 인코더 이득이 없음"))
OUT["z_rows"] = Z

# T2V 6개 자료 평균 차이의 합산 z (독립 가정)
diffs = [a - b for a, b in zip(vr_6b, vr_1b)]
ns = [N[k][0] for k in ["MSRVTT_1kA", "LSMDC", "DiDeMo", "MSVD", "ANet_val1", "VATEX"]]
ses = [100 * math.sqrt(se_p(a / 100, n) ** 2 + se_p(b / 100, n) ** 2) for a, b, n in zip(vr_6b, vr_1b, ns)]
mean_d = avg(diffs)
se_mean = math.sqrt(sum(s * s for s in ses)) / 6
OUT["t2v_6b_vs_1b_pooled"] = {"diffs": [round(d, 2) for d in diffs], "mean": round(mean_d, 2),
                              "se_mean_unpaired": round(se_mean, 2), "z": round(mean_d / se_mean, 2),
                              "note": "자료 25.5M 대 400M, 크기 6배와 자료 16배가 함께 바뀜"}

# ---------------------------------------------------------------- 7. SOTA 득실표
# (표, 항목, 우리 6B 값, 최고 비교값, 비교 대상)
S = [
    ("2", "K400", 92.1, 91.1, "InternVideo(앙상블)"), ("2", "K600", 91.9, 91.3, "InternVideo"),
    ("2", "K700", 85.9, 84.0, "InternVideo"), ("2", "SSv2", 77.5, 77.3, "MVD-H"),
    ("2", "MiT", 51.2, 49.0, "CoCa-g"), ("2", "ANet", 95.9, 94.7, "UniFormerV2-L"),
    ("2", "HACS", 97.0, 95.4, "UniFormerV2-L"),
    ("3", "K400", 88.8, 88.0, "ViT-22B/CoCa-g"), ("3", "K600", 89.1, 88.5, "CoCa-g"),
    ("3", "K700", 81.0, 81.1, "CoCa-g"), ("3", "MiT", 47.8, 47.4, "CoCa-g"),
    ("3", "SSv2", 67.7, 72.2, "V-JEPA-H"),
    ("4", "K400", 84.2, 78.4, "DINOv2-g"), ("4", "SSv2", 56.7, 38.3, "DINOv2-g"),
    ("4", "UCF", 97.3, 91.8, "TVTSv2-H"), ("4", "HMDB", 80.7, 65.7, "TVTSv2-H"),
    ("5", "UCF", 89.5, 78.0, "TVTSv2"), ("5", "HMDB", 56.7, 52.1, "TVTSv2"),
    ("5", "SSv2-MC", 63.5, 48.4, "TVTSv2"), ("5", "Charades", 34.6, 32.4, "VideoPrism-g"),
    ("6", "K400", 72.7, 76.4, "VideoPrism-g"), ("6", "K600", 71.7, 68.9, "InternVL-6B"),
    ("6", "K700", 64.2, 60.6, "InternVL-6B"),
    ("7", "THUMOS14", 72.0, 71.6, "InternVideo(+flow)"), ("7", "HACS", 43.3, 41.3, "InternVideo"),
    ("7", "ANet", 41.2, 39.0, "InternVideo"), ("7", "FineAction", 27.7, 18.2, "VideoMAEv2-g"),
    ("8", "YT-VIS19", 64.2, 63.4, "Mask2Former InternViT(같은 교사 계열)"),
    ("9", "MSRVTT T2V", 55.9, 42.4, "ViCLIP"), ("9", "MSRVTT V2T", 53.7, 71.0, "VideoPrism-g"),
    ("9", "LSMDC T2V", 33.8, 24.9, "UMT-L"), ("9", "LSMDC V2T", 30.1, 21.9, "UMT-L"),
    ("9", "DiDeMo T2V", 57.9, 48.6, "UMT-L"), ("9", "DiDeMo V2T", 57.1, 49.9, "UMT-L"),
    ("9", "MSVD T2V", 59.3, 49.1, "ViCLIP"), ("9", "MSVD V2T", 83.1, 75.1, "ViCLIP"),
    ("9", "ANet T2V", 63.2, 52.7, "VideoPrism-g"), ("9", "ANet V2T", 56.5, 50.3, "VideoPrism-g"),
    ("9", "VATEX T2V", 71.5, 62.5, "VideoPrism-g"), ("9", "VATEX V2T", 85.3, 77.1, "VideoPrism-g"),
    ("10", "MSRVTT T2V", 62.8, 58.8, "UMT-L"), ("10", "MSRVTT V2T", 60.2, 58.6, "UMT-L"),
    ("10", "LSMDC T2V", 46.4, 43.0, "UMT-L"), ("10", "LSMDC V2T", 46.7, 41.4, "UMT-L"),
    ("10", "DiDeMo T2V", 74.2, 70.4, "UMT-L"), ("10", "DiDeMo V2T", 71.9, 65.7, "UMT-L"),
    ("10", "MSVD T2V", 61.4, 58.2, "UMT-L"), ("10", "MSVD V2T", 85.2, 82.4, "UMT-L"),
    ("10", "ANet T2V", 74.1, 66.8, "UMT-L"), ("10", "ANet V2T", 69.7, 64.4, "UMT-L"),
    ("10", "VATEX T2V", 75.5, 72.0, "UMT-L"), ("10", "VATEX V2T", 89.3, 86.0, "UMT-L"),
    ("12", "AudioCaps zs", 37.1, 27.7, "VIP-ANT"), ("12", "ClothoV1 zs", 17.4, 12.1, "LanguageBind"),
    ("12", "ClothoV2 zs", 17.4, 12.1, "LanguageBind"), ("12", "AudioCaps ft", 55.2, 52.0, "VAST"),
    ("12", "ClothoV1 ft", 25.3, 25.1, "VAST"), ("12", "ClothoV2 ft", 27.2, 26.9, "VAST"),
    ("13", "ClothoAQA", 30.14, 22.24, "MWAFM"), ("13", "AMAVQA", 80.51, 67.54, "MWAFM"),
    ("13", "ESC-50", 98.6, 98.1, "BEATs"),
    ("14", "MVBench", 67.2, 54.6, "VideoLLaMA2(GPT-4V 43.5)"),
    ("14", "EgoSchema", 60.0, 72.2, "Gemini 1.5 Pro"), ("14", "Perception Test", 63.4, 54.7, "Gemini 1.0 Ultra"),
    ("25", "MSRVTT MC", 94.4, 93.4, "InternVideo"), ("25", "LSMDC MC", 76.9, 82.8, "VIOLET(미세조정)"),
]
rows = [{"table": t, "item": i, "ours": a, "best_other": b, "other": o, "margin": round(a - b, 2)} for t, i, a, b, o in S]
wins = [r for r in rows if r["margin"] > 0]
losses = [r for r in rows if r["margin"] < 0]
small = [r for r in wins if r["margin"] <= 0.5]
OUT["sota_ledger"] = {
    "n_cells": len(rows), "wins": len(wins), "losses": len(losses),
    "wins_margin_le_0_5": len(small), "small_items": [f'표{r["table"]} {r["item"]} ({r["margin"]})' for r in small],
    "loss_items": [f'표{r["table"]} {r["item"]} ({r["margin"]})' for r in losses],
    "median_win_margin": sorted(r["margin"] for r in wins)[len(wins) // 2],
    "rows": rows,
    "note": "본문 표의 셀 수는 약 %d개로, 초록의 '60개 이상 과제'와 그림 1의 70개 과제는 본문 표만으로는 세어지지 않음(부록 표 미포함)" % len(rows),
}

# ---------------------------------------------------------------- 8. 손실 식
# 코드의 손실 2 - 2 cos 은 L2 정규화된 벡터에서 ||a-b||^2 (채널 합)과 같다. 논문 식 1은 'MSE'.
import random
random.seed(0)
a = [random.gauss(0, 1) for _ in range(16)]
b = [random.gauss(0, 1) for _ in range(16)]
na = math.sqrt(sum(x * x for x in a))
nb = math.sqrt(sum(x * x for x in b))
au = [x / na for x in a]
bu = [x / nb for x in b]
cos = sum(x * y for x, y in zip(au, bu))
sq = sum((x - y) ** 2 for x, y in zip(au, bu))
OUT["loss_identity"] = {"2-2cos": 2 - 2 * cos, "sum_sq_diff": sq, "mean_sq_diff_over_16": sq / 16,
                        "note": "채널 합 제곱오차와 같고, 채널 평균 MSE와는 채널 수(16)배 차이. 식 1의 Z가 어느 쪽인지 논문은 쓰지 않음"}

OUT["tables"] = T
with open(os.path.join(HERE, "internvideo2_checks_results.json"), "w", encoding="utf-8") as f:
    json.dump(OUT, f, ensure_ascii=False, indent=1)

if __name__ == "__main__":
    print(json.dumps({k: OUT[k] for k in ["params", "tokens", "stage1", "stage2", "stage3", "gpu_hours", "t2v_6b_vs_1b_pooled", "loss_identity"]}, ensure_ascii=False, indent=1))
    print(json.dumps(T, ensure_ascii=False, indent=1))
    for r in Z:
        print(r)
    s = OUT["sota_ledger"]
    print(s["n_cells"], s["wins"], s["losses"], s["wins_margin_le_0_5"], s["small_items"], s["loss_items"], s["median_win_margin"])
