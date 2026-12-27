"""Mixture-of-Transformers (arXiv:2411.04996) 산술 검산. 표준 라이브러리만 쓰는 CPU 계산(1초 미만).

하는 일
  A. 표 1, 3, 4, 5의 배치 크기와 토큰 수 재계산
  B. 표의 모델 크기를 (층, 은닉, 어휘, SwiGLU 규칙)에서 다시 세어 이름과 대조
  C. 층당 파라미터: 밀집, MoT(K=2,3), MoE(E=2,3,4)와 PpF 식(§6.1)의 분기점
  D. FLOPs: MoT와 밀집의 토큰당 FLOPs, 그림 11의 "절반", 163M 대 1.4B의 "8배"
  E. 논문 그림에서 읽은 step-matching 비율 s의 정리: 헤드라인 수치의 출처, 벽시계 환산, 규모 추세, 오기 점검
  F. Transfusion 수치(그림 10-12)의 일관성, CIDEr 표본 오차 경계

논문에 없는 값은 "가정"으로 표시한다. 결과는 mot_arith_results.json에 저장한다.
실행: python3 -I analysis/mot_arith.py
"""
import json
import math
from pathlib import Path

OUT = Path(__file__).resolve().parent / "mot_arith_results.json"
R = {}


def ffn_hidden(d, mult=4.0, multiple_of=256):
    """공식 저장소 SimpleFeedForward 규칙: int(2*hidden/3)을 multiple_of의 배수로 올림 (hidden = mult*d)."""
    h = int(2 * (mult * d) / 3)
    return multiple_of * ((h + multiple_of - 1) // multiple_of)


# ---------------------------------------------------------------- A. 표의 토큰 수
SEQ = 4096
tables = {
    "표1 Chameleon": [
        ("37M", 12, 32, 160_000, 1.57, 0.252),
        ("94M", 8, 32, 160_000, 1.05, 0.168),
        ("443M", 6, 64, 160_000, 1.57, 0.252),
        ("1.5B", 4, 128, 120_000, 2.10, 0.252),
        ("7B", 2, 384, 120_000, 3.15, 0.377),
    ],
    "표3 Chameleon+Speech": [
        ("443M", 6, 64, 160_000, 1.57, 0.252),
        ("880M", 4, 128, 120_000, 2.10, 0.252),
        ("1.5B", 4, 128, 120_000, 2.10, 0.252),
        ("7B", 2, 384, 120_000, 3.15, 0.377),
    ],
    "표4 Transfusion": [
        ("163M", 4, 128, 250_000, 2.10, 0.524),
        ("760M", 4, 128, 250_000, 2.10, 0.524),
        ("1.4B", 2, 256, 250_000, 2.10, 0.524),
        ("7B", 2, 256, 250_000, 2.10, 0.524),
    ],
    "표5 절제": [("880M", 4, 128, 120_000, 2.10, 0.252)],
}
A = []
for name, rows in tables.items():
    for size, bs, gpus, steps, tb_paper, tok_paper in rows:
        tb = bs * gpus * SEQ
        tok = tb * steps
        A.append({
            "table": name, "size": size, "tokens_per_batch_M": round(tb / 1e6, 3), "paper_tokens_per_batch_M": tb_paper,
            "total_T": round(tok / 1e12, 4), "paper_total_T": tok_paper,
            "ok": abs(tb / 1e6 - tb_paper) < 0.006 and abs(tok / 1e12 - tok_paper) < 0.0006,
        })
R["A_token_budget"] = A

# ---------------------------------------------------------------- B. 모델 크기 재계산
# (이름, 층, 은닉, 어휘, 명목 크기[M]). Chameleon 어휘 65,536(가정: Chameleon 논문), Transfusion은 Llama 2 어휘 32,000(§3.4.1).
sizes = [
    ("Chameleon 37M", 4, 256, 65536, 37), ("Chameleon 94M", 8, 512, 65536, 94), ("Chameleon 443M", 24, 1024, 65536, 443),
    ("Chameleon 880M", 24, 1536, 65536, 880), ("Chameleon 1.5B", 24, 2048, 65536, 1500), ("Chameleon 7B", 32, 4096, 65536, 7000),
    ("Transfusion 163M", 16, 768, 32000, 163), ("Transfusion 760M", 24, 1536, 32000, 760),
    ("Transfusion 1.4B", 24, 2048, 32000, 1400), ("Transfusion 7B", 32, 4096, 32000, 7000),
]
B = []
for name, L, D, V, nominal in sizes:
    h = ffn_hidden(D)
    attn = 4 * D * D
    ffn = 3 * D * h
    nonemb = L * (attn + ffn)
    emb = 2 * V * D  # 입력 임베딩 + 출력 헤드(분리 가정)
    total = nonemb + emb
    B.append({"model": name, "L": L, "D": D, "V": V, "ffn_hidden": h, "ffn_over_D2": round(ffn / D / D, 3),
              "nonemb_M": round(nonemb / 1e6, 1), "emb_M": round(emb / 1e6, 1), "total_M": round(total / 1e6, 1),
              "nominal_M": nominal, "rel_err_pct": round(100 * (total / 1e6 - nominal) / nominal, 2)})
R["B_sizes"] = B

# ---------------------------------------------------------------- C. 층당 파라미터
def per_layer(D, variant, K=1, E=1):
    """층당 파라미터 수(정규화 가중치 제외). variant: 'paper' (FFN=3D^2, §6.1) 또는 'swiglu' (공식 저장소 규칙)."""
    a = 4 * D * D
    f = 3 * D * D if variant == "paper" else 3 * D * ffn_hidden(D)
    return a, f


C = {}
for variant in ("paper", "swiglu"):
    for D in (4096,):
        a, f = per_layer(D, variant)
        dense = a + f
        rows = {"dense": dense}
        for K in (2, 3):
            rows[f"MoT_K{K}"] = K * (a + f)
        for E in (2, 3, 4):
            rows[f"MoE_E{E}"] = a + E * f + E * D  # 라우터 E*D (논문 식은 K*D로 적었으나 문맥상 E*D)
        added = {k: v - dense for k, v in rows.items()}
        C[f"{variant}_D{D}"] = {
            "a_over_D2": round(a / D / D, 3), "f_over_D2": round(f / D / D, 3),
            "per_layer_over_D2": {k: round(v / D / D, 3) for k, v in rows.items()},
            "added_over_D2": {k: round(v / D / D, 3) for k, v in added.items()},
            "MoT_K3_minus_MoE_E4_added_over_D2": round((added["MoT_K3"] - added["MoE_E4"]) / D / D, 3),
            "MoT_K2_vs_MoE_E4_total_ratio": round(rows["MoT_K2"] / rows["MoE_E4"], 3),
            "MoT_K3_vs_MoE_E4_total_ratio": round(rows["MoT_K3"] / rows["MoE_E4"], 3),
        }
# 분기점: MoT가 MoE보다 층당 추가 파라미터가 작은 조건 (a+f)(K-1) < f(E-1)
def breakeven(a, f):
    out = {}
    for K in (2, 3, 4):
        out[f"K={K}"] = round(1 + (a + f) * (K - 1) / f, 3)  # 이 E보다 커야 MoT가 더 적게 추가
    return out


C["breakeven_E_needed_for_MoT_to_add_fewer_params"] = {
    "paper_3D2": breakeven(4, 3),
    "swiglu_7B_f_over_D2": breakeven(4, round(3 * ffn_hidden(4096) / 4096, 4)),
}
# 7B 규모의 총 비임베딩 파라미터(B 단위)
L7, D7 = 32, 4096
a7, f7 = per_layer(D7, "swiglu")
C["seven_B_nonembedding_total_B"] = {
    "dense": round(L7 * (a7 + f7) / 1e9, 2),
    "MoT_K2": round(L7 * 2 * (a7 + f7) / 1e9, 2),
    "MoT_K3": round(L7 * 3 * (a7 + f7) / 1e9, 2),
    "MoE_E4": round(L7 * (a7 + 4 * f7) / 1e9, 2),
    "MoE_E2": round(L7 * (a7 + 2 * f7) / 1e9, 2),
    "MoE_E3": round(L7 * (a7 + 3 * f7) / 1e9, 2),
}
R["C_params_per_layer"] = C

# ---------------------------------------------------------------- D. FLOPs
def flops_per_token(L, D, V, T=SEQ, with_head=True, extra_params=0):
    """토큰당 순전파 FLOPs: 2*(층 행렬곱 파라미터 + 출력 헤드) + attention 점수(인과, 평균 길이 T/2) 2*L*T*D.
    임베딩 조회는 FLOPs 0. extra_params: U-Net 같은 추가 파라미터(가정: 파라미터 수만큼 2배)."""
    h = ffn_hidden(D)
    mat = L * (4 * D * D + 3 * D * h)
    head = V * D if with_head else 0
    attn = 2 * L * T * D
    return 2 * (mat + head + extra_params) + attn


D_ = {}
# MoT는 토큰이 어느 모달리티든 같은 모양의 행렬곱을 하므로 토큰당 FLOPs가 밀집과 같다(toy에서 형상으로 다시 센다).
dense7 = flops_per_token(32, 4096, 65536)
D_["dense_7B_fwd_GFLOPs_per_token"] = round(dense7 / 1e9, 2)
D_["attn_score_share_7B_pct"] = round(100 * 2 * 32 * SEQ * 4096 / dense7, 1)
# MoE-4x 라우터 FLOPs: 층당 2*D*E (FFN 하나 안의 가정: 용량 1, 토큰당 평균 전문가 1개)
router = 32 * 2 * 4096 * 4
D_["MoE4x_router_share_of_dense_pct"] = round(100 * router / dense7, 4)
# 그림 11: 760M MoT vs 1.4B 밀집 (Transfusion 어휘 32,000)
f760 = flops_per_token(24, 1536, 32000)
f14 = flops_per_token(24, 2048, 32000)
f163 = flops_per_token(16, 768, 32000)
unet = 270e6  # §3.4.1 "U-Net 0.27B 추가 파라미터". FLOPs는 알 수 없어 파라미터 비례 가정(이미지 토큰에만 쓰이므로 상한 쪽)
D_["fig11_760M_over_1.4B_flops"] = round(f760 / f14, 3)
D_["fig11_760M_over_1.4B_flops_with_unet_assumed"] = round(flops_per_token(24, 1536, 32000, extra_params=unet) /
                                                           flops_per_token(24, 2048, 32000, extra_params=unet), 3)
D_["fig11_163M_vs_1.4B_ratio_x"] = round(f14 / f163, 2)
D_["fig11_163M_vs_1.4B_ratio_x_with_unet_assumed"] = round(flops_per_token(24, 2048, 32000, extra_params=unet) /
                                                           flops_per_token(16, 768, 32000, extra_params=unet), 2)
R["D_flops"] = D_

# ---------------------------------------------------------------- E. step-matching 비율 s (논문 그림에서 읽음)
# 그림 6(훈련 손실), 그림 24(검증 손실, Obelisc), 그림 25(Chameleon+Speech 검증, Obelisc)의 MoT s 값. 각 패널의 범례 라벨.
S_cham_train = {"image": {"37M": .260, "94M": .199, "443M": .271, "1.5B": .350, "7B": .348},
                "text": {"37M": .546, "94M": .530, "443M": .610, "1.5B": .662, "7B": .558}}
S_cham_val = {"image": {"37M": .250, "94M": .225, "443M": .294, "1.5B": .382, "7B": .431},
              "text": {"37M": .597, "94M": .570, "443M": .639, "1.5B": .721, "7B": .553}}
S_speech_val_img = {"37M": .227, "94M": .210, "443M": .282, "880M": .343, "1.5B": .369, "7B": .402}
MoE4_train = {"image": {"37M": .496, "94M": .358, "443M": .490, "1.5B": .745, "7B": 1.012},
              "text": {"37M": .591, "94M": .531, "443M": .731, "1.5B": .713, "7B": .635}}
order = ["37M", "94M", "443M", "1.5B", "7B"]


def spearman(xs, ys):
    def rank(v):
        idx = sorted(range(len(v)), key=lambda i: v[i])
        r = [0] * len(v)
        for pos, i in enumerate(idx):
            r[i] = pos + 1
        return r
    rx, ry = rank(xs), rank(ys)
    n = len(xs)
    return 1 - 6 * sum((a - b) ** 2 for a, b in zip(rx, ry)) / (n * (n * n - 1))


E = {}
E["scale_trend_spearman_size_vs_s"] = {
    "Chameleon image train (Fig 6)": round(spearman(list(range(5)), [S_cham_train["image"][k] for k in order]), 2),
    "Chameleon image val (Fig 24)": round(spearman(list(range(5)), [S_cham_val["image"][k] for k in order]), 2),
    "Chameleon text train (Fig 6)": round(spearman(list(range(5)), [S_cham_train["text"][k] for k in order]), 2),
    "Chameleon+Speech image val (Fig 25)": round(spearman(list(range(6)), list(S_speech_val_img.values())), 2),
}
E["note_scale"] = "s가 클수록 MoT가 밀집을 따라잡는 데 더 많은 스텝이 필요하다. 이미지 s가 규모와 함께 커지면 이득(1/s)이 줄어든다."
# 훈련 토큰 / 파라미터 (표 1의 총 토큰, 크기 B의 총 파라미터)
tpp = {}
for row in [("37M", 0.252), ("94M", 0.168), ("443M", 0.252), ("1.5B", 0.252), ("7B", 0.377)]:
    n = [b for b in B if b["model"] == "Chameleon " + row[0]][0]["total_M"] * 1e6
    tpp[row[0]] = round(row[1] * 1e12 / n)
E["chameleon_tokens_per_param"] = tpp
E["chameleon7B_vs_chameleon_paper_tokens_pct"] = round(100 * 0.377 / 9.2, 1)

# 벽시계(그림 19) 대 스텝(그림 5, 6, 24): 단계당 시간 비
wall = {"image_train": (.472, .348), "text_train": (.756, .558), "image_val": (.584, .431), "text_val": (.749, .553)}
wall_moe = {"image_train": (1.707, 1.012), "text_train": (1.070, .635), "image_val": (2.002, 1.187), "text_val": (1.013, .601)}
E["wallclock_over_step_ratio_MoT"] = {k: round(a / b, 3) for k, (a, b) in wall.items()}
E["wallclock_over_step_ratio_MoE4x"] = {k: round(a / b, 3) for k, (a, b) in wall_moe.items()}
E["mot_per_step_overhead_pct"] = round(100 * (sum(a / b for a, b in wall.values()) / 4 - 1), 1)
E["moe4x_per_step_overhead_pct"] = round(100 * (sum(a / b for a, b in wall_moe.values()) / 4 - 1), 1)
E["headline_decomposition_7B"] = {
    "FLOPs 55.8% = 7B text 훈련 손실의 s (그림 6t)": .558,
    "훈련 손실 전체 s (그림 5b)": .455, "이미지 훈련 s (그림 5d)": .348,
    "벽시계 75.6% = 0.558 x 단계당 시간비": round(.558 * 1.355, 3),
    "벽시계 47.2% = 0.348 x 단계당 시간비": round(.348 * 1.355, 3),
}
# 속도 환산: FLOPs 이득 -> 시간 이득
E["speedup_x"] = {"text FLOPs": round(1 / .558, 2), "image FLOPs": round(1 / .348, 2),
                  "text wallclock": round(1 / .756, 2), "image wallclock": round(1 / .472, 2)}

# 오기 점검
E["speech_s_range_check"] = {
    "그림 9 음성 훈련 s (443M, 880M, 1.5B)": [.151, .194, .199],
    "논문 서술 §3.3.3, 그림 9 캡션": "15.1%-33.6%",
    "0.336이 실제로 붙은 패널": "1.5B 이미지 훈련 손실 매칭 (그림 9r)",
}
E["transfusion_image_s_range_check"] = {"그림 12 이미지 훈련 s (163M, 760M, 1.4B)": [.254, .176, .175],
                                        "논문 서술": "17.5%-26.4%", "읽은 범위": "17.5%-25.4%"}
E["transfusion_7B_s"] = {"훈련 손실 (그림 10c)": .309, "검증 손실 (그림 10e)": .374, "1/3": round(1 / 3, 3),
                         "서론 서술": "검증 손실과 CIDEr에서 less than one third", "판정": "검증 s=0.374는 1/3보다 크다"}
E["speech_headline"] = {"훈련 (그림 8b)": .229, "LL60K (그림 8d)": .313, "PPL30K (그림 8f)": .372,
                        "요약": "37.2%는 음성 검증 두 세트 중 나쁜 쪽(최댓값)"}
# 그림 18 수평 확장: 443M, 배치/GPU 6(표 1에서 가정), 160k 스텝
gpu_rows = []
for g, si, st in [(16, .421, .757), (32, .345, .694), (64, .294, .639), (256, .216, .509)]:
    tb = g * 6 * SEQ
    gpu_rows.append({"gpus": g, "tokens_per_batch_M": round(tb / 1e6, 2), "total_tokens_T": round(tb * 160_000 / 1e12, 3),
                     "s_image_val": si, "s_text_val": st})
E["fig18_horizontal"] = gpu_rows
E["fig18_note"] = "GPU 수를 늘리면 전역 배치와 총 토큰이 함께 커진다(스텝 고정). 이득 증가가 병렬 규모 때문인지 데이터 양 때문인지 분리되지 않는다."
R["E_step_matching"] = E

# ---------------------------------------------------------------- F. Transfusion 수치
F = {}
fid11 = {"1.4B dense": 24.688, "163M MoT": 26.920, "760M MoT": 21.145}
fid12 = {"1.4B dense": 19.318, "163M MoT": 21.586, "760M MoT": 15.749}
F["fid_offset_fig11_minus_fig12"] = {k: round(fid11[k] - fid12[k], 3) for k in fid11}
F["fid_delta_760MoT_minus_1.4Bdense"] = {"fig11": round(fid11["760M MoT"] - fid11["1.4B dense"], 3),
                                         "fig12": round(fid12["760M MoT"] - fid12["1.4B dense"], 3)}
F["metrics_760MoT_vs_1.4Bdense"] = {"CLIP": (0.214, 0.206), "CIDEr": (0.320, 0.286), "FID(fig12 scale)": (15.749, 19.318)}
F["same_size_dense_vs_MoT"] = {
    "163M": {"FID": (27.428, 21.586), "CLIP": (0.185, 0.195), "CIDEr": (0.142, 0.232)},
    "760M": {"FID": (25.576, 15.749), "CLIP": (0.196, 0.214), "CIDEr": (0.251, 0.320)},
    "1.4B": {"FID": (19.318, 15.850), "CLIP": (0.206, 0.217), "CIDEr": (0.286, 0.335)},
    "7B (그림 10, FID는 다른 평가 설정)": {"FID": (19.502, 18.862), "CLIP": (0.222, 0.227), "CIDEr": (0.315, 0.406)},
}
F["same_size_improvement_pct_FID"] = {k: round(100 * (v["FID"][0] - v["FID"][1]) / v["FID"][0], 1)
                                      for k, v in F["same_size_dense_vs_MoT"].items()}
# CIDEr: COCO Karpathy test 5,000장 (논문 §3.4.1이 Karpathy test split이라고만 적음. 크기는 가정).
n = 5000
d = 0.320 - 0.286
sigma_max = d / (1.96 * math.sqrt(2 / n))
F["cider_760MoT_vs_1.4Bdense"] = {"diff": round(d, 3), "n_images_assumed": n,
                                  "unpaired_z=1.96을_넘으려면_이미지당_SD가_다음보다_작아야_함": round(sigma_max, 3),
                                  "비고": "이미지당 SD는 논문에 없다. 훈련 시드 분산은 이 경계에 들어 있지 않다."}
R["F_transfusion"] = F

OUT.write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
print("saved", OUT.name, OUT.stat().st_size, "bytes")
for k in ("A_token_budget",):
    print(k, "all ok:", all(r["ok"] for r in R[k]))
print("B max |err| %:", max(abs(b["rel_err_pct"]) for b in B))
print("C paper:", C["paper_D4096"]["added_over_D2"])
print("C swiglu:", C["swiglu_D4096"]["added_over_D2"])
print("breakeven:", C["breakeven_E_needed_for_MoT_to_add_fewer_params"])
print("D:", D_)
print("E trend:", E["scale_trend_spearman_size_vs_s"], "tpp", tpp)
print("E wall:", E["wallclock_over_step_ratio_MoT"], E["wallclock_over_step_ratio_MoE4x"])
print("F:", F["fid_offset_fig11_minus_fig12"], F["cider_760MoT_vs_1.4Bdense"])
