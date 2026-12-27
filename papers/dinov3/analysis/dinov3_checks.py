"""DINOv3(arXiv:2508.10104) 표·식 재계산. numpy와 표준 라이브러리만 씁니다(모델·가중치·데이터 없음).

실행: OMP_NUM_THREADS=1 python3 dinov3_checks.py  -> dinov3_checks_results.json
모든 수치는 논문 표(숫자는 pdftotext로 옮겨 적음)와 공식 코드 설정 파일에서 가져왔습니다.
"""
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = {}

# ---------------------------------------------------------------- 1. 파라미터 수와 FLOPs
def block_params(d, h, swiglu, qkv_bias, align=8):
    attn = d * 3 * d + (3 * d if qkv_bias else 0) + d * d + d
    if swiglu:
        hid = int(h * 2 / 3)
        hid = hid + (-hid % align)
        ffn = 2 * (d * hid + hid) + hid * d + d
        ffn_mat = 3 * d * hid
    else:
        hid = int(h)
        ffn = d * hid + hid + hid * d + d
        ffn_mat = 2 * d * hid
    norms = 2 * 2 * d
    ls = 2 * d
    mat = 4 * d * d + ffn_mat  # 행렬곱에 쓰이는 가중치(FLOPs용)
    return attn + ffn + norms + ls, mat, hid


def vit(name, d, depth, ratio, swiglu, qkv_bias, patch=16, n_reg=4, align=8, extra_norms=3):
    bp, mat, hid = block_params(d, ratio * d, swiglu, qkv_bias, align)
    top = 3 * patch * patch * d + d + d + n_reg * d + d + extra_norms * 2 * d  # 패치 임베딩, cls, register, mask 토큰, 최종 norm
    return dict(name=name, d=d, depth=depth, params=depth * bp + top, mat_per_block=mat, ffn_hidden=hid, patch=patch, n_reg=n_reg)


def gflops(m, res):
    n = (res // m["patch"]) ** 2
    tok = n + 1 + m["n_reg"]
    lin = 2 * m["mat_per_block"] * m["depth"] * tok
    att = 4 * tok * tok * m["d"] * m["depth"]
    emb = 2 * (3 * m["patch"] ** 2) * m["d"] * n
    return (lin + att + emb) / 1e9


models = [
    vit("ViT-S/16", 384, 12, 4, False, True),
    vit("ViT-S+/16", 384, 12, 6, True, True),
    vit("ViT-B/16", 768, 12, 4, False, True),
    vit("ViT-L/16", 1024, 24, 4, False, True),
    vit("ViT-H+/16", 1280, 32, 6, True, True),
    vit("ViT-7B/16", 4096, 40, 3, True, False, align=64),
]
fig16a_params = {"ViT-S/16": 21, "ViT-S+/16": 29, "ViT-B/16": 86, "ViT-L/16": 300, "ViT-H+/16": 840, "ViT-7B/16": 6716}
fig16a_gf = {"ViT-S/16": (12, 63), "ViT-S+/16": (16, 79), "ViT-B/16": (47, 216), "ViT-L/16": (163, 721), "ViT-H+/16": (450, 1903), "ViT-7B/16": (3550, 14515)}
rows = []
for m in models:
    g256, g512 = gflops(m, 256), gflops(m, 512)
    p, (a, b) = m["params"] / 1e6, fig16a_gf[m["name"]]
    rows.append(dict(model=m["name"], ffn_hidden=m["ffn_hidden"], params_M=round(p, 1), paper_params_M=fig16a_params[m["name"]],
                     params_rel_err_pct=round(100 * (p / fig16a_params[m["name"]] - 1), 2),
                     gflops_256=round(g256, 1), paper_256=a, rel_err_256_pct=round(100 * (g256 / a - 1), 1),
                     gflops_512=round(g512, 1), paper_512=b, rel_err_512_pct=round(100 * (g512 / b - 1), 1)))
R["params_flops"] = rows

# DINOv2 ViT-g/14 (Table 2 좌측 열): 패치 14, 임베딩 1536, 40 블록, SwiGLU ffn 비율 4 -> 은닉 4096, register 4
g = vit("ViT-g/14", 1536, 40, 4, True, True, patch=14, align=64)
R["dinov2_g_params_M"] = round(g["params"] / 1e6, 1)
R["vit7b_over_g_param_ratio"] = round(models[-1]["params"] / g["params"], 2)

# ---------------------------------------------------------------- 2. 학습 토큰·FLOPs·GPU 시간(부록 C, 표 20)
tok_global, tok_local = (256 // 16) ** 2, (112 // 16) ** 2
tok_per_img = 2 * tok_global + 8 * tok_local
B = 4096
R["tokens_per_batch_M"] = round(B * tok_per_img / 1e6, 3)  # 논문: 3.7M
p7 = models[-1]
f_tok = 2 * p7["mat_per_block"] * p7["depth"]  # 토큰당 순전파 FLOPs(행렬곱만)
student = 3 * f_tok * B * tok_per_img            # 학생 순전파+역전파
teacher = f_tok * B * 2 * tok_global             # 교사 순전파(전역 크롭 2개)
per_iter = student + teacher
total = per_iter * 1_000_000
gpu_h = 61_440
eff = total / (gpu_h * 3600)
R["train_flops"] = dict(per_iter_PFLOP=round(per_iter / 1e15, 1), total_1M_iter_ZFLOP=round(total / 1e21, 3),
                        implied_TFLOPs_per_GPU=round(eff / 1e12, 0),
                        vs_h100_bf16_dense_peak_989=round(eff / 989e12, 2), vs_h100_fp8_dense_peak_1979=round(eff / 1979e12, 2),
                        note="H100 SXM 정격 값(외부 자료, 논문 미기재)을 분모로 썼고 어텐션 FLOPs와 헤드 FLOPs는 제외")
R["carbon"] = {k: dict(mwh=round(h * w * 1.1 / 1e6, 1), tco2=round(h * w * 1.1 * 0.385 / 1e6, 1))
               for k, (h, w) in {"MetaCLIP": (368640, 400), "DINOv2": (22016, 400), "DINOv3": (61440, 700)}.items()}
R["carbon"]["project_9M_gpuh_at_700W_tCO2"] = round(9e6 * 700 * 1.1 * 0.385 / 1e6, 0)
R["gpu_days_1M_iter_256gpu"] = round(gpu_h / 256 / 24, 1)

# ---------------------------------------------------------------- 3. 다중 학생 증류 비용(5.2절)
def student_cost(m):  # 학습 1스텝/이미지 FLOPs(순전파x3, 전역 2 + 지역 8 크롭)
    return 3 * (2 * gflops(m, 256) + 8 * gflops(m, 112)) * 1e9

teach_cost = 2 * gflops(p7, 256) * 1e9
stu = [student_cost(m) for m in models[:-1]]  # S, S+, B, L, H+
sep = sum(teach_cost + s for s in stu)
sh = teach_cost + sum(stu)
R["multi_student"] = dict(students=[m["name"] for m in models[:-1]], teacher_per_img_TFLOP=round(teach_cost / 1e12, 2),
                          student_per_img_TFLOP=[round(s / 1e12, 3) for s in stu],
                          separate_total_TFLOP=round(sep / 1e12, 2), shared_total_TFLOP=round(sh / 1e12, 2),
                          saving_x=round(sep / sh, 2), saving_formula="(K-1)*C_T / (separate) ; K=5",
                          teacher_over_ViT_S_fwd_256=round(gflops(p7, 256) / gflops(models[0], 256), 0))

# ---------------------------------------------------------------- 4. Gram 손실 식 검산
rng = np.random.default_rng(0)
P, d = 64, 128


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


XS, XG = unit(rng.normal(size=(P, d))), unit(rng.normal(size=(P, d)))
fro = np.sum((XS @ XS.T - XG @ XG.T) ** 2)            # 식 (2) 그대로
mse = np.mean((XS @ XS.T - XG @ XG.T) ** 2)           # 코드 GramLoss(MSELoss)
# (a) 합 대 평균: P^2 배
# (b) 직교 변환 불변성: X_S -> X_S Q 이면 손실 불변, 정확히 0 이 되는 조건
Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
inv = np.max(np.abs((XG @ Q) @ (XG @ Q).T - XG @ XG.T))
# (c) 독립 무작위 단위 벡터의 기대 손실: 비대각 항 E[(s-g)^2]=2/d, 대각은 0
exp_mse = 2 / d * (1 - 1 / P)
# (d) 해석적 기울기 d||S-G||^2/dX = 4(S-G)X (정규화 전 X, S=XX^T) 를 유한 차분과 대조
X0 = rng.normal(size=(P, d)) * 0.3
G0 = XG @ XG.T
f = lambda X: np.sum((X @ X.T - G0) ** 2)
grad = 4 * (X0 @ X0.T - G0) @ X0
eps, num = 1e-6, np.zeros_like(X0)
for (i, j) in [(0, 0), (3, 5), (10, 100), (63, 127)]:
    E = np.zeros_like(X0); E[i, j] = eps
    num[i, j] = (f(X0 + E) - f(X0 - E)) / (2 * eps)
gerr = max(abs(num[i, j] - grad[i, j]) / (abs(grad[i, j]) + 1e-12) for (i, j) in [(0, 0), (3, 5), (10, 100), (63, 127)])
# (e) 손실 0 이면 X_S = X_G Q ? : rank 조건. P<=d 이고 G가 계수 P 이면 직교 변환 외 해가 없음
U1 = XG; Gm = U1 @ U1.T
evals = np.linalg.eigvalsh(Gm)
# (f) 논문 그림 7c 의 y 축 척도(1e-2)와 대조: Frobenius 합이면 P^2 배
P_paper = (256 // 16) ** 2
R["gram_loss"] = dict(
    fro_over_mse_ratio=round(float(fro / mse), 3), P_toy=P, P_squared=P * P,
    paper_P_global_crop_256=P_paper, paper_P_squared=P_paper ** 2,
    orth_invariance_max_abs_diff=float(inv),
    expected_mse_independent_unit_vectors_closed_form=round(exp_mse, 6), mse_toy_independent=round(float(mse), 6),
    grad_formula_max_rel_err=float(gerr), gram_rank_full=bool(evals.min() > 1e-8),
    fig7c_read_values_mse_scale="약 3e-2에서 약 0.5e-2로 하락(그림 7c y 축 1e-2 단위)",
    fig7c_if_frobenius_sum_scale=f"MSE 값 x {P_paper ** 2} = 약 {3e-2 * P_paper ** 2:.0f}에서 약 {0.5e-2 * P_paper ** 2:.0f}",
    w_gram_2_if_frobenius_sum_relative_to_dino_loss="그림 7a,b에서 iBOT 약 3, DINO 약 6: Frobenius 합이면 가중 2의 Gram 항이 다른 항의 1e3-1e4배가 됨",
)

# ---------------------------------------------------------------- 5. 표 재계산(본문 서술 대 표 숫자)
T3 = {  # ADE, Cityscapes, VOC, NYU(rmse), KITTI(rmse)
    "AM-RADIOv2.5": (53.0, 78.4, 85.4, 0.340, 2.918), "PEspatial": (49.3, 73.2, 82.7, 0.362, 3.082),
    "SigLIP2": (42.7, 64.8, 72.7, 0.494, 3.273), "PEcore": (38.9, 61.1, 69.2, 0.590, 4.119),
    "Franca": (46.3, 68.7, 82.9, 0.445, 3.140), "DINOv2": (49.5, 75.6, 83.1, 0.372, 2.624),
    "Web-DINO": (42.7, 68.3, 76.1, 0.466, 3.158), "DINOv3": (55.9, 81.1, 86.6, 0.309, 2.346)}
v3 = T3["DINOv3"]
claims = []


def claim(where, text, computed, stated, tol=0.05):
    claims.append(dict(where=where, claim=text, computed=round(computed, 3), stated=stated, match=abs(computed - stated) <= tol))


claim("표 3", "ADE20k: SSL 최강 DINOv2 대비 '6 mIoU 넘게'", v3[0] - T3["DINOv2"][0], 6.0, tol=1.0)
claim("표 3", "ADE20k: 약지도 최강(SigLIP2) 대비 '13점 넘게'", v3[0] - T3["SigLIP2"][0], 13.0, tol=1.0)
claim("표 3", "ADE20k: PEspatial 대비 '6점 넘게'", v3[0] - T3["PEspatial"][0], 6.0, tol=1.0)
claim("표 3", "ADE20k: AM-RADIO 대비 '거의 3점'", v3[0] - T3["AM-RADIOv2.5"][0], 3.0, tol=0.2)
claim("표 3", "Cityscapes: AM-RADIO 대비 '2.5점'", v3[1] - T3["AM-RADIOv2.5"][1], 2.5)
claim("표 3", "Cityscapes: 그 밖의 모든 백본 대비 '5.5점 이상'", v3[1] - T3["DINOv2"][1], 5.5)
claim("표 3", "KITTI: DINOv2 대비 RMSE 0.278", T3["DINOv2"][4] - v3[4], 0.278, tol=0.0006)
T4 = {"AM-RADIOv2.5": (59.4, 56.8), "PEspatial": (53.8, 49.6), "SigLIP2": (49.4, 42.6), "PEcore": (39.9, 23.1),
      "Franca": (54.6, 51.0), "DINOv2": (60.1, 56.1), "Web-DINO": (55.0, 32.2), "DINOv3": (64.4, 58.7)}
claim("표 4", "NAVI: DINOv2 대비 +4.3", 64.4 - 60.1, 4.3)
claim("표 4", "NAVI: PEspatial이 DINOv2보다 '-11.6% 재현율' 뒤짐", 53.8 - 60.1, -11.6)
claim("표 4", "NAVI: PEspatial이 Franca보다 -0.8", 53.8 - 54.6, -0.8)
claim("표 4", "SPair: DINOv2 대비 +2.6", 58.7 - 56.1, 2.6)
claim("표 4", "SPair: AM-RADIO 대비 +1.9", 58.7 - 56.8, 1.9)
claims[-6]["note"] = "상대 차이로 보면 (60.1-53.8)/53.8=11.7%, (53.8-60.1)/60.1=-10.5%. -11.6과 일치하는 정의를 찾지 못함"
claim("그림 14", "VOC07: DINOv3 대 이전 DINO 최고(S/16 61.1) '5.9 CorLoc 향상'", 66.1 - 61.1, 5.9)
claims[-1]["note"] = "DINO B/16(60.1) 기준 6.0, DINOv2(55.6) 기준 10.5. 5.9에 일치하는 쌍이 없음"
claim("표 5", "DAVIS-L: DINOv2 대비 +6.7", 83.3 - 76.6, 6.7)
claim("표 7", "ImageNet-R: DINOv2 대비 '+10%'", 91.1 - 81.1, 10.0, tol=0.2)
claim("표 7", "Sketch: DINOv2 대비 '+6%'", 71.3 - 65.4, 6.0, tol=0.2)
claim("표 7", "ObjectNet: DINOv2 대비 '+13%'", 79.0 - 66.4, 13.0, tol=0.5)
claim("표 7", "ImageNet val: SigLIP2 대비 '0.7점 뒤'", 89.1 - 88.4, 0.7)
claim("표 7", "ImageNet val: PE 대비 '0.9점 뒤'", 89.3 - 88.4, 0.9)
claim("표 9", "Met GAP: DINOv2 대비 +10.8", 55.4 - 44.6, 10.8)
claim("표 9", "AmsterTime: DINOv2 대비 +7.6", 56.5 - 48.9, 7.6)
claim("표 15", "CNX-T ADE20k 향상 +17.9", 42.7 - 24.8, 17.9)
claim("표 15", "CNX-L ADE20k 향상 +14.5", 47.8 - 33.3, 14.5)
claim("표 15", "CNX-T IN-ReAL(256) -0.7", 86.6 - 87.3, -0.7)
claim("표 14", "ViT-L ADE20k: 최강 경쟁(DINOv2 L)보다 '6점 넘게'", 54.9 - 48.8, 6.0, tol=0.5)
claim("표 14", "ViT-B ADE20k: 다음 경쟁보다 '약 3점'", 51.8 - 48.4, 3.0, tol=0.5)
claim("그림 9b", "L_HRef(x2)가 L_Ref(x1)보다 ADE20k '+2'", 55.7 - 53.6, 2.0, tol=0.2)
claim("표 17", "SatLidar val MAE 2.4->2.2", 2.4 - 2.2, 0.2)
claim("표 26", "저소득 대 고소득 상대 하락 '23%'", 100 * (90.9 - 69.6) / 90.9, 23.0, tol=0.5)
claim("표 26", "DINOv3 유럽 대 아프리카 상대차 '14% 넘게'", 100 * (90.7 - 76.7) / 90.7, 14.0, tol=1.5)
claim("표 26", "DINOv2 유럽 대 아프리카 상대차 '17% 넘게'", 100 * (89.7 - 74.0) / 89.7, 17.0, tol=0.6)
R["text_vs_table_claims"] = claims

# 표 22 -> 표 8 Fine-S 평균, 표 22 의 Cal101 = CUB 중복
T22 = {  # Food C10 C100 SUN Cars Aircr VOC DTD Pets Cal101 Flowers CUB, 표 22의 Avg, 표 8의 Fine-S
    "AM-RADIOv2.5": ([96.5, 99.5, 95.0, 82.8, 95.4, 91.7, 90.3, 88.6, 96.7, 98.8, 99.7, 91.5], 93.9, 93.9),
    "SigLIP2": ([97.7, 99.3, 92.7, 85.1, 96.5, 88.7, 91.0, 87.7, 98.7, 90.3, 99.7, 90.3], 93.7, 93.7),
    "PEcore": ([97.8, 99.5, 95.3, 85.2, 96.5, 92.0, 90.5, 88.2, 98.7, 93.3, 99.5, 93.3], 94.5, 94.5),
    "AIMv2": ([96.6, 99.3, 93.3, 83.4, 95.6, 84.2, 90.5, 87.4, 96.8, 90.7, 99.7, 90.7], 92.9, 92.9),
    "EVA-CLIP": ([96.9, 99.5, 95.4, 85.0, 95.4, 81.6, 90.2, 87.1, 98.4, 90.6, 99.6, 90.6], 92.9, 92.9),
    "Franca": ([89.2, 98.6, 90.4, 73.7, 89.7, 74.1, 89.4, 80.6, 93.2, 97.6, 97.8, 78.4], 87.7, 87.7),
    "DINOv2": ([95.6, 99.5, 94.5, 78.9, 94.6, 88.5, 88.4, 86.8, 96.8, 95.9, 99.7, 91.6], 92.6, 92.6),
    "Web-DINO": ([96.1, 99.5, 93.4, 77.5, 95.0, 88.8, 87.0, 79.9, 92.9, 93.1, 99.6, 78.9], 90.2, 90.2),
    "DINOv3": ([96.9, 99.6, 96.0, 81.1, 95.0, 88.2, 88.2, 87.2, 97.0, 94.8, 99.7, 92.4], 93.0, 93.0)}
f22 = {}
for k, (v, avg22, avg8) in T22.items():
    mean = float(np.mean(v))
    dup = abs(v[9] - v[11]) < 1e-9  # Cal101 열과 CUB 열이 같은 값인가
    implied_cal = 12 * avg22 - (sum(v) - v[9])  # 표기된 평균이 맞다면 Cal101 칸이 가져야 할 값(반올림 오차 +-0.6)
    f22[k] = dict(recomputed_mean=round(mean, 2), stated=avg22, abs_diff=round(abs(mean - avg22), 2), cal101_equals_cub=dup,
                  implied_cal101_if_avg_correct=round(implied_cal, 1))
R["table22_fine_s_means"] = f22

# 표 9 대 표 23(같은 수치여야 하는 열)
t9 = {"AM-RADIOv2.5": (47.5, 85.7, 30.5, 23.1), "SigLIP2": (25.1, 60.9, 13.9, 15.5), "PEcore": (32.7, 68.9, 10.6, 23.1),
      "AIMv2": (28.8, 71.4, 29.5, 14.6), "EVA-CLIP": (27.1, 65.6, 0.5, 18.9), "Franca": (14.3, 51.6, 27.2, 21.1),
      "DINOv2": (58.2, 84.6, 44.6, 48.9), "Web-DINO": (31.2, 80.3, 35.2, 30.6), "DINOv3": (60.7, 87.1, 55.4, 56.5)}
t23 = {"AM-RADIOv2.5": (50.7, 85.3, 30.5, 46.7), "SigLIP2": (25.1, 60.9, 0.0, 15.5), "PEcore": (32.7, 68.9, 10.6, 23.1),
       "AIMv2": (28.8, 71.4, 29.5, 23.1), "EVA-CLIP": (27.1, 65.6, 0.5, 18.9), "Franca": (14.3, 51.6, 27.2, 21.1),
       "DINOv2": (58.2, 84.6, 44.6, 48.9), "Web-DINO": (31.2, 80.3, 35.2, 30.6), "DINOv3": (60.7, 87.1, 55.4, 56.5)}
cols = ["Oxford-H", "Paris-H", "Met GAP", "AmsterTime"]
mm = []
for k in t9:
    for c, a, b in zip(cols, t9[k], t23[k]):
        if abs(a - b) > 1e-9:
            mm.append(dict(model=k, column=c, table9=a, table23=b))
R["table9_vs_table23_mismatch"] = mm

# 표 15 중복 행(CNX-T와 CNX-S의 DINOv3 IN-R, ObjectNet 4칸)
t15_T = (73.7, 74.1, 52.6, 58.7)
t15_S = (73.7, 74.1, 52.6, 58.7)
R["table15_T_S_identical_4_cells"] = t15_T == t15_S

# 표 18 평균
t18c = {"DOFA": [68.7, 98.4, 96.6, 55.7, 98.2, 61.6, 79.9], "Best of Prithvi-v2": [71.2, 98.8, 96.4, 54.1, 98.1, 59.1, 79.6],
        "Tolan": [66.0, 97.1, 95.2, 56.3, 94.3, 58.1, 77.8], "DINOv3 Sat L": [73.0, 96.5, 94.1, 60.6, 96.0, 57.4, 79.6],
        "DINOv3 Sat 7B": [74.0, 97.2, 94.8, 62.3, 96.1, 62.1, 81.1], "DINOv3 Web 7B": [74.6, 97.7, 97.0, 57.9, 98.3, 63.8, 81.6]}
t18s = {"DOFA": [81.2, 61.6, 58.5, 77.4, 95.1, 35.7, 68.3], "Best of Prithvi-v2": [90.2, 69.4, 59.1, 81.0, 95.3, 41.9, 72.8],
        "Tolan": [92.8, 73.7, 58.1, 83.1, 94.7, 35.1, 72.9], "DINOv3 Sat L": [94.2, 75.6, 61.8, 83.7, 95.2, 36.8, 74.5],
        "DINOv3 Sat 7B": [94.1, 76.6, 62.6, 83.4, 95.5, 37.6, 75.0], "DINOv3 Web 7B": [96.0, 76.5, 66.4, 83.7, 95.9, 36.8, 75.9]}
R["table18_means"] = {t: {k: dict(recomputed=round(float(np.mean(v[:6])), 2), stated=v[6]) for k, v in tab.items()}
                      for t, tab in (("classification", t18c), ("segmentation", t18s))}
# 15개 과제 중 12개 최고? (표 18, 19에서 DINOv3 최고값과 이전 최고 비교)
prev_cls = np.max([t18c[k][:6] for k in ("DOFA", "Best of Prithvi-v2", "Tolan")], axis=0)
dino_cls = np.max([t18c[k][:6] for k in ("DINOv3 Sat L", "DINOv3 Sat 7B", "DINOv3 Web 7B")], axis=0)
prev_seg = np.max([t18s[k][:6] for k in ("DOFA", "Best of Prithvi-v2", "Tolan")], axis=0)
dino_seg = np.max([t18s[k][:6] for k in ("DINOv3 Sat L", "DINOv3 Sat 7B", "DINOv3 Web 7B")], axis=0)
cls_win = (dino_cls > prev_cls).tolist()
seg_win = (dino_seg > prev_seg).tolist()
t19_win = [56.2 > 54.4, 71.4 > 71.9, 80.5 > 79.5]
R["eo_wins"] = dict(cls=cls_win, seg=seg_win, loveda_isaid_dior=t19_win, total=sum(cls_win) + sum(seg_win) + sum(t19_win),
                    cls_margins=[round(float(x), 1) for x in (dino_cls - prev_cls)], seg_margins=[round(float(x), 1) for x in (dino_seg - prev_seg)])

# ---------------------------------------------------------------- 6. 그림 1b: 상대 성능 격차 재계산(집계 방식 미기재)
def rel_deficit(wsl, v3, lower_better=False):
    return [100 * (1 - (v / w if lower_better else w / v)) for w, v in zip(wsl, v3)]  # wsl이 DINOv3 대비 얼마나 낮은가(%)


seg_gap = rel_deficit([42.7, 64.8, 72.7], [55.9, 81.1, 86.6])
dep_gap = rel_deficit([0.494, 3.273], [0.309, 2.346], lower_better=True)
trk_wsl = [56.1, 62.3, 62.9, 52.0, 57.3, 55.1, 28.0, 30.3, 29.2]
trk_v3 = [71.1, 79.7, 83.3, 74.1, 80.2, 80.7, 46.0, 53.9, 55.6]
trk_gap = rel_deficit(trk_wsl, trk_v3)
R["fig1b_relative_gap"] = dict(segmentation=round(float(np.mean(seg_gap)), 1), paper_seg=22,
                               depth=round(float(np.mean(dep_gap)), 1), paper_depth=33,
                               tracking=round(float(np.mean(trk_gap)), 1), paper_tracking=34,
                               note="그림 1b는 약지도 최강 모델을 DINOv3 대비 상대 성능(%)으로 표시. 집계 방식(평균 종류, 포함 데이터셋)은 본문에 없음. 여기서는 표 3, 5의 약지도 최강(SigLIP 2)을 열별로 DINOv3에 나눈 상대 결핍의 단순 평균")

# ---------------------------------------------------------------- 7. 표 14 대 7B: 증류 ViT-L과 교사 비교
t14L = dict(IN_ReaL=90.2, IN_R=88.1, Obj=74.8, Ox_H=63.1, ADE=54.9, NYU=0.352, DAVIS=79.9, NAVI=62.3, SPair=61.2)
t7B = dict(IN_ReaL=90.4, IN_R=91.1, Obj=79.0, Ox_H=60.7, ADE=55.9, NYU=0.309, DAVIS=79.7, NAVI=64.4, SPair=58.7)
R["distilled_L_vs_7B_teacher"] = {k: dict(L=t14L[k], teacher7B=t7B[k], L_minus_teacher=round(t14L[k] - t7B[k], 3)) for k in t14L}
R["distilled_L_vs_7B_teacher_note"] = "NYU는 낮을수록 좋음. 7B 수치는 표 3, 4, 5(DAVIS는 M=960px), 7, 9. 같은 평가 설정인지 논문이 명시하지 않아 대조는 근사"
t14H = dict(IN_ReaL=90.3, IN_R=90.0, Obj=78.6, Ox_H=64.5, ADE=54.8, NYU=0.352, DAVIS=79.3, NAVI=63.3, SPair=56.3)
R["H+_vs_L"] = {k: round(t14H[k] - t14L[k], 3) for k in t14L}
t14S = dict(DINOv2_S=dict(IN_ReaL=87.3, IN_R=54.0, Obj=47.8, Ox_H=39.5, ADE=45.5, NYU=0.446, DAVIS=73.6, NAVI=53.4, SPair=51.6),
            DINOv3_S=dict(IN_ReaL=87.0, IN_R=60.4, Obj=50.9, Ox_H=49.5, ADE=47.0, NYU=0.403, DAVIS=72.7, NAVI=56.3, SPair=50.4))
R["table14_S_dino_v3_minus_v2"] = {k: round(t14S["DINOv3_S"][k] - t14S["DINOv2_S"][k], 3) for k in t14S["DINOv2_S"]}

# ---------------------------------------------------------------- 8. 이항 표본 오차(데이터셋 크기는 외부 지식, 논문 미기재)
def se_pct(p, n):
    return 100 * math.sqrt(p * (1 - p) / n)


sets = {"ImageNet-val": (50_000, 0.884, 0.891, 0.893), "ImageNet-V2": (10_000, 0.814, 0.816, 0.816),
        "IN-ReaL(약 50,000)": (50_000, 0.904, 0.905, 0.904), "IN-R": (30_000, 0.911, 0.922, 0.922), "IN-A": (7_500, 0.869, 0.846, 0.890)}
bin_rows = []
for k, (n, a, b, c) in sets.items():
    sa, sb = se_pct(a, n), se_pct(b, n)
    z = (b - a) * 100 / math.sqrt(sa * sa + sb * sb)  # 독립 가정. 같은 이미지에 대한 짝 자료이면 오차는 더 작으므로 보수적
    bin_rows.append(dict(dataset=k, n_assumed=n, dinov3=a * 100, sigLIP2=b * 100, ci95_halfwidth_dinov3=round(1.96 * sa, 2), z_dinov3_vs_siglip2_unpaired=round(z, 2)))
R["binomial_checks_table7"] = bin_rows
R["binomial_note"] = "n은 공개 데이터셋 표준 크기(논문 표에 없음, 외부 지식). IN-A 비교는 PE(89.0) 대 DINOv3(86.9)도 같은 방향. z는 독립 근사"
# 그림 9b: IN1k 선형 88.2 대 88.0 / 87.9 / 88.1 (n=50,000)
se = se_pct(0.88, 50_000)
R["fig9b_in1k_noise"] = dict(se_pct_each=round(se, 3), se_diff_unpaired=round(math.sqrt(2) * se, 3),
                             diffs=[round(x - 88.2, 1) for x in (88.0, 88.0, 87.9, 88.1)],
                             note="차이 -0.1~-0.3은 이항 표본 오차 안(독립 근사 SE 0.20). 단일 실행이라 선형 프로브 초기화 분산은 미포함")

# ---------------------------------------------------------------- 9. Gram 이득 분해(그림 9b, 표 3)
dino2_ade, v3_base_ade, v3_gram_ade, v3_final_ade = 49.5, 50.3, 55.7, 55.9
R["dense_gain_decomposition_ade20k"] = dict(
    total_gain_over_dinov2_g=round(v3_final_ade - dino2_ade, 1), no_gram_7b_minus_dinov2_g=round(v3_base_ade - dino2_ade, 1),
    gram_hres_gain=round(v3_gram_ade - v3_base_ade, 1), gram_share_of_total_pct=round(100 * (v3_gram_ade - v3_base_ade) / (v3_final_ade - dino2_ade), 0),
    caveat="그림 9b 평가 설정이 표 3과 같다는 가정(두 표의 7B 수치 55.7과 55.9가 근접). 그림 9b의 기준선은 1M 스텝 7B. 그림 8b에서 읽은 약 200k 스텝 ADE20k는 약 53.")
R["fig8_fig5_read_values"] = dict(
    note="그림에서 읽은 값(오차 약 +-0.5)",
    vit7b_voc_miou={"200k": 85.5, "1M": 82.2}, vit_g_voc_miou={"200k": 84.5, "1M": 81.5},
    ade20k_original={"250k": 53.0, "1M": 50.3}, ade20k_ref={"1M+": 53.6}, ade20k_href={"1M+": 55.7},
    voc_original={"250k": 85.3, "1M": 82.1}, voc_ref={"1M+": 85.5}, voc_href={"1M+": 86.6})

with open(os.path.join(HERE, "dinov3_checks_results.json"), "w", encoding="utf-8") as fh:
    json.dump(R, fh, ensure_ascii=False, indent=1)
print(json.dumps({k: R[k] for k in ("params_flops", "tokens_per_batch_M", "train_flops", "carbon", "multi_student", "gram_loss")}, ensure_ascii=False, indent=1))
print("claims mismatches:", [c for c in claims if not c["match"]])
print("T22:", f22)
print("T9 vs T23:", mm)
print("EO:", R["eo_wins"])
print("fig1b:", R["fig1b_relative_gap"])
print("decomp:", R["dense_gain_decomposition_ade20k"])
print("binom:", bin_rows)
print("L vs 7B:", R["distilled_L_vs_7B_teacher"])
print("H+ vs L:", R["H+_vs_L"], "S:", R["table14_S_dino_v3_minus_v2"])
