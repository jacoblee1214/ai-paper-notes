"""Depth Anything (V1) 재계산: 표 전사 일관성, 평가 표본 수 대비 차이, 기여 분해, 기준선 자기 보고와의 대조,
데이터·학습 산술, 파라미터·FLOPs, 손실식(식 5-9) 성질 검산.
실행: OMP_NUM_THREADS=1 python3 analysis/table_check.py
출력: analysis/table_check_results.json. numpy와 표준 라이브러리만 쓴다. 모델 추론, 가중치, 학습 없음."""
import itertools
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
out = {}

# ------------------------------------------------------------------ 1. 논문 표 전사 (pdftotext)
DS = ["KITTI", "NYU", "Sintel", "DDAD", "ETH3D", "DIODE"]
# 표 2: (AbsRel, d1), 데이터셋 순서는 DS
T2 = {
    "MiDaS-L": [(.127, .850), (.048, .980), (.587, .699), (.251, .766), (.139, .867), (.075, .942)],
    "DA-S": [(.080, .936), (.053, .972), (.464, .739), (.247, .768), (.127, .885), (.076, .939)],
    "DA-B": [(.080, .939), (.046, .979), (.432, .756), (.232, .786), (.126, .884), (.069, .946)],
    "DA-L": [(.076, .947), (.043, .981), (.458, .760), (.230, .789), (.127, .882), (.066, .952)],
}
# 표 9 (ViT-L, AbsRel만). 행: 라벨만(교사) / +무라벨 / +무라벨+강한 증강 S / +무라벨+S+L_feat
T9 = {
    "Ll": [.085, .053, .492, .245, .134, .070],
    "Ll+Lu": [.085, .054, .481, .242, .138, .073],
    "Ll+Lu+S": [.081, .048, .469, .235, .134, .068],
    "Ll+Lu+S+Lfeat": [.076, .043, .458, .230, .127, .066],
}
# 표 6 (ViT-L): 학습 데이터셋 하나만 썼을 때 (AbsRel, d1) 6개 + 평균 AbsRel, d1 (논문 기재 평균)
T6 = {
    "BlendedMVS": ([(.089, .918), (.068, .958), (.556, .689), (.305, .731), (.148, .845), (.092, .921)], (.210, .844), 115_000),
    "DIML": ([(.099, .907), (.055, .969), (.573, .722), (.381, .657), (.142, .859), (.107, .908)], (.226, .837), 927_000),
    "HRWSI": ([(.095, .917), (.062, .966), (.502, .731), (.270, .750), (.186, .775), (.087, .935)], (.200, .846), 20_000),
    "IRS": ([(.105, .892), (.057, .970), (.568, .714), (.328, .691), (.143, .845), (.088, .926)], (.215, .840), 103_000),
    "MegaDepth": ([(.217, .741), (.071, .953), (.632, .660), (.479, .566), (.142, .852), (.104, .910)], (.274, .780), 128_000),
    "TartanAir": ([(.088, .920), (.061, .964), (.602, .723), (.332, .690), (.160, .818), (.088, .928)], (.222, .841), 306_000),
    "All labeled": ([(.085, .934), (.053, .971), (.492, .748), (.245, .771), (.134, .874), (.070, .945)], (.180, .874), 1_599_000),
}
# 표 12 (ViT-S): 허용 여백 alpha -> AbsRel 6개와 평균
T12 = {1.00: ([.085, .055, .523, .250, .134, .079], .188),
       0.85: ([.080, .053, .464, .247, .127, .076], .175),
       0.70: ([.079, .054, .482, .248, .127, .077], .178)}
# 표 13 (ViT-S): L_feat 적용 위치 (없음 / 무라벨 U / 라벨 L)
T13 = {"none": ([.083, .055, .478, .249, .133, .080], .180),
       "U": ([.080, .053, .464, .247, .127, .076], .175),
       "L": ([.084, .054, .472, .252, .133, .081], .179)}

mean = lambda v: sum(v) / len(v)
chk = {}
# 1a. 기재된 평균 대 재계산 평균
chk["T6_mean_absrel_diff"] = {k: round(mean([c[0] for c in v[0]]) - v[1][0], 4) for k, v in T6.items()}
chk["T6_mean_d1_diff"] = {k: round(mean([c[1] for c in v[0]]) - v[1][1], 4) for k, v in T6.items()}
chk["T12_mean_diff"] = {str(k): round(mean(v[0]) - v[1], 4) for k, v in T12.items()}
chk["T13_mean_diff"] = {k: round(mean(v[0]) - v[1], 4) for k, v in T13.items()}
# 1b. 같은 설정이 여러 표에 나오는 곳의 일치 (전사 값 비교)
chk["T9_row1_eq_T6_All_labeled"] = [x for x in T9["Ll"]] == [c[0] for c in T6["All labeled"][0]]
chk["T9_row4_eq_T2_DA-L"] = T9["Ll+Lu+S+Lfeat"] == [c[0] for c in T2["DA-L"]]
chk["T12_a085_eq_T2_DA-S"] = T12[0.85][0] == [c[0] for c in T2["DA-S"]][:1] + [T2["DA-S"][1][0], T2["DA-S"][2][0], T2["DA-S"][3][0], T2["DA-S"][4][0], T2["DA-S"][5][0]]
chk["T13_U_eq_T12_a085"] = T13["U"][0] == T12[0.85][0]

# 1c. V2 논문 표 2의 V1 행(`depth_anything_v2/analysis/table_check.py`의 전사 값)과 V1 표 2의 일치 (KITTI, NYU, Sintel, ETH3D, DIODE)
V2_V1 = {
    "DA-S": [(.080, .936), (.053, .972), (.464, .739), (.127, .885), (.076, .939)],
    "DA-B": [(.080, .939), (.046, .979), (.432, .756), (.126, .884), (.069, .946)],
    "DA-L": [(.076, .947), (.043, .981), (.458, .760), (.127, .882), (.066, .952)],
}
idx5 = [0, 1, 2, 4, 5]
chk["V2_table2_V1_rows_equal_V1_table2_30_values"] = all(V2_V1[m][j] == T2[m][i] for m in V2_V1 for j, i in enumerate(idx5))
out["transcription_consistency"] = chk

# ------------------------------------------------------------------ 2. 표 2 재계산
t2 = {}
for m, v in T2.items():
    ar = [c[0] for c in v]; d1 = [c[1] for c in v]
    t2[m] = {"mean_absrel_6": round(mean(ar), 4), "mean_d1_6": round(mean(d1), 4)}
for m in ("DA-S", "DA-B", "DA-L"):
    wins_a = sum(T2[m][i][0] < T2["MiDaS-L"][i][0] for i in range(6))
    ties_a = sum(T2[m][i][0] == T2["MiDaS-L"][i][0] for i in range(6))
    wins_d = sum(T2[m][i][1] > T2["MiDaS-L"][i][1] for i in range(6))
    t2[m]["vs_MiDaS_absrel_wins_of_6"] = int(wins_a)
    t2[m]["vs_MiDaS_d1_wins_of_6"] = int(wins_d)
    t2[m]["vs_MiDaS_absrel_rel_change_pct"] = {DS[i]: round(100 * (T2[m][i][0] / T2["MiDaS-L"][i][0] - 1), 1) for i in range(6)}
    t2[m]["mean_absrel_rel_change_pct"] = round(100 * (t2[m]["mean_absrel_6"] / t2["MiDaS-L"]["mean_absrel_6"] - 1), 1)
# B가 MiDaS-L보다 "분명히 우월" 한가: 칸별 AbsRel/d1
t2["B_vs_MiDaS_cellwise"] = {DS[i]: {"absrel": [T2["DA-B"][i][0], T2["MiDaS-L"][i][0]], "d1": [T2["DA-B"][i][1], T2["MiDaS-L"][i][1]]} for i in range(6)}
t2["S_beats_MiDaS_absrel_on"] = [DS[i] for i in range(6) if T2["DA-S"][i][0] < T2["MiDaS-L"][i][0]]
# 크기 순서 S<B<L 이 칸마다 단조인가 (AbsRel 감소)
mono = {}
for i, d in enumerate(DS):
    a = [T2[m][i][0] for m in ("DA-S", "DA-B", "DA-L")]
    mono[d] = "단조 개선" if a[0] > a[1] > a[2] else ("B가 최고" if a[1] < min(a[0], a[2]) else "L 이하 동점 또는 역전")
t2["size_monotone_absrel"] = mono
# MiDaS의 KITTI, NYU 칸은 학습에 쓴 데이터라 제로샷이 아님: 이 두 칸을 빼면
four = [2, 3, 4, 5]
t2["four_true_zero_shot_cells_mean_absrel"] = {m: round(mean([T2[m][i][0] for i in four]), 4) for m in T2}
out["table2"] = t2

# ------------------------------------------------------------------ 3. 기여 분해 (표 9, 표 2)
t9 = {}
for k, v in T9.items():
    t9[k] = {"mean_absrel": round(mean(v), 4)}
base = mean(T9["Ll"])
for k, v in T9.items():
    t9[k]["mean_rel_to_teacher_pct"] = round(100 * (mean(v) / base - 1), 1)
    t9[k]["per_dataset_rel_pct"] = {DS[i]: round(100 * (v[i] / T9["Ll"][i] - 1), 1) for i in range(6)}
mi = t2["MiDaS-L"]["mean_absrel_6"]
final = mean(T9["Ll+Lu+S+Lfeat"])
t9["share_of_gain_over_MiDaS"] = {
    "MiDaS_mean": mi, "teacher_mean": round(base, 4), "student_mean": round(final, 4),
    "teacher_part_pct": round(100 * (mi - base) / (mi - final), 1),
    "unlabeled_part_pct": round(100 * (base - final) / (mi - final), 1),
    "note": "교사(라벨만)와 MiDaS는 인코더(DINOv2 대 BEiT), 학습 데이터, 평가 정렬이 모두 달라 앞 몫은 단일 요인이 아님. KITTI, NYU의 MiDaS 칸은 제로샷이 아님"}
# 4칸 (진짜 제로샷)만
mi4 = mean([T2["MiDaS-L"][i][0] for i in four]); b4 = mean([T9["Ll"][i] for i in four]); f4 = mean([T9["Ll+Lu+S+Lfeat"][i] for i in four])
t9["share_of_gain_over_MiDaS_4zero_shot_cells"] = {"MiDaS": round(mi4, 4), "teacher": round(b4, 4), "student": round(f4, 4),
                                                  "unlabeled_part_pct": round(100 * (b4 - f4) / (mi4 - f4), 1)}
# 평균에서 Sintel 지배: 평균 AbsRel 변화량 중 Sintel 몫
t9["sintel_share_of_mean_change_teacher_to_student_pct"] = round(100 * (T9["Ll"][2] - T9["Ll+Lu+S+Lfeat"][2]) / sum(T9["Ll"][i] - T9["Ll+Lu+S+Lfeat"][i] for i in range(6)), 1)
# 단계별 증분 (평균 AbsRel)
steps = ["Ll", "Ll+Lu", "Ll+Lu+S", "Ll+Lu+S+Lfeat"]
t9["step_deltas_mean_absrel"] = {f"{steps[i]}->{steps[i+1]}": round(mean(T9[steps[i+1]]) - mean(T9[steps[i]]), 4) for i in range(3)}
# 표 12/13 해석
t9["T12_alpha_effect_vs_no_Lfeat_vitS"] = {"no_Lfeat(T13 none)": .180, "alpha=1.00": .188, "alpha=0.85": .175, "alpha=0.70": .178,
                                          "rel_pct_alpha1.00_vs_none": round(100 * (.188 / .180 - 1), 1), "rel_pct_alpha0.85_vs_none": round(100 * (.175 / .180 - 1), 1)}
t9["T12_sintel_share_of_alpha_diff_pct"] = {"1.00_vs_0.85": round(100 * (T12[1.0][0][2] - T12[0.85][0][2]) / sum(T12[1.0][0][i] - T12[0.85][0][i] for i in range(6)), 1),
                                           "0.70_vs_0.85": round(100 * (T12[0.7][0][2] - T12[0.85][0][2]) / sum(T12[0.7][0][i] - T12[0.85][0][i] for i in range(6)), 1)}
out["ablation_decomposition"] = t9

# ------------------------------------------------------------------ 4. 표 6: 학습 데이터 장수 대 일반화 (정확 순열 검정)
def ranks(x):
    o = sorted(range(len(x)), key=lambda i: x[i]); r = [0] * len(x)
    for p, i in enumerate(o): r[i] = p + 1
    return r
names = [k for k in T6 if k != "All labeled"]
n_img = [T6[k][2] for k in names]; ar = [T6[k][1][0] for k in names]
rn, ra = ranks(n_img), ranks(ar)
def spear(a, b):
    n = len(a); d2 = sum((x - y) ** 2 for x, y in zip(a, b)); return 1 - 6 * d2 / (n * (n * n - 1))
rho = spear(rn, ra)
perm = [spear(rn, list(p)) for p in itertools.permutations(ra)]
p_two = sum(abs(x) >= abs(rho) - 1e-12 for x in perm) / len(perm)
out["table6_size_vs_generalization"] = {"datasets": names, "n_images": n_img, "mean_absrel": ar, "spearman_rho": round(rho, 3),
                                        "exact_perm_p_two_sided": round(p_two, 3), "n_perm": len(perm),
                                        "all_labeled_vs_best_single_pct": round(100 * (.180 / .200 - 1), 1),
                                        "best_single": "HRWSI (20K)", "worst_single": "MegaDepth (128K)"}

# ------------------------------------------------------------------ 5. 평가 표본 수 대비 민감도 (이미지별 결과가 없어 가정으로 계산)
# n: NYU 654, KITTI 697, ETH3D 454, Sintel 1064, DIODE 771, DDAD 3950.
#    NYU, KITTI는 공식 저장소 파일 목록 줄 수(654, 697), DDAD는 ZoeDepth 표 7(3950), Sintel, ETH3D는 MiDaS 논문, DIODE는 ZoeDepth 표 7의 합(devkit 목록은 612).
N_EVAL = {"KITTI": 697, "NYU": 654, "Sintel": 1064, "DDAD": 3950, "ETH3D": 454, "DIODE": 771}
sens = {}
claims = {"DA-L vs MiDaS (표 2)": ("DA-L", "MiDaS-L"), "DA-B vs MiDaS (표 2)": ("DA-B", "MiDaS-L"), "DA-S vs MiDaS (표 2)": ("DA-S", "MiDaS-L"),
          "DA-L vs DA-B (표 2)": ("DA-L", "DA-B"), "DA-B vs DA-S (표 2)": ("DA-B", "DA-S")}
for cname, (a, b) in claims.items():
    rows = {}
    for i, d in enumerate(DS):
        mu = T2[b][i][0]; delta = T2[a][i][0] - T2[b][i][0]
        zs = {}
        for r in (0.3, 0.6, 1.0):  # 짝지은 이미지별 AbsRel 차이의 표준편차 = r * (기준선 평균 AbsRel)
            se = r * mu / math.sqrt(N_EVAL[d]); zs[f"r={r}"] = round(delta / se, 1)
        rows[d] = {"delta_absrel": round(delta, 3), "n": N_EVAL[d], "z": zs}
    sens[cname] = rows
out["table2_sensitivity"] = {"assumption": "짝지은 이미지별 AbsRel 차이의 표준편차 = r x 기준선 평균 AbsRel, 이미지를 독립으로 봄(장면 내 프레임 상관이 크면 z는 줄어듦). 이미지별 결과가 없어 가정으로만 계산",
                             "n_source": "KITTI 697, NYU 654: 공식 저장소 train_test_inputs 줄 수. DDAD 3950: ZoeDepth 표 7. Sintel 1064, ETH3D 454: MiDaS 논문 표 1·§4. DIODE 771: ZoeDepth 표 7(325 + 446), DIODE devkit 목록은 612",
                             "claims": sens}
# 필요한 최소 차이 (z=2, r=0.6)
out["table2_min_detectable_delta_absrel_z2"] = {d: round(2 * 0.6 * T2["MiDaS-L"][i][0] / math.sqrt(N_EVAL[d]) , 4) for i, d in enumerate(DS)}
# 장면 군집(대략): KITTI 28 주행, NYU 16 장면 종류 (공식 목록 경로 집계). 군집 수를 유효 표본으로 삼는 보수적 경우
out["scene_clusters_from_official_file_lists"] = {"KITTI_eigen_test_images": 697, "KITTI_drive_dirs": 28, "NYU_test_images": 654, "NYU_scene_type_dirs": 16}

# ------------------------------------------------------------------ 6. 미세조정(표 3, 4)과 제로샷 메트릭(표 5): 기준선 재측정 대 자기 보고
# ZoeDepth 논문(arXiv:2302.12288) 표 1(NYU), 표 3-4(제로샷), 표 2·부록에서 옮긴 자기 보고 값
zoe_pub = {
    "NYU(M12-N)": {"d1": .955, "absrel": .075, "rmse": .270, "log10": .032},
    "SUN": {"d1": .864, "absrel": .119}, "iBims": {"d1": .658, "absrel": .169},
    "HyperSim": {"d1": .292, "absrel": .410}, "vKITTI2": {"d1": .864, "absrel": .100}, "DIODE-out": {"d1": .269, "absrel": .852},
}
zoe_da = {  # DA 논문이 "우리 환경에서 재현" 이라 적은 ZoeDepth 값 (표 3, 5)
    "NYU(M12-N)": {"d1": .951, "absrel": .077, "rmse": .282, "log10": .033},
    "SUN": {"d1": .545, "absrel": .520}, "iBims": {"d1": .656, "absrel": .169},
    "HyperSim": {"d1": .302, "absrel": .407}, "vKITTI2": {"d1": .844, "absrel": .106}, "DIODE-out": {"d1": .237, "absrel": .814},
}
da_zero = {"SUN": {"d1": .660, "absrel": .500}, "iBims": {"d1": .714, "absrel": .150}, "HyperSim": {"d1": .361, "absrel": .363},
           "vKITTI2": {"d1": .913, "absrel": .085}, "DIODE-out": {"d1": .288, "absrel": .794}}
n_zoe = {"SUN": 5050, "iBims": 100, "HyperSim": 7690, "vKITTI2": 1701, "DIODE-out": 446, "NYU(M12-N)": 654}
rec = {}
for k in zoe_pub:
    pub, rep = zoe_pub[k], zoe_da[k]
    row = {"n_eval_ZoeDepth_table7": n_zoe[k], "published": pub, "reproduced_by_DA": rep}
    row["reproduced_worse_in_all_listed_metrics"] = bool(all((rep[m] < pub[m]) if m in ("d1",) else (rep[m] > pub[m]) for m in rep))
    if k in da_zero:
        row["DA_value"] = da_zero[k]
        row["DA_beats_published_ZoeDepth"] = {"absrel": da_zero[k]["absrel"] < pub["absrel"], "d1": da_zero[k]["d1"] > pub["d1"]}
        row["DA_beats_reproduced_ZoeDepth"] = {"absrel": da_zero[k]["absrel"] < rep["absrel"], "d1": da_zero[k]["d1"] > rep["d1"]}
    rec[k] = row
out["zoedepth_reproduction_vs_published"] = rec
out["SUN_RGBD_absrel_ratio_reproduced_over_published"] = round(.520 / .119, 2)
out["SUN_RGBD_DA_absrel_over_published_zoe"] = round(.500 / .119, 2)
# NYU 미세조정 표 3의 이전 최강(VPD)과의 격차
out["table3_nyu_vs_VPD"] = {"delta_absrel": round(.056 - .069, 3), "rel_pct": round(100 * (.056 / .069 - 1), 1), "n": 654,
                            "vs_published_ZoeD_M12_N_absrel_rel_pct": round(100 * (.056 / .075 - 1), 1)}
out["table4_kitti_vs_best"] = {"d1_ours": .982, "d1_best_prior": .978, "delta": .004, "absrel_ours": .046, "absrel_best_prior": .048, "n": 697,
                               "note": "표 4의 이전 최강 줄은 NDDepth/GEDepth(자기 보고). ZoeDepth* 재현 KITTI AbsRel .054, d1 .971"}

# ------------------------------------------------------------------ 7. 분할 과제 (표 7, 8, 11): 이득의 출처
out["segmentation_decomposition"] = {
    "ADE20K": {"prev_best_ViT-Adapter_BEiT-L": 58.3, "DINOv2_L_same_head": 58.8, "DepthAnything_L": 59.4,
               "gain_from_DINOv2_vs_prev_best": round(58.8 - 58.3, 1), "gain_from_MDE_training_vs_DINOv2": round(59.4 - 58.8, 1),
               "share_of_total_gain_from_MDE_training_pct": round(100 * (59.4 - 58.8) / (59.4 - 58.3), 1), "val_images": 2000,
               "note": "표 11은 DINOv2와 Depth Anything을 같은 Mask2Former 설정에서 비교. 표 8의 58.3은 다른 방법(ViT-Adapter)이라 헤드·해상도가 다름. 시드 1개"},
    "Cityscapes_ms": {"prev_best": 84.6, "ours": 86.2, "val_images": 500, "note": "표 7 m.s. 열. s.s. 84.8 대 이전 최고 83.6. Cityscapes에는 DINOv2 대조 행이 없음"},
}

# ------------------------------------------------------------------ 8. 데이터·학습 산술 (표 1, 4.1절)
lab = {"BlendedMVS": 115_000, "DIML": 927_000, "HRWSI": 20_000, "IRS": 103_000, "MegaDepth": 128_000, "TartanAir": 306_000}
unl = {"BDD100K": 8.2e6, "Google Landmarks": 4.1e6, "ImageNet-21K": 13.1e6, "LSUN": 9.8e6, "Objects365": 1.7e6, "Open Images V7": 7.8e6, "Places365": 6.5e6, "SA-1B": 11.1e6}
L_sum, U_sum = sum(lab.values()), sum(unl.values())
stu_labeled = U_sum / 2  # 배치 비율 라벨:무라벨 = 1:2, 무라벨 1회 순회
data = {"labeled_sum": L_sum, "labeled_claimed": "1.5M", "unlabeled_sum": int(U_sum), "unlabeled_claimed": "62M",
        "DIML_share_of_labeled_pct": round(100 * lab["DIML"] / L_sum, 1),
        "labeled_to_unlabeled_ratio_sets": round(U_sum / L_sum, 1),
        "student_labeled_samples_seen": int(stu_labeled), "student_labeled_epochs": round(stu_labeled / L_sum, 1),
        "student_total_samples": int(stu_labeled + U_sum),
        "teacher_samples_20_epochs": 20 * L_sum,
        "unlabeled_driving_share_pct(BDD100K)": round(100 * unl["BDD100K"] / U_sum, 1),
        "unlabeled_SA1B_share_pct": round(100 * unl["SA-1B"] / U_sum, 1)}
out["data_arithmetic"] = data

# ------------------------------------------------------------------ 9. 파라미터와 FLOPs (코드 구조에서 닫힌 식, 518x518)
def vit_params(d, L, n_tok=37 * 37 + 1):
    pe = 14 * 14 * 3 * d + d
    glob = d + n_tok * d + d
    mlp = 2 * 4 * d * d + 4 * d + d
    blk = (3 * d * d + 3 * d) + (d * d + d) + 4 * d + 2 * d + mlp
    return pe + glob + L * blk + 2 * d
def head_params(d, f, oc):
    p = sum(d * c + c for c in oc)
    p += oc[0] ** 2 * 16 + oc[0] + oc[1] ** 2 * 4 + oc[1] + oc[3] ** 2 * 9 + oc[3]
    p += sum(c * f * 9 for c in oc)
    rcu = 2 * (f * f * 9 + f)
    p += 4 * (f * f + f + 2 * rcu)
    p += f * (f // 2) * 9 + f // 2
    p += (f // 2) * 32 * 9 + 32 + 32 + 1
    return p
def vit_macs(d, L, N=37 * 37 + 1):
    return L * (4 * N * d * d + 2 * N * N * d + 8 * N * d * d) + N * 14 * 14 * 3 * d
def head_macs(f, oc, d, P=37):
    r = {1: 148, 2: 74, 3: 37, 4: 19}
    m = sum(P * P * d * c for c in oc)
    m += (P * P) * oc[0] ** 2 * 16 + (P * P) * oc[1] ** 2 * 4 + r[4] ** 2 * oc[3] ** 2 * 9
    for i, c in enumerate(oc, 1): m += r[i] ** 2 * c * f * 9
    rcu = lambda s: 2 * s * s * f * f * 9
    m += rcu(19) + 37 ** 2 * f * f + 2 * rcu(37) + 74 ** 2 * f * f + 2 * rcu(74) + 148 ** 2 * f * f + 2 * rcu(148) + 296 ** 2 * f * f
    m += 296 ** 2 * f * (f // 2) * 9 + 518 ** 2 * (f // 2) * 32 * 9 + 518 ** 2 * 32
    return m
CFG = {"S": (384, 12, 64, [48, 96, 192, 384]), "B": (768, 12, 128, [96, 192, 384, 768]), "L": (1024, 24, 256, [256, 512, 1024, 1024])}
PAPER_M = {"S": 24.8, "B": 97.5, "L": 335.3}
par = {}
for k, (d, L, f, oc) in CFG.items():
    enc, hd = vit_params(d, L), head_params(d, f, oc)
    em, hm = vit_macs(d, L), head_macs(f, oc, d)
    par[k] = {"encoder_M": round(enc / 1e6, 2), "head_M": round(hd / 1e6, 2), "total_M": round((enc + hd) / 1e6, 2), "paper_M": PAPER_M[k],
              "ratio_to_paper": round((enc + hd) / 1e6 / PAPER_M[k], 4),
              "encoder_GFLOPs_518": round(2 * em / 1e9, 1), "head_GFLOPs_518": round(2 * hm / 1e9, 1), "total_GFLOPs_518": round(2 * (em + hm) / 1e9, 1)}
out["params_flops"] = par
out["params_flops_note"] = "FLOPs = 2 x MAC, 518x518 입력(토큰 1369 + CLS), BN 없음, 활성화·보간·정규화 제외. 학습 코드가 없어 학습 FLOPs는 3x 순전파 근사"
out["midas_param_M_readme"] = 345.0
out["params_ratio_L_vs_MiDaS"] = round(335.3 / 345.0, 3)
# 학습 계산량 (ViT-L 교사·학생, 학생 크기 S/B도 따로)
F = {k: par[k]["total_GFLOPs_518"] * 1e9 for k in par}
enc_L = par["L"]["encoder_GFLOPs_518"] * 1e9
tr = {}
t_teacher = 3 * F["L"] * data["teacher_samples_20_epochs"]
t_label = F["L"] * U_sum
t_stu = {k: 3 * F[k] * data["student_total_samples"] for k in F}
t_frozen = enc_L * U_sum  # 고정 DINOv2-L 순전파가 무라벨 이미지에만 걸린다고 가정 (L_feat는 무라벨 데이터에 적용, 표 13)
tr = {"teacher_ViT-L_PFLOPs": round(t_teacher / 1e15), "pseudo_labeling_PFLOPs": round(t_label / 1e15), "frozen_DINOv2_forward_PFLOPs_assumed_L": round(t_frozen / 1e15),
      "student_PFLOPs": {k: round(v / 1e15) for k, v in t_stu.items()},
      "total_with_student_L_PFLOPs": round((t_teacher + t_label + t_frozen + t_stu["L"]) / 1e15),
      "total_with_student_L_FLOPs_sci": f"{(t_teacher + t_label + t_frozen + t_stu['L']):.2e}",
      "unlabeled_part_share_pct": round(100 * (t_label + t_frozen + 3 * F["L"] * U_sum) / (t_teacher + t_label + t_frozen + t_stu["L"]), 1),
      "caveat": "배치 크기, 학습 반복 수, 정밀도, 고정 인코더의 크기는 논문 본문에 없음. 학생이 무라벨을 한 번 순회하고 비율 1:2라는 서술만으로 표본 수를 역산"}
out["training_compute"] = tr

# ------------------------------------------------------------------ 10. 손실식 성질 (식 1-3, 5-9)
rng = np.random.default_rng(0)
loss = {}
# 10a. 식 9 특징 정렬: 코사인은 크기에 불변, 기울기는 f에 수직이고 크기 sin(theta)/|f|, 여백 이상 화소는 기울기 0
N, D = 4096, 64
fp = rng.standard_normal((N, D))
noise_scale = np.where(rng.random(N) < 0.5, 0.25, 1.6)[:, None]  # 절반은 정렬된 화소, 절반은 어긋난 화소(합성)
f = fp + noise_scale * rng.standard_normal((N, D))
def cosv(a, b): return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
c = cosv(f, fp)
alpha = 0.85
Lfeat_full = (1 - c).mean()
active = c < alpha
L_norm_HW = ((1 - c) * active).sum() / N
L_norm_active = ((1 - c) * active).sum() / max(active.sum(), 1)
loss["eq9"] = {"mean_cos": round(float(c.mean()), 3), "frac_pixels_above_margin(excluded)": round(float(1 - active.mean()), 3),
               "L_no_margin": round(float(Lfeat_full), 4), "L_margin_normalized_by_HW": round(float(L_norm_HW), 4), "L_margin_normalized_by_active": round(float(L_norm_active), 4),
               "ratio_active_over_HW_normalization": round(float(L_norm_active / L_norm_HW), 2)}
# 크기 불변과 기울기 성질 (한 화소, 해석적 기울기 대 유한 차분)
a, b = rng.standard_normal(D), rng.standard_normal(D)
cos1 = lambda x, y: x @ y / (np.linalg.norm(x) * np.linalg.norm(y))
g_an = -(b / (np.linalg.norm(a) * np.linalg.norm(b)) - cos1(a, b) * a / np.linalg.norm(a) ** 2)
eps = 1e-6; g_fd = np.array([-(cos1(a + eps * np.eye(D)[i], b) - cos1(a - eps * np.eye(D)[i], b)) / (2 * eps) for i in range(D)])
loss["eq9"]["grad_analytic_vs_finite_diff_maxabs"] = float(np.abs(g_an - g_fd).max())
loss["eq9"]["scale_invariant"] = bool(abs(cos1(3.7 * a, b) - cos1(a, b)) < 1e-12)
loss["eq9"]["grad_orthogonal_to_f"] = float(abs(g_an @ a) / (np.linalg.norm(g_an) * np.linalg.norm(a)))
loss["eq9"]["grad_norm_times_f_norm_equals_sin_theta"] = [float(np.linalg.norm(g_an) * np.linalg.norm(a)), float(math.sqrt(1 - cos1(a, b) ** 2))]
loss["eq9"]["max_sin_theta_of_excluded_pixels(alpha=0.85)"] = round(math.sqrt(1 - 0.85 ** 2), 3)
loss["eq9"]["random_features_d1024_expected_cos"] = round(float(np.mean([cos1(rng.standard_normal(1024), rng.standard_normal(1024)) for _ in range(200)])), 3)
loss["eq9"]["formula_note"] = "논문 식 9에는 여백 조건이 식에 없고 본문 한 문단에만 있음. 정규화(HW 대 활성 화소 수)도 미기재"

# 10b. 식 1-3 정렬: 아핀 불변, 식 5-8 CutMix 마스크 영역에서의 정렬 해석 두 가지
def align(d, t=None, s=None):
    t = np.median(d) if t is None else t
    s = np.mean(np.abs(d - t)) if s is None else s
    return (d - t) / s
H = W = 32
yy, xx = np.mgrid[0:H, 0:W]
dgt = 1.0 + 0.5 * np.sin(xx / 5.0) + 0.3 * np.cos(yy / 7.0)
pred = 3.7 * dgt + 2.0  # 아핀 변환만 다르고 완전히 정확한 예측
rho = lambda p, g: np.abs(align(p) - align(g)).mean()
loss["eq1_3_affine_invariance"] = float(rho(pred, dgt))
res = {}
for frac in (0.1, 0.25, 0.5, 0.75):
    h = int(round(H * math.sqrt(frac))); w = h
    M = np.zeros((H, W)); M[:h, :w] = 1
    p_eff = M.mean()
    # 해석 A: 마스크 밖을 0으로 두고 전체 HW에 대해 중앙값, 평균절대편차 계산 (식 3을 문자 그대로)
    la = np.abs(align(pred * M) - align(dgt * M)).mean()
    # 해석 B: 마스크 안 화소만으로 정렬
    idx = M.astype(bool)
    lb = np.abs(align(pred[idx]) - align(dgt[idx])).mean()
    res[f"area_frac={p_eff:.2f}"] = {"literal_masked_alignment_loss": round(float(la), 4), "region_alignment_loss": round(float(lb), 12),
                                     "median_of_masked_map_is_zero": bool(np.median(pred * M) == 0)}
loss["eq7_masked_alignment_two_readings"] = res
# 식 8: 두 항의 가중 평균. 각 항의 rho가 이미 1/HW 합이라면 면적 비율이 두 번 곱해짐
w2 = {}
for p in (0.1, 0.25, 0.5, 0.75):
    w2[f"p={p}"] = {"weights_sum_if_rho_per_region_mean": 1.0, "effective_weight_sum_if_rho_has_1_over_HW": round(p * p + (1 - p) ** 2, 3)}
loss["eq8_double_area_weighting"] = w2
# CutMix 상자 면적 분포는 본문에 없음 (원 CutMix는 Beta(1,1)에서 lam을 뽑고 면적 1-lam). 그 가정에서 해석 "1/HW" 의 기대 가중합
lam = np.linspace(0.0005, 0.9995, 2000)  # 균등 격자 = Beta(1,1) 적분
loss["eq8_expected_effective_weight_sum_if_area_uniform"] = round(float(np.mean(lam ** 2 + (1 - lam) ** 2)), 3)
out["loss_checks"] = loss

# ------------------------------------------------------------------ 11. 라벨-무라벨 배치와 합 가중
out["overall_loss_note"] = "논문: 전체 손실은 L_l, L_u, L_feat의 평균(\"average combination\"). 배치 라벨:무라벨 = 1:2, 라벨 데이터에는 수평 뒤집기만."

json.dump(out, open(os.path.join(HERE, "table_check_results.json"), "w"), ensure_ascii=False, indent=1)
print("ok")
