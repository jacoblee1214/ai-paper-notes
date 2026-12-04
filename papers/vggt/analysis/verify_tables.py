"""VGGT (arXiv:2503.11651v1) 표 재계산과 표본 오차 점검. 표준 라이브러리만 쓴다.

실행: python3 analysis/verify_tables.py   -> analysis/verify_tables_results.json
모든 입력 수치는 논문 표(괄호 안 표 번호)에서 옮긴 것이다. 장면·영상·쌍의 수는 논문에 없는 경우가 많아서
EXTERNAL 로 표시한 값은 외부 지식(미확인)이고, 쓰지 않아도 결론이 서도록 민감도 격자로 계산한다.
장면별 결과는 공개되지 않아서 짝지음 차이의 표준편차 σ_d 는 가정값이다.
"""
import json
import math
from pathlib import Path

OUT = Path(__file__).with_name("verify_tables_results.json")
R = {}


def z_of(delta, sigma_d, n):
    return delta / (sigma_d / math.sqrt(n))


def n_needed(delta, sigma_d, z=2.0):
    return math.ceil((z * sigma_d / delta) ** 2)


# ---------------------------------------------------------------- 표 1: RealEstate10K / CO3Dv2 AUC@30 (10 프레임)
T1 = {  # 이름: (Re10K, CO3Dv2, 시간 s, 테스트 시 최적화 여부, 동시기 연구 여부)
    "Colmap+SPSG": (45.2, 25.3, 15, True, False),
    "PixSfM": (49.4, 30.1, 20, True, False),
    "PoseDiff": (48.0, 66.5, 7, False, False),
    "DUSt3R": (67.7, 76.7, 7, True, False),
    "MASt3R": (76.4, 81.8, 9, True, False),
    "VGGSfM v2": (78.9, 83.4, 10, True, False),
    "MV-DUSt3R": (71.3, 69.5, 0.6, False, True),
    "CUT3R": (75.3, 82.8, 0.6, False, True),
    "FLARE": (78.8, 83.3, 0.5, False, True),
    "Fast3R": (72.7, 82.5, 0.2, False, True),
}
ours_ff = (85.3, 88.2)
ours_ba = (93.5, 91.8)
best_re = max(T1.items(), key=lambda kv: kv[1][0])
best_co = max(T1.items(), key=lambda kv: kv[1][1])
gap_re = round(ours_ff[0] - best_re[1][0], 1)
gap_co = round(ours_ff[1] - best_co[1][1], 1)
R["table1"] = {
    "best_baseline_Re10K": [best_re[0], best_re[1][0]], "ours_FF_gap_Re10K": gap_re,
    "best_baseline_CO3Dv2": [best_co[0], best_co[1][1]], "ours_FF_gap_CO3Dv2": gap_co,
    "ours_BA_minus_FF": {"Re10K": round(ours_ba[0] - ours_ff[0], 1), "CO3Dv2": round(ours_ba[1] - ours_ff[1], 1)},
    "gap_to_DUSt3R_FF": {"Re10K": round(ours_ff[0] - 67.7, 1), "CO3Dv2": round(ours_ff[1] - 76.7, 1)},
    "gap_to_MASt3R": {"Re10K": round(ours_ff[0] - 76.4, 1), "CO3Dv2": round(ours_ff[1] - 81.8, 1)},
    "gap_to_best_non_concurrent": {
        "Re10K": round(ours_ff[0] - max(v[0] for k, v in T1.items() if not v[4]), 1),
        "CO3Dv2": round(ours_ff[1] - max(v[1] for k, v in T1.items() if not v[4]), 1)},
    "time_speedup_vs_VGGSfMv2": round(10 / 0.2, 1),
    "time_ratio_BA": round(1.8 / 0.2, 1),
}
# 필요한 장면 수 n (z=2) 와 가정 σ_d. AUC@30 은 장면(시퀀스)당 0-100 점수라서 σ_d 가 15-35 정도라고 가정.
R["table1_n_needed_for_z2"] = {
    f"Re10K gap {gap_re} / σ_d={s}": n_needed(gap_re, s) for s in (15, 25, 35)}
R["table1_n_needed_for_z2"].update({f"CO3Dv2 gap {gap_co} / σ_d={s}": n_needed(gap_co, s) for s in (15, 25, 35)})
R["table1_note"] = (
    "논문은 장면 수를 적지 않는다. 필요한 장면 수는 위와 같고, 표준 테스트 세트가 수백 개 단위이면(외부 지식, 미확인) "
    "표본 오차로 뒤집히는 격차는 아니다. 문제는 표본 오차가 아니라 비교 조건이다: (1) CO3Dv2 는 VGGT 와 학습 기반 기준선의 "
    "학습 데이터에 들어 있다(논문 §4.1 'trained on Co3Dv2'). (2) 공식 평가 코드(evaluation 브랜치)는 41개 학습 범주의 test 시퀀스에서 "
    "시퀀스당 10 프레임을 무작위로 뽑고 범주 평균을 낸다. (3) 동시기 연구(‡)는 같은 해상도·프레임 수인지 논문에 없다.")

# ---------------------------------------------------------------- 표 2: DTU
T2 = {  # Acc, Comp, Overall(논문), GT 카메라 사용
    "Gipuma": (0.283, 0.873, 0.578, True), "MVSNet": (0.396, 0.527, 0.462, True), "CIDER": (0.417, 0.437, 0.427, True),
    "PatchmatchNet": (0.427, 0.377, 0.417, True), "MASt3R": (0.403, 0.344, 0.374, True), "GeoMVSNet": (0.331, 0.259, 0.295, True),
    "DUSt3R": (2.677, 0.805, 1.741, False), "Ours": (0.389, 0.374, 0.382, False),
}
R["table2_overall_recalc"] = {k: {"paper": v[2], "mean(Acc,Comp)": round((v[0] + v[1]) / 2, 4),
                                  "일치(반올림 0.001)": abs(round((v[0] + v[1]) / 2, 3) - v[2]) <= 0.0011}
                              for k, v in T2.items()}
with_cam = {k: v[2] for k, v in T2.items() if v[3]}
better_than = [k for k, v in with_cam.items() if T2["Ours"][2] < v]
worse_than = [k for k, v in with_cam.items() if T2["Ours"][2] >= v]
R["table2_inconsistency"] = ("논문 표 2 의 PatchmatchNet 행은 Acc 0.427, Comp 0.377, Overall 0.417 이다. 평균은 0.402 라서 "
                             "표의 Overall 이 평균과 0.015 어긋난다. 나머지 7개 행은 평균과 일치한다. 이 행에서 VGGT(0.382)가 이기는 결론은 바뀌지 않는다.")
R["table2_rank"] = {"VGGT 가 이긴 GT 카메라 방법": better_than, "VGGT 가 진 GT 카메라 방법": worse_than,
                    "DUSt3R 대비 Overall 감소 %": round((1 - 0.382 / 1.741) * 100, 1),
                    "GeoMVSNet 대비 Overall 비": round(0.382 / 0.295, 3), "MASt3R 대비 Overall 차": round(0.382 - 0.374, 3)}

# ---------------------------------------------------------------- 표 3: ETH3D 점 지도 (10 프레임)
T3 = {"DUSt3R": (1.167, 0.842, 1.005, 7), "MASt3R": (0.968, 0.684, 0.826, 9),
      "Ours (Point)": (0.901, 0.518, 0.709, 0.2), "Ours (Depth+Cam)": (0.873, 0.482, 0.677, 0.2)}
R["table3_overall_recalc"] = {k: {"paper": v[2], "mean": round((v[0] + v[1]) / 2, 4),
                                  "일치": abs(round((v[0] + v[1]) / 2, 3) - v[2]) <= 0.0011} for k, v in T3.items()}
R["table3_gains"] = {
    "Point vs MASt3R Overall %": round((1 - 0.709 / 0.826) * 100, 1),
    "Depth+Cam vs MASt3R Overall %": round((1 - 0.677 / 0.826) * 100, 1),
    "Depth+Cam vs Point Overall (절대, 상대 %)": [round(0.709 - 0.677, 3), round((1 - 0.677 / 0.709) * 100, 1)],
    "Depth+Cam vs Point Acc 상대 %": round((1 - 0.873 / 0.901) * 100, 1),
    "Depth+Cam vs Point Comp 상대 %": round((1 - 0.482 / 0.518) * 100, 1),
}
R["table3_time_check"] = {
    "표 3 시간 s (10 프레임)": 0.2,
    "표 9 N=10 백본 s": 0.14,
    "표 9 본문 DPT 헤드 s/프레임": 0.03,
    "깊이 헤드 하나 + 카메라 헤드(백본의 약 5%) 합 추정 s": round(0.14 * 1.05 + 10 * 0.03, 2),
    "해석": "표 3 의 '~0.2 s' 는 깊이+카메라 경로의 표 9 환산(약 0.45 s)보다 작다. 해상도·청크·측정 구간이 다를 수 있고 논문에 정의가 없다.",
}

# ---------------------------------------------------------------- 표 4: ScanNet-1500 (Roma 대비)
T4 = {"Roma": (31.8, 53.4, 70.9), "Ours": (33.9, 55.2, 73.4), "CasMTR": (27.1, 47.0, 64.4), "DKM": (29.4, 50.7, 68.3)}
d4 = [round(a - b, 1) for a, b in zip(T4["Ours"], T4["Roma"])]
N4 = 1500  # 'ScanNet-1500' 이름에서의 쌍 수 (EXTERNAL: 미확인)
R["table4"] = {"Ours - Roma (AUC@5, @10, @20)": d4, "쌍 수(이름에서, 미확인)": N4,
               "z 격자 (σ_d = 쌍당 점수 차이 표준편차, 0-100 점 단위)": {
                   f"σ_d={s}": [round(z_of(d, s, N4), 2) for d in d4] for s in (20, 30, 40, 50)}}
R["table4_note"] = ("AUC@t 는 쌍당 max(회전오차, 병진방향오차) 가 임계 t 이하인 비율을 임계값에 대해 적분한 값이라 쌍당 점수의 평균이다. "
                    "σ_d 40 이상이면 z 2 안팎이라 +2점 격차는 경계다. 본문은 'highest accuracy among all baselines' 라고만 쓴다.")

# ---------------------------------------------------------------- 표 5·6 ETH3D 절제 (Overall, 10 프레임, 단일 실행)
T5 = {"Cross-Attention": (1.287, 0.835, 1.061), "Global only": (1.032, 0.621, 0.827), "Alternating (AA)": (0.901, 0.518, 0.709)}
T6 = {"w/o camera": (1.042, 0.627, 0.834), "w/o depth": (0.920, 0.534, 0.727), "w/o track": (0.976, 0.603, 0.790), "full": (0.901, 0.518, 0.709)}
R["table5_overall_recalc"] = {k: {"paper": v[2], "mean": round((v[0] + v[1]) / 2, 4)} for k, v in T5.items()}
R["table6_overall_recalc"] = {k: {"paper": v[2], "mean": round((v[0] + v[1]) / 2, 4)} for k, v in T6.items()}
R["table5_6_same_full_row"] = "표 3 'Ours (Point)', 표 5 AA, 표 6 full 이 모두 0.901 / 0.518 / 0.709 로 같다(같은 모형을 재사용)."
N_ETH = 13  # EXTERNAL: ETH3D 고해상도 다중 시점 훈련 장면 수(논문에 없음, 미확인)
d5 = {"AA vs Global only": 0.827 - 0.709, "AA vs Cross-Attn": 1.061 - 0.709,
      "full vs w/o camera": 0.834 - 0.709, "full vs w/o track": 0.790 - 0.709, "full vs w/o depth": 0.727 - 0.709}
R["table5_6_deltas_overall"] = {k: round(v, 3) for k, v in d5.items()}
R["table5_6_max_sigma_d_for_z2"] = {
    f"{k} (n={n})": round(v * math.sqrt(n) / 2, 3) for k, v in d5.items() for n in (N_ETH, 25)}
R["table5_6_note"] = (
    "ETH3D 장면 수와 장면별 결과가 논문에 없다. n=13(외부 지식, 미확인)이면 z>=2 가 되려면 장면별 짝지음 Overall 차이의 표준편차가 "
    "AA 대 global-only 에서 0.21 이하, 깊이 제거(0.018)에서는 0.03 이하여야 한다. 장면별 Chamfer 값이 장면마다 크게 다르므로 "
    "깊이 헤드의 기여는 표만으로 검정할 수 없다. 전부 단일 학습 실행이라 시드 분산이 빠져 있다.")

# ---------------------------------------------------------------- 표 7: 새 시점 합성 (GSO)
T7 = {"LGM": (21.44, 0.832, 0.122, 256), "GS-LRM": (29.59, 0.944, 0.051, 256), "LVSM": (31.71, 0.957, 0.027, 256), "Ours-NVS*": (30.41, 0.949, 0.033, 224)}
R["table7"] = {"Ours - LVSM PSNR": round(30.41 - 31.71, 2), "Ours - GS-LRM PSNR": round(30.41 - 29.59, 2),
               "해상도": "Ours 224, 다른 방법 256 (같은 조건 아님)", "학습 데이터": "Ours 는 Objaverse 의 약 20% 규모 내부 데이터",
               "입력 카메라": "Ours 는 입력 카메라 미사용, 다른 방법은 사용"}

# ---------------------------------------------------------------- 표 8: TAP-Vid (AJ, δ_avg^vis, OA)
T8 = {"TAPTR": [(49.0, 64.4, 85.2), (60.8, 76.2, 87.0), (63.0, 76.1, 91.1)],
      "LocoTrack": [(52.9, 66.8, 85.3), (69.7, 83.2, 89.5), (62.9, 75.3, 87.2)],
      "BootsTAPIR": [(54.6, 68.4, 86.5), (70.8, 83.0, 89.9), (61.4, 73.6, 88.7)],
      "CoTracker": [(49.6, 64.3, 83.3), (67.4, 78.9, 85.2), (61.8, 76.1, 88.3)],
      "CoTracker+Ours": [(57.2, 69.0, 88.9), (72.1, 84.0, 91.6), (64.7, 77.5, 91.4)]}
DS = ["Kinetics", "RGB-S", "DAVIS"]
NV = {"Kinetics": 1189, "RGB-S": 50, "DAVIS": 30}   # EXTERNAL: TAP-Vid 영상 수(논문에 없음, 미확인)
gain = {}
for i, ds in enumerate(DS):
    a, b = T8["CoTracker+Ours"][i], T8["CoTracker"][i]
    gain[ds] = {"AJ": round(a[0] - b[0], 1), "δ": round(a[1] - b[1], 1), "OA": round(a[2] - b[2], 1)}
R["table8_gain_vs_CoTracker"] = gain
R["table8_z_grid_AJ"] = {}
for i, ds in enumerate(DS):
    g = gain[ds]["AJ"]
    R["table8_z_grid_AJ"][ds] = {"n(미확인)": NV[ds], **{f"σ_d={s}": round(z_of(g, s, NV[ds]), 2) for s in (10, 15, 20, 25)}}
best_other = {ds: max((k for k in T8 if k != "CoTracker+Ours"), key=lambda k, i=i: T8[k][i][0]) for i, ds in enumerate(DS)}
R["table8_ours_vs_best_other_AJ"] = {
    ds: {"best_other": best_other[ds], "AJ other": T8[best_other[ds]][i][0], "AJ ours": T8["CoTracker+Ours"][i][0],
         "diff": round(T8["CoTracker+Ours"][i][0] - T8[best_other[ds]][i][0], 1)} for i, ds in enumerate(DS)}
R["table8_note"] = ("CoTracker 대 CoTracker+Ours 는 특징 추출기가 다르다(작은 CNN 대 1.2B VGGT 백본). 같은 용량 비교가 아니고 VGGT 의 사전학습 "
                    "데이터(Kubric, PointOdyssey 포함)가 섞인다. 질의 방식(first/strided)과 해상도는 논문에 없다.")

# ---------------------------------------------------------------- 표 9: 시간·메모리 (arch_cost.py 가 적합). 여기서는 주장 점검.
T9_N = [1, 2, 4, 8, 10, 20, 50, 100, 200]
T9_T = [0.04, 0.05, 0.07, 0.11, 0.14, 0.31, 1.04, 3.12, 8.75]
R["table9_scaling"] = {
    "시간 비 t(200)/t(100)": round(8.75 / 3.12, 2), "시간 비 t(100)/t(50)": round(3.12 / 1.04, 2), "시간 비 t(50)/t(20)": round(1.04 / 0.31, 2),
    "순수 2차(4배)와 선형(2배) 사이": "N 이 2배일 때 2.8배, 3.0배, 2.8배 -> 선형과 2차의 혼합",
    "프레임당 시간 ms": {n: round(t / n * 1000, 1) for n, t in zip(T9_N, T9_T)},
}
R["claim_under_1s"] = {
    "그림 1 캡션": "up to hundreds of images ... in less than a second",
    "표 9 백본만, 1 s 를 넘는 최소 N": next(n for n, t in zip(T9_N, T9_T) if t > 1.0),
    "N=100 백본 s": 3.12, "N=200 백본 s": 8.75,
    "해석": "표 9 로는 약 48 프레임까지만 1초 안이고(백본만), DPT 헤드를 하나 켜면 약 22 프레임까지다. 100-200 프레임은 3-9초(헤드 제외)이다.",
}

# ---------------------------------------------------------------- 표 10: IMC phototourism
T10 = {"VGGT": (39.23, 52.74, 71.26), "VGGT+BA": (66.37, 75.16, 84.91), "VGGSfMv2": (59.32, 67.78, 76.82), "VGGSfM": (45.23, 58.89, 73.92),
       "MASt3R": (30.25, 46.79, 57.42), "DUSt3R": (13.46, 21.24, 35.62), "DFSfM(LoFTR)": (46.55, 58.74, 72.19),
       "PixSfM(SP+SG)": (45.19, 57.22, 70.47), "COLMAP": (23.58, 32.66, 44.79)}
R["table10"] = {
    "VGGT FF - VGGSfMv2 (AUC@3, @5, @10)": [round(a - b, 2) for a, b in zip(T10["VGGT"], T10["VGGSfMv2"])],
    "VGGT FF - DFSfM (LoFTR)": [round(a - b, 2) for a, b in zip(T10["VGGT"], T10["DFSfM(LoFTR)"])],
    "VGGT FF - PixSfM(SP+SG)": [round(a - b, 2) for a, b in zip(T10["VGGT"], T10["PixSfM(SP+SG)"])],
    "VGGT+BA - VGGSfMv2": [round(a - b, 2) for a, b in zip(T10["VGGT+BA"], T10["VGGSfMv2"])],
    "BA 이득 (AUC@3, @5, @10)": [round(a - b, 2) for a, b in zip(T10["VGGT+BA"], T10["VGGT"])],
    "FF 가 이기는 기준선 수 (AUC@3 / @5 / @10, 테스트 시 최적화 기준선 포함)": [
        sum(1 for k, v in T10.items() if not k.startswith("VGGT") and T10["VGGT"][j] > v[j]) for j in range(3)],
    "총 기준선 수": len([k for k in T10 if not k.startswith("VGGT")]),
}
R["table10_note"] = ("IMC 에서는 피드포워드가 느슨한 임계값(AUC@10)에서만 여러 최적화 기준선을 넘고 VGGSfMv2 에는 진다. "
                     "엄격한 AUC@3 에서는 -20.1, AUC@5 에서는 -15.0 이다. BA 를 붙이면 세 임계값 모두 VGGSfMv2 를 +7~8 넘는다. "
                     "'forward 한 번으로 최적화 기반을 이긴다' 는 Re10K/CO3Dv2/ETH3D 에서 맞고 IMC 에서는 BA 가 필요하다. "
                     "IMC 장면 수는 논문에 없다.")

# ---------------------------------------------------------------- 학습·평가 설정 산술
R["training_arith"] = {
    "A100 GPU-시간 (64 x 9일)": 64 * 9 * 24,
    "스텝 160K, 워밍업 8K 비율": round(8_000 / 160_000, 3),
    "프레임 샘플 수 (GPU당 48 가정, 스텝 160K, 64 GPU)": 48 * 64 * 160_000,
    "코드 기본 설정 워밍업 비율": 0.05,
}
R["readme_vs_paper_CO3D_AUC30"] = {
    "논문 표 1 피드포워드": 88.2, "evaluation 브랜치 README 전체 평가": 89.5, "README 메인 (원 체크포인트, 빠른 평가 10시퀀스/범주)": 89.98,
    "README 상업 체크포인트": 90.37, "차이 (89.5 - 88.2)": 1.3,
    "해석": "저자는 1.3점 차이를 '구현 차이' 로 설명한다. 이 차이는 표 1 의 VGGT 대 FLARE(83.3) 격차(4.9)의 약 27% 라서, 코드와 논문 평가 조건이 달랐음을 뜻한다."}

OUT.write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({k: R[k] for k in ("table1", "table2_rank", "table3_gains", "table4", "table5_6_deltas_overall",
                                     "table8_gain_vs_CoTracker", "table8_z_grid_AJ", "table10")}, ensure_ascii=False, indent=1)[:5500])
