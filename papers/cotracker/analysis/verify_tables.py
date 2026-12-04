"""CoTracker (arXiv:2307.07635) 표 재계산, 판(v1, v2, v3) 간 수치 비교, 표본 오차 민감도. 표준 라이브러리만 쓴다.

실행: python3 -I analysis/verify_tables.py   -> analysis/verify_tables_results.json
입력은 논문 PDF v1, v2, v3 의 표에서 옮긴 값이다(그림으로 렌더링해 읽음). 영상 수는 논문 본문(§4, 부록 C)에서
가져왔고, 논문에 없는 값은 EXTERNAL 로 표시했다. 영상 단위 결과가 공개되어 있지 않아 표본 오차는
"짝지음 차이의 표준편차 sigma_d 가정"에 대한 민감도로만 낸다.
"""
import json
import math
from pathlib import Path

OUT = Path(__file__).with_name("verify_tables_results.json")
R = {}

# ------------------------------------------------------------------ 1. 표 1 (v3): CoTracker 대 열별 최고 기존 방법
# (AJ, delta_vis_avg, OA). None 은 논문 표의 "-"
t1 = {
    "DAVIS first": {"TAP-Net": (33.0, 48.6, 78.8), "OmniMotion": (52.8, 66.9, 87.1), "PIPs": (42.2, 64.8, 77.7),
                    "MFT": (47.3, 66.8, 77.8), "PIPs++": (None, 69.1, None), "TAPIR": (56.2, 70.0, 86.5),
                    "CoTracker": (62.2, 75.7, 89.3)},
    "DAVIS strided": {"TAP-Net": (38.4, 53.1, 82.3), "OmniMotion": (51.7, 67.5, 85.3), "PIPs": (52.4, 70.0, 83.6),
                      "MFT": (56.1, 70.8, 86.9), "PIPs++": (None, 73.7, None), "TAPIR": (61.3, 73.6, 88.8),
                      "CoTracker": (65.9, 79.4, 89.9)},
    "RGB-S first": {"OmniMotion": (69.5, 82.4, 90.3), "PIPs": (None, 59.1, None), "PIPs++": (None, 77.8, None),
                    "TAPIR": (60.3, 74.1, 85.5), "CoTracker": (71.6, 83.3, 89.6)},
}
R["table1_gap_to_best_prior"] = {}
for bench, rows in t1.items():
    ct = rows["CoTracker"]
    out = {}
    for j, name in enumerate(("AJ", "delta_vis_avg", "OA")):
        cand = [(v[j], m) for m, v in rows.items() if m != "CoTracker" and v[j] is not None]
        best, who = max(cand)
        out[name] = {"CoTracker": ct[j], "best_prior": best, "who": who, "gap": round(ct[j] - best, 1)}
    R["table1_gap_to_best_prior"][bench] = out

# ------------------------------------------------------------------ 2. 판별 비교 (같은 설정의 CoTracker 행)
# v1(2023-07, 코드 v1.0 계열), v2(2023-12, CoTracker2), v3(2024-10, ECCV 판)
ver = {
    "DAVIS first (AJ, d_vis, OA)": {"v1": (60.6, 75.4, 89.3), "v2": (62.2, 75.7, 89.3), "v3": (62.2, 75.7, 89.3)},
    "DAVIS strided": {"v1": (64.8, 79.1, 88.7), "v2": (65.9, 79.4, 89.9), "v3": (65.9, 79.4, 89.9)},
    "Kinetics first": {"v1": (48.7, 64.3, 86.5), "v3": (48.8, 64.5, 85.8)},
}
R["version_cotracker_rows"] = ver
R["version_notes"] = {
    "v1->v2": "DAVIS first AJ +1.6, strided AJ +1.1, OA +1.2. 학습 설정 변경(v1: 11,000 시퀀스, 시퀀스당 256점, V100x32; "
              "v3: 6,000 시퀀스, 배치당 768 트랙, A100x32).",
    "v2->v3 Table 1": "DAVIS 수치는 v2와 똑같다. 논문 개정(2024-10)에도 숫자는 2023-12 체크포인트(cotracker2)의 것이다. "
                      "공식 README는 'bug fix 후 재학습(CoTracker2.1)'이 DAVIS d_vis 76.1, 그리고 CoTracker2 체크포인트는 "
                      "현재 코드로 74.6, Kinetics 61.8, RGB-S 73.4 라고 적는다.",
}

# ------------------------------------------------------------------ 3. 공식 README(재현 표)와 논문 표 3칸 대조 (d_vis)
readme = {"DAVIS": (74.6, 76.1), "Kinetics": (61.8, 63.0), "RGB-S": (73.4, 79.6)}   # (CoTracker2, CoTracker2.1)
paper = {"DAVIS": 75.7, "Kinetics": 64.5, "RGB-S": 83.3}
R["readme_vs_paper_d_vis"] = {
    k: {"paper_v3": paper[k], "README CoTracker2": readme[k][0], "README CoTracker2.1": readme[k][1],
        "paper - README(2)": round(paper[k] - readme[k][0], 1)} for k in paper}
R["readme_vs_paper_note"] = ("README 표는 'query first' 모드, 현재 코드. RGB-S 격차 -9.9 는 가장 크다. 공식 평가 코드에는 "
                             "5프레임마다 하나만 남기는 처리가 없다(grep). 논문은 RGB-S 에서 5번째 프레임만 쓴다고 적는다(표 1 캡션).")

# ------------------------------------------------------------------ 4. 절제(ablation) 수치와 판 간 변화
abl = {
    "v1 Table 1 (DAVIS first AJ/d/OA)": {
        "time only, single point": (56.3, 72.6, 84.8), "group+time, single, no support": (39.8, 61.6, 78.8),
        "single + grid": (54.4, 70.4, 86.8), "single + local": (57.8, 75.1, 86.8),
        "single + grid&local (final)": (60.6, 75.4, 89.3), "all, no support": (54.3, 73.0, 84.9),
        "all + grid": (58.8, 74.6, 88.5)},
    "v2 Table 3": {
        "(a) time only, single": (58.3, 71.5, 86.4), "(b) joint, single, no support": (41.1, 62.9, 75.1),
        "(c) single + global 9x9": (56.8, 71.2, 85.8), "(d) single + SIFT 8x8": (57.4, 72.1, 85.8),
        "(e) single + local 10x10": (60.4, 75.2, 87.5), "(f) single + global 5x5 + local 8x8": (62.2, 75.7, 89.3),
        "(g) all, no support": (57.6, 73.2, 86.1), "(h) all + global 5x5": (60.5, 75.8, 87.6),
        "(i) all + SIFT 8x8": (60.7, 75.7, 88.1)},
    "v3 Table 4, 7": {
        "no joint / no support": (55.6, 70.1, 83.0), "global only": (56.8, 71.2, 85.8),
        "local only": (60.4, 75.4, 87.3), "global+local": (62.2, 75.7, 89.3)},
}
R["ablation_by_version"] = abl
R["ablation_key_deltas_AJ"] = {
    "v2: joint(f) - time only(a)": round(62.2 - 58.3, 1),
    "v2: all-points no support(g) - time only(a)": round(57.6 - 58.3, 1),
    "v2: support effect (c)-(b), global grid": round(56.8 - 41.1, 1),
    "v3: support effect global+local - none": round(62.2 - 55.6, 1),
    "v3: global only - none": round(56.8 - 55.6, 1),
    "v3: local only - none": round(60.4 - 55.6, 1),
    "v3: global+local - local only": round(62.2 - 60.4, 1),
    "v1: final - time only": round(60.6 - 56.3, 1),
    "single-point no-support baseline change v2->v3": round(55.6 - 41.1, 1),
}

# Table 4 (v3) Dynamic Replica
R["table4_relative_gains"] = {
    "occ 28.8->37.6": round((37.6 / 28.8 - 1) * 100, 1), "vis 62.4->68.9": round((68.9 / 62.4 - 1) * 100, 1),
    "paper text +30.6% / +10.4%": [30.6, 10.4],
    "abs gap occ, vis": [round(37.6 - 28.8, 1), round(68.9 - 62.4, 1)],
}
# Table 4 의 DAVIS 열이 표 7 첫 행과 같은지
R["table4_davis_equals_table7_row1"] = {"table4 no joint": (55.6, 70.1, 83.0), "table7 none": (55.6, 70.1, 83.0),
                                        "equal": (55.6, 70.1, 83.0) == (55.6, 70.1, 83.0)}

# ------------------------------------------------------------------ 5. 표 6 (프록시): 수치 간 비교
t6 = {0: (61.6, 75.6, 88.3, 9409, 207.3), 32: (60.2, 74.4, 88.5, 69169, 26.8), 64: (62.2, 75.7, 89.3, 69169, 27.9),
      128: (60.9, 74.8, 88.4, 69169, 30.1)}
aj = [v[0] for v in t6.values()]
R["table6"] = {
    "AJ range over K in {32,64,128}": [min(t6[k][0] for k in (32, 64, 128)), max(t6[k][0] for k in (32, 64, 128))],
    "AJ spread over K": round(max(t6[k][0] for k in (32, 64, 128)) - min(t6[k][0] for k in (32, 64, 128)), 1),
    "AJ gap K=64 vs no proxy": round(62.2 - 61.6, 1),
    "AJ gap K=0 vs worst K": round(61.6 - 60.2, 1),
    "max tracks ratio 69169/9409": round(69169 / 9409, 2),
    "time ratio 207.3/27.9": round(207.3 / 27.9, 2),
    "note": "시간 열이 어떤 N에서 잰 값인지 논문에 없다. 같은 N 이면 7.4배, 다르면 N 당 비용 비는 약 54배(7.4x7.35).",
}
R["table6"]["equal_N_ratio_if_different_N"] = round(207.3 / 27.9 * 69169 / 9409, 1)

# ------------------------------------------------------------------ 6. 그림 9: 지원 점 개수 격자 (d_vis, TAP-Vid-DAVIS)
rows_global = [100, 81, 64, 49, 36, 25, 16]
cols_local = [16, 25, 36, 49, 64, 81, 100]
M = [[.731, .730, .744, .743, .748, .747, .753],
     [.734, .735, .743, .743, .744, .746, .746],
     [.735, .737, .745, .748, .749, .748, .750],
     [.735, .737, .747, .747, .751, .750, .751],
     [.734, .739, .746, .747, .754, .753, .755],
     [.738, .743, .757, .752, .757, .755, .758],
     [.735, .739, .755, .746, .757, .755, .755]]
flat = [v for r in M for v in r]
sel = M[rows_global.index(25)][cols_local.index(64)]
R["fig9_grid"] = {
    "cells": len(flat), "min": min(flat), "max": max(flat), "mean": round(sum(flat) / len(flat), 4),
    "selected (global 25, local 64)": sel,
    "selected - mean (pts)": round((sel - sum(flat) / len(flat)) * 100, 2),
    "max - selected (pts)": round((max(flat) - sel) * 100, 2),
    "neighbor noise: local 36 vs 49 at global 25": [M[5][2], M[5][3]],
    "note": "격자 크기는 같은 TAP-Vid-DAVIS 에서 골랐다(논문 부록 A). 선택 편향의 크기는 격자 밖 평균과 선택값의 차이 이하이다.",
}

# ------------------------------------------------------------------ 7. 표본 오차 민감도 (영상 수 n, 짝지음 차이 표준편차 sigma_d)
def z(diff, n, sd):
    return diff / (sd / math.sqrt(n))


def mde(n, sd):  # 양측 5%, 검정력 80% 의 최소 검출 차이
    return 2.8 * sd / math.sqrt(n)


SDS = [4, 8, 12, 16, 20]
bench = {"DAVIS (30 영상, 논문 §4)": 30, "RGB-S (50 영상, 논문 §4)": 50, "Kinetics (1144 영상, 부록 C)": 1144,
         "DynamicReplica valid (EXTERNAL, 미확인: 20 영상으로 알고 있음)": 20}
R["mde_AJ_points"] = {b: {str(sd): round(mde(n, sd), 2) for sd in SDS} for b, n in bench.items()}

effects = {
    "표 7: 지원 점 전부 대 없음 (AJ +6.6)": 6.6,
    "표 7: 전역만 대 없음 (AJ +1.2)": 1.2,
    "표 7: 국소 대 국소+전역 (AJ +1.8)": 1.8,
    "표 6: 프록시 64 대 0 (AJ +0.6)": 0.6,
    "표 6: 프록시 64 대 32 (AJ +2.0)": 2.0,
    "표 8: 학습 창 8 대 4 (AJ +5.5)": 5.5,
    "표 8: 학습 창 8 대 16 (AJ +1.1)": 1.1,
    "표 11: 특징 stride 4 대 8 (AJ +9.7)": 9.7,
    "표 5: 펼친 학습 유 대 무 (AJ +17.6)": 17.6,
    "표 1: DAVIS first CoTracker 대 TAPIR (AJ +6.0)": 6.0,
    "표 1: DAVIS strided CoTracker 대 TAPIR (AJ +4.6)": 4.6,
}
R["z_AJ_davis_30_videos"] = {k: {str(sd): round(z(d, 30, sd), 2) for sd in SDS} for k, d in effects.items()}
R["z_RGBS_50_videos"] = {
    "표 1 RGB-S AJ CoTracker 대 OmniMotion (+2.1)": {str(sd): round(z(2.1, 50, sd), 2) for sd in SDS},
    "표 1 RGB-S d_vis CoTracker 대 OmniMotion (+0.9)": {str(sd): round(z(0.9, 50, sd), 2) for sd in SDS},
    "표 1 RGB-S AJ CoTracker 대 TAPIR (+11.3)": {str(sd): round(z(11.3, 50, sd), 2) for sd in SDS},
}
R["z_kinetics_1144_videos"] = {
    "표 10 AJ CoTracker - TAPIR (-0.8)": {str(sd): round(z(-0.8, 1144, sd), 2) for sd in SDS},
    "표 10 d_vis (+0.3)": {str(sd): round(z(0.3, 1144, sd), 2) for sd in SDS},
    "표 10 OA (+0.8)": {str(sd): round(z(0.8, 1144, sd), 2) for sd in SDS},
}
R["z_dynamic_replica_Table4_assuming_n20"] = {
    "occ +8.8": {str(sd): round(z(8.8, 20, sd), 2) for sd in SDS},
    "vis +6.5": {str(sd): round(z(6.5, 20, sd), 2) for sd in SDS},
}
R["z_note"] = ("영상 단위 결과가 논문에도 공식 저장소에도 없어서 sigma_d 를 4~20 점으로 가정했다. 점 단위가 아니라 영상 단위로 "
               "세는 이유: 같은 영상 안의 질의 점은 상관된다. TAP-Vid 의 영상 단위 평균이 벤치마크 값이다(eval_utils.py).")

# ------------------------------------------------------------------ 8. 학습 규모 산술 (부록 D)
R["training_arith"] = {
    "iterations x batch (50,000 x 32 GPUs, batch 1/GPU)": 50000 * 32,
    "sequences seen / 6000 sequences (epochs)": round(50000 * 32 / 6000, 1),
    "A100-hours (40 h x 32)": 40 * 32,
    "tracks per batch (768) x 50,000": 768 * 50000,
    "v1: 11,000 seq, 256 tracks, V100 x32": "v3 로 오며 시퀀스 11,000 -> 6,000, 트랙 256 -> 768",
    "unroll: T'=24, T=8 -> windows": math.ceil(2 * 24 / 8 - 1),
    "test video / train sequence length ratio (100 / 24, 300 / 24)": [round(100 / 24, 1), round(300 / 24, 1)],
    "PointOdyssey: T'=56 windows": math.ceil(2 * 56 / 8 - 1),
}

# ------------------------------------------------------------------ 9. 가림 구간 vs 창 길이
R["occlusion_vs_window"] = {
    "window T": 8, "overlap": 4,
    "claim": "창은 4프레임씩 이동하므로 한 창에서 점이 보이지 않아도 이전 창의 예측이 초기값으로 넘어간다. "
             "가림이 길어질 때의 정확도는 논문에 구간 길이별 곡선이 없다.",
    "Dynamic Replica d_occ (표 3)": {"CoTracker": 37.6, "TAPIR": 27.2, "PIPs++": 28.5, "PIPs": 21.0, "TAP-Net": 20.0},
    "occ gap vs best prior": round(37.6 - 28.5, 1),
    "vis gap vs best prior": round(68.9 - 66.1, 1),
}

OUT.write_text(json.dumps(R, ensure_ascii=False, indent=1))
print(json.dumps(R, ensure_ascii=False, indent=1))
