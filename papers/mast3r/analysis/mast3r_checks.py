"""MASt3R (arXiv:2406.09756v1) 검산. numpy만 쓴다.
실행: tools/memguard.sh 1024 python mast3r_checks.py  (BLAS 스레드 1)
결과는 mast3r_checks_results.json. 논문 수치는 paper/paper.txt 의 표를 옮긴 것이다.
모델 추론, 가중치·데이터 다운로드, 몬테카를로는 하지 않는다. 6절은 정리(보조정리 B.2)를 한 인스턴스에서 확인하는 결정적 계산이다."""
import json
import math
import os

import numpy as np

R = {}
HERE = os.path.dirname(os.path.abspath(__file__))


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


# ---------- 1. 표 재계산 ----------
r1 = {}
# 표 3 오른쪽 DTU: Overall = (Acc + Comp) / 2
dtu = {
    "Camp": (0.835, 0.554, 0.695), "Furu": (0.613, 0.941, 0.777), "Tola": (0.342, 1.190, 0.766),
    "Gipuma": (0.283, 0.873, 0.578), "MVSNet": (0.396, 0.527, 0.462), "CVP-MVSNet": (0.296, 0.406, 0.351),
    "UCS-Net": (0.338, 0.349, 0.344), "CER-MVS": (0.359, 0.305, 0.332), "CIDER": (0.417, 0.437, 0.427),
    "PatchmatchNet": (0.427, 0.277, 0.352), "GeoMVSNet": (0.331, 0.259, 0.295),
    "DUSt3R": (2.677, 0.805, 1.741), "MASt3R": (0.403, 0.344, 0.374),
    "MASt3R coarse (표 5)": (0.652, 0.592, 0.622),
}
rows = {}
for k, (a, c, o) in dtu.items():
    rows[k] = {"overall_paper": o, "overall_recomputed": round((a + c) / 2, 4),
               "match_3dp": abs((a + c) / 2 - o) <= 0.0006}
r1["dtu_overall_mean"] = rows
r1["dtu_overall_all_match"] = all(v["match_3dp"] for v in rows.values())
learned = ["MVSNet", "CVP-MVSNet", "UCS-Net", "CER-MVS", "CIDER", "PatchmatchNet", "GeoMVSNet"]
r1["dtu_mast3r_vs_learned_overall"] = {k: round(dtu["MASt3R"][2] - dtu[k][2], 3) for k in learned}
r1["dtu_mast3r_beats_n_of_7_learned"] = sum(dtu["MASt3R"][2] < dtu[k][2] for k in learned)
# 표 5 오른쪽: 거친 매칭만 쓸 때의 악화 배율 (본문 "nearly doubling")
r1["dtu_coarse_over_c2f_ratio"] = {
    "acc": round(0.652 / 0.403, 3), "comp": round(0.592 / 0.344, 3), "overall": round(0.622 / 0.374, 3)}
# 표 3 왼쪽 본문 수치
r1["re10k_mAA_gain_vs_best_multiview_DUSt3R-GA"] = round(76.4 - 67.7, 1)  # 본문 8.7
r1["re10k_mAA_gain_vs_DUSt3R_pairwise"] = round(76.4 - 61.2, 1)  # 본문 15.2
r1["co3d_RRA15_MASt3R_minus_DUSt3R-GA"] = round(94.6 - 96.2, 1)
r1["co3d_RTA15_MASt3R_minus_DUSt3R"] = round(91.9 - 88.4, 1)
r1["co3d_mAA30_MASt3R_minus_DUSt3R"] = round(81.8 - 77.2, 1)
# 표 5 왼쪽(코스-파인 이득), 밤 top1
r1["aachen_night_top1_c2f_gain"] = [round(70.2 - 55.5, 1), round(88.0 - 82.2, 1), round(97.4 - 95.8, 1)]
R["1_table_recompute"] = r1

# ---------- 2. Map-free 비교 조건 (표 1, 2) ----------
t2 = {  # 시험 집합: (depth, reproj px, VCRE prec %, VCRE AUC, 중앙 오차 m, 도, pose prec %, pose AUC)
    "RPR": ("DPT", 147.1, 40.2, 0.402, 1.68, 22.5, 6.0, 0.060),
    "SIFT": ("DPT", 222.8, 25.0, 0.504, 2.93, 61.4, 10.3, 0.252),
    "SP+SG": ("DPT", 160.3, 36.1, 0.602, 1.88, 25.4, 16.8, 0.346),
    "LoFTR": ("KBR", 165.0, 34.3, 0.634, 2.23, 37.8, 11.0, 0.295),
    "DUSt3R": ("DPT", 116.0, 50.3, 0.697, 0.97, 7.1, 21.6, 0.394),
    "MASt3R_DPT": ("DPT", 104.0, 54.2, 0.726, 0.80, 2.2, 27.0, 0.456),
    "MASt3R_auto": ("auto", 48.7, 79.3, 0.933, 0.36, 2.2, 54.7, 0.740),
    "MASt3R_direct": ("auto", 53.2, 79.1, 0.941, 0.42, 3.1, 53.0, 0.777),
}
t1 = {  # 검증 집합
    "I_DUSt3R_3d": (125.8, 45.2, 0.704, 1.10, 9.4, 17.0, 0.344),
    "II_MASt3R_3d": (112.0, 49.9, 0.732, 0.94, 3.6, 21.5, 0.409),
    "III_MASt3R-M_feat": (107.7, 51.7, 0.744, 1.10, 10.8, 19.3, 0.382),
    "IV_MASt3R_feat": (112.9, 51.5, 0.752, 0.93, 3.0, 23.2, 0.435),
    "V_MASt3R_feat_auto": (57.2, 75.9, 0.934, 0.46, 3.0, 51.7, 0.746),
}
auc = lambda k: t2[k][3]
r2 = {}
r2["headline_30pt"] = {
    "auc_auto_minus_LoFTR+KBR(논문이 고른 비교)": round(auc("MASt3R_auto") - auc("LoFTR"), 3),
    "auc_auto_minus_DUSt3R(같은 표의 최상위 기준선, 서론이 '현재 최고')": round(auc("MASt3R_auto") - auc("DUSt3R"), 3),
    "auc_DPT_minus_LoFTR+KBR": round(auc("MASt3R_DPT") - auc("LoFTR"), 3),
    "auc_DPT_minus_DUSt3R(같은 DPT 깊이)": round(auc("MASt3R_DPT") - auc("DUSt3R"), 3),
    "auc_auto_minus_DPT(깊이 출처만 바꿈)": round(auc("MASt3R_auto") - auc("MASt3R_DPT"), 3),
    "auc_direct_minus_matching_auto": round(auc("MASt3R_direct") - auc("MASt3R_auto"), 3),
}
gain_vs_dust3r = auc("MASt3R_auto") - auc("DUSt3R")
r2["decomposition_vs_DUSt3R_test"] = {
    "total": round(gain_vs_dust3r, 3),
    "matching+extra_training(같은 DPT 깊이)": round(auc("MASt3R_DPT") - auc("DUSt3R"), 3),
    "depth_source(DPT -> MASt3R 깊이)": round(auc("MASt3R_auto") - auc("MASt3R_DPT"), 3),
    "depth_share": round((auc("MASt3R_auto") - auc("MASt3R_DPT")) / gain_vs_dust3r, 3),
    "note": "한 경로의 분해다. DUSt3R에 자체 깊이를 붙인 행이 없어 다른 경로(깊이 먼저)는 계산할 수 없다.",
}
a1 = lambda k: t1[k][2]
r2["val_ablation_auc"] = {
    "II-I(3d, MASt3R 학습 효과 = 데이터·시간 혼입)": round(a1("II_MASt3R_3d") - a1("I_DUSt3R_3d"), 3),
    "IV-II(3d -> feat 매칭, 같은 가중치)": round(a1("IV_MASt3R_feat") - a1("II_MASt3R_3d"), 3),
    "IV-III(3D 손실 추가)": round(a1("IV_MASt3R_feat") - a1("III_MASt3R-M_feat"), 3),
    "V-IV(자체 깊이)": round(a1("V_MASt3R_feat_auto") - a1("IV_MASt3R_feat"), 3),
    "III_reproj_better_than_IV": t1["III_MASt3R-M_feat"][0] < t1["IV_MASt3R_feat"][0],
    "III_prec_better_than_IV": t1["III_MASt3R-M_feat"][1] > t1["IV_MASt3R_feat"][1],
    "III_pose_median_deg_vs_IV": [t1["III_MASt3R-M_feat"][4], t1["IV_MASt3R_feat"][4]],
}
# 표본: 검증 36,998 프레임/65 장면, 시험 14,778 프레임/130 장면 (Map-free 논문 arXiv:2210.05494 3절)
N_VAL_FR, N_VAL_SC, N_TEST_FR, N_TEST_SC = 36998, 65, 14778, 130


def sd_threshold(delta_pts, n_scenes):
    """장면 단위로 짝지은 차이의 표준편차가 이 값보다 작으면 두 방법의 차이가 z>1.96 (장면을 독립 단위로 볼 때)."""
    return delta_pts * math.sqrt(n_scenes) / 1.96


cmp = []
for name, d, n_sc in [
    ("시험 AUC: MASt3R(DPT) - DUSt3R", 2.9, N_TEST_SC), ("시험 AUC: MASt3R(DPT) - LoFTR+KBR", 9.2, N_TEST_SC),
    ("시험 AUC: auto - direct", 0.8, N_TEST_SC), ("시험 정밀도: MASt3R(DPT) - DUSt3R", 3.9, N_TEST_SC),
    ("검증 AUC: IV - III", 0.8, N_VAL_SC), ("검증 AUC: IV - II", 2.0, N_VAL_SC), ("검증 AUC: II - I", 2.8, N_VAL_SC),
]:
    cmp.append({"비교": name, "차이(점)": d, "장면 수": n_sc, "SD_d 상한(점)": round(sd_threshold(d, n_sc), 1)})
r2["scene_level_paired_sd_threshold"] = cmp
# 프레임을 독립으로 볼 때(하한) 비짝 정밀도 차이의 z
p1, p2 = 0.543, 0.503
r2["iid_frame_z_precision_MASt3R_DPT_vs_DUSt3R(비짝, 하한)"] = round(
    (0.542 - 0.503) / math.sqrt(0.542 * 0.458 / N_TEST_FR + 0.503 * 0.497 / N_TEST_FR), 1)
r2["wilson95_test_precision_auto_iid_frames"] = [round(x, 4) for x in wilson(round(0.793 * N_TEST_FR), N_TEST_FR)]
r2["wilson95_test_precision_auto_scene_level_n130"] = [round(x, 3) for x in wilson(round(0.793 * N_TEST_SC), N_TEST_SC)]
R["2_mapfree"] = r2

# ---------- 3. 표 4 격자 검사와 표본 오차 ----------
def feasible(v, n):
    for c in range(n + 1):
        x = 100.0 * c / n
        if abs(x - v) <= 0.0501 or (v <= x < v + 0.1):  # 반올림 또는 내림
            return True
    return False


T4 = {  # (Day 3, Night 3, DUC1 3, DUC2 3)
    "Kapture+R2D2": [(91.3, 97.0, 99.5), (78.5, 91.6, 100), (41.4, 60.1, 73.7), (47.3, 67.2, 73.3)],
    "SP+SG": [(89.8, 96.1, 99.4), (77.0, 90.6, 100), (49.0, 68.7, 80.8), (53.4, 77.1, 82.4)],
    "SP+LightGlue": [(90.2, 96.0, 99.4), (77.0, 91.1, 100), (49.0, 68.2, 79.3), (55.0, 74.8, 79.4)],
    "LoFTR": [(88.7, 95.6, 99.0), (78.5, 90.6, 99.0), (47.5, 72.2, 84.8), (54.2, 74.8, 85.5)],
    "DKM": [None, None, (51.5, 75.3, 86.9), (63.4, 82.4, 87.8)],
    "DUSt3R top1": [(72.7, 89.6, 98.1), (59.7, 80.1, 93.2), (36.4, 55.1, 66.7), (27.5, 42.7, 49.6)],
    "DUSt3R top20": [(79.4, 94.3, 99.5), (74.9, 91.1, 99.0), (53.0, 74.2, 89.9), (61.8, 77.1, 84.0)],
    "MASt3R top1": [(79.6, 93.5, 98.7), (70.2, 88.0, 97.4), (41.9, 64.1, 73.2), (38.9, 55.7, 62.6)],
    "MASt3R top20": [(83.4, 95.3, 99.4), (76.4, 91.6, 100), (55.1, 77.8, 90.4), (71.0, 84.7, 89.3)],
    "MASt3R top40": [(82.2, 93.9, 99.5), (75.4, 91.6, 100), (56.1, 79.3, 90.9), (71.0, 87.0, 91.6)],
}
grid = {}
for label, col, ns in [("Aachen Day", 0, [824]), ("Aachen Night", 1, [98, 191]), ("InLoc DUC1", 2, [198, 201]),
                       ("InLoc DUC2", 3, [131])]:
    for n in ns:
        tot = ok = 0
        bad = []
        for m, cells in T4.items():
            if cells[col] is None:
                continue
            for j, v in enumerate(cells[col]):
                tot += 1
                f = feasible(v, n)
                ok += f
                if not f:
                    bad.append(f"{m}[{j}]={v}")
        grid[f"{label} n={n}"] = {"feasible": f"{ok}/{tot}", "infeasible": bad[:8]}
R["3_table4_grid"] = grid
# 표본 오차 (밤 n=191, InLoc n=198, 131)
def cnt(p, n):
    return round(p * n / 100)


r3 = {}
def mcn(label, pa, pb, n):
    ka, kb = cnt(pa, n), cnt(pb, n)
    net = ka - kb
    # McNemar z = (b-c)/sqrt(b+c) > 1.96  <=>  b+c < net^2/1.96^2
    return {"비교": label, "n": n, "정답 수": [ka, kb], "순차이": net,
            "z>1.96이 되려면 불일치 쌍 b+c 가": f"{(net/1.96)**2:.1f} 미만" if net > 0 else "해당 없음(음수)",
            "불일치 비율 상한": round((net / 1.96) ** 2 / n, 3) if net > 0 else None,
            "비짝 wilson 구간 겹침": [tuple(round(x, 3) for x in wilson(ka, n)), tuple(round(x, 3) for x in wilson(kb, n))]}


r3["mcnemar"] = [
    mcn("InLoc DUC2 첫 임계: MASt3R top20 71.0 vs DKM 63.4", 71.0, 63.4, 131),
    mcn("InLoc DUC2 셋째 임계: top40 91.6 vs DKM 87.8", 91.6, 87.8, 131),
    mcn("InLoc DUC1 첫 임계: MASt3R top40 56.1 vs DKM 51.5", 56.1, 51.5, 198),
    mcn("InLoc DUC1 둘째 임계: top40 79.3 vs DKM 75.3", 79.3, 75.3, 198),
    mcn("Aachen Night 첫 임계: SP+SG 77.0 vs MASt3R top20 76.4 (n=191)", 77.0, 76.4, 191),
    mcn("Aachen Day 첫 임계: SP+SG 89.8 vs MASt3R top20 83.4 (n=824)", 89.8, 83.4, 824),
]
r3["aachen_day_n"] = 824
r3["wilson_halfwidth_pts_at_80pct"] = {str(n): round(100 * (wilson(round(0.8 * n), n)[1] - wilson(round(0.8 * n), n)[0]) / 2, 1)
                                       for n in (131, 191, 198, 824, 1800, 14778)}
R["3_table4_stats"] = r3

# ---------- 4. 빠른 상호 최근접 매칭의 산술 ----------
r4 = {}
W, H, d, p = 512, 384, 24, 16
N = W * H
r4["N_pixels_512x384"] = N
r4["naive_pairs"] = N * N
r4["naive_sim_matrix_GB_fp32"] = round(N * N * 4 / 1e9, 1)
r4["naive_flops_one_matmul_2N2d"] = 2 * N * N * d
r4["WH_over_k"] = {str(k): round(N / k, 1) for k in (768, 3000, 12000, 49000)}
# 그림 3 가운데에서 읽은 활성 점 수(막대 높이, 근사). 합이 질의 수를 결정한다.
active = [2950, 2650, 1000, 300, 80, 10, 0]
Tbar = sum(active) / 3000
r4["fig3_center_read_active"] = active
r4["Tbar_iterations_per_seed"] = round(Tbar, 2)
# 같은 알고리즘, 시작점 k 대 N: 질의 수 비 = N/k (반복 횟수가 같다면)
r4["like_for_like_ratio_k3000"] = round(N / 3000, 1)
r4["paper_reported_speedup"] = 64
r4["paper_over_ideal"] = round(64 / (N / 3000), 3)
# 한 번의 N x N 행렬곱(양방향 argmax)과 비교
fast_flops = 2 * N * d * (sum(active) * 2)  # I1->I2 와 I2->I1 질의가 같다고 가정
r4["fast_flops_k3000"] = fast_flops
r4["ratio_vs_single_full_matmul"] = round(r4["naive_flops_one_matmul_2N2d"] / fast_flops, 1)
# 모델 순전파 FLOPs 근사 (ViT-L 24층 d=1024 인코더, ViT-B 12층 d=768 디코더, 토큰 768개/장, DPT 헤드 제외)
T = (W // p) * (H // p)
enc_mac = 2 * (24 * 12 * 1024 ** 2 * T + 24 * 2 * T * T * 1024)  # 두 장, 선형 + 어텐션
dec_mac = 2 * 12 * (16 * 768 ** 2 * T + 2 * 2 * T * T * 768)  # 자기 + 교차 어텐션, MLP
r4["tokens_per_image"] = T
r4["forward_GFLOPs_enc_dec_approx"] = round(2 * (enc_mac + dec_mac) / 1e9, 0)
r4["naive_matmul_over_forward"] = round(r4["naive_flops_one_matmul_2N2d"] / (2 * (enc_mac + dec_mac)), 2)
r4["note"] = ("GPU에서 행렬곱으로 하면 전수 매칭 FLOPs는 순전파와 같은 자릿수라서 '순전파보다 훨씬 오래 걸린다'는 서술은 "
              "그림 3 오른쪽처럼 CPU 한 코어·KD 트리 조건에서 성립한다.")
# 서술 대 코드: 격자 간격 S=8 이면 시작점 수
r4["code_default_grid_S8_k"] = (H // 8) * (W // 8)
R["4_fast_nn_arithmetic"] = r4

# ---------- 5. 정리 검산: 최근접 그래프의 구조 (보조정리 B.2, 명제 B.4) ----------
def nn_graph(D1, D2):
    S = D1 @ D2.T
    return S, S.argmax(1), S.argmax(0)  # 1->2, 2->1


def frm(nn12, nn21, seeds, S, max_iter=100):
    U = seeds.copy()
    conv_pairs = set()
    active_counts = []
    queries = 0
    for t in range(max_iter):
        if len(U) == 0:
            break
        active_counts.append(len(U))
        V = nn12[U]
        U2 = nn21[V]
        queries += 2 * len(U)
        rec = U2 == U
        for u, v in zip(U[rec], V[rec]):
            conv_pairs.add((int(u), int(v)))
        U = U2[~rec]
    return conv_pairs, active_counts, queries, len(U)


def smooth_field(rng, gh, gw, d, sig):
    x = rng.standard_normal((gh, gw, d))
    k = np.exp(-0.5 * (np.arange(-3 * sig, 3 * sig + 1) / sig) ** 2)
    k /= k.sum()
    for ax in (0, 1):
        x = np.apply_along_axis(lambda v: np.convolve(v, k, mode="same"), ax, x)
    return x.reshape(-1, d)


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


rng = np.random.default_rng(0)
r5 = {}
for name, make in [("iid", lambda: (unit(rng.standard_normal((3000, d))), unit(rng.standard_normal((3000, d))))),
                   ("smooth", None)]:
    if name == "iid":
        D1, D2 = make()
    else:
        base = smooth_field(rng, 48, 64, d, 2)
        D1 = unit(base + 0.3 * smooth_field(rng, 48, 64, d, 1))
        D2 = unit(base + 0.3 * smooth_field(rng, 48, 64, d, 1))
    n = len(D1)
    S, nn12, nn21 = nn_graph(D1, D2)
    full = {(int(i), int(nn12[i])) for i in range(n) if nn21[nn12[i]] == i}
    # (a) 모든 노드를 시작점으로: 모두 순환(상호 쌍)에 도달하는가, 도달 쌍이 전체 상호 집합 M과 같은가
    pairs_all, act_all, q_all, left_all = frm(nn12, nn21, np.arange(n), S)
    # (b) 단조성 식 21: 경로를 따라 s 가 증가
    mono = True
    for u0 in range(0, n, 7):
        u = u0
        prev = -np.inf
        for _ in range(60):
            v = nn12[u]
            s1 = S[u, v]
            if s1 < prev - 1e-12:
                mono = False
            prev = s1
            u2 = nn21[v]
            s2 = S[u2, v]
            if s2 < prev - 1e-12:
                mono = False
            prev = s2
            if u2 == u:
                break
            u = u2
    # (c) k 시작점(N/65.5) 부분집합
    k = int(round(n / 65.5))
    seeds = np.sort(rng.choice(n, size=k, replace=False))
    pairs_k, act_k, q_k, left_k = frm(nn12, nn21, seeds, S)
    r5[name] = {
        "N": n, "full_reciprocal_set_size": len(full),
        "all_seeds_converge": left_all == 0, "unconverged_after_all": left_all,
        "all_seeds_pairs_equal_M": pairs_all == full,
        "monotone_similarity_eq21": mono,
        "active_counts_all_seeds": act_all[:8], "iterations_to_converge_all": len(act_all),
        "k": k, "pairs_with_k_seeds": len(pairs_k), "pairs_le_k": len(pairs_k) <= k,
        "pairs_k_subset_of_M": pairs_k <= full,
        "active_counts_k": act_k, "queries_all": q_all, "queries_k": q_k,
        "query_ratio_all_over_k": round(q_all / q_k, 1), "ideal_N_over_k": round(n / k, 1),
        "Tbar_k": round(sum(act_k) / k, 2),
    }
R["5_frm_theorem_check"] = r5

# ---------- 6. 식 10, 11과 공개 코드의 InfoNCE ----------
def infonce_code_proper(D1, D2, T):
    """공개 코드 InfoNCE(mode='proper') 재작성: logits = D1 D2^T / T, 양쪽 방향 교차 엔트로피 합 (평균 전)."""
    sim = np.exp(D1 @ D2.T / T)
    pos = np.diag(sim)
    return -(np.log(pos / sim.sum(0)) + np.log(pos / sim.sum(1)))


def infonce_paper_eq10(D1, D2, s_fn):
    """식 10을 그대로: -log s(i,j)/sum_k s(k,j) - log s(i,j)/sum_k s(i,k)."""
    s = s_fn(D1 @ D2.T)
    pos = np.diag(s)
    return -(np.log(pos / s.sum(0)) + np.log(pos / s.sum(1)))


rng = np.random.default_rng(1)
n_m = 512
Dg = unit(rng.standard_normal((n_m, d)))
D2n = unit(Dg + 0.2 * rng.standard_normal((n_m, d)))  # 양성 쌍이 가까운 인스턴스
r6 = {}
T_code = 0.07
a = infonce_code_proper(Dg, D2n, T_code).mean()
b = infonce_paper_eq10(Dg, D2n, lambda x: np.exp(x / T_code)).mean()
r6["code_proper_equals_eq10_with_s=exp(+sim/T)"] = bool(abs(a - b) < 1e-9)
r6["loss_value_n512_T0.07"] = round(float(a), 4)
# 식 11을 문자 그대로(부호 -, τ=0.07 곱셈)
lit = infonce_paper_eq10(Dg, D2n, lambda x: np.exp(-0.07 * x)).mean()
chance = 2 * math.log(n_m)
r6["eq11_literal(-tau*sim, tau=0.07)_loss"] = round(float(lit), 4)
r6["chance_level_2logN"] = round(chance, 4)
# 같은 입력에서 정렬을 높였을 때(D2=D1) 손실의 변화: 문자 그대로면 정렬이 손실을 올린다
lit_aligned = infonce_paper_eq10(Dg, Dg, lambda x: np.exp(-0.07 * x)).mean()
code_aligned = infonce_code_proper(Dg, Dg, T_code).mean()
r6["aligned_D2=D1"] = {"eq11_literal": round(float(lit_aligned), 4), "code_T0.07": round(float(code_aligned), 4)}
r6["eq11_literal_logit_range"] = [-0.07, 0.07]
r6["code_logit_range_T0.07"] = [-1 / 0.07, 1 / 0.07]
r6["code_logit_range_T0.05(공개 학습 명령)"] = [-1 / 0.05, 1 / 0.05]
# 24차원 구에서 N=4096 음성이 서로 코사인 c 를 가질 때의 손실 바닥(한 방향)
floor = {}
for c in (0.5, 0.3, 0.1, 0.0):
    for T in (0.07, 0.05):
        floor[f"c={c},T={T}"] = round(math.log(1 + 4095 * math.exp(-(1 - c) / T)), 4)
r6["per_direction_loss_floor_N4096"] = floor
# 샘플한 대응점 중 이웃 화소가 음성으로 들어올 기대 개수
N_img = 512 * 384
r6["expected_neighbor_negatives_per_positive"] = {
    f"n_corres={nc},radius={rr}": round(((2 * rr + 1) ** 2 - 1) * nc / N_img, 3)
    for nc in (4096, 8192) for rr in (1, 2, 4)}
R["6_infonce"] = r6

# ---------- 7. 파라미터와 학습 규모 ----------
r7 = {}
idim = 1024 + 768
hid = int(4 * idim)
for tag, out_extra in (("two_confs=False(논문 서술)", 0), ("two_confs=True(공개 학습 명령)", 1)):
    out = (24 + out_extra) * p * p
    params = idim * hid + hid + hid * out + out
    r7[f"desc_head_params_{tag}"] = params
    r7[f"desc_head_params_x2_{tag}"] = 2 * params
r7["hidden_dim"] = hid
r7["output_features_per_patch_token(24*16*16)"] = 24 * 256
steps_epoch = 650_000 // 64
r7["paper_steps_per_epoch"] = steps_epoch
r7["paper_total_steps_35ep"] = steps_epoch * 35
r7["paper_total_pair_samples_35ep"] = 650_000 * 35
readme_counts = {"Habitat512": 57000, "BlendedMVS": 68400, "MegaDepth": 68400, "ARKitScenes": 45600, "Co3d": 22800,
                 "StaticThings3D": 22800, "ScanNetpp": 45600, "TartanAir": 45600, "UnrealStereo4K": 4560,
                 "VirtualKitti": 1140, "WildRgbd": 22800, "NianticMapFree": 145920, "DL3DV_nlight": 57000,
                 "DL3DV_not-nlight": 57000, "Internal": 34200}
tot = sum(readme_counts.values())
r7["readme_pairs_per_epoch"] = tot
r7["readme_shares_pct"] = {k: round(100 * v / tot, 2) for k, v in readme_counts.items()}
r7["equal_share_if_14_datasets_pct"] = round(100 / 14, 2)
r7["readme_epochs_50_total_pair_samples"] = tot * 50
r7["readme_vs_paper_pairs_per_epoch_ratio"] = round(tot / 650_000, 3)
R["7_params_training"] = r7

with open(os.path.join(HERE, "mast3r_checks_results.json"), "w") as f:
    json.dump(R, f, ensure_ascii=False, indent=1)
print(json.dumps(R, ensure_ascii=False, indent=1))
