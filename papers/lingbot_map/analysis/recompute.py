"""LingBot-Map(arXiv:2604.14141) 인쇄된 표 재계산과 계산량 산술 검산. 입력은 논문(v3, v2)에 인쇄된 숫자와 공개 코드의 설정 값뿐이다.
실행: python3 -I analysis/recompute.py  -> analysis/recompute_results.json   (numpy만 필요, 난수 없음, 수 초)
"""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = {}


def chk(name, stated, computed, tol):
    return {"claim": name, "stated": stated, "computed": round(computed, 4), "match": abs(stated - computed) <= tol}


# ---------------------------------------------------------------- v3 표 (인쇄값)
T2 = {  # Oxford Spires sparse: AUC@15, AUC@30, ATE, RPE-trans, RPE-rot
    "Fast3R": ("offline", 1.20, 2.99, 34.80, 8.21, 59.51), "VGGT": ("offline", 23.84, 35.09, 24.78, 8.87, 22.79),
    "DA3": ("offline", 49.84, 56.68, 12.87, 3.22, 16.17), "FastVGGT": ("offline", 21.68, 34.64, 22.43, 7.25, 16.12),
    "Pi3": ("offline", 38.64, 48.65, 14.03, 2.58, 10.33), "DroidSLAM": ("optim", 8.58, 21.41, 21.84, 1.02, 6.90),
    "MegaSAM": ("optim", 15.91, 28.03, 13.80, 0.76, 7.24), "VIPE": ("optim", 45.35, 51.88, 10.52, 0.43, 5.98),
    "StreamVGGT": ("online", 10.91, 17.04, 28.41, 6.35, 16.28), "SLAM3R": ("online", 1.67, 5.10, 29.69, 7.57, 27.50),
    "InfiniteVGGT": ("online", 10.25, 16.33, 30.49, 5.72, 15.01), "Spann3R": ("online", 2.06, 5.09, 32.12, 3.54, 14.37),
    "Stream3R-w": ("online", 6.56, 11.03, 33.03, 4.73, 16.79), "Stream3R": ("online", 9.67, 15.21, 29.58, 6.67, 16.90),
    "CUT3R": ("online", 5.98, 14.95, 18.16, 1.17, 7.18), "TTT3R": ("online", 13.92, 25.90, 19.35, 2.28, 13.30),
    "Wint3R": ("online", 11.61, 23.42, 21.10, 1.62, 6.27), "LingBot-Map": ("online", 63.22, 76.46, 5.37, 0.93, 3.69),
}
T2_cols = ["AUC@15", "AUC@30", "ATE", "RPE-trans", "RPE-rot"]
higher = [True, True, False, False, False]
best = {}
for j, c in enumerate(T2_cols):
    vals = sorted(((v[1 + j], k) for k, v in T2.items()), reverse=higher[j])
    rank = [k for _, k in vals].index("LingBot-Map") + 1
    best[c] = {"rank_of_lingbot": rank, "of": len(vals), "leader": vals[0][1], "leader_value": vals[0][0]}
R["table2_rank"] = best

T3 = {  # sparse ATE, dense ATE, FPS (v3 인쇄: 괄호 안 증가량)
    "CUT3R": (18.16, 32.47, 14.31, 29.21), "TTT3R": (19.35, 25.05, 5.70, 28.97), "Wint3R": (21.10, 32.90, 11.80, 3.88),
    "InfiniteVGGT": (30.49, 31.75, 1.26, 7.78), "Stream3R-w": (33.03, 33.73, 0.70, 13.66), "LingBot-Map": (5.37, 5.60, 0.23, 20.29),
}
R["table3_delta_check"] = {k: {"printed": v[2], "computed": round(v[1] - v[0], 2), "dense_over_sparse": round(v[1] / v[0], 2)} for k, v in T3.items()}

T4 = {  # ETH3D (auc3, auc30, ate), 7-Scenes, T&T
    "SLAM3R": (1.10, 19.03, 1.98, 5.13, 69.05, 0.11, 1.68, 37.48, 1.42), "Spann3R": (0.72, 23.34, 2.11, 2.99, 59.59, 0.20, 1.80, 25.85, 2.12),
    "InfiniteVGGT": (13.88, 63.81, 1.47, 8.45, 74.58, 0.12, 19.27, 71.39, 1.01), "CUT3R": (8.04, 47.52, 1.43, 1.63, 43.86, 0.30, 1.23, 19.93, 1.80),
    "TTT3R": (8.47, 60.05, 1.22, 5.79, 72.19, 0.11, 5.42, 64.16, 0.67), "Wint3R": (8.07, 64.02, 0.86, 2.94, 65.02, 0.12, 2.88, 49.48, 0.88),
    "Stream3R": (12.41, 60.57, 1.67, 9.84, 74.81, 0.11, 31.88, 71.32, 0.76), "Stream3R-w": (6.76, 50.90, 1.72, 7.91, 63.21, 0.26, 18.86, 62.45, 1.23),
    "LingBot-Map": (40.34, 87.96, 0.43, 13.20, 79.06, 0.08, 44.99, 92.34, 0.21),
}
t4_hi = [True, True, False] * 3
t4_names = ["ETH3D AUC3", "ETH3D AUC30", "ETH3D ATE", "7S AUC3", "7S AUC30", "7S ATE", "TT AUC3", "TT AUC30", "TT ATE"]
t4_rank = {}
for j, c in enumerate(t4_names):
    vals = sorted(((v[j], k) for k, v in T4.items()), reverse=t4_hi[j])
    others = [x for x in vals if x[1] != "LingBot-Map"]
    lb = T4["LingBot-Map"][j]
    t4_rank[c] = {"lingbot": lb, "best_baseline": others[0][1], "best_baseline_value": others[0][0],
                  "ratio_to_best_baseline": round(lb / others[0][0], 2), "rank": [k for _, k in vals].index("LingBot-Map") + 1}
R["table4_rank"] = t4_rank

T5 = {  # ETH3D (acc, comp, f1), 7-Scenes, NRGBD
    "StreamVGGT": (0.64, 0.34, 58.11, 0.04, 0.11, 69.44, 0.13, 0.05, 45.08), "InfiniteVGGT": (0.65, 0.35, 57.69, 0.04, 0.11, 68.53, 0.13, 0.05, 42.27),
    "CUT3R": (0.57, 0.50, 67.63, 0.07, 0.10, 58.98, 0.25, 0.15, 32.22), "TTT3R": (0.41, 0.22, 68.48, 0.03, 0.08, 77.25, 0.16, 0.06, 53.55),
    "Wint3R": (0.28, 0.21, 77.28, 0.03, 0.07, 78.81, 0.09, 0.04, 56.96), "Stream3R": (0.44, 0.28, 72.87, 0.02, 0.09, 78.79, 0.21, 0.07, 54.07),
    "Stream3R-w": (0.58, 0.37, 67.09, 0.04, 0.15, 71.94, 0.20, 0.06, 53.74), "LingBot-Map": (0.17, 0.08, 86.80, 0.03, 0.04, 82.38, 0.07, 0.03, 65.10),
}
t5_names = ["ETH3D Acc", "ETH3D Comp", "ETH3D F1", "7S Acc", "7S Comp", "7S F1", "NRGBD Acc", "NRGBD Comp", "NRGBD F1"]
t5_hi = [False, False, True] * 3
t5 = {}
for j, c in enumerate(t5_names):
    vals = sorted(((v[j], k) for k, v in T5.items()), reverse=t5_hi[j])
    lb = T5["LingBot-Map"][j]
    tied = [k for v, k in vals if abs(v - lb) < 1e-9 and k != "LingBot-Map"]
    t5[c] = {"lingbot": lb, "rank_strict": [v for v, _ in vals].index(lb) + 1, "tied_with": tied, "leader": vals[0][1], "leader_value": vals[0][0]}
R["table5_rank"] = t5

# ---------------------------------------------------------------- 본문 주장 재계산
claims = []
claims.append(chk("Oxford sparse: AUC@15 대 CUT3R (10.6x)", 10.6, 63.22 / 5.98, 0.06))
claims.append(chk("Oxford sparse: ATE CUT3R 대 LingBot (3.4x)", 3.4, 18.16 / 5.37, 0.03))
claims.append(chk("CUT3R sparse->dense ATE 배수 (1.8x)", 1.8, 32.47 / 18.16, 0.03))
claims.append(chk("LingBot dense-sparse ATE (+0.23)", 0.23, 5.60 - 5.37, 0.005))
claims.append(chk("T&T AUC@30 격차 (+20.95)", 20.95, 92.34 - 71.39, 0.005))
claims.append(chk("T&T ATE 배수 (3.2x)", 3.2, 0.67 / 0.21, 0.02))
claims.append(chk("ETH3D ATE 배수 (2x)", 2.0, 0.86 / 0.43, 0.01))
claims.append(chk("ETH3D F1 격차 (9.52)", 9.52, 86.80 - 77.28, 0.005))
claims.append(chk("7-Scenes F1 격차 (3.57)", 3.57, 82.38 - 78.81, 0.005))
claims.append(chk("NRGBD F1 격차 (8.14)", 8.14, 65.10 - 56.96, 0.005))
claims.append(chk("표 7: row3 대 row4 RPE-rot 배수 (2.4x)", 2.4, 5.35 / 2.26, 0.05))
claims.append(chk("표 7: RPE-rot 증가 (+3.09)", 3.09, 5.35 - 2.26, 0.005))
claims.append(chk("표 7: row2->4 AUC@3 (+2.12)", 2.12, 15.75 - 13.63, 0.005))
claims.append(chk("표 7: row4->5 ATE (-1.48)", 1.48, 7.46 - 5.98, 0.005))
claims.append(chk("표 7: row1->2 AUC@3 (+3.83)", 3.83, 13.63 - 9.80, 0.005))
claims.append(chk("표 8: 속도 배수 (1.7x)", 1.7, 20.29 / 11.87, 0.02))
claims.append(chk("표 8: 메모리 배수 (2.7x)", 2.7, 36.06 / 13.28, 0.02))
claims.append(chk("3.4절: FlashInfer 대 PyTorch FPS (~2x)", 2.0, 20 / 10.5, 0.1))
R["text_claims_v3"] = claims
R["text_claims_all_match"] = all(c["match"] for c in claims)

# 표 2 "거의 모든 지표에서 최고" 점검
R["table2_nonbest_metrics"] = [c for c, v in best.items() if v["rank_of_lingbot"] != 1]

# ---------------------------------------------------------------- v2 -> v3 변경 (v2 인쇄값은 arXiv v2 PDF에서 옮김)
V2 = {
    "Oxford sparse ATE": (6.42, 5.37), "Oxford sparse AUC@15": (61.64, 63.22), "Oxford sparse AUC@30": (75.16, 76.46),
    "Oxford sparse RPE-trans": (1.01, 0.93), "Oxford dense ATE": (7.11, 5.60),
    "ETH3D AUC3": (27.79, 40.34), "ETH3D AUC30": (86.20, 87.96), "ETH3D ATE": (0.22, 0.43),
    "7-Scenes AUC3": (12.63, 13.20), "7-Scenes AUC30": (78.59, 79.06), "7-Scenes ATE": (0.08, 0.08),
    "T&T AUC3": (45.80, 44.99), "T&T AUC30": (92.80, 92.34), "T&T ATE": (0.20, 0.21),
    "ETH3D Acc": (0.09, 0.17), "ETH3D Comp": (0.03, 0.08), "ETH3D F1": (98.98, 86.80),
    "7-Scenes Acc": (0.02, 0.03), "7-Scenes Comp": (0.07, 0.04), "7-Scenes F1": (80.39, 82.38),
    "NRGBD F1": (64.26, 65.10),
}
R["v2_to_v3"] = {k: {"v2": a, "v3": b, "abs": round(b - a, 3), "rel_pct": round((b / a - 1) * 100, 1)} for k, (a, b) in V2.items()}
V2_T4 = {
    "SLAM3R": (1.46, 22.95, 1.98, 4.79, 66.92, 0.11, 2.87, 47.92, 1.42),
    "Spann3R": (1.13, 23.02, 2.1, 2.79, 57.87, 0.2, 2.22, 32.22, 2.11),
    "InfiniteVGGT": (12.0, 62.2, 1.46, 8.45, 73.4, 0.12, 21.69, 77.76, 1.0),
    "CUT3R": (10.63, 57.77, 1.43, 1.5, 42.44, 0.29, 1.71, 25.19, 1.79),
    "TTT3R": (9.98, 56.12, 1.22, 5.52, 71.23, 0.1, 9.01, 71.3, 0.66),
    "Wint3R": (11.31, 58.71, 0.86, 2.74, 63.02, 0.12, 3.84, 57.85, 0.88),
    "Stream3R": (13.73, 64.76, 1.67, 9.31, 73.7, 0.1, 39.27, 81.33, 0.76),
    "Stream3R-w": (9.0, 58.69, 1.71, 7.47, 61.7, 0.25, 24.69, 72.3, 1.22),
}
# v2 표 4의 기준선 행(ETH3D auc3,auc30,ate | 7-Scenes | T&T)을 v3과 비교. 표 2·3·5의 기준선 행은 v2와 v3에서 인쇄값이 모두 같다(2026-12-24 파싱 비교).
d4 = {k: [round(b - a, 2) for a, b in zip(V2_T4[k], T4[k])] for k in V2_T4}
R["v2_to_v3_table4_baseline_deltas"] = d4
R["v2_to_v3_table4_baseline_auc30_mean_delta"] = {
    "ETH3D": round(sum(d4[k][1] for k in d4) / len(d4), 2), "7-Scenes": round(sum(d4[k][4] for k in d4) / len(d4), 2), "T&T": round(sum(d4[k][7] for k in d4) / len(d4), 2)}
R["v2_to_v3_table4_baseline_ate_max_abs_delta"] = max(abs(d4[k][i]) for k in d4 for i in (2, 5, 8))
R["v2_to_v3_notes"] = "표 2, 3, 5의 기준선 행은 v2와 같다. 표 4의 기준선은 AUC 값만 바뀌고(T&T AUC@30 평균 -8.0) ATE는 그대로(최대 0.01)라서 AUC 계산이 v3에서 바뀐 것으로 보인다."
# v3에서 바뀐 ETH3D ATE 때문에 'nearly 4x lower than Wint3R'가 'x2'로 바뀜
R["v2_eth3d_ate_vs_wint3r"] = round(0.86 / 0.22, 2)
R["v3_eth3d_ate_vs_wint3r"] = round(0.86 / 0.43, 2)
# 절제 증가분과 프로토콜 변화의 크기 비교(상대 %)
abl = {"anchor init (row1->2) ATE": (8.59, 7.88), "context tokens (row2->4) ATE": (7.88, 7.46), "rel loss (row3->4) ATE": (8.25, 7.46),
       "video RoPE (row4->5) ATE": (7.46, 5.98), "window64 vs full ATE": (6.60, 5.98)}
R["ablation_relative_ate_change_pct"] = {k: round((b / a - 1) * 100, 1) for k, (a, b) in abl.items()}
R["protocol_shift_relative_ate_change_pct"] = {"Oxford sparse (v2->v3)": round((5.37 / 6.42 - 1) * 100, 1), "Oxford dense (v2->v3)": round((5.60 / 7.11 - 1) * 100, 1),
                                               "ETH3D (v2->v3, 악화)": round((0.43 / 0.22 - 1) * 100, 1)}

# ---------------------------------------------------------------- 3.2절 복잡도 산술
def ctx_tokens(T, M, n, k, m=1):
    """GCA: 앵커 n프레임 + 창 k프레임은 이미지 토큰 포함(M+6), 나머지는 6토큰. m>1이면 캐시에 들어가는 프레임은 T/m개."""
    t = math.ceil(T / m)
    full = min(t, n + k)
    return full * (M + 6) + max(t - full, 0) * 6


def causal_tokens(T, M, m=1):
    return math.ceil(T / m) * (M + 6)


cx = {}
for M in (500, 999):
    cx[f"M={M}"] = {
        "growth_ratio_causal_over_gca_per_frame": round((M + 6) / 6, 1),
        "T=10000,n=3,k=16 causal": causal_tokens(10000, M), "T=10000,n=3,k=16 gca": ctx_tokens(10000, M, 3, 16),
        "ratio": round(causal_tokens(10000, M) / ctx_tokens(10000, M, 3, 16), 1),
        "T=10000,n=8,k=64 gca": ctx_tokens(10000, M, 8, 64), "ratio_n8k64": round(causal_tokens(10000, M) / ctx_tokens(10000, M, 8, 64), 1),
    }
R["complexity_3_2"] = cx
R["paper_text_claims"] = {"3.2 growth reduction": "roughly 70x (v2: 80x)", "Conclusion": "roughly 80x", "example causal": "~5e6", "example GCA": "~7e4",
                          "M_that_gives_70x": 6 * 70 - 6, "M_that_gives_80x": 6 * 80 - 6}
R["patch_tokens_518x378"] = (518 // 14) * (378 // 14)
R["patch_tokens_504x378"] = (504 // 14) * (378 // 14)

# ---------------------------------------------------------------- KV 캐시 바이트 (공개 코드 설정: 24 블록, dim 1024, bf16, K와 V)
L, D, B = 24, 1024, 2
per_token = L * 2 * D * B
R["kv_bytes_per_token"] = per_token
M, S = 999, 6


def kv_gb(tokens):
    return tokens * per_token / 1e9


mem = {}
for T in (320, 1000, 3840, 10000):
    mem[f"T={T}"] = {
        "causal_full_history_GB": round(kv_gb(causal_tokens(T, M - 0)), 1),
        "gca_n8_k64_m1_GB": round(kv_gb(ctx_tokens(T, M, 8, 64)), 2),
        "gca_n8_k64_keyframe_auto_GB": round(kv_gb(ctx_tokens(T, M, 8, 64, m=max(1, math.ceil(T / 320)))), 2),
    }
R["kv_cache_gb"] = mem
R["kv_check_table8"] = {"printed_full_GB": 36.06, "printed_gca_GB": 13.28, "kv_full_T320_GB": round(kv_gb(causal_tokens(320, M)), 2),
                        "kv_gca_T320_GB": round(kv_gb(ctx_tokens(320, M, 8, 64)), 2),
                        "printed_diff_GB": round(36.06 - 13.28, 2), "kv_diff_GB": round(kv_gb(causal_tokens(320, M)) - kv_gb(ctx_tokens(320, M, 8, 64)), 2)}
# 공개 코드: 특수 토큰 페이지 풀 용량 (flashinfer_cache.py: max_total_frames=max_frame_num+100, page_size=patches_per_frame)
max_total = 1024 + 100
pages = math.ceil(max_total * S / M) + 16
R["special_pool"] = {"max_total_frames": max_total, "special_pages": pages, "page_size": M, "capacity_tokens": pages * M, "capacity_frames": pages * M // S}
# 자동 keyframe 간격 (benchmark/methods/lingbot_map.py): 1 if N<=320 else ceil(N/320)
auto = {N: (1 if N <= 320 else math.ceil(N / 320)) for N in (320, 1000, 3840, 10000)}
R["auto_keyframe_interval"] = auto
R["oxford_dense_cache_frames_with_auto"] = math.ceil(3840 / auto[3840])
R["oxford_sparse_cache_frames"] = 320

# 표 9 (창 k x 앵커 n) ATE 단조성
T9 = {2: [12.0, 7.9, 6.0, 5.5, 5.6], 4: [11.9, 7.8, 5.8, 5.4, 5.4], 8: [11.2, 8.0, 5.5, 5.3, 5.3]}
R["table9_n_effect_at_k64"] = {"n2": 5.5, "n4": 5.4, "n8": 5.3, "range": 0.2}
R["table9_k_effect_n8"] = {"k16->k64": round(5.3 / 11.2, 2), "k64->k128": 0.0}
R["table9_nonmonotone"] = {"n=8,k=32 vs n=2,k=32": [8.0, 7.9]}
R["table9_default_vs_table2"] = {"table9_n8_k64": 5.3, "table2_ate": 5.37}

# 훈련 비용 산술
R["train_cost_gpu_hours"] = {"stage1_printed": 21500, "stage1_check_64gpu_2weeks": 64 * 14 * 24, "stage2_64gpu_1week": 64 * 7 * 24,
                             "ablation_each": 3840, "ablation_rows_x_each": 5 * 3840}
R["train_cost_note"] = "Stage 1 = 64 GPU x 14 d x 24 h = 21,504 GPU-h (21,500과 일치). Stage 2 = 64 x 7 x 24 = 10,752 GPU-h(본문은 'about one week')."

# ---------------------------------------------------------------- 시퀀스 수와 부호 검정 필요조건
# 장면 수: 공식 benchmark/README.md "Benchmark Results" 표(#Scenes)와 데이터셋 코드. 시퀀스별 결과는 비공개라 부트스트랩은 못 한다.
SCENES = {"Oxford Spires": 10, "ETH3D": 11, "7-Scenes(시퀀스)": 18, "Tanks and Temples": 6, "Neural RGB-D": 9, "KITTI(00-10)": 11}


def sign_p(wins, n):
    """양측 정확 부호 검정(귀무: 승률 1/2). 동률 없음 가정."""
    k = max(wins, n - wins)
    tail = sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n
    return min(1.0, 2 * tail)


st = {}
for name, n in SCENES.items():
    need = next(w for w in range((n + 1) // 2, n + 1) if sign_p(w, n) < 0.05)
    st[name] = {"n": n, "p_all_wins": sign_p(n, n), "p_one_loss": sign_p(n - 1, n), "min_wins_for_p_lt_0.05": need}
R["sign_test_requirements"] = st
R["sign_test_note"] = "장면별 짝 결과가 없어 실제 승수는 모른다. 표의 평균 격차가 실제 장면 다수에서의 우세인지는 확인할 수 없고, 위는 '이만큼은 이겨야 유의'라는 필요조건이다."
# 조밀 Oxford는 희소와 같은 궤적(처음 3,840프레임, 12 간격으로 320프레임): preprocess/oxford.py max_frames=3840, configs stride 12 대 1
R["oxford_sparse_vs_dense"] = {"dense_frames": 3840, "sparse_stride": 12, "sparse_frames": 3840 // 12, "same_trajectory_segment": True}
# README 데이터셋 집계 대 논문 인쇄값 (공식 benchmark/README.md, 같은 체크포인트)
R["readme_vs_paper"] = {
    "ETH3D ATE": {"readme": 0.439, "paper_v3": 0.43}, "KITTI ATE": {"readme": 24.046, "paper_v3": 24.12},
    "Oxford ATE": {"readme": 5.374, "paper_v3": 5.37}, "T&T ATE": {"readme": 0.210, "paper_v3": 0.21}, "7-Scenes ATE": {"readme": 0.079, "paper_v3": 0.08},
    "ETH3D AUC@30 micro": {"readme": 87.97, "paper_v3": 87.96}, "ETH3D AUC@30 macro": {"readme": 81.10, "paper_v3": None},
    "ETH3D AUC@3 micro": {"readme": 40.34, "paper_v3": 40.34}, "ETH3D AUC@3 macro": {"readme": 37.22, "paper_v3": None},
    "ETH3D F1": {"readme": 86.80, "paper_v3": 86.80}, "7-Scenes F1": {"readme": 82.38, "paper_v3": 82.38}, "NRGBD F1": {"readme": 65.10, "paper_v3": 65.10},
}
R["readme_micro_minus_macro_eth3d_auc30"] = round(87.97 - 81.10, 2)

(HERE / "recompute_results.json").write_text(json.dumps(R, ensure_ascii=False, indent=1))
print("all text claims match:", R["text_claims_all_match"])
print("table2 non-best:", R["table2_nonbest_metrics"])
print(json.dumps({k: R[k] for k in ("complexity_3_2", "kv_cache_gb", "kv_check_table8", "special_pool", "auto_keyframe_interval")}, indent=1))
for c in claims:
    if not c["match"]:
        print("MISMATCH", c)
