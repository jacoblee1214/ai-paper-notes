"""arXiv:2603.06704(CA-MLLM) 검산과 표 재계산. 결과는 mllm_spatial_checks_results.json 에 저장한다.

A. 핀홀 모형 산술: 식 1-2 불변성, 장면 전체의 (Z 신축, 초점 신축) 불변성, 직교성 제약이 초점을 고정함,
   리사이즈(s)에서 깊이 Z/s·가로 X 불변 예측, 3D IoU 0.25 임계의 닫힌 식.
B. 표 재계산: 표 1(P·R·F1), 그림 6(그림에서 읽은 값), 표 5(효과와 가산성), 표 2·3·4(평균 정의, 순위), BLINK·CV-Bench 정수 문항 검사.
C. 표본 오차 가정 계산(문항·인스턴스 수가 논문에 없어 가정값으로 민감도만 본다).

몬테카를로 없음(격자와 닫힌 식만). 실행: OMP_NUM_THREADS=1 python3 analysis/mllm_spatial_checks.py   (numpy, scipy)
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy import optimize, stats

HERE = Path(__file__).resolve().parent
R = {}


# --------------------------------------------------------------------------------------
# A. 핀홀 모형 산술
# --------------------------------------------------------------------------------------
def part_a():
    out = {}
    # A1. h = f H / Z 가 (a f, b H, a b Z) 에서 불변 (부록 A 식 6의 결합 스케일링). 격자 검사.
    f, H, Z = np.meshgrid([300.0, 577.0, 1100.0], [0.4, 1.0, 2.1], [1.2, 3.0, 7.5], indexing="ij")
    err = 0.0
    for a in (0.25, 0.8, 1.0, 1.7, 4.0):
        for b in (0.3, 1.0, 2.2):
            err = max(err, float(np.max(np.abs((a * f) * (b * H) / (a * b * Z) - f * H / Z) / (f * H / Z))))
    out["A1_coupled_scaling_max_rel_err"] = err
    # 한 번의 측정(h)에 미지수 3개(f,H,Z) -> 같은 h 를 주는 집합은 2차원 곡면
    out["A1_unknowns_vs_equations"] = {"unknowns": 3, "equations": 1, "equivalence_class_dim": 2}

    # A2. 장면 전체의 같은 변환 (X,Y,Z,f)->(X,Y,lam Z,lam f)는 모든 점의 픽셀 좌표를 보존한다.
    #     (유일하게 막히는 것: 이 변환은 Z축만 늘려 물체의 깊이 방향 크기를 lam 배 하므로 형태 사전지식으로 구별된다.)
    g = np.linspace(-1.5, 1.5, 7)
    X, Y = np.meshgrid(g, g)
    Zs = np.linspace(1.0, 6.0, 6)
    pts = np.array([(x, y, z) for z in Zs for x, y in zip(X.ravel(), Y.ravel())])
    f0, cx, cy = 577.0, 320.0, 240.0

    def project(p, ff):
        return np.stack([ff * p[:, 0] / p[:, 2] + cx, ff * p[:, 1] / p[:, 2] + cy], 1)

    err_pix = 0.0
    for lam in (0.5, 0.8, 1.25, 2.0):
        p2 = pts.copy()
        p2[:, 2] *= lam
        err_pix = max(err_pix, float(np.max(np.abs(project(p2, lam * f0) - project(pts, f0)))))
    out["A2_scene_stretch_max_pixel_err"] = err_pix
    # 균일 스케일 (X,Y,Z)->(k X, k Y, k Z)도 같은 이미지(전역 미터 스케일 모호성)
    err_k = max(float(np.max(np.abs(project(k * pts, f0) - project(pts, f0)))) for k in (0.3, 2.0, 5.0))
    out["A2_uniform_scale_max_pixel_err"] = err_k

    # A3. 직교하는 두 방향의 소실점으로 f 를 복원: f^2 = -(v1-c).(v2-c)  (단일 영상 보정의 고전 결과)
    d1 = np.array([1.0, 0.2, 1.0])
    d2 = np.cross(d1, np.array([0.0, 1.0, 0.0]))
    d2 = d2 / np.linalg.norm(d2)
    d1 = d1 / np.linalg.norm(d1)
    assert abs(d1 @ d2) < 1e-12

    def vp(d, ff):
        return np.array([ff * d[0] / d[2] + cx, ff * d[1] / d[2] + cy])

    v1, v2 = vp(d1, f0) - [cx, cy], vp(d2, f0) - [cx, cy]
    f_rec = math.sqrt(-(v1 @ v2))
    out["A3_focal_recovered_from_orthogonal_vps"] = {"f_true": f0, "f_rec": f_rec}
    # 신축된 장면(lam)에서 원래 직교였던 방향은 직교가 아니다: cos = (lam^2-1) c1 c2 / (|d1'||d2'|)
    ang = {}
    for lam in (0.8, 1.25, 2.0):
        e1, e2 = d1 * [1, 1, lam], d2 * [1, 1, lam]
        c = float(e1 @ e2 / (np.linalg.norm(e1) * np.linalg.norm(e2)))
        ang[str(lam)] = round(math.degrees(math.acos(c)), 2)
    out["A3_angle_between_formerly_orthogonal_dirs_deg"] = ang

    # A4. 리사이즈 s: K' = diag(s,s,1) K. 카메라 비인식 모델이 f_train 을 가정하면 Z_pred = Z/s, X_pred = X (가로 불변).
    rows = []
    for s in (0.5, 0.6, 0.7, 0.8, 0.9, 1.1, 1.2, 1.3, 1.4, 1.5):
        Zt, Xt, u = 3.0, 0.8, 410.0  # 3 m 앞, 가로 0.8 m 인 물체의 픽셀 u = f X/Z + cx
        u_true = f0 * Xt / Zt + cx
        cx_s = s * cx
        u_s = s * u_true  # 리사이즈된 픽셀(중심 기준 정렬 가정)
        # 높이 단서: 모델은 h_pred = f_train H_prior / Z_pred  => Z_pred = f_train H_prior / h_resized
        H_ = 1.0
        h_resized = s * f0 * H_ / Zt
        Z_pred = f0 * H_ / h_resized
        X_pred = (u_s - cx_s) * Z_pred / f0
        rows.append({"s": s, "Z_pred_over_Z": round(Z_pred / Zt, 4), "X_pred_over_X": round(X_pred / Xt, 4),
                     "dz_m_at_Z3": round(Z_pred - Zt, 3)})
    out["A4_resize_depth_only_error"] = rows
    out["A4_note"] = "Z_pred=Z/s, X_pred=X: 오차는 광축 방향 평행이동(깊이 척도)뿐이다. 논문은 'Z_pred ~ Z/s'만 쓰고 가로 불변은 쓰지 않는다."

    # A5. 3D IoU 임계: 깊이 방향으로만 delta 어긋난 같은 크기 상자, 깊이 길이 d -> IoU = (1-t)/(1+t), t=|delta|/d. IoU>=0.25 <=> t<=0.6
    t = np.linspace(0, 1.2, 1201)
    iou = np.where(t < 1, (1 - t) / (1 + t), 0.0)
    t_star = float(t[np.argmin(np.abs(iou - 0.25))])
    out["A5_iou_threshold_t_star"] = {"t_star_grid": t_star, "t_star_exact": 0.6}
    # 따라서 s 에서 hit 조건: |1/s - 1| <= 0.6 * rho, rho = (물체 깊이 길이)/(물체까지 거리)
    out["A5_required_rho_for_hit"] = {str(s): round(abs(1 / s - 1) / 0.6, 3) for s in (0.5, 0.6, 0.7, 0.8, 0.9, 1.1, 1.2, 1.3, 1.4, 1.5)}

    # A6. 코드의 증강(src/qwen_vl/data/utils.py)이 내재 행렬을 s 로 곱하고 오프셋을 정수 floor 로 쓰는 것의 오차(너비 518 가정)
    W, Hh = 518, 392
    worst = 0.0
    for s in np.linspace(0.5, 1.5, 101):
        nw, nh = int(round(Hh * s)), int(round(W * s))  # 코드는 new_h=round(H s), new_w=round(W s)
        eff_x = int(round(W * s)) / W
        eff_y = int(round(Hh * s)) / Hh
        worst = max(worst, abs(eff_x - s) / s, abs(eff_y - s) / s)
    out["A6_intrinsic_scale_vs_effective_resize_max_rel_err"] = worst

    # A7. 코드의 카메라 임베딩 입력 [(u-cx)/100, (v-cy)/100, fx/100, fy/100] 대 논문의 광선 R=(u-cx)/fx
    #     같은 방향(광선)을 주는 (u-cx, f) 쌍이 입력에서 다르게 보이는지: 같은 광선, 다른 f
    ray = 0.25
    pairs = []
    for fx in (300.0, 577.0, 1100.0):
        pairs.append({"fx": fx, "u_minus_cx": ray * fx, "paper_Rx": ray, "code_x": ray * fx / 100, "code_fx": fx / 100})
    out["A7_same_ray_different_inputs"] = pairs
    return out


# --------------------------------------------------------------------------------------
# B. 표 재계산
# --------------------------------------------------------------------------------------
TABLE1 = [  # 모델, 학습, 평가, P, R, F1 (표 1, 31 common classes)
    ("Qwen2.5-VL 3B", "ScanNet", "val", 47.5, 44.2, 45.7),
    ("Qwen2.5-VL 3B", "6개 혼합", "val", 38.4, 33.3, 35.4),
    ("Qwen2.5-VL 3B", "ScanNet", "x0.8", 26.4, 22.9, 24.3),
    ("Qwen2.5-VL 3B", "ScanNet", "x1.2", 33.0, 30.5, 31.6),
    ("VG-LLM 4B", "ScanNet", "val", 48.3, 45.0, 46.5),
    ("VG-LLM 4B", "6개 혼합", "val", 49.5, 43.6, 46.0),
    ("VG-LLM 4B", "ScanNet", "x0.8", 26.7, 25.0, 25.8),
    ("VG-LLM 4B", "ScanNet", "x1.2", 34.7, 32.1, 33.2),
]
SCALES = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5]
# 그림 6에서 읽은 값 (700 dpi 렌더의 데이터 라벨을 눈으로 읽음)
FIG6 = {
    "a_single_frame_det_F1": {
        "Qwen2.5-VL-3B": [13.6, 23.8, 33.4, 37.1, 50.6, 60.2, 50.2, 40.8, 32.4, 25.2, 20.4],
        "VG-LLM-4B": [5.8, 11.4, 23.5, 36.8, 51.5, 60.7, 51.1, 40.2, 33.0, 26.4, 19.8],
        "Ours-4B": [52.1, 55.4, 57.0, 58.7, 60.1, 59.9, 58.1, 55.2, 52.2, 46.7, 45.5],
    },
    "b_video_det_F1": {
        "Qwen2.5-VL-3B": [10.9, 20.9, 33.1, 40.2, 50.7, 60.2, 50.4, 38.9, 30.8, 25.2, 18.8],
        "VG-LLM-4B": [6.7, 14.2, 25.3, 39.1, 52.4, 61.6, 53.0, 41.8, 31.5, 25.0, 19.7],
        "Ours-4B": [55.5, 58.6, 59.7, 60.3, 59.2, 62.0, 59.4, 55.3, 51.1, 50.3, 47.5],
    },
    "c_video_grounding_Acc": {
        "Qwen2.5-VL-3B": [4.5, 9.7, 16.9, 26.0, 33.4, 37.5, 31.8, 23.9, 17.6, 12.6, 8.8],
        "VG-LLM-4B": [2.9, 6.1, 13.3, 23.5, 33.9, 39.8, 33.2, 24.6, 17.2, 11.9, 8.2],
        "Ours-4B": [34.9, 37.3, 38.8, 39.5, 39.5, 39.6, 39.1, 38.3, 37.5, 35.9, 34.6],
        "Ours-4B (intrinsics unknown)": [20.5, 27.9, 33.8, 38.3, 39.5, 38.9, 35.9, 30.4, 25.3, 20.3, 17.4],
    },
}
TABLE5 = [  # (Ray, Aug, Prior), P, R, F1  (x1.2, 20 classes, ScanNet 단일 프레임)
    ((0, 0, 0), 40.8, 37.7, 39.1),
    ((1, 0, 0), 42.9, 39.7, 41.2),
    ((0, 1, 0), 43.8, 40.4, 42.0),
    ((0, 0, 1), 45.7, 41.1, 43.1),
    ((1, 0, 1), 46.2, 42.8, 44.3),
    ((1, 1, 1), 54.6, 50.1, 52.1),
]
# 표 2 (SPAR-Bench full): 이름 -> [Avg, Low, 8개, Medium, 3개, High, 9개]
SPAR = {
    "InternVL2-8B": [33.02, 26.83, 25.75, 30.88, 20.67, 20.78, 39.03, 36.19, 19.15, 22.19, 36.49, 63.36, 28.00, 18.11, 37.37, 64.71, 54.46, 42.75, 37.36, 26.32, 34.14, 31.10, 20.86, 24.65],
    "InternVL2.5-8B": [36.28, 29.46, 25.78, 29.31, 23.79, 18.76, 46.82, 42.68, 22.62, 25.89, 31.88, 61.32, 28.00, 6.32, 43.80, 59.71, 56.85, 51.75, 44.23, 41.55, 36.56, 41.57, 22.52, 39.50],
    "LLaVA-OV-7B": [31.20, 21.79, 30.33, 26.94, 18.58, 13.87, 10.43, 13.64, 31.24, 29.29, 26.13, 38.68, 30.25, 9.47, 40.14, 56.47, 55.06, 37.25, 48.63, 38.23, 30.38, 33.72, 26.49, 35.01],
    "Qwen2.5-VL-7B": [33.07, 28.75, 31.33, 33.66, 21.99, 14.97, 42.88, 37.73, 23.83, 23.64, 22.97, 33.33, 28.75, 6.83, 40.27, 58.24, 51.49, 44.75, 50.00, 32.13, 33.87, 32.85, 27.15, 31.93],
    "LLaVA-v1.5-7B": [23.65, 10.85, 5.17, 12.53, 17.37, 11.34, 7.25, 5.26, 18.73, 9.12, 26.50, 24.43, 26.75, 28.31, 34.09, 51.18, 52.38, 34.25, 24.18, 26.87, 34.68, 29.94, 22.52, 30.81],
    "LLaVA-v1.6-7B": [13.21, 8.53, 12.14, 0.00, 20.35, 0.27, 10.76, 0.41, 24.27, 0.00, 4.79, 6.62, 7.75, 0.00, 20.18, 51.76, 7.74, 6.25, 32.14, 6.37, 39.52, 10.47, 21.52, 5.88],
    "VG-LLM-4B": [60.36, 52.81, 83.97, 44.75, 34.27, 16.96, 79.08, 60.63, 66.20, 36.63, 51.35, 39.69, 63.00, 25.82, 72.92, 89.12, 63.69, 81.25, 83.79, 77.84, 68.82, 60.17, 59.60, 71.99],
    "SPAR-8B": [63.25, 65.53, 81.53, 79.22, 38.25, 35.51, 78.93, 79.18, 68.13, 63.50, 63.01, 78.88, 73.00, 37.14, 61.29, 86.47, 79.76, 64.00, 69.23, 59.00, 47.31, 50.00, 42.38, 53.50],
    "Ours-4B": [68.35, 59.94, 89.61, 49.12, 57.07, 19.27, 88.02, 63.40, 77.60, 35.42, 60.42, 47.84, 73.00, 31.01, 81.74, 92.35, 68.75, 87.50, 91.76, 84.21, 79.57, 66.86, 83.44, 81.23],
}
SPAR_HUMAN = [67.27, 55.31, 72.75, 74.25, 28.75, 36.25, 78.25, 52.25, 66.5, 33.50, 72.32, 92, 64, 60.97, 76.22, 80, 94, 70, 92, 80, 78, 82, 50, 60]
# 표 3 (VSI-Bench), 8개 하위 점수가 모두 있는 행: Avg, ObjCount, AbsDist, ObjSize, RoomSize, RelDist, RelDir, RoutePlan, ApprOrder
VSI = {
    "GPT-4o": [34.0, 46.2, 5.3, 43.8, 38.2, 37.0, 41.3, 31.5, 28.5],
    "GPT-5-Chat": [49.1, 52.4, 36.6, 68.0, 55.5, 49.9, 47.4, 33.0, 49.8],
    "Gemini-1.5-Flash": [42.1, 49.8, 30.8, 53.5, 54.4, 37.7, 41.0, 31.5, 37.8],
    "Gemini-1.5-Pro": [45.4, 56.2, 30.9, 64.1, 43.6, 51.3, 46.3, 36.0, 34.6],
    "Gemini-2.5-Pro": [52.7, 48.2, 35.6, 71.3, 51.7, 58.9, 42.4, 46.8, 66.7],
    "Qwen2.5VL-3B": [30.6, 24.3, 24.7, 31.7, 22.6, 38.3, 41.6, 26.3, 21.2],
    "Qwen2.5VL-72B": [37.0, 25.1, 29.3, 54.5, 38.8, 38.2, 37.0, 34.0, 28.9],
    "VG-LLM-4B": [47.3, 66.0, 37.8, 55.2, 59.2, 44.6, 45.6, 33.5, 36.4],
    "Ours-4B": [46.8, 71.3, 39.3, 50.4, 65.9, 50.7, 45.5, 31.4, 20.2],
}
# 표 4: CV-Bench-3D (Avg, Depth, Dist), BLINK-Spatial (Avg, Depth, SpatialRel, MultiView)
T4 = {
    "GPT-4V": [69.1, None, None, 62.8, 60.0, 72.7, 55.6],
    "GPT-4o": [83.0, None, None, 67.6, 74.2, 69.2, 59.4],
    "Gemini-2.5-Pro": [90.8, 91.0, 90.7, 71.6, 87.9, 91.6, 35.3],
    "Qwen2.5-VL-3B": [69.5, 74.5, 66.2, 64.7, 68.5, 81.1, 44.4],
    "Qwen2.5-VL-7B": [77.3, 84.5, 76.5, 73.8, 79.0, 86.7, 55.6],
    "Qwen2.5-VL-32B": [79.1, 83.0, 83.2, 66.8, 69.4, 86.0, 45.1],
    "Qwen2.5-VL-72B": [81.0, 88.7, 81.0, 68.6, 79.8, 85.3, 40.6],
    "SAT-LLaVA-Video-7B": [78.4, None, None, 62.6, 66.1, 73.4, 48.1],
    "SPAR-8B": [89.1, None, None, None, None, None, None],
    "VG-LLM-4B": [91.3, None, None, 68.4, 79.8, 71.3, 54.1],
    "Ours-4B": [90.7, 89.8, 91.5, 77.0, 77.4, 66.4, 87.2],
}


def part_b1_table1():
    out = {"rows": []}
    for m, tr, ev, p, r, f1 in TABLE1:
        harm = 2 * p * r / (p + r)
        out["rows"].append({"model": m, "train": tr, "eval": ev, "P": p, "R": r, "F1": f1,
                            "harmonic_of_P_R": round(harm, 2), "F1_minus_harmonic": round(f1 - harm, 2)})
    d = {}
    for m in ("Qwen2.5-VL 3B", "VG-LLM 4B"):
        sub = {(tr, ev): f1 for mm, tr, ev, p, r, f1 in TABLE1 if mm == m}
        base = sub[("ScanNet", "val")]
        d[m] = {
            "mixed_minus_single": round(sub[("6개 혼합", "val")] - base, 2),
            "x0.8_retention": round(sub[("ScanNet", "x0.8")] / base, 3),
            "x1.2_retention": round(sub[("ScanNet", "x1.2")] / base, 3),
            "drop_x0.8_over_drop_x1.2": round((base - sub[("ScanNet", "x0.8")]) / (base - sub[("ScanNet", "x1.2")]), 3),
        }
    out["summary"] = d
    # 1/s 모델의 이동 크기 비: s=0.8 은 |1/s-1|=0.25, s=1.2 는 0.1667
    out["pure_depth_shift_ratio_0.8_over_1.2"] = round(abs(1 / 0.8 - 1) / abs(1 / 1.2 - 1), 3)
    return out


def part_b2_fig6():
    out = {}
    s = np.array(SCALES)
    for panel, series in FIG6.items():
        o = {}
        for name, v in series.items():
            v = np.array(v)
            base = v[5]
            off = np.arange(len(s)) != 5
            o[name] = {
                "F_at_1.0": float(base),
                "mean_over_10_nonunit_scales": round(float(v[off].mean()), 2),
                "min": float(v.min()),
                "retention_min": round(float(v.min() / base), 3),
                "retention_x0.8": round(float(v[3] / base), 3),
                "retention_x1.2": round(float(v[7] / base), 3),
                "retention_x0.5": round(float(v[0] / base), 3),
                "retention_x1.5": round(float(v[10] / base), 3),
            }
        names = list(series)
        if "Qwen2.5-VL-3B" in series and "VG-LLM-4B" in series:
            q, g = np.array(series["Qwen2.5-VL-3B"]), np.array(series["VG-LLM-4B"])
            off = np.arange(len(s)) != 5
            o["qwen_vs_vgllm_max_abs_diff_nonunit"] = round(float(np.max(np.abs(q - g)[off])), 2)
            o["qwen_vs_vgllm_x1.1_to_1.5_max_abs_diff"] = round(float(np.max(np.abs(q - g)[6:])), 2)
        ours = np.array(series["Ours-4B"])
        best = np.maximum(np.array(series["Qwen2.5-VL-3B"]), np.array(series["VG-LLM-4B"]))
        o["ours_minus_best_baseline"] = {str(sc): round(float(d), 1) for sc, d in zip(SCALES, ours - best)}
        out[panel] = o
    # 줌인(s>1) 쪽 보유율과 영상 면적비 1/s^2 비교
    area = {}
    for panel in ("a_single_frame_det_F1", "b_video_det_F1"):
        for name in ("Qwen2.5-VL-3B", "VG-LLM-4B", "Ours-4B"):
            v = np.array(FIG6[panel][name])
            area[f"{panel}|{name}"] = {str(sc): round(float(v[i] / v[5] / (1 / sc**2)), 2) for i, sc in enumerate(SCALES) if sc > 1}
    out["zoom_in_retention_over_area_fraction"] = area
    # 내재 행렬 미지정 변형(그림 6c): 알려진 K 대비 손실
    k = np.array(FIG6["c_video_grounding_Acc"]["Ours-4B"])
    u = np.array(FIG6["c_video_grounding_Acc"]["Ours-4B (intrinsics unknown)"])
    out["fig6c_known_vs_unknown_K"] = {
        "gap_known_minus_unknown": {str(sc): round(float(d), 1) for sc, d in zip(SCALES, k - u)},
        "unknown_retention_x0.5": round(float(u[0] / u[5]), 3),
        "unknown_retention_x1.5": round(float(u[10] / u[5]), 3),
        "known_retention_x0.5": round(float(k[0] / k[5]), 3),
    }
    return out


def fit_lognormal_retention():
    """깊이만 Z/s 로 어긋난다는 모형: hit <=> |1/s-1| <= 0.6 rho, rho=(깊이 길이/거리) ~ LogNormal(mu, sigma).
    retention(s) = 1 - Phi((ln(x/0.6) - mu)/sigma), x=|1/s-1|. s<1 쪽과 s>1 쪽을 따로 맞춰 같은 곡선인지 본다."""
    out = {}
    s_all = np.array(SCALES)
    for panel in ("a_single_frame_det_F1", "b_video_det_F1"):
        for name in ("Qwen2.5-VL-3B", "VG-LLM-4B"):
            v = np.array(FIG6[panel][name])
            ret = v / v[5]
            res = {}
            for side, mask in (("s<1", s_all < 1), ("s>1", s_all > 1), ("both", s_all != 1.0)):
                x = np.abs(1 / s_all[mask] - 1)
                y = ret[mask]

                def resid(p):
                    mu, sg = p[0], abs(p[1]) + 1e-6
                    return 1 - stats.norm.cdf((np.log(x / 0.6) - mu) / sg) - y

                best = None
                for mu0 in (-2.0, -1.0, -0.5, 0.0):
                    for sg0 in (0.5, 1.0, 2.0):
                        sol = optimize.least_squares(resid, [mu0, sg0])
                        if best is None or sol.cost < best.cost:
                            best = sol
                res[side] = {"mu": round(float(best.x[0]), 3), "sigma": round(float(abs(best.x[1])), 3),
                             "median_rho": round(float(math.exp(best.x[0])), 3),
                             "rmse_retention": round(float(math.sqrt(2 * best.cost / len(x))), 3)}
            out[f"{panel}|{name}"] = res
    return out


def part_b4_table5():
    out = {"rows": []}
    base = TABLE5[0][3]
    for (ray, aug, pri), p, r, f1 in TABLE5:
        out["rows"].append({"ray": ray, "aug": aug, "prior": pri, "P": p, "R": r, "F1": f1, "delta_vs_base": round(f1 - base, 1),
                            "harmonic": round(2 * p * r / (p + r), 2)})
    d = {tuple(k): v for k, v in [((a, b, c), f) for (a, b, c), p, r, f in TABLE5]}
    single = {k: d[k] - base for k in ((1, 0, 0), (0, 1, 0), (0, 0, 1))}
    out["single_effects"] = {"ray": round(single[(1, 0, 0)], 1), "aug": round(single[(0, 1, 0)], 1), "prior": round(single[(0, 0, 1)], 1)}
    out["additive_prediction_all3"] = round(sum(single.values()), 1)
    out["observed_all3"] = round(d[(1, 1, 1)] - base, 1)
    out["interaction_all3"] = round(d[(1, 1, 1)] - base - sum(single.values()), 1)
    out["ray_plus_prior_additive"] = round(single[(1, 0, 0)] + single[(0, 0, 1)], 1)
    out["ray_plus_prior_observed"] = round(d[(1, 0, 1)] - base, 1)
    out["aug_gain_on_top_of_ray_prior"] = round(d[(1, 1, 1)] - d[(1, 0, 1)], 1)
    out["cells_present"] = 6
    out["cells_total_2^3"] = 8
    out["missing_cells"] = ["ray+aug", "aug+prior"]
    # 3개 구성 요소의 모든 순서로 본 한계 기여는 두 칸이 없어 정할 수 없다: 가능한 범위만 적는다
    out["note"] = "ray+aug, aug+prior 칸이 없어 'ray와 aug의 시너지'를 'prior를 포함한 3자 시너지'와 구별할 수 없다."
    return out


def part_c_noise():
    """매크로 F1(클래스 평균)의 표본 오차 민감도. 클래스당 정답 상자 수 N 을 가정(논문에 없음)."""
    out = {}
    for C in (20, 31):
        for F in (0.4, 0.6):
            for N in (10, 30, 100, 300):
                se = math.sqrt(F * (1 - F) / N / C)  # 클래스별 F1 을 비율로 근사, 독립 가정
                out[f"C{C}_F{F}_N{N}"] = {"SE_macroF1_pts": round(100 * se, 2), "SE_diff_unpaired_pts": round(100 * se * math.sqrt(2), 2),
                                          "min_diff_2sigma_pts": round(200 * se * math.sqrt(2), 2)}
    return out


def part_b5_spar():
    out = {"rows": {}}
    for name, v in {**SPAR, "Human(tiny)": SPAR_HUMAN}.items():
        avg, low, t8, med, t3, high, t9 = v[0], v[1], v[2:10], v[10], v[11:14], v[14], v[15:24]
        o = {
            "low_recomputed": round(float(np.mean(t8)), 2), "low_reported": low,
            "medium_reported": med,
            "medium_mean_3": round(float(np.mean(t3)), 2),
            "medium_mean_first2": round(float(np.mean(t3[:2])), 2),
            "high_recomputed": round(float(np.mean(t9)), 2), "high_reported": high,
            "avg_reported": avg,
            "avg_mean_of_levels": round((low + med + high) / 3, 2),
            "avg_mean_20_tasks": round(float(np.mean(list(t8) + list(t3) + list(t9))), 2),
        }
        o["medium_matches"] = "3개 평균" if abs(o["medium_mean_3"] - med) < 0.02 else ("앞 2개 평균" if abs(o["medium_mean_first2"] - med) < 0.02 else "불일치")
        out["rows"][name] = o
    # Ours 의 Medium 을 3개 평균으로 바꾸면
    o = out["rows"]["Ours-4B"]
    o["medium_if_3task"] = o["medium_mean_3"]
    out["ours_avg_levels_with_3task_medium"] = round((o["low_reported"] + o["medium_mean_3"] + o["high_reported"]) / 3, 2)
    v = out["rows"]["VG-LLM-4B"]
    out["vgllm_avg_levels_with_3task_medium"] = round((v["low_reported"] + v["medium_mean_3"] + v["high_reported"]) / 3, 2)
    out["spar8b_avg_levels_reported_medium"] = out["rows"]["SPAR-8B"]["avg_mean_of_levels"]
    # Avg 정의 후보별 최대 오차 (Human 제외, 완전 3-task Medium 행만)
    for key in ("avg_mean_of_levels", "avg_mean_20_tasks"):
        errs = {n: round(r[key] - r["avg_reported"], 2) for n, r in out["rows"].items()}
        out[f"err_{key}"] = errs
    return out


def part_b6_vsi_t4():
    out = {"vsi": {}, "t4": {}}
    for name, v in VSI.items():
        out["vsi"][name] = {"avg_reported": v[0], "avg_recomputed": round(float(np.mean(v[1:])), 2)}
    v, g = VSI["Ours-4B"], VSI["VG-LLM-4B"]
    tasks = ["ObjCount", "AbsDist", "ObjSize", "RoomSize", "RelDist", "RelDir", "RoutePlan", "ApprOrder"]
    out["vsi_ours_minus_vgllm"] = {t: round(a - b, 1) for t, a, b in zip(tasks, v[1:], g[1:])}
    out["vsi_rank_of_ours_avg"] = 1 + sum(1 for n, x in VSI.items() if n != "Ours-4B" and x[0] > v[0])
    out["vsi_n_rows"] = len(VSI)
    # SE 가정: 하위 점수당 문항 수 n_task (논문에 없음, 수백 가정). 평균의 SE ~ sqrt(sum var_i)/8
    for n_task in (300, 600):
        se_each = math.sqrt(0.5 * 0.5 / n_task) * 100
        se_avg = se_each / math.sqrt(8)
        out[f"vsi_avg_SE_pts_if_n_task_{n_task}"] = round(se_avg, 2)
    # 4지선다 무작위 기준 25%: Appearance Order
    out["vsi_appr_order_ours_vs_chance25"] = round(v[8] - 25.0, 1)
    # CV-Bench, BLINK 평균
    for name, v in T4.items():
        o = {}
        if v[1] is not None:
            o["cv_avg_reported"] = v[0]
            o["cv_mean_of_2"] = round((v[1] + v[2]) / 2, 2)
            o["cv_diff_reported_minus_mean"] = round(v[0] - (v[1] + v[2]) / 2, 2)
        if v[3] is not None and v[4] is not None:
            o["blink_avg_reported"] = v[3]
            o["blink_mean_of_3"] = round((v[4] + v[5] + v[6]) / 3, 2)
            o["blink_diff"] = round(v[3] - (v[4] + v[5] + v[6]) / 3, 2)
        out["t4"][name] = o
    return out


def grim(value, n):
    ks = [k for k in range(n + 1) if round(100 * k / n + 1e-9, 1) == round(value + 1e-9, 1) or abs(100 * k / n - value) <= 0.05 + 1e-9]
    return ks[0] if ks else None


def part_b7_blink_cv():
    """BLINK 검증 분할(깊이 124, 공간관계 143, 다시점 133), CV-Bench-3D(깊이 600, 거리 600): 보고값이 k/n 으로 환원되는지.
    n 값은 공개 벤치마크의 기억 값이다(논문에 없음). 환원 가능 비율이 높으면 n 이 맞다는 약한 증거."""
    ns = {"cv_depth": 600, "cv_dist": 600, "blink_depth": 124, "blink_sprel": 143, "blink_multi": 133}
    idx = {"cv_depth": 1, "cv_dist": 2, "blink_depth": 4, "blink_sprel": 5, "blink_multi": 6}
    ok = tot = 0
    detail = {}
    for name, v in T4.items():
        for key, i in idx.items():
            if v[i] is None:
                continue
            k = grim(v[i], ns[key])
            tot += 1
            ok += k is not None
            detail[f"{name}|{key}"] = {"value": v[i], "k": k, "n": ns[key]}
    # 우연 기준: 1자리 반올림 값이 k/n 격자에 걸릴 확률 ~ 간격 대비 (n=124: 100/124=0.806 간격, 0.1 폭 -> 약 12%)
    chance = {k: round(min(1.0, 0.1 / (100 / n)), 3) for k, n in ns.items()}
    out = {"reducible": ok, "total": tot, "chance_rate_per_cell": chance, "detail": detail}

    # Ours vs VG-LLM: BLINK 다시점/공간관계, 짝지음 정보가 없어 McNemar 범위로 본다
    def mcnemar_range(k1, k2, n):
        d = k1 - k2
        dmin = abs(d)
        dmax = min(k1, n - k2) + min(k2, n - k1)  # 가능한 최대 불일치 수
        def p_exact(D, d):
            b = (D + abs(d)) // 2
            return float(min(1.0, 2 * stats.binom.cdf(min(b, D - b), D, 0.5)))
        return {"k_ours": k1, "k_vg": k2, "n": n, "diff_pts": round(100 * d / n, 1),
                "p_min_if_discordant=|d|": p_exact(dmin, d), "p_max_if_discordant_max": p_exact(dmax if (dmax - abs(d)) % 2 == 0 else dmax - 1, d)}

    out["multi_view_ours_vs_vgllm"] = mcnemar_range(grim(87.2, 133), grim(54.1, 133), 133)
    out["spatial_rel_ours_vs_vgllm"] = mcnemar_range(grim(66.4, 143), grim(71.3, 143), 143)
    out["spatial_rel_ours_vs_qwen7b"] = mcnemar_range(grim(66.4, 143), grim(86.7, 143), 143)
    out["depth_ours_vs_vgllm"] = mcnemar_range(grim(77.4, 124), grim(79.8, 124), 124)
    # CV-Bench-3D: 두 칸 평균 차이 0.6 pt, n=1200
    out["cv3d_ours_vs_vgllm_diff"] = round(90.7 - 91.3, 1)
    out["cv3d_binomial_SE_pts_n1200"] = round(100 * math.sqrt(0.91 * 0.09 / 1200), 2)
    # Wilson 구간 (다시점 Ours)
    def wilson(k, n, z=1.96):
        p = k / n
        den = 1 + z * z / n
        c = (p + z * z / (2 * n)) / den
        h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
        return round(100 * (c - h), 1), round(100 * (c + h), 1)

    out["wilson_ours_multi_view"] = wilson(grim(87.2, 133), 133)
    out["wilson_vgllm_multi_view"] = wilson(grim(54.1, 133), 133)
    out["wilson_ours_spatial_rel"] = wilson(grim(66.4, 143), 143)
    return out


def part_b8_rank():
    ranks = {}
    cols = {"VSI avg": ("vsi", 0), "CV3D avg": ("t4", 0), "BLINK avg": ("t4", 3), "BLINK depth": ("t4", 4), "BLINK spatial rel": ("t4", 5), "BLINK multi-view": ("t4", 6), "CV depth": ("t4", 1), "CV dist": ("t4", 2)}
    for label, (tab, i) in cols.items():
        d = VSI if tab == "vsi" else T4
        vals = {n: v[i] for n, v in d.items() if v[i] is not None}
        ours = vals["Ours-4B"]
        rank = 1 + sum(1 for n, x in vals.items() if n != "Ours-4B" and x > ours)
        best = max(vals.items(), key=lambda kv: kv[1])
        ranks[label] = {"ours": ours, "rank": rank, "of": len(vals), "best": best[0], "best_value": best[1]}
    s = {n: v[0] for n, v in SPAR.items()}
    ranks["SPAR-Bench full avg"] = {"ours": s["Ours-4B"], "rank": 1 + sum(1 for n, x in s.items() if n != "Ours-4B" and x > s["Ours-4B"]), "of": len(s)}
    return ranks


VSI_N = [565, 834, 953, 288, 710, 968, 194, 618]  # VSI-Bench 과제별 문항 수(합 5130). 출처: 이 저장소 geometry_matter/analysis/03 (HF test.jsonl 집계). 논문 264에는 없음.


def part_vsi_se():
    """VSI-Bench 하위 점수 차의 표본 오차(짝짓지 않음, 이항 분산 p(1-p)<=0.25 상한. 수치형 과제의 MRA는 근사)."""
    tasks = ["ObjCount", "AbsDist", "ObjSize", "RoomSize", "RelDist", "RelDir", "RoutePlan", "ApprOrder"]
    a, b = VSI["Ours-4B"][1:], VSI["VG-LLM-4B"][1:]
    out = {"n_total": sum(VSI_N), "per_task": {}}
    var_sum = 0.0
    for t, n, x, y in zip(tasks, VSI_N, a, b):
        px, py = x / 100, y / 100
        se = math.sqrt(px * (1 - px) / n + py * (1 - py) / n) * 100
        se_cons = math.sqrt(0.25 / n * 2) * 100
        out["per_task"][t] = {"n": n, "diff": round(x - y, 1), "SE_binom": round(se, 2), "z": round((x - y) / se, 1), "z_conservative_p0.5": round((x - y) / se_cons, 1)}
        var_sum += (px * (1 - px) + py * (1 - py)) / n
    se_avg = math.sqrt(var_sum) / 8 * 100
    out["avg_diff"] = round(float(np.mean(a) - np.mean(b)), 2)
    out["avg_SE_unpaired"] = round(se_avg, 2)
    out["avg_z_unpaired"] = round(float(np.mean(a) - np.mean(b)) / se_avg, 2)
    # 4지선다 등장순서의 무작위 기준 25%에 대한 Ours 20.2 의 z (n=618)
    out["ApprOrder_ours_vs_chance25_z"] = round((20.2 - 25.0) / (math.sqrt(0.25 * 0.75 / 618) * 100), 1)
    return out


def main():
    R["A_pinhole"] = part_a()
    R["B1_table1"] = part_b1_table1()
    R["B2_fig6"] = part_b2_fig6()
    R["B3_lognormal_retention_fit"] = fit_lognormal_retention()
    R["B4_table5"] = part_b4_table5()
    R["B5_spar"] = part_b5_spar()
    R["B6_vsi_cv_blink"] = part_b6_vsi_t4()
    R["B7_blink_cv_integer_counts"] = part_b7_blink_cv()
    R["B8_ranks"] = part_b8_rank()
    R["B9_vsi_se"] = part_vsi_se()
    R["C_noise_sensitivity"] = part_c_noise()
    (HERE / "mllm_spatial_checks_results.json").write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(R, ensure_ascii=False, indent=1)[:200000])


if __name__ == "__main__":
    main()
