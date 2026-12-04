"""Depth Anything V2 재계산: 표 일관성, DA-2K 표본 오차, 데이터·학습 산술, 파라미터·FLOPs, 손실식 검산.
실행: python3 -I analysis/fetch_da2k_annotations.py (한 번) -> python3 -I analysis/table_check.py
출력: analysis/table_check_results.json. numpy만 쓴다. 모델 추론·가중치 없음."""
import json, math, os, collections
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
out = {}

def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h

# ---------------------------------------------------------------- 1. 논문 표(전사)
T2 = {  # 표 2 (KITTI, NYU, Sintel, ETH3D, DIODE) 각 (AbsRel, d1)
 "V1-S": [(.080,.936),(.053,.972),(.464,.739),(.127,.885),(.076,.939)],
 "V1-B": [(.080,.939),(.046,.979),(.432,.756),(.126,.884),(.069,.946)],
 "V1-L": [(.076,.947),(.043,.981),(.458,.760),(.127,.882),(.066,.952)],
 "V2-S": [(.078,.936),(.053,.973),(.500,.718),(.142,.851),(.073,.942)],
 "V2-B": [(.078,.939),(.049,.976),(.495,.734),(.137,.858),(.068,.950)],
 "V2-L": [(.074,.946),(.045,.979),(.487,.752),(.131,.865),(.066,.952)],
 "V2-G": [(.075,.948),(.044,.979),(.506,.772),(.132,.862),(.065,.954)],
}
BENCH = ["KITTI", "NYU", "Sintel", "ETH3D", "DIODE"]
# 평가 이미지 수: NYU 654, ETH3D 454, Sintel 1064는 MiDaS 논문(arXiv:1907.01341) 기재. KITTI 652, DIODE 771은 기억 기반(V1·V2 논문에 없음)
NIMG = {"KITTI": 652, "NYU": 654, "Sintel": 1064, "ETH3D": 454, "DIODE": 771}
t2 = {}
wins = collections.Counter()
for size in "SBL":
    v1, v2 = T2["V1-" + size], T2["V2-" + size]
    for i, b in enumerate(BENCH):
        dA = v2[i][0] - v1[i][0]; dD = v2[i][1] - v1[i][1]
        rel = 100 * dA / v1[i][0]
        # 짝지은 차이의 이미지별 표준편차가 이 값보다 작아야 |차이|가 z=1.96에서 유의
        sd_break = abs(dA) * math.sqrt(NIMG[b]) / 1.96
        t2[f"{size}/{b}"] = {"absrel_v1": v1[i][0], "absrel_v2": v2[i][0], "d_absrel": round(dA, 3), "rel_pct": round(rel, 1),
                             "d_d1": round(dD, 3), "sd_break_even_absrel": round(sd_break, 4)}
        wins["v2_better_absrel" if dA < 0 else "v1_better_absrel" if dA > 0 else "tie_absrel"] += 1
        wins["v2_better_d1" if dD > 0 else "v1_better_d1" if dD < 0 else "tie_d1"] += 1
out["table2_v2_minus_v1"] = t2
out["table2_win_counts_over_15_cells"] = dict(wins)
# 평균(5개 데이터셋 단순 평균)
out["table2_mean_absrel"] = {k: round(sum(a for a, _ in v) / 5, 4) for k, v in T2.items()}
out["table2_mean_d1"] = {k: round(sum(d for _, d in v) / 5, 4) for k, v in T2.items()}

# 표 5, 9, 13, 10, 11에서 같은 설정이 같은 값인지 (논문 전사값 비교)
same = {
 "T5 ViT-L Dl-only == T9 All labeled == T13 DINOv2-L": [(.081,.937),(.048,.976),(.516,.731),(.133,.864),(.071,.949)],
 "T5 teacher ViT-G == T13 DINOv2-G": [(.075,.947),(.044,.979),(.530,.767),(.131,.865),(.066,.954)],
}
out["consistency_note"] = {
 "same_setting_rows_match": list(same.keys()),
 "T2_ViT-G_student_vs_T5_teacher": {b: {"T2": T2["V2-G"][i], "T5teacher": same["T5 teacher ViT-G == T13 DINOv2-G"][i]} for i, b in enumerate(BENCH)},
 "T5_ViT-S_Dl+Du_vs_T2_V2-S": "T5 ViT-S (Du only) == T2 V2-S == T10 All unlabeled == T11 All eight sets : 모든 칸 일치(수동 확인)",
}

# ---------------------------------------------------------------- 2. DA-2K
ann_path = os.path.join(HERE, "..", "data", "da2k_annotations.json")
ann = json.load(open(ann_path))
sc = collections.OrderedDict()
for k, v in ann.items():
    s = k.split("/")[1]
    sc.setdefault(s, [0, 0]); sc[s][0] += 1; sc[s][1] += len(v)
N_IMG = len(ann); N_PAIR = sum(len(v) for v in ann.values())
per_img = collections.Counter(len(v) for v in ann.values())
out["da2k_counts"] = {"images": N_IMG, "pairs": N_PAIR, "pairs_per_image_hist": dict(per_img),
                      "mean_pairs_per_image": round(N_PAIR / N_IMG, 3),
                      "per_scenario": {s: {"images": a, "pairs": b, "pair_share_pct": round(100 * b / N_PAIR, 1)} for s, (a, b) in sc.items()},
                      "closer_point_always_point1": all(a["closer_point"] == "point1" for v in ann.values() for a in v)}
# 표 14 (Dl-only / Du-only, 시나리오 순서: indoor outdoor non_real transparent adverse aerial underwater object, 논문 열 순서)
ORDER = ["indoor", "outdoor", "non_real", "transparent_reflective", "adverse_style", "aerial", "underwater", "object"]
w = np.array([sc[s][1] for s in ORDER], float); w /= w.sum()
T14 = {"S/Dl": [88.1,87.8,90.8,86.9,90.6,93.8,94.9,89.9], "S/Du": [92.9,93.0,98.4,94.4,95.7,96.4,99.2,96.6],
       "B/Dl": [91.2,91.9,95.7,90.2,90.9,96.4,94.9,96.6], "B/Du": [96.2,94.8,98.7,96.3,96.7,99.0,100,97.3],
       "L/Dl": [94.5,93.9,98.4,93.9,96.3,97.4,99.2,98.0], "L/Du": [96.4,93.9,99.0,96.3,97.3,99.5,99.2,98.0]}
REPORT = {"S/Dl": 89.8, "S/Du": 95.3, "B/Dl": 92.9, "B/Du": 97.0, "L/Dl": 96.0, "L/Du": 97.1}  # 표 5, 표 3
wm = {}
for k, a in T14.items():
    a = np.array(a)
    wm[k] = {"pair_weighted_mean": round(float(a @ w), 2), "unweighted_mean": round(float(a.mean()), 2), "reported": REPORT[k]}
out["da2k_table14_mean_check"] = wm

# 모델별 전체 정확도와 Wilson 구간, 군집 효과(이미지당 평균 2.0쌍) 민감도
T3 = {"Marigold": 86.8, "GeoWizard": 88.1, "DepthFM": 85.8, "V1(크기 미기재)": 88.5, "V2-S": 95.3, "V2-B": 97.0, "V2-L": 97.1, "V2-G": 97.4}
mbar = N_PAIR / N_IMG
ci = {}
for m, a in T3.items():
    k = round(a / 100 * N_PAIR); lo, hi = wilson(k, N_PAIR)
    row = {"acc": a, "wilson95_pct": [round(100 * lo, 2), round(100 * hi, 2)], "halfwidth_pp": round(50 * (hi - lo), 2)}
    for rho in (0.3, 1.0):  # 같은 이미지 쌍 간 정답 상관 rho: DEFF = 1 + (m-1) rho
        deff = 1 + (mbar - 1) * rho
        n_eff = N_PAIR / deff; k_eff = a / 100 * n_eff
        lo2, hi2 = wilson(k_eff, n_eff)
        row[f"wilson95_pct_rho{rho}"] = [round(100 * lo2, 2), round(100 * hi2, 2)]
    ci[m] = row
out["da2k_model_ci"] = ci

def unpaired_z(a, b, n=N_PAIR, deff=1.0):
    pa, pb = a / 100, b / 100
    se = math.sqrt((pa * (1 - pa) + pb * (1 - pb)) / n * deff)
    return (pb - pa) / se
pairs = [("Marigold", "V1(크기 미기재)"), ("GeoWizard", "V1(크기 미기재)"), ("V1(크기 미기재)", "V2-S"), ("V2-S", "V2-B"), ("V2-B", "V2-L"), ("V2-L", "V2-G"), ("Marigold", "V2-G"), ("Marigold", "GeoWizard")]
out["da2k_pair_tests_unpaired"] = {f"{a} -> {b}": {"diff_pp": round(T3[b] - T3[a], 1), "diff_pairs": round((T3[b] - T3[a]) / 100 * N_PAIR),
                                                  "z_unpaired": round(unpaired_z(T3[a], T3[b]), 2), "z_deff2": round(unpaired_z(T3[a], T3[b], deff=2.0), 2)} for a, b in pairs}
# 짝지은 검정에 필요한 쌍: 두 모델이 같은 2,068쌍에 대해 불일치한 쌍 수 b+c를 알면 McNemar. 최소 불일치 = |차이|쌍 수.
# 표 5의 ablation(Dl+Du vs Du-only)
abl = {"S": (94.1, 95.3), "B": (96.7, 97.0), "L": (97.3, 97.1)}
out["da2k_table5_dl_du_vs_du"] = {k: {"diff_pp": round(b - a, 1), "diff_pairs": round((b - a) / 100 * N_PAIR), "z_unpaired": round(unpaired_z(a, b), 2)} for k, (a, b) in abl.items()}
out["da2k_table6_manual_vs_pseudo"] = {"diff_pp": 9.5, "diff_pairs": round(.095 * N_PAIR), "z_unpaired": round(unpaired_z(80.2, 89.7), 1)}
out["da2k_table5_Dl_only_vs_Dl_Du_S"] = {"S": round(unpaired_z(89.8, 95.3), 1), "B": round(unpaired_z(92.9, 97.0), 1), "L": round(unpaired_z(96.0, 97.1), 1)}

# 선택 편향 상한: 불일치 선별(파이프라인 1) 쌍에서는 4개 모델의 정답 수가 1..3이므로 평균 정확도 합 <= 3
for tag, v2acc in (("V2-S", 95.3), ("V2-L", 97.1), ("V2-G", 97.4)):
    S = (T3["V1(크기 미기재)"] + T3["Marigold"] + T3["GeoWizard"] + T3[tag]) / 100
    out.setdefault("da2k_pipeline1_share_upper_bound", {})[tag] = {"sum_of_4_accuracies": round(S, 3), "p1_max": round(4 - S, 3),
        "note": "투표 모델 4개(V1, Marigold, GeoWizard, ours)의 표 3 정확도를 평가 쌍 전체의 정확도로 가정. 파이프라인 1 비율 p1 <= 4 - S"}

# ---------------------------------------------------------------- 3. 데이터·학습 산술
syn = {"BlendedMVS": 115e3, "Hypersim": 60e3, "IRS": 103e3, "TartanAir": 306e3, "VKITTI2": 20e3}
ps = {"BDD100K": 8.2e6, "GoogleLandmarks": 4.1e6, "ImageNet-21K": 13.1e6, "LSUN": 9.8e6, "Objects365": 1.7e6, "OpenImagesV7": 7.8e6, "Places365": 6.5e6, "SA-1B": 11.1e6}
S_syn, S_ps = sum(syn.values()), sum(ps.values())
t_samples = 64 * 160e3; s_samples = 192 * 480e3
out["data_arithmetic"] = {
    "synthetic_sum": S_syn, "synthetic_claimed": 595e3, "synthetic_gap": S_syn - 595e3,
    "pseudo_sum": S_ps, "pseudo_claimed": 62e6,
    "teacher_samples_seen": t_samples, "teacher_epochs_over_synthetic": round(t_samples / S_syn, 1),
    "student_samples_seen": s_samples, "student_epochs_over_pseudo": round(s_samples / S_ps, 2),
    "sa1b_only_epochs_table11": round(s_samples / ps["SA-1B"], 1),
    "pseudo_to_synthetic_ratio": round(S_ps / S_syn, 1),
    "share_of_pseudo": {k: round(100 * v / S_ps, 1) for k, v in ps.items()},
    "hrwsi_5pct_note": "B.9: HRWSI는 합성 학습 이미지의 5%라고 서술",
}

# ---------------------------------------------------------------- 4. 파라미터와 FLOPs
def vit_params(d, L, ffn, n_tok=37 * 37 + 1):
    pe = 14 * 14 * 3 * d + d
    glob = d + n_tok * d + d  # cls, pos_embed, mask_token
    if ffn == "mlp": mlp = 2 * 4 * d * d + 4 * d + d
    else:
        h = (int(4 * d * 2 / 3) + 7) // 8 * 8
        mlp = d * 2 * h + 2 * h + h * d + d
    blk = (3 * d * d + 3 * d) + (d * d + d) + 4 * d + 2 * d + mlp  # qkv, proj, 2 LN, 2 LayerScale
    return pe + glob + L * blk + 2 * d  # final LN

def head_params(d, f, oc):
    p = sum(d * c + c for c in oc)  # projects
    p += oc[0] ** 2 * 16 + oc[0] + oc[1] ** 2 * 4 + oc[1] + oc[3] ** 2 * 9 + oc[3]  # resize layers
    p += sum(c * f * 9 for c in oc)  # layer*_rn (bias 없음)
    rcu = 2 * (f * f * 9 + f)
    p += 4 * (f * f + f + 2 * rcu)  # refinenet 4개: out_conv + resConfUnit1,2
    p += f * (f // 2) * 9 + f // 2  # output_conv1
    p += (f // 2) * 32 * 9 + 32 + 32 * 1 + 1  # output_conv2
    return p

CFG = {"S": (384, 12, "mlp", 64, [48, 96, 192, 384]), "B": (768, 12, "mlp", 128, [96, 192, 384, 768]),
       "L": (1024, 24, "mlp", 256, [256, 512, 1024, 1024]), "G": (1536, 40, "swiglufused", 384, [1536] * 4)}
README_M = {"S": 24.8, "B": 97.5, "L": 335.3, "G": 1300}
def vit_macs(d, L, ffn, N=37 * 37 + 1):
    if ffn == "mlp": mlp = 8 * N * d * d
    else:
        h = (int(4 * d * 2 / 3) + 7) // 8 * 8; mlp = N * (d * 2 * h + h * d)
    per = 4 * N * d * d + 2 * N * N * d + mlp  # qkv+proj, QK^T + AV, ffn
    return L * per + N * 14 * 14 * 3 * d
def head_macs(f, oc, d, P=37):
    r = {1: 148, 2: 74, 3: 37, 4: 19}
    m = sum(P * P * d * c for c in oc)
    m += (P * P) * oc[0] ** 2 * 16  # convT k4 s4: 입력 위치당 oc0*oc0*16 MAC
    m += (P * P) * oc[1] ** 2 * 4 + r[4] ** 2 * oc[3] ** 2 * 9
    for i, c in enumerate(oc, 1): m += r[i] ** 2 * c * f * 9
    rcu = lambda s: 2 * s * s * f * f * 9
    m += rcu(19) + 37 ** 2 * f * f  # refinenet4
    m += 2 * rcu(37) + 74 ** 2 * f * f
    m += 2 * rcu(74) + 148 ** 2 * f * f
    m += 2 * rcu(148) + 296 ** 2 * f * f
    m += 296 ** 2 * f * (f // 2) * 9 + 518 ** 2 * (f // 2) * 32 * 9 + 518 ** 2 * 32
    return m
par = {}
for k, (d, L, ffn, f, oc) in CFG.items():
    enc, hd = vit_params(d, L, ffn), head_params(d, f, oc)
    em, hm = vit_macs(d, L, ffn), head_macs(f, oc, d)
    par[k] = {"encoder_M": round(enc / 1e6, 2), "head_M": round(hd / 1e6, 2), "total_M": round((enc + hd) / 1e6, 2),
              "readme_M": README_M[k], "ratio_to_readme": round((enc + hd) / 1e6 / README_M[k], 3),
              "encoder_GFLOPs_518": round(2 * em / 1e9, 1), "head_GFLOPs_518": round(2 * hm / 1e9, 1), "total_GFLOPs_518": round(2 * (em + hm) / 1e9, 1)}
out["params_flops"] = par
out["params_flops_note"] = "FLOPs = 2*MAC, 518x518 입력(토큰 1369+CLS), 헤드는 DPT 구조를 코드에서 읽어 해상도별로 근사(BN 없음, 활성화·보간·정규화 제외)."
# 입력 해상도별 인코더 FLOPs (짧은 변을 518로 맞추고 14의 배수로 반올림, 종횡비 유지: 코드 Resize lower_bound)
grids = {"518x518 (37x37)": (37, 37), "640x480 (37x49)": (37, 49), "1280x720 (37x66)": (37, 66), "KITTI 1242x375 (37x123)": (37, 123)}
res_tab = {}
for gname, (gh, gw) in grids.items():
    N = gh * gw + 1
    row = {}
    for k in "SL":
        d, L, ffn = CFG[k][:3]
        enc = 2 * vit_macs(d, L, ffn, N=N) / 1e9
        head = par[k]["head_GFLOPs_518"] * (gh * gw) / (37 * 37)  # 헤드는 면적에 비례한다고 근사
        row[k] = {"tokens": N, "encoder_GFLOPs": round(enc, 0), "head_GFLOPs_approx": round(head, 0), "total_GFLOPs": round(enc + head, 0)}
    res_tab[gname] = row
out["flops_by_input_size"] = res_tab
out["latency_vs_flops_fig1"] = {"Large_V100_ms": 213, "Large_GFLOPs": par["L"]["total_GFLOPs_518"], "Large_effective_TFLOPs": round(par["L"]["total_GFLOPs_518"] / 213, 2),
                                "Small_V100_ms": 60, "Small_GFLOPs": par["S"]["total_GFLOPs_518"], "Small_effective_TFLOPs": round(par["S"]["total_GFLOPs_518"] / 60, 2),
                                "DepthFM_s_over_Large_s": round(2.1 / 0.213, 1)}
# 학습·라벨링 총계산 (3 * 순전파 FLOPs 근사: 순전파 + 역전파)
fw = {k: 2 * (vit_macs(*CFG[k][:3]) + head_macs(CFG[k][3], CFG[k][4], CFG[k][0])) for k in CFG}
out["compute_estimate"] = {
    "teacher_labeling_62.3M_images_PFLOPs(forward only, ViT-G)": round(fw["G"] * S_ps / 1e15, 0),
    "student_train_PFLOPs(3x forward, 92.16M samples)": {k: round(3 * fw[k] * s_samples / 1e15, 0) for k in CFG},
    "teacher_train_PFLOPs(3x forward, 10.24M samples, ViT-G)": round(3 * fw["G"] * t_samples / 1e15, 0),
    "note": "특징 정렬 손실의 고정 DINOv2 순전파(+1 forward)는 제외. 한 번의 라벨링과 4개 학생 학습을 모두 합한 값이 아님."}

# ---------------------------------------------------------------- 5. 손실식 검산
rng = np.random.default_rng(0)
def align(d):
    t = np.median(d); s = np.mean(np.abs(d - t)); return (d - t) / s
def L_ssi(pred, gt, trim=0.0):
    r = np.abs(align(pred) - align(gt))
    if trim > 0: r = np.sort(r)[: int(round((1 - trim) * r.size))]
    return r.mean()
def grad_match(pred, gt, K=4):
    R = align(pred.ravel()).reshape(pred.shape) - align(gt.ravel()).reshape(gt.shape); tot = 0.0
    for k in range(K):
        Rk = R[:: 2 ** k, :: 2 ** k]
        tot += (np.abs(np.diff(Rk, axis=1)).sum() + np.abs(np.diff(Rk, axis=0)).sum()) / Rk.size
    return tot
gt = rng.random((64, 64)) + 0.5
pred = gt + 0.05 * rng.standard_normal(gt.shape)
a, b = 3.7, -1.2
chk = {"L_ssi_base": L_ssi(pred, gt), "L_ssi_affine_pred": L_ssi(a * pred + b, gt), "L_ssi_affine_gt": L_ssi(pred, a * gt + b),
       "L_gm_base": grad_match(pred, gt), "L_gm_affine_pred": grad_match(a * pred + b, gt), "L_gm_flat_sharpness_gap": None}
chk["ssi_invariant"] = bool(abs(chk["L_ssi_base"] - chk["L_ssi_affine_pred"]) < 1e-9 and abs(chk["L_ssi_base"] - chk["L_ssi_affine_gt"]) < 1e-9)
chk["gm_invariant"] = bool(abs(chk["L_gm_base"] - chk["L_gm_affine_pred"]) < 1e-9)
# 모서리가 뭉개진 예측은 L_gm이 L_ssi보다 더 크게 늘어나는지 (계단 깊이 + 블러)
step = np.where(np.arange(64)[None, :] < 32, 1.0, 2.0) * np.ones((64, 1))
blur = np.apply_along_axis(lambda r: np.convolve(r, np.ones(5) / 5, mode="same"), 1, step)
chk["step_vs_blur"] = {"L_ssi": [L_ssi(step, step), L_ssi(blur, step)], "L_gm": [grad_match(step, step), grad_match(blur, step)]}
chk.pop("L_gm_flat_sharpness_gap")
# 상위 10% 손실 제외: 오차가 가우시안일 때 평균 |r|이 얼마나 줄어드는가, 이상치 비율 eps
r = np.abs(rng.standard_normal(2_000_000)); q = np.quantile(r, 0.9)
chk["trim10_gaussian_mean_abs_ratio"] = round(float(r[r <= q].sum() / r.size / r.mean()), 3)
chk["trim10_gaussian_threshold_sigma"] = round(float(q), 3)
# 이상치(라벨 오류) 비율 eps가 10%를 넘으면 상위 10% 제외로 다 못 걸러냄
chk["trim10_outlier_removal"] = {f"eps={e}": round(min(1.0, 0.10 / e), 2) for e in (0.02, 0.05, 0.10, 0.20)}
out["loss_checks"] = chk

# 메트릭 미세조정 손실 SiLog(lambda=0.5)는 전역 스케일 불변이 아님 (코드 metric_depth/util/loss.py)
def silog(p, t, lam=0.5):
    d = np.log(t) - np.log(p); return math.sqrt((d ** 2).mean() - lam * d.mean() ** 2)
t = rng.random(1000) * 9 + 1
out["silog_not_scale_invariant"] = {f"scale_{c}": round(silog(c * t, t), 4) for c in (1.0, 1.1, 2.0)} | {"expected_0.707*|ln c| for c=2": round(math.sqrt(0.5) * math.log(2), 4)}

# ---------------------------------------------------------------- 6. 상대 -> 미터 변환: 시차 이동 b 무시의 오차
rows = {}
for beta in (0.05, 0.1, 0.3):  # b/a [1/m], 시차 s = a/z + b
    for z0 in (1.0,):
        rows[f"beta={beta}/m"] = {f"z={z}": round((1 + beta * z0) / (1 + beta * z), 3) for z in (0.5, 2.0, 5.0)}
out["affine_disparity_scale_only_ratio_zest_over_z"] = {"anchor_z0_m": 1.0, "formula": "z_est/z = (1+beta*z0)/(1+beta*z)", "table": rows}

json.dump(out, open(os.path.join(HERE, "table_check_results.json"), "w"), ensure_ascii=False, indent=1)
print("saved")
