"""REPA 표 재계산: 17.5배의 계산 방식, 같은 FID 반복 수 비교, 계산량 산술, 잡음 가정 아래 구별 가능성, 표 간 일치 점검.
입력은 모두 논문(arXiv v4) 인쇄 표(표 2, 3, 5, 8, 9, 10, 4)와 SiT 논문 표 1·8. 학습·추론 없음. 결과는 tables_results.json.
실행: python3 -I repa_tables.py   (numpy, scipy)
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy import integrate, stats

OUT = Path(__file__).resolve().parent / "tables_results.json"
R = {}

# ---- 인쇄 표 값 ----
T8 = {  # 표 8: SiT + REPA, 반복 수(K) -> FID (cfg 없음)
    "B": {50: 78.2, 100: 49.5, 200: 33.2, 400: 24.4},
    "L": {50: 55.4, 100: 24.1, 200: 14.0, 400: 10.0},
    "XL": {50: 52.3, 100: 19.4, 200: 11.1, 400: 7.9, 1000: 6.4, 4000: 5.9},  # 1000K=표 3
}
VAN = {  # 기준선 (SiT 논문 표 1·8, REPA 표 3·8이 그대로 옮김)
    "B": {400: 33.0},
    "L": {400: 18.8},
    "XL": {400: 17.2, 7000: 8.3},
}


def iters_to_reach(curve, f):
    """로그-로그 선형 보간으로 FID f에 처음 도달하는 반복 수(K). 곡선 밖이면 None."""
    pts = sorted(curve.items())
    for (i0, f0), (i1, f1) in zip(pts[:-1], pts[1:]):
        if f1 <= f <= f0:
            w = (math.log(f0) - math.log(f)) / (math.log(f0) - math.log(f1))
            return math.exp(math.log(i0) + w * (math.log(i1) - math.log(i0)))
    return None


# ---- S1 속도 향상: 목표 FID에 따라 달라짐 ----
s1 = {}
for m in ("B", "L", "XL"):
    for it, f in VAN[m].items():
        r = iters_to_reach(T8[m], f)
        s1[f"{m}@vanilla{it}K(FID {f})"] = {
            "repa_iters_K": None if r is None else round(r, 1),
            "speedup": None if r is None else round(it / r, 2),
        }
s1["headline_7M/400K"] = 7000 / 400
s1["table3_nominal"] = {"SiT-XL 400K(17.2)/REPA150K(13.6)": round(400 / 150, 2),
                        "DiT-XL 7M(9.6)/REPA850K(9.6)": round(7000 / 850, 2),
                        "SiT-L 400K(18.8)/REPA 700K(8.4)": "REPA가 더 오래 학습, 반복 수 비교 아님"}
s1["REPA_1M_vs_vanilla_7M_cfg(1.96 vs 2.06, 표 4 에폭)"] = round(1400 / 200, 2)
s1["REPA_800ep_vs_1400ep_cfg(1.80 vs 2.06)"] = round(1400 / 800, 2)
s1["vanilla는 도달하지 못하는 FID"] = "REPA 4M FID 5.9, 1M 6.4는 기준선 7M(8.3)보다 낮아 비율 정의 불가"
R["S1_speedup_by_target_fid"] = s1

# ---- S2 에폭 환산 ----
N_IMG = 1281167
R["S2_epochs"] = {f"{k}K iters": round(k * 1000 * 256 / N_IMG, 1) for k in (150, 400, 700, 1000, 4000, 7000)}

# ---- S3 계산량 산술 (MACs, 256 토큰, 학습=순전파 3배) ----
def vit_macs(d, L, N=256, patch_in=None):
    per_tok = 12 * d * d + 2 * N * d
    m = N * per_tok * L
    if patch_in:
        m += N * patch_in * d
    return m

cfgs = {"B": (768, 12), "L": (1024, 24), "XL": (1152, 28)}
dino = {"DINOv2-B": (768, 12, 14 * 14 * 3), "DINOv2-L": (1024, 24, 14 * 14 * 3), "DINOv2-g": (1536, 40, 14 * 14 * 3)}
s3 = {}
sit = {k: vit_macs(*v) for k, v in cfgs.items()}
s3["SiT_fwd_GMACs"] = {k: round(v / 1e9, 1) for k, v in sit.items()}
s3["DiT_paper_XL_GFLOPs(검증용)"] = 118.64
# DINOv2-g는 SwiGLU/FFN 비율이 달라 근사(mlp_ratio 4로 가정)
s3["DINOv2_fwd_GMACs"] = {k: round(vit_macs(d, L, 256, p) / 1e9, 1) for k, (d, L, p) in dino.items()}
ov = {}
for sm, enc in (("XL", "DINOv2-B"), ("L", "DINOv2-L"), ("L", "DINOv2-B"), ("B", "DINOv2-B"), ("XL", "DINOv2-g")):
    d, L, p = dino[enc]
    e = vit_macs(d, L, 256, p)
    ov[f"SiT-{sm}+{enc}"] = round(e / (3 * sit[sm]), 3)  # 교사 순전파 / 학생 학습(순+역)
s3["train_overhead_ratio"] = ov
# 사영 MLP: 세 층, 은닉 2048 (공식 코드 projector_dim=2048, 논문은 은닉 크기 미기재)
def mlp_params(h, pd, z):
    return h * pd + pd + pd * pd + pd + pd * z + z
sit_params = {"B": 130e6, "L": 458e6, "XL": 675e6}
s3["projector_params(M)"] = {k: round(mlp_params(cfgs[k][0], 2048, 768) / 1e6, 2) for k in cfgs}
s3["projector_frac"] = {k: round(mlp_params(cfgs[k][0], 2048, 768) / sit_params[k], 4) for k in cfgs}
# 보정 속도 향상: 반복 수 비율 / (1 + 오버헤드)
s3["compute_adjusted_speedup"] = {
    "XL 17.5x (B 교사)": round(17.5 / (1 + ov["SiT-XL+DINOv2-B"]), 2),
    "L: REPA(DINOv2-L) 같은 FID 18.8 도달 반복 수 기반": None,
    "B 2.0x(200K vs 400K, FID 33.2 vs 33.0)": round(2.0 / (1 + ov["SiT-B+DINOv2-B"]), 2),
}
rl = iters_to_reach(T8["L"], 18.8)
s3["compute_adjusted_speedup"]["L: REPA(DINOv2-L) 같은 FID 18.8 도달 반복 수 기반"] = {
    "iters_K": round(rl, 1), "iter_ratio": round(400 / rl, 2),
    "adjusted(DINOv2-L 교사)": round(400 / rl / (1 + ov["SiT-L+DINOv2-L"]), 2),
    "adjusted(DINOv2-B 교사, 표 8 설명 기준)": round(400 / rl / (1 + ov["SiT-L+DINOv2-B"]), 2),
}
# 처리량: 8xH100, 5.4 step/s (부록 D)
s3["wallclock_hours_8xH100_at_5.4steps_per_s"] = {f"{k}K": round(k * 1000 / 5.4 / 3600, 1) for k in (400, 1000, 4000)}
s3["vanilla_7M_hours_if_throughput_scales_with_FLOPs"] = round(7e6 / (5.4 * (1 + ov["SiT-XL+DINOv2-B"])) / 3600, 1)
R["S3_compute"] = s3

# ---- S4 샘플링 NFE (공식 코드 euler_maruyama_sampler 구조) ----
def sampler_cost(num_steps=250, low=0.0, high=1.0, cfg=True):
    t = np.concatenate([np.linspace(1.0, 0.04, num_steps), [0.0]])
    t_eval = t[:-1]  # 마지막 줄 포함 num_steps 번 평가
    guided = int(np.sum((t_eval <= high) & (t_eval >= low))) if cfg else 0
    return {"model_evals": len(t_eval), "guided_evals": guided, "forward_passes(batch-doubled)": len(t_eval) + guided}
R["S4_sampler"] = {
    "no_cfg": sampler_cost(cfg=False),
    "cfg_full": sampler_cost(),
    "cfg_interval_0_0.7": sampler_cost(high=0.7),
}

# ---- S5 잡음 가정 아래 절제 차이의 구별 가능성 (FID 상대 표준편차 가정) ----
T2 = {
    "encoder": {"MAE-L": 12.5, "DINO-B": 11.9, "MoCov3-L": 11.9, "I-JEPA-H": 11.6, "CLIP-L": 11.0, "SigLIP-L": 10.2, "DINOv2-L": 10.0, "DINOv2-B": 9.7, "DINOv2-g": 9.8},
    "depth": {"6": 10.3, "8": 10.0, "10": 10.5, "12": 11.2, "14": 11.6, "16": 12.1},
    "objective": {"NT-Xent": 10.0, "cos": 9.9},
}
T5 = {"0.25": 8.6, "0.5": 7.9, "0.75": 7.8, "1.0": 7.8}
def pair_z(a, b, cv):
    sd = cv * math.sqrt(a * a + b * b)
    return (a - b) / sd
s5 = {}
for cv in (0.01, 0.03):
    rows = {}
    for name, d in (("encoder(vs DINOv2-L)", T2["encoder"]), ("depth(vs 8)", T2["depth"]), ("objective", T2["objective"]), ("lambda(vs 0.5)", T5)):
        ref = {"encoder(vs DINOv2-L)": "DINOv2-L", "depth(vs 8)": "8", "objective": "NT-Xent", "lambda(vs 0.5)": "0.5"}[name]
        rows[name] = {k: round(pair_z(v, d[ref], cv), 2) for k, v in d.items() if k != ref}
    s5[f"cv={cv}"] = rows
# 구별 가능한(|z|>=2) 쌍의 비율
cnt = {}
for cv in (0.01, 0.03):
    allz = [abs(z) for g in s5[f"cv={cv}"].values() for z in g.values()]
    cnt[f"cv={cv}"] = {"pairs": len(allz), "|z|>=2": int(sum(z >= 2 for z in allz))}
s5["counts"] = cnt
# 구별 가능 최소 FID 차이(FID 10 부근, |z|=2)
s5["min_detectable_diff_at_FID10"] = {f"cv={cv}": round(2 * cv * 10 * math.sqrt(2), 3) for cv in (0.01, 0.03)}
R["S5_noise_sensitivity"] = s5

# ---- S6 최고치 선택 편향: 표 10의 가이던스 구간 탐색 8개 설정 ----
t10 = [2.23, 1.78, 1.48, 1.44, 1.56, 1.45, 1.42]  # 표 10 REPA 행 (w=2.0 구간 5개 + w=1.9, 1.8). 첫 행은 [0,0.8] 2.23
cfg_rows = {"[0,0.8] w2.0": 2.23, "[0,0.75] w2.0": 1.78, "[0,0.7] w2.0": 1.48, "[0,0.65] w2.0": 1.44, "[0,0.6] w2.0": 1.56, "[0,0.7] w1.9": 1.45, "[0,0.7] w1.8": 1.42}
vals = sorted(cfg_rows.values())
# k개 독립 정규 잡음의 최솟값 기대 편향: -sigma * E[max of k std normal] (수치 적분)
def emax(k):
    f = lambda x: k * x * stats.norm.pdf(x) * stats.norm.cdf(x) ** (k - 1)
    return integrate.quad(f, -10, 10)[0]
s6 = {"configs_in_table10": len(cfg_rows), "values": cfg_rows,
      "best": vals[0], "second": vals[1], "third": vals[2],
      "E_max_std_normal_k7": round(emax(7), 4), "E_max_std_normal_k8": round(emax(8), 4)}
for cv in (0.01, 0.02):
    sd = cv * 1.45
    s6[f"expected_selection_bias_FID(cv={cv})"] = round(emax(7) * sd, 4)
    s6[f"gap_best_second_in_sigma(cv={cv})"] = round((vals[1] - vals[0]) / (sd * math.sqrt(2)), 2)
s6["note"] = "탐색에 쓴 평가가 최종 보고와 같은 50K 표본·같은 시드인지 논문에 없음. 동률에 가까운 설정이 3개(1.42, 1.44, 1.45)."
R["S6_selection"] = s6

# ---- S7 표 간 일치 점검 ----
R["S7_consistency"] = {
    "SiT-L/2 REPA 400K FID": {"표3": 9.7, "표8": 10.0, "표2(DINOv2-L, NT-Xent)": 10.0, "표2(DINOv2-B)": 9.7,
                            "해석": "표 3 값은 표 2의 DINOv2-B 행과 같고 표 7은 SiT-L에 DINOv2-L·NT-Xent를 적어 설정이 서로 어긋남"},
    "표 8 설명문 vs 표 7": "표 8 설명은 모든 SiT에 DINOv2-B·cos 유사도, 표 7은 SiT-L에 DINOv2-L·NT-Xent·700K",
    "표4 vs 표10 (FID 1.42 행)": {"Rec 표4": 0.65, "Rec 표10": 0.64, "IS 둘 다": 305.7, "sFID 둘 다": 4.70},
    "표4 SiT-XL+REPA 200에폭 FID 1.96": "부록 표 8·9·10에 같은 설정의 값 없음(1M 반복 CFG 값)",
    "표9 w=1.35 4M": {"FID": 1.80, "표4 800에폭": 1.80, "일치": True},
    "기준선 출처": "표 3의 기준선 8.3·17.2·19.5·9.6·23.3·33.0·18.8은 SiT 논문 표 1과 같은 값(재평가 아님). SiT 표 8 SDE 8.26, 17.19.",
    "DiT 기준선": "DiT 표 2 19.47(400K), 9.62(7M)",
    "SiT 논문 증강": "SiT/DiT 학습은 가로 뒤집기 사용, REPA 학습은 증강 없음(부록 D), fp16·기울기 클리핑 1.0(공식 코드)",
}

# ---- S8 표적 인코더: 선형 탐침 정확도 대 FID (표 2, 9행) ----
enc = {"MAE-L": (57.3, 12.5), "DINO-B": (59.3, 11.9), "MoCov3-L": (63.0, 11.9), "I-JEPA-H": (62.1, 11.6), "CLIP-L": (67.2, 11.0),
       "SigLIP-L": (68.8, 10.2), "DINOv2-L": (68.1, 10.0), "DINOv2-B": (65.7, 9.7), "DINOv2-g": (65.7, 9.8)}
acc = np.array([v[0] for v in enc.values()]); fid = np.array([v[1] for v in enc.values()])
rho = stats.spearmanr(acc, fid)[0]; r = stats.pearsonr(acc, fid)[0]
rng = np.random.default_rng(0)
bs = []
for _ in range(5000):
    i = rng.integers(0, len(acc), len(acc))
    if len(set(acc[i])) > 2:
        bs.append(stats.spearmanr(acc[i], fid[i])[0])
bs = np.array([b for b in bs if not np.isnan(b)])
sl = np.polyfit(acc, fid, 1)
no_dino = [k for k in enc if not k.startswith("DINOv2")]
a2 = np.array([enc[k][0] for k in no_dino]); f2 = np.array([enc[k][1] for k in no_dino])
R["S8_encoder_acc_vs_fid"] = {
    "n": len(acc), "spearman": round(float(rho), 3), "pearson": round(float(r), 3),
    "spearman_bootstrap_95CI(n=9 재표집, 시드 0)": [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)],
    "linear_fit_FID_per_acc_point": round(float(sl[0]), 3),
    "DINOv2 세 행 제외 spearman": round(float(stats.spearmanr(a2, f2)[0]), 3),
    "DINOv2 세 행 제외 n": len(a2),
    "DINOv2-B vs L": "정확도 65.7 대 68.1(L이 높음)인데 FID 9.7 대 10.0(B가 낮음)",
    "ImageNet 미포함 인코더(CLIP, SigLIP)": "표 6: FID 11.0, 10.2",
}

OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False))
print(json.dumps(R['S8_encoder_acc_vs_fid'], indent=1, ensure_ascii=False))
