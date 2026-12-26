"""Semidiscrete FM (arXiv:2509.25519) 인쇄된 표·그림 값 재계산과 계산량 산술. 표본 추출과 학습은 없다.

입력은 논문에 인쇄된 숫자(표 2, 표 3, 그림 4·7의 빨간 I-FM 값)와 그림에서 읽은 근사값(그림 4·6·7, 'readout'으로 표시)이다.
그림에서 읽은 값은 로그축·픽셀 읽기라 오차가 있다(FID 읽기 ±0.15 이내, 시간 읽기 ±30%).

S1  표 2: 상대 개선률, 승패, 굵은 글씨 점검, ε 사이 차이
S2  표 3: CelebA 초해상도 차이
S3  Euler NFE 등가: SD-FM의 NFE n 결과가 I-FM의 몇 NFE와 같은가(로그-로그 보간)
S4  가정한 FID 잡음에서의 구별 가능성
S5  에폭·반복 산술(표 4)
S6  쌍 만들기 계산량: 조회 FLOPs, SD-OT 전체 FLOPs, 12시간 환산, 학습 시간 대비
S7  표 1 점근식의 비율(n/(ε²N))
S8  그림 6(MeanFlow) 읽기값

실행: cd analysis && python3 -I paper_tables.py  -> tables_results.json
"""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
R = {}

# ------------------------------------------------------------------ 입력(인쇄값)
NFE = [4, 8, 16, "Dopri5"]
T2 = {  # 표 2: 위 4개는 무조건부, 아래 4개는 클래스 조건부
    "ImageNet-64 (PCA 500)": {
        "I-FM": {"unc": [79.95, 37.90, 19.68, 9.10], "cond": [34.51, 12.95, 7.39, 3.91]},
        "eps=0": {"unc": [45.62, 23.75, 15.02, 8.42], "cond": [26.04, 12.06, 7.32, 3.63]},
        "eps=0.01": {"unc": [45.68, 23.91, 15.10, 8.45], "cond": [26.15, 12.26, 7.51, 3.63]},
        "eps=0.1": {"unc": [45.90, 24.05, 15.35, 8.58], "cond": [25.92, 12.16, 7.42, 3.64]},
    },
    "PetFace (full d)": {
        "I-FM": {"unc": [56.53, 26.85, 13.38, 1.26], "cond": [47.66, 21.91, 11.56, 1.09]},
        "eps=0": {"unc": [20.54, 12.77, 7.50, 1.26], "cond": [19.10, 12.10, 7.13, 1.05]},
        "eps=0.01": {"unc": [20.58, 12.91, 7.67, 1.23], "cond": [19.32, 12.10, 7.06, 1.04]},
        "eps=0.1": {"unc": [20.96, 12.96, 7.59, 1.18], "cond": [19.46, 12.20, 7.18, 1.04]},
    },
}
# 표 2에서 굵게 표시된 칸(그림 이미지 판독): (데이터셋, 조건, NFE 인덱스) -> 굵은 행 이름 목록
BOLD = {
    ("ImageNet-64 (PCA 500)", "unc"): [["eps=0"], ["eps=0"], ["eps=0"], ["eps=0"]],
    ("ImageNet-64 (PCA 500)", "cond"): [["eps=0.1"], ["eps=0"], ["eps=0"], ["eps=0", "eps=0.01"]],
    ("PetFace (full d)", "unc"): [["eps=0"], ["eps=0"], ["eps=0"], ["eps=0.1"]],
    ("PetFace (full d)", "cond"): [["eps=0"], ["eps=0", "eps=0.01"], ["eps=0.01"], ["eps=0.01", "eps=0.1"]],
}
T3 = {  # 표 3: CelebA 64x64 초해상도, (σ, 배율) -> {방법: (PSNR, SSIM)}
    ("0.1", "4x"): {"I-FM": (21.17, 0.67), "eps=0": (21.38, 0.69), "eps=0.01": (21.41, 0.69)},
    ("0.2", "4x"): {"I-FM": (20.04, 0.61), "eps=0": (20.44, 0.63), "eps=0.01": (20.42, 0.63)},
    ("0.1", "8x"): {"I-FM": (17.52, 0.50), "eps=0": (17.87, 0.51), "eps=0.01": (17.94, 0.52)},
    ("0.2", "8x"): {"I-FM": (16.50, 0.44), "eps=0": (17.35, 0.48), "eps=0.01": (17.34, 0.48)},
}
# 그림에서 읽은 근사값(readout). I-FM 값은 그림 안에 인쇄된 빨간 숫자(정확), SD-FM ε=0 은 점 위치 읽기(근사).
FIG = {
    "ImageNet-32 unc (fig4, SD=readout)": {"I-FM": [67.70, 24.64, 12.03, 5.13], "SD-FM eps=0": [28.3, 13.5, 8.41, 4.19]},
    "ImageNet-32 cond (fig7, SD=readout)": {"I-FM": [31.78, 12.18, 6.95, 3.41], "SD-FM eps=0": [20.9, 9.61, 5.81, 2.69]},
}


def rel(a, b):  # a(기준) -> b, 감소율 %
    return 100 * (a - b) / a


# ------------------------------------------------------------------ S1
def s1():
    out = {"rel_improvement_pct_eps0_vs_IFM": {}, "wins": {}, "bold_check": {}, "eps_spread": {}}
    n_cells = 0; ties = 0; losses = 0
    for ds, rows in T2.items():
        for cond in ("unc", "cond"):
            key = f"{ds} {cond}"
            out["rel_improvement_pct_eps0_vs_IFM"][key] = [round(rel(rows["I-FM"][cond][i], rows["eps=0"][cond][i]), 1) for i in range(4)]
            for eps in ("eps=0", "eps=0.01", "eps=0.1"):
                for i in range(4):
                    n_cells += 1
                    a, b = rows["I-FM"][cond][i], rows[eps][cond][i]
                    if b == a: ties += 1
                    if b > a: losses += 1
            # 굵은 글씨가 실제 최솟값(동률 포함)과 일치하는지
            ok = []
            for i in range(4):
                vals = {k: rows[k][cond][i] for k in ("eps=0", "eps=0.01", "eps=0.1")}
                mn = min(vals.values())
                argmins = sorted(k for k, v in vals.items() if v == mn)
                ok.append({"nfe": NFE[i], "argmin": argmins, "bold_printed": sorted(BOLD[(ds, cond)][i]), "match": argmins == sorted(BOLD[(ds, cond)][i])})
            out["bold_check"][key] = ok
            # ε 세 값 사이 최대-최소 폭
            out["eps_spread"][key] = [round(max(rows[k][cond][i] for k in ("eps=0", "eps=0.01", "eps=0.1")) - min(rows[k][cond][i] for k in ("eps=0", "eps=0.01", "eps=0.1")), 2) for i in range(4)]
    out["wins"] = {"cells_SD_vs_IFM": n_cells, "ties": ties, "SD_worse_than_IFM": losses}
    out["bold_mismatches"] = sum(1 for v in out["bold_check"].values() for r in v if not r["match"])
    return out


# ------------------------------------------------------------------ S2
def s2():
    out = {}
    for k, rows in T3.items():
        base = rows["I-FM"]
        out[f"sigma={k[0]} {k[1]}"] = {m: {"dPSNR": round(v[0] - base[0], 2), "dSSIM": round(v[1] - base[1], 2)} for m, v in rows.items() if m != "I-FM"}
        out[f"sigma={k[0]} {k[1]}"]["eps0_vs_eps0.01_dPSNR"] = round(rows["eps=0"][0] - rows["eps=0.01"][0], 2)
    return out


# ------------------------------------------------------------------ S3
def nfe_equiv(ifm, sd, i):
    """I-FM의 Euler FID(NFE 4,8,16)를 로그-로그로 보간·외삽해 sd[i]와 같은 FID가 되는 NFE를 구한다."""
    ns = [4, 8, 16]; f = ifm[:3]; target = sd[i]
    lf = [math.log(v) for v in f]; ln = [math.log(n) for n in ns]
    # 구간 선택
    for a in range(2):
        if f[a] >= target >= f[a + 1]:
            frac = (lf[a] - math.log(target)) / (lf[a] - lf[a + 1])
            return math.exp(ln[a] + frac * (ln[a + 1] - ln[a])), "interp"
    if target < f[2]:  # 외삽(마지막 구간 기울기)
        slope = (lf[1] - lf[2]) / (ln[2] - ln[1])
        return math.exp(ln[2] + (lf[2] - math.log(target)) / slope), "extrap"
    slope = (lf[0] - lf[1]) / (ln[1] - ln[0])
    return math.exp(ln[0] - (math.log(target) - lf[0]) / slope), "extrap_low"


def s3():
    out = {}
    sets = {}
    for ds, rows in T2.items():
        for cond in ("unc", "cond"):
            sets[f"{ds} {cond}"] = (rows["I-FM"][cond], rows["eps=0"][cond], "table")
    for k, v in FIG.items():
        sets[k] = (v["I-FM"], v["SD-FM eps=0"], "readout")
    for k, (ifm, sd, src) in sets.items():
        res = []
        for i, n in enumerate([4, 8, 16]):
            e, how = nfe_equiv(ifm, sd, i)
            res.append({"sd_nfe": n, "ifm_equiv_nfe": round(e, 1), "multiplier": round(e / n, 2), "method": how})
        out[k] = {"source": src, "rows": res}
    return out


# ------------------------------------------------------------------ S4
def sd_fid(f, cv, floor=0.03):
    return math.sqrt((cv * f) ** 2 + floor**2)


def s4():
    out = {}
    for cv in (0.005, 0.01, 0.02):
        rows = []
        for ds, t in T2.items():
            for cond in ("unc", "cond"):
                for i in range(4):
                    a = t["I-FM"][cond][i]
                    for eps in ("eps=0", "eps=0.01", "eps=0.1"):
                        b = t[eps][cond][i]
                        z = (a - b) / math.sqrt(sd_fid(a, cv) ** 2 + sd_fid(b, cv) ** 2)
                        rows.append(("SD_vs_IFM", ds, cond, NFE[i], eps, z))
                    for e1, e2 in (("eps=0", "eps=0.01"), ("eps=0", "eps=0.1")):
                        a2, b2 = t[e1][cond][i], t[e2][cond][i]
                        z = (b2 - a2) / math.sqrt(sd_fid(a2, cv) ** 2 + sd_fid(b2, cv) ** 2)  # + 이면 e1 이 더 좋음
                        rows.append((f"{e1}_vs_{e2}", ds, cond, NFE[i], e2, z))
        sdifm = [abs(r[5]) for r in rows if r[0] == "SD_vs_IFM"]
        eps_cmp = [abs(r[5]) for r in rows if r[0] != "SD_vs_IFM"]
        out[f"cv={cv}"] = {
            "SD_vs_IFM_cells": len(sdifm), "SD_vs_IFM_|z|<2": sum(1 for z in sdifm if z < 2),
            "eps_pair_cells": len(eps_cmp), "eps_pair_|z|<2": sum(1 for z in eps_cmp if z < 2),
            "eps0_better_than_eps0.01_and_|z|>=2": sum(1 for r in rows if r[0] == "eps=0_vs_eps=0.01" and r[5] >= 2),
            "eps0_better_than_eps0.1_and_|z|>=2": sum(1 for r in rows if r[0] == "eps=0_vs_eps=0.1" and r[5] >= 2),
            "eps0.01_or_0.1_better_than_eps0_and_|z|>=2": sum(1 for r in rows if r[0] != "SD_vs_IFM" and r[5] <= -2),
        }
    out["assumption"] = "실행당 FID 잡음 SD = sqrt((cv*FID)^2 + 0.03^2). 논문은 표본 수·시드·구간을 적지 않았으므로 가정이다(측정 아님)."
    return out


# ------------------------------------------------------------------ S5
def s5():
    imgnet_train = 1_281_167
    out = {
        "imagenet32": {"iters": 438_000, "batch": 1024, "pairs": 438_000 * 1024,
                       "epochs_over_1.281M": 438_000 * 1024 / imgnet_train, "printed_epochs": 350, "N_with_flip": 2.56e6},
        "imagenet64": {"iters": 957_000, "batch": 800, "pairs": 957_000 * 800,
                       "epochs_over_1.281M": 957_000 * 800 / imgnet_train, "printed_epochs": 575},
        "petface64": {"pairs": 957_000 * 800, "epochs_over_1.27M": 957_000 * 800 / 1.27e6, "printed_epochs": 575},
    }
    out["imagenet64"]["gap_pct_vs_printed"] = 100 * (out["imagenet64"]["epochs_over_1.281M"] - 575) / 575
    out["imagenet32"]["gap_pct_vs_printed"] = 100 * (out["imagenet32"]["epochs_over_1.281M"] - 350) / 350
    return out


# ------------------------------------------------------------------ S6
def s6():
    out = {}
    cfg = {  # (이름, N, d)
        "ImageNet-32 full d": (2.56e6, 3072),
        "ImageNet-32 PCA 1000": (2.56e6, 1000),
        "ImageNet-64 full d": (2.56e6, 12288),
        "ImageNet-64 PCA 500": (2.56e6, 500),
        "PetFace-64 full d": (1.27e6, 12288),
    }
    out["lookup_flops_per_pair_2Nd"] = {k: 2 * N * d for k, (N, d) in cfg.items()}
    pairs32 = 438_000 * 1024
    out["imagenet32_total_pairs"] = pairs32
    out["imagenet32_total_lookup_flops_full_d"] = pairs32 * 2 * 2.56e6 * 3072
    # SD-OT 전체 FLOPs: 그림 2 가로축 끝 ≈ 900 N 노이즈 표본(읽기), 300,000 반복(부록 C.1)
    samples_over_N = 900
    N, d = 2.56e6, 3072
    samples = samples_over_N * N
    out["sdot_noise_samples_(fig2_readout)"] = samples
    out["sdot_implied_batch_size_per_step"] = samples / 300_000
    out["sdot_total_flops_2Nd_per_sample"] = samples * 2 * N * d
    out["table1_preprocessing_N_d_K_with_K=300000_flops(2x)"] = 2 * N * d * 300_000
    out["table1_understatement_factor_(batch)"] = samples / 300_000
    hours, gpus = 12, 8
    flops_per_gpu_s = out["sdot_total_flops_2Nd_per_sample"] / (hours * 3600 * gpus)
    out["sdot_implied_flops_per_gpu_s"] = flops_per_gpu_s
    out["sdot_implied_fraction_of_H100_bf16_dense_peak_989TF"] = flops_per_gpu_s / 989e12
    out["sdot_implied_fraction_of_H100_fp32_67TF"] = flops_per_gpu_s / 67e12
    # 학습 시간 대비(그림 4·7에서 읽은 시간, 로그축이라 ±30%)
    theta = (1.1e-4, 1.4e-4)           # 빨간 점선: 한 쌍의 손실 기울기 시간
    sd_time = (2.8e-5, 3.8e-5)         # SD-FM ε=0 의 쌍당 시간
    fm_h = [pairs32 * th / 3600 for th in theta]
    lk_h = [pairs32 * s / 3600 for s in sd_time]
    out["readout_theta_s"] = theta
    out["readout_sdfm_time_per_pair_s"] = sd_time
    out["sd_over_theta"] = [sd_time[0] / theta[0], sd_time[1] / theta[1]]
    out["fm_training_hours_if_theta_is_node_amortized"] = fm_h
    out["lookup_hours"] = lk_h
    out["sdot_hours_printed"] = 12
    out["sdfm_total_hours"] = [12 + fm_h[0] + lk_h[0], 12 + fm_h[1] + lk_h[1]]
    out["sdfm_over_ifm_total_time"] = [(12 + fm_h[0] + lk_h[0]) / fm_h[0], (12 + fm_h[1] + lk_h[1]) / fm_h[1]]
    out["sdot_over_fm_training"] = [12 / fm_h[0], 12 / fm_h[1]]
    out["caveat"] = "Θ를 8×H100 노드 단위로 상각한 쌍당 시간이라고 가정했다(논문은 하드웨어와 Θ의 단위를 적지 않음). 포텐셜 g는 한 번 구해 재사용할 수 있으므로 여러 학습에 나누면 부담이 줄어든다."
    # MeanFlow DiT-XL/2 300 에폭 대비(대략): 학습 표본 수와 모델 FLOPs로 거친 규모 비교
    ep = 300; imgs = 1_281_167 * ep
    dit_xl_fwd_gflops = 118.6   # DiT-XL/2 256x256, 논문 표(DiT) 값, 이 분석에서 재확인 안 함
    out["meanflow_xl2_pairs"] = imgs
    out["meanflow_xl2_train_flops_fwd_bwd_3x_no_jvp_overhead"] = imgs * 3 * dit_xl_fwd_gflops * 1e9
    out["sdot_latent_flops_d4096"] = samples * 2 * N * 4096
    out["sdot_over_meanflow_train_flops"] = out["sdot_latent_flops_d4096"] / out["meanflow_xl2_train_flops_fwd_bwd_3x_no_jvp_overhead"]
    return out


# ------------------------------------------------------------------ S7
def s7():
    N = 2.56e6
    rows = []
    for n in (2**15, 2**17, 2**19):
        for eps in (0.01, 0.1):
            rows.append({"n": n, "eps": eps, "ratio_n_over_eps2_N": n / (eps**2 * N)})
    return {"N": N, "per_pair_big_O_ratio_OTFM_over_SDFM": rows,
            "note": "Table 1의 O(dn/ε²) 대 dN 비. 상수와 Sinkhorn 반복 수를 버린 점근 비율이라 실제 비용 비는 아니다."}


# ------------------------------------------------------------------ S8
def s8():
    # 그림 6 읽기값(±0.5, 오차막대 XL 1-NFE ±1, 나머지 ±0.3 안팎). 범례: 굵은 원=XL/2, 얇은 x=M/2
    d = {"XL/2": {"I-MF": [49.0, 42.1, 39.3, 36.7], "SD-MF": [44.1, 39.1, 35.5, 34.1]},
         "M/2": {"I-MF": [72.5, 69.6, 66.6, 64.2], "SD-MF": [71.7, 67.4, 65.3, 63.8]}}
    out = {"readout_nfe": [1, 2, 4, 8], "values": d}
    out["rel_gain_pct"] = {m: [round(rel(a, b), 1) for a, b in zip(v["I-MF"], v["SD-MF"])] for m, v in d.items()}
    out["note"] = "그림에서 읽은 근사값. 오차막대 의미(시드 수 등)는 논문에 없음. M/2는 40 에폭, XL/2는 300 에폭 무조건부 MeanFlow."
    return out


if __name__ == "__main__":
    R["S1_table2"] = s1()
    R["S2_table3"] = s2()
    R["S3_nfe_equivalence"] = s3()
    R["S4_noise_sensitivity"] = s4()
    R["S5_epochs"] = s5()
    R["S6_cost"] = s6()
    R["S7_table1_ratios"] = s7()
    R["S8_meanflow_fig6"] = s8()
    R["figure_readouts_used"] = FIG
    with open(os.path.join(HERE, "tables_results.json"), "w") as fh:
        json.dump(R, fh, indent=1, ensure_ascii=False)
    print(json.dumps(R["S1_table2"]["rel_improvement_pct_eps0_vs_IFM"], indent=0))
    print(R["S1_table2"]["wins"], "bold mismatches:", R["S1_table2"]["bold_mismatches"])
    print(json.dumps(R["S1_table2"]["eps_spread"]))
    for k, v in R["S3_nfe_equivalence"].items():
        print(k, [(r["sd_nfe"], r["ifm_equiv_nfe"], r["multiplier"], r["method"]) for r in v["rows"]])
    print(json.dumps(R["S4_noise_sensitivity"], ensure_ascii=False, indent=0))
    print(json.dumps(R["S5_epochs"]))
    c = R["S6_cost"]
    print({k: c[k] for k in c if k not in ("caveat",)})
    print(json.dumps(R["S8_meanflow_fig6"]["rel_gain_pct"]))
    print(json.dumps(R["S2_table3"]))
