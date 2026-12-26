"""AlphaFlow 표 재계산 (논문 표 1, 2, 4, 5, 6 + 부록 표 3의 구조 산술). 학습·모델 추론 없음.

S1 표 1 상대 개선율과 FACM 비교 행, S2 표 간 불일치, S3 표 4 변동, S4 잡음 가정 아래 구별 가능성,
S5 FID 평가 방식(균형 클래스), S6 파라미터·FLOPs, S7 학습 비용 모델(전방 패스 단위), S8 표 2a 단조성.
결과는 tables_results.json.
"""
import json, math, statistics as st

R = {}

# ----------------------------------------------------------- 논문 표 값 (전사)
T1 = {  # (NFE1 FID, FDD, NFE2 FID, FDD)
    "MF-B/2": (6.04, 312.3, 5.17, 232.1), "aF-B/2": (5.40, 287.1, 5.01, 231.8),
    "MF-XL/2": (3.47, 185.8, 2.46, 108.7), "aF-XL/2": (2.95, 164.6, 2.34, 105.7),
    "aF-XL/2+": (2.58, 148.4, 2.15, 96.8),
    "FACM 120x2": (9.54, 410.4, 7.31, 362.0), "FACM 240x2": (6.59, 327.7, 4.73, 278.6),
}
rel = lambda base, new: 100 * (base - new) / base
S1 = {}
S1["XL2_vs_MF_1NFE_FID_pct"] = rel(3.47, 2.95)            # 논문: 15%
S1["XL2_vs_MF_1NFE_FDD_pct"] = rel(185.8, 164.6)          # 논문: 12%
S1["XL2_vs_FACM120x2_FID_pct"] = rel(9.54, 2.95)          # 논문: 70%
S1["XL2_vs_FACM120x2_FDD_pct"] = rel(410.4, 164.6)        # 논문: 60%
S1["XL2_vs_FACM240x2_FID_pct"] = rel(6.59, 2.95)          # 같은 240 에폭 행
S1["XL2_vs_FACM240x2_FDD_pct"] = rel(327.7, 164.6)
S1["XL2_vs_MF_2NFE_FID_pct"] = rel(2.46, 2.34)
S1["XL2_vs_MF_2NFE_FDD_pct"] = rel(108.7, 105.7)
S1["B2_vs_MF_1NFE_FID_pct"] = rel(6.04, 5.40)
S1["B2_vs_MF_2NFE_FID_pct"] = rel(5.17, 5.01)
S1["B2_vs_MF_2NFE_FDD_pct"] = rel(232.1, 231.8)
S1["epochs_ratio_aF_XLplus_vs_FACM"] = (240 + 60) / (800 + 250 * 2)       # 논문: 23%
S1["epochs_ratio_aF_XLplus_vs_FACM_if_x2_cost_counted"] = (240 + 60) / (800 * 1 + 250 * 2 * 2)
R["S1_table1_relative"] = S1
R["S1_note"] = ("논문 §5.1의 '240 에폭 기준 FACM-XL/2 대비 70%(60%)'는 120x2 행(9.54, 410.4)과 일치한다. "
                "같은 240 에폭인 240x2 행(6.59, 327.7)과는 55.2%(49.8%)다. 'FACM 에폭 x2'는 에폭당 계산이 약 2배라는 표 주석을 따르면 "
                "α-Flow 에폭과 직접 비교하는 쪽이 오히려 FACM에 불리하다. 12%는 11.4%의 올림.")

# ----------------------------------------------------------- 표 간 불일치
S2 = {
    "table1_vs_table6_aF-XL2_2NFE_FID": (2.34, 2.32),
    "table2b_50pct_const_vs_25pct_const_dup": {"25%": (44.4, 844.1, 42.1, 836.3), "50%": (43.9, 844.1, 42.1, 836.3)},
    "table5c_vs_5d_alpha0.005_FID": (46.2, 45.6),
    "table5d_MeanFlow_vs_table2a_Constant0.0_FID": (43.3, 44.4),
    "text_best_2NFE_aF-XL2_vs_aF-XL2plus": {"text": {"aF-XL/2": (2.09, 0.40), "aF-XL/2+": (2.28, 0.45)},
                                          "figure4_read": "XL/2+ 곡선이 XL/2보다 낮다(약 2.1 대 2.3). 본문 서술이 서로 바뀐 것으로 보임"},
    "MF-XL2plus_Table4_label_dist_vs_Table1_random": {"Table4(label~ImageNet dist.)": (3.06, 2.16), "aF-XL2plus Table1 random": (2.58, 2.15)},
}
R["S2_inconsistencies"] = S2
# 표 2b: 50% 행의 상수 일정 FDD 844.1, 2NFE 42.1/836.3이 25% 행과 완전히 같음 (3개 값 중복)
R["S2_table2b_dup_note"] = "50% 행(43.9)의 FDD 844.1, 2-NFE 42.1·836.3이 25% 행(44.4)과 같은 값 세 개가 겹친다: 전사 오류 가능성"

# ----------------------------------------------------------- 표 4 변동 (XL/2+ 미세조정 배치 크기)
T4 = {256: (3.13, 167.2, 2.31, 97.1), 512: (3.05, 164.3, 2.21, 95.2), 1024: (3.06, 165.7, 2.16, 93.4),
      2048: (3.29, 169.6, 2.10, 96.6), 4096: (3.13, 168.9, 2.16, 95.1)}
cols = list(zip(*T4.values()))
names = ["1NFE_FID", "1NFE_FDD", "2NFE_FID", "2NFE_FDD"]
S3 = {}
for nm, col in zip(names, cols):
    S3[nm] = {"mean": st.mean(col), "sd": st.stdev(col), "range": max(col) - min(col), "cv_pct": 100 * st.stdev(col) / st.mean(col)}
R["S3_table4_batchsize_spread"] = S3
R["S3_note"] = ("배치 크기를 바꾼 5개 미세조정의 FID 표준편차는 1-NFE 0.09, 2-NFE 0.08이다. 시드 반복이 아니라 설정 변화가 섞여 있으므로 "
                "시드 잡음의 상한 쪽 추정이 아니라 '같은 평가 프로토콜에서 학습 실행 사이의 규모'를 가늠하는 거친 값이다.")

# ----------------------------------------------------------- 잡음 가정 아래 구별 가능성
# 학습 실행당 FID 표준편차를 가정(외부 지식): XL 1-NFE 0.05-0.10, 2-NFE 0.05-0.08, B/2-비CFG(FID~40) 변동계수 1-3%
pairs = [  # (이름, 차이, 기준 FID 규모, 구간)
    ("XL/2 1-NFE (MF 3.47 -> aF 2.95)", 3.47 - 2.95, "XL"),
    ("XL/2 2-NFE (2.46 -> 2.34)", 2.46 - 2.34, "XL"),
    ("XL/2+ 1-NFE (MF+ 3.06 -> aF+ 2.58)", 3.06 - 2.58, "XL"),
    ("XL/2+ 2-NFE (MF+ 2.16 -> aF+ 2.15)", 2.16 - 2.15, "XL"),
    ("XL/2 2-NFE balanced (2.26 -> 2.16)", 2.26 - 2.16, "XL"),
    ("B/2 1-NFE (6.04 -> 5.40)", 6.04 - 5.40, "B"),
    ("B/2 2-NFE (5.17 -> 5.01)", 5.17 - 5.01, "B"),
    ("B/2-non-cfg 1-NFE best (43.1 -> 40.0)", 43.1 - 40.0, "B40"),
    ("B/2-non-cfg 2-NFE best (36.2 vs MF 38.5@50%)", 38.5 - 36.2, "B40"),
    ("Table 2a: Sigmoid150K->250K vs Const0.0 (44.4 -> 41.3)", 44.4 - 41.3, "B40"),
    ("Table 2a: Sigmoid0K->400K vs Sigmoid200K->200K (41.4 -> 40.0)", 41.4 - 40.0, "B40"),
    ("Table 2a: Sigmoid150K->250K vs Sigmoid200K->200K (41.4 -> 41.3)", 41.4 - 41.3, "B40"),
    ("Table 5c: alpha=5e-3 vs 2e-3 (46.2 vs 50.3)", 50.3 - 46.2, "B40"),
    ("Table 5b: alpha/(.) vs 1/(.) (52.2 -> 49.7)", 52.2 - 49.7, "B50"),
]
sd_levels = {"XL": (0.03, 0.06, 0.09), "B": (0.05, 0.10, 0.15), "B40": (0.4, 0.8, 1.2), "B50": (0.5, 1.0, 1.5)}
S4 = []
for name, diff, grp in pairs:
    row = {"pair": name, "diff": round(diff, 3), "group": grp, "assumed_sd_run": sd_levels[grp]}
    row["z_for_each_sd"] = [round(diff / (math.sqrt(2) * s), 2) for s in sd_levels[grp]]
    row["breakeven_sd(z=2)"] = round(diff / (2 * math.sqrt(2)), 3)
    S4.append(row)
R["S4_distinguishability"] = S4
R["S4_note"] = ("두 실행의 차를 sqrt(2)*sd로 나눈 z. sd는 외부 지식 기반 가정(XL FID 0.03-0.09, B/2 0.05-0.15, FID~40 영역 1-3%). "
                "breakeven_sd는 z=2가 되는 실행당 sd이며 이보다 실제 sd가 작으면 구별된다.")

# ----------------------------------------------------------- 균형 클래스 (표 6)
T6 = {  # random, balanced : (1-FID, 1-FDD, 1-FCD, 2-FID, 2-FDD, 2-FCD)
    "MF-XL/2": {"random": (3.47, 185.8, 3.39, 2.46, 108.7, 2.40), "balanced": (3.33, 182.8, 3.34, 2.26, 106.1, 2.36)},
    "aF-XL/2": {"random": (2.95, 164.6, 3.14, 2.32, 105.7, 2.42), "balanced": (2.81, 162.4, 3.10, 2.16, 103.2, 2.37)},
    "aF-XL/2+": {"random": (2.58, 148.4, 3.07, 2.15, 96.8, 2.31), "balanced": (2.44, 147.2, 3.04, 1.95, 94.6, 2.30)},
}
S5 = {"balanced_effect_pct": {}, "aF_vs_MF_improvement_pct": {}}
for mdl, d in T6.items():
    S5["balanced_effect_pct"][mdl] = {k: round(rel(a, b), 1) for k, a, b in
                                      zip(("1FID", "1FDD", "1FCD", "2FID", "2FDD", "2FCD"), d["random"], d["balanced"])}
for proto in ("random", "balanced"):
    mf, a1, a2 = T6["MF-XL/2"][proto], T6["aF-XL/2"][proto], T6["aF-XL/2+"][proto]
    S5["aF_vs_MF_improvement_pct"][proto] = {
        "XL/2": {k: round(rel(x, y), 1) for k, x, y in zip(("1FID", "1FDD", "1FCD", "2FID", "2FDD", "2FCD"), mf, a1)},
        "XL/2+": {k: round(rel(x, y), 1) for k, x, y in zip(("1FID", "1FDD", "1FCD", "2FID", "2FDD", "2FCD"), mf, a2)}}
R["S5_balanced_class"] = S5
R["S5_note"] = ("균형 클래스 표본은 FID를 4-9% 낮추고 FDD·FCD는 거의 안 바꾼다(논문 부록 I의 서술과 일치). "
                "α-Flow의 상대 이득은 1-NFE FID에서 두 방식 모두 약 15-16%, 2-NFE FID XL/2에서는 5.7%(무작위) 대 4.4%(균형)로 줄고 "
                "FCD에서는 XL/2의 2-NFE 이득이 +-1% 안이다.")

# ----------------------------------------------------------- 파라미터·FLOPs (표 3)
def dit(d, depth, N=256, latent_c=4, patch=2, classes=1000, extra_t_embed=1):
    p = depth * (12 * d * d + 6 * d * d + 13 * d)              # 바이어스 포함 개략
    t_embed = (256 * d + d) + (d * d + d)
    emb = patch * patch * latent_c * d + d
    y_embed = (classes + 1) * d
    final = 2 * d * d + 2 * d + d * (patch * patch * 2 * latent_c) + patch * patch * 2 * latent_c
    params = p + t_embed * (1 + extra_t_embed) + emb + y_embed + final
    macs_blk = 12 * N * d * d + 2 * N * N * d                  # QKV+proj(4Nd^2) + MLP(8Nd^2) + QK^T, AV
    macs = depth * macs_blk + N * patch * patch * latent_c * d + N * d * (patch * patch * 2 * latent_c)
    return params, macs
S6 = {}
for name, d, depth, p_paper, f_paper in (("B/2", 768, 12, 131, 23.1), ("XL/2", 1152, 28, 676, 119.0)):
    pa, ma = dit(d, depth)
    S6[name] = {"params_M_calc": round(pa / 1e6, 1), "params_M_paper": p_paper, "GMACs_calc": round(ma / 1e9, 1),
                "G_paper": f_paper, "note": "표의 'FLOPs(G)'는 곱셈-누산(MAC) 수와 같은 규모(DiT 관례)"}
R["S6_params_flops"] = S6

# ----------------------------------------------------------- 학습 비용 모델 (단위: 전방 패스 F, 역전파 2F)
# 공식 코드 정적 읽기: JVP는 r<t 표본에만, 목표용 전방은 no-grad, CFG 목표는 배치 전체에 전방 2회(kappa!=0)
def cost_per_sample(kind, jvp, cfg):
    c = 3.0                       # 주 전방 1 + 역전파 2
    c += 2.0 if cfg else 0.0      # CFG 목표(조건 1 + 무조건 1)
    if kind == "mf":
        c += jvp
    elif kind == "alpha_mid":
        c += 1.0                  # u(z_s, r, s) 전방
    return c

def alpha_at(k, ks, ke, gamma=25.0, eta=5e-3):
    if k < ks: cur = 1.0
    elif k > ke: cur = 0.0
    else:
        mid = ks + (ke - ks) / 2
        cur = 1.0 - 1.0 / (1.0 + math.exp(-(k - mid) / (ke - ks) * gamma))
    return 1.0 if cur > 1 - eta else (0.0 if cur < eta else cur)

def total_cost(total, ks, ke, ratio_fm, jvp, cfg, mode):
    acc = 0.0
    for k in range(0, total, 1000):
        a = alpha_at(k, ks, ke) if mode == "alpha" else 0.0
        c_fm = cost_per_sample("fm", jvp, cfg)
        if a == 1.0: c_r = cost_per_sample("fm", jvp, cfg)
        elif a == 0.0: c_r = cost_per_sample("mf", jvp, cfg)
        else: c_r = cost_per_sample("alpha_mid", jvp, cfg)
        acc += ratio_fm * c_fm + (1 - ratio_fm) * c_r
    return acc / (total // 1000)
S7 = {}
for jvp in (2.0, 3.0):
    S7[f"jvp={jvp}F"] = {
        "XL cfg: MF(ratio 0.5)": total_cost(1_200_000, 0, 0, 0.5, jvp, True, "mf"),
        "XL cfg: aFlow(600K->1M, ratio 0.5)": total_cost(1_200_000, 600_000, 1_000_000, 0.5, jvp, True, "alpha"),
        "B non-cfg: MF(ratio 0.75)": total_cost(400_000, 0, 0, 0.75, jvp, False, "mf"),
        "B non-cfg: aFlow(0->400K, ratio 0.5)": total_cost(400_000, 0, 400_000, 0.5, jvp, False, "alpha"),
        "B non-cfg: MF 경계 표본 계산 비중(r=t)": (0.75 * cost_per_sample("fm", jvp, False)) /
            (0.75 * cost_per_sample("fm", jvp, False) + 0.25 * cost_per_sample("mf", jvp, False)),
        "XL cfg: MF 경계 표본 계산 비중(ratio 0.5)": (0.5 * cost_per_sample("fm", jvp, True)) /
            (0.5 * cost_per_sample("fm", jvp, True) + 0.5 * cost_per_sample("mf", jvp, True)),
    }
    s = S7[f"jvp={jvp}F"]
    s["XL aFlow/MF 비용비"] = s["XL cfg: aFlow(600K->1M, ratio 0.5)"] / s["XL cfg: MF(ratio 0.5)"]
    s["B aFlow/MF 비용비"] = s["B non-cfg: aFlow(0->400K, ratio 0.5)"] / s["B non-cfg: MF(ratio 0.75)"]
R["S7_training_cost_model"] = S7
R["S7_note"] = ("가정: 전방 F, 역전파 2F, JVP는 r<t 표본에만 2-3F(공식 코드 정적 읽기), CFG 목표 전방 2회는 배치 전체에 적용. "
                "논문의 '계산의 75%가 경계 사례(r=t)'는 표본 비율이고 FLOPs 비중은 약 60-64%(B 비CFG)이다. 시간·FLOPs 실측은 논문에 없다. "
                "같은 에폭이면 α-Flow의 학습 FLOPs가 MeanFlow보다 약 10-16% 낮다고 추정되므로 에폭 동일 비교는 α-Flow에 불리한 쪽이다(가정에 의존).")
# 에폭 산술
S7b = {"XL_epochs": 1_200_000 * 256 / 1_281_167, "XLplus_finetune_epochs": 75_000 * 1024 / 1_281_167, "B_nocfg_epochs": 400_000 * 256 / 1_281_167}
R["S7_epochs_arithmetic"] = S7b

# ----------------------------------------------------------- 표 2a/2b 단조성
t2a = {"Const0.0": (44.4, 844.1, 42.1, 836.3), "S0-100": (44.3, 860.3, 40.8, 826.9), "S50-150": (44.1, 846.8, 39.9, 811.6),
       "S100-200": (42.4, 828.0, 38.3, 795.4), "S150-250": (41.3, 818.8, 38.1, 793.1), "S200-200": (41.4, 794.4, 38.8, 796.7),
       "S0-400": (40.0, 785.4, 37.1, 782.9)}
R["S8_table2a_pretrain_trend_1NFE_FID"] = [t2a[k][0] for k in ("Const0.0", "S0-100", "S50-150", "S100-200", "S150-250")]
R["S8_table2a_transition_FID_FDD"] = {k: t2a[k][:2] for k in ("S200-200", "S150-250", "S0-400")}
R["S8_note"] = ("ks를 0에서 150K로 늘리면 1-NFE FID가 44.3->41.3으로 단조 감소(실효 α=1 구간 28K->178K). "
                "전환 폭 비교에서 FID는 41.4(200->200, 즉시 전환)->41.3(150->250)->40.0(0->400)이고 FDD는 794.4->818.8->785.4로 비단조라 "
                "'길고 부드러운 전환이 낫다'는 서술은 0->400K 한 점이 떠받치고 있다. 단일 실행.")
# 표 2a: 즉시 전환(FM 사전학습 후 MeanFlow)이 전체 이득에서 차지하는 몫
R["S8_hard_switch_share_of_gain"] = {
    "1NFE_FID": (44.4 - 41.4) / (44.4 - 40.0), "2NFE_FID": (42.1 - 38.8) / (42.1 - 37.1),
    "1NFE_FDD": (844.1 - 794.4) / (844.1 - 785.4), "2NFE_FDD": (836.3 - 796.7) / (836.3 - 782.9)}
# 표 5d: 이산 alpha-Flow(고정 alpha)가 MeanFlow에 못 미치는 정도
R["S8_table5d_gap_to_MeanFlow_FID"] = {"alpha=0.005 fixed": 45.6, "MeanFlow": 43.3, "gap": 45.6 - 43.3, "Shortcut": 59.8, "v_target": 59.2, "+adaptive": 49.7}
json.dump(R, open("tables_results.json", "w"), indent=1, ensure_ascii=False)
for k in ("S1_table1_relative", "S3_table4_batchsize_spread", "S5_balanced_class", "S6_params_flops", "S7_training_cost_model", "S7_epochs_arithmetic"):
    print(k, json.dumps(R[k], ensure_ascii=False)[:1500])
for row in S4: print(row)
