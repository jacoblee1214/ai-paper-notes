"""LearnPruner (arXiv:2604.23950v2) 인쇄된 표 재계산. 표 1, 2, 4(RelAcc), 5(효율 산술), 7(예산), 3(영상 표본 오차).
입력은 논문 PDF에서 옮긴 값이고 외부 자료와 모델 호출은 없다."""
import json, math, itertools
from pathlib import Path

OUT = Path(__file__).with_name("recompute_results.json")
res = {}

# ---------- 표 1 (LLaVA-1.5-7B). 열: GQA SQA VQAT POPE MME VQAv2 MMB MMBCN, RelAcc(인쇄) ----------
B1 = ["GQA", "SQA", "VQAT", "POPE", "MME", "VQAv2", "MMB", "MMBCN"]
T1 = {
 "Vanilla": ([61.9, 69.5, 58.2, 85.9, 1862, 78.5, 64.7, 58.3], 100.0),
 128: {
  "FastV": ([49.6, 60.2, 50.6, 59.6, 1490, 61.8, 56.1, 51.4], 82.1),
  "SparseVLM": ([56, 67.1, 54.9, 80.5, 1696, 73.8, 60.0, 51.1], 92.6),
  "DivPrune": ([59.3, 69.0, 56.1, 86.7, 1718, 76.0, 62.0, 54.8], 96.4),
  "DART": ([57.9, 69.1, 56.3, 80.4, 1721, 74.7, 60.7, 57.3], 95.4),
  "VisPruner": ([58.2, 69.1, 57.0, 84.6, 1794, 75.8, 62.7, 57.3], 97.3),
  "VisionZip": ([57.6, 68.9, 56.8, 83.2, 1762, 75.6, 62.0, 56.7], 96.3),
  "VisionZip‡": ([58.9, 68.3, 57.0, 83.7, 1823, 76.6, 62.6, None], 97.3),
  "TwigVLM": ([60.6, 69.5, 57.8, 86.6, 1818, 77.9, 63.5, None], 99.0),
  "LearnPruner": ([60.3, 68.5, 57.3, 86.7, 1820, 77.3, 63.8, 56.8], 98.5)},
 64: {
  "FastV": ([46.1, 51.1, 47.8, 48.0, 1256, 55.0, 48.0, 42.7], 71.4),
  "SparseVLM": ([52.7, 62.2, 51.8, 75.1, 1505, 68.2, 56.2, 46.1], 85.6),
  "DivPrune": ([57.8, 68.2, 54.7, 85.6, 1674, 74.1, 59.3, 52.3], 93.9),
  "DART": ([54.7, 69.3, 54.7, 73.9, 1705, 71.3, 59.5, 54.0], 91.9),
  "VisPruner": ([55.4, 69.1, 55.8, 80.4, 1689, 72.7, 61.3, 55.1], 94.3),
  "VisionZip": ([55.1, 69.0, 55.5, 77.0, 1690, 72.4, 60.1, 55.4], 93.0),
  "VisionZip‡": ([57.0, 68.8, 56.0, 80.9, 1756, 74.2, 61.5, None], 95.1),
  "TwigVLM": ([58.8, 70.0, 55.8, 82.7, 1760, 75.6, 60.4, None], 96.0),
  "LearnPruner": ([58.9, 68.3, 56.6, 86.8, 1750, 76.0, 62.6, 55.7], 96.9)},
 32: {
  "FastV": ([41.5, 42.6, 42.5, 32.5, 1090, 43.4, 37.8, 33.2], 58.6),
  "SparseVLM": ([48.3, 57.3, 46.1, 67.9, 1290, 58.6, 51.4, 40.6], 77.5),
  "DivPrune": ([54.9, 68.6, 52.9, 81.5, 1611, 71.2, 57.6, 49.1], 90.5),
  "DART": ([52.9, 69.3, 52.2, 69.1, 1615, 67.1, 58.5, 50.0], 88.0),
  "VisPruner": ([52.2, 69.2, 53.9, 72.7, 1567, 67.7, 58.4, 52.7], 89.7),
  "VisionZip": ([51.8, 68.8, 53.1, 68.7, 1536, 67.1, 57.7, 50.3], 87.8),
  "LearnPruner": ([57.2, 68.2, 56.1, 84.5, 1672, 74.0, 60.8, 55.5], 94.8)},
}
# ---------- 표 2 (LLaVA-NeXT-7B). 열: GQA SQA VQAT MME VQAv2 MMB ----------
B2 = ["GQA", "SQA", "VQAT", "MME", "VQAv2", "MMB"]
T2 = {
 "Vanilla": ([64.2, 70.2, 61.3, 1842, 81.2, 67.9], 100.0),
 640: {
  "SparseVLM": ([60.3, 67.7, 57.8, 1772, 77.1, 65.7], 95.4),
  "DivPrune": ([61.9, 67.8, 57.0, 1760, 79.3, 65.8], 96.0),
  "VisionZip": ([61.3, 68.1, 60.2, 1787, 79.1, 66.3], 97.1),
  "VisionZip‡": ([62.4, 67.9, 60.8, 1778, 79.9, 65.9], 97.5),
  "TwigVLM": ([63.4, 69.9, 58.6, 1864, 81.2, 67.4], 99.1),
  "LearnPruner": ([63.8, 70.0, 60.5, 1837, 80.5, 67.5], 99.3)},
 320: {
  "SparseVLM": ([57.7, 67.3, 55.9, 1694, 73.4, 64.3], 92.3),
  "DivPrune": ([61.1, 67.7, 56.2, 1724, 77.2, 63.9], 94.3),
  "VisionZip": ([59.3, 67.3, 58.9, 1702, 76.2, 63.1], 93.9),
  "VisionZip‡": ([61.0, 67.5, 59.3, 1770, 78.4, 64.4], 95.9),
  "TwigVLM": ([62.2, 68.7, 57.4, 1758, 79.7, 65.0], 96.3),
  "LearnPruner": ([62.2, 68.6, 58.4, 1845, 78.3, 66.8], 97.5)},
 160: {
  "SparseVLM": ([51.2, 67.5, 46.4, 1542, 66.3, 63.1], 85.0),
  "DivPrune": ([59.3, 67.1, 54.1, 1643, 75.0, 62.9], 91.7),
  "VisionZip": ([55.5, 68.3, 56.2, 1630, 71.4, 60.1], 90.1),
  "VisionZip‡": ([58.2, 67.5, 57.3, 1699, 75.6, 63.9], 93.3),
  "LearnPruner": ([58.7, 67.6, 55.0, 1784, 76.2, 65.3], 94.0)},
}
# ---------- 표 4 (Qwen2.5-VL-7B). 열: GQA SQA VQAT MME VQAv2 MMB ----------
T4 = {
 "Vanilla": ([59.7, 77.4, 76.7, 2324, 83.9, 83.8], 100.0),
 426: {"FastV": ([58.4, 79.1, 75.7, 2330, 81.4, 81.4], 98.9), "LearnPruner": ([59.3, 77.4, 75.2, 2339, 82.4, 83.2], 99.3)},
 284: {"FastV": ([53.6, 77.8, 72.7, 2228, 77.8, 79.1], 94.7), "LearnPruner": ([59.0, 77.0, 74.4, 2358, 81.7, 82.2], 98.7)},
 142: {"FastV": ([42.8, 70.5, 54.8, 1565, 57.2, 56.2], 71.4), "LearnPruner": ([51.9, 76.1, 70.8, 2292, 79.3, 81.8], 94.1)},
}

def relacc(vals, van, mme_idx, mode):
    """mode: 'mean_ratio' 벤치마크별 비율의 산술 평균(MME는 원점수 비)
             'mean_ratio_mme2800' MME를 /2800로 환산한 뒤 같은 평균 (비율이라 동일 결과이므로 생략용)
             'sum_ratio' 원점수 합의 비(MME가 지배)
             'mean_ratio_no_mme' MME 제외
             'mean_ratio_no_mmbcn' MMBCN 제외"""
    idx = [i for i, v in enumerate(vals) if v is not None]
    if mode == "mean_ratio":
        r = [vals[i] / van[i] for i in idx]
        return 100 * sum(r) / len(r)
    if mode == "sum_ratio":
        return 100 * sum(vals[i] for i in idx) / sum(van[i] for i in idx)
    if mode == "no_mme":
        r = [vals[i] / van[i] for i in idx if i != mme_idx]
        return 100 * sum(r) / len(r)
    if mode == "min_ratio":
        return 100 * min(vals[i] / van[i] for i in idx)

def check_table(T, mme_idx, name, bench):
    van = T["Vanilla"][0]
    rows = []
    for budget, methods in T.items():
        if budget == "Vanilla":
            continue
        for m, (vals, printed) in methods.items():
            r = {"table": name, "budget": budget, "method": m, "printed": printed}
            for mode in ["mean_ratio", "sum_ratio", "no_mme"]:
                r[mode] = round(relacc(vals, van, mme_idx, mode), 2)
            r["diff_mean_ratio"] = round(r["mean_ratio"] - printed, 2)
            r["worst_bench"] = bench[min((i for i, v in enumerate(vals) if v is not None), key=lambda i: vals[i] / van[i])]
            r["worst_ratio"] = round(relacc(vals, van, mme_idx, "min_ratio"), 1)
            rows.append(r)
    return rows

rows = check_table(T1, 4, "T1", B1) + check_table(T2, 3, "T2", B2) + check_table(T4, 3, "T4", B2)
res["relacc_rows"] = rows
res["relacc_max_abs_diff_mean_ratio"] = max(abs(r["diff_mean_ratio"]) for r in rows)
res["relacc_mismatch_gt_0.15"] = [(r["table"], r["budget"], r["method"], r["printed"], r["mean_ratio"]) for r in rows if abs(r["diff_mean_ratio"]) > 0.15]
res["relacc_sum_ratio_would_give"] = [(r["table"], r["budget"], r["method"], r["printed"], r["sum_ratio"]) for r in rows if r["method"] == "LearnPruner"]
res["relacc_no_mme_learnpruner"] = [(r["table"], r["budget"], r["printed"], r["no_mme"]) for r in rows if r["method"] == "LearnPruner"]

# 가장 약한 벤치마크 (최악 칸): 평균이 가리는 것
res["learnpruner_worst_cells"] = [(r["table"], r["budget"], r["worst_bench"], r["worst_ratio"]) for r in rows if r["method"] == "LearnPruner"]

# ---------- 초록의 "약 95%와 5.5%": 어느 칸의 조합인가 ----------
res["abstract_claim"] = {
 "tokens_5.5pct": {"llava15_32_of_576": round(32 / 576 * 100, 2), "next_160_of_2880": round(160 / 2880 * 100, 2),
                   "qwen25vl_142_of_1280": round(142 / 1280 * 100, 2)},
 "relacc_at_that_budget": {"llava15": 94.8, "next": 94.0, "qwen25vl_at_11.1pct": 94.1},
 "speedup_3.2x_is": "표 5 LLaVA-NeXT 160토큰의 총 시간 (2307.6/711.7)",
 "speedup_same_budget_llava15_32tok_total": round(761.6 / 507.3, 2),
 "speedup_same_budget_llava15_32tok_prefill": round(463.2 / 201.4, 2),
}

# ---------- 표 5 산술 ----------
T5 = {  # (tokens_nominal, TFLOPs, prefill_ms, total_ms, kv_MB, mem_GB)
 "llava15": [(576, 8.6, 463.2, 761.6, 318.9, 14.7), (128, 2.8, 262.6, 569.8, 95.0, 13.5), (32, 1.6, 201.4, 507.3, 47.0, 13.3)],
 "next": [(2880, 31.9, 1891.5, 2307.6, 1156.1, 20.6), (640, 11.4, 683.0, 1083.6, 369.4, 16.3), (160, 5.2, 315.6, 711.7, 129.4, 13.5)],
}
KV_PER_TOKEN_MIB = 2 * 32 * 4096 * 2 / 2**20  # K,V x 32층 x 4096 x fp16 = 0.5 MiB
t5 = {}
for k, rows5 in T5.items():
    base = rows5[0]
    out = []
    for (n, tf, pre, tot, kv, mem) in rows5:
        out.append({"nominal_vision": n, "TFLOPs_x": round(base[1] / tf, 2), "prefill_x": round(base[2] / pre, 2),
                    "total_x": round(base[3] / tot, 2), "kv_x": round(base[4] / kv, 2),
                    "kv_implied_tokens_per_layer_avg": round(kv / KV_PER_TOKEN_MIB, 1),
                    "total_minus_prefill_ms": round(tot - pre, 1)})
    t5[k] = out
res["table5_ratios"] = t5
# KV로 역산한 평균 토큰 수: 비전 토큰 = 암시 토큰 - 비전 외 토큰(고정). 같은 오프셋이 세 행에서 같은지 본다.
for k, rows5 in T5.items():
    imp = [kv / KV_PER_TOKEN_MIB for (_, _, _, _, kv, _) in rows5]
    res[f"kv_offset_{k}"] = [round(i - n, 1) for i, (n, *_r) in zip(imp[1:], rows5[1:])]
    res[f"kv_baseline_implied_vision_{k}"] = round(imp[0] - (imp[1] - rows5[1][0]), 1)
# LLaVA-1.5: 비전 외 토큰 = 638 - 576 = 62
# TFLOPs = a + b*N 적합 (b = 2*P_layers)
P_LAYERS = 32 * (4 * 4096**2 + 3 * 4096 * 11008)  # LLaMA-7B 층 파라미터
b = 2 * P_LAYERS / 1e12
res["P_layers_B"] = round(P_LAYERS / 1e9, 3)
res["b_TFLOPs_per_token"] = round(b, 5)
for k in ["llava15", "next"]:
    rows5 = T5[k]
    imp = [kv / KV_PER_TOKEN_MIB for (_, _, _, _, kv, _) in rows5]
    a = [tf - b * n for (_, tf, *_r), n in zip(rows5, imp)]
    res[f"tflops_const_{k}"] = [round(x, 3) for x in a]
    # 사전 채우기 시간 = c + s*N
    s = (rows5[0][2] - rows5[2][2]) / (imp[0] - imp[2])
    c = rows5[0][2] - s * imp[0]
    pred_mid = c + s * imp[1]
    res[f"prefill_fit_{k}"] = {"ms_per_token": round(s, 4), "const_ms": round(c, 1), "pred_mid_ms": round(pred_mid, 1), "actual_mid_ms": rows5[1][2],
                               "implied_TFLOPs_per_s": round(b * 1e12 / (s * 1e-3) / 1e12, 1)}
    res[f"total_const_ms_{k}"] = [round(r[3] - r[2], 1) for r in rows5]
res["text_claims_check"] = {
 "sec4.4_llava15_text": "prefill 5.4x, total 2.3x",
 "table5_llava15_32tok": {"TFLOPs_x": 5.4, "prefill_x": 2.3, "total_x": 1.5, "kv_x": 6.8},
 "sec1_intro_text": "prefill 2.3x, total 1.5x (표와 일치)",
}

# ---------- 표 7(예산): 층 평균 토큰 수 ----------
def avg_budget(R1, R2, k, L=32):
    return (k * R1 + (L - k) * R2) / L
t7a = [(8, 129, 43), (10, 120, 40), (12, 111, 37), (14, 105, 35), (16, 96, 32)]
t7b = [(1, 85, 85), (1.5, 102, 68), (2, 114, 57), (3, 129, 43), (4, 136, 34)]
res["table7a_avg_budget_k_layers_R1"] = [(k, R1, R2, round(avg_budget(R1, R2, k), 2)) for k, R1, R2 in t7a]
res["table7b_avg_budget_if_k12"] = [(r, R1, R2, round(avg_budget(R1, R2, 12), 2), R1 + R2) for r, R1, R2 in t7b]
res["table7b_avg_budget_if_k8"] = [(r, R1, R2, round(avg_budget(R1, R2, 8), 2)) for r, R1, R2 in t7b]
res["default_k12_ratio3_for_budgets"] = {B: {"R2": round(B * 32 / (3 * 12 + 20), 1), "R1": round(3 * B * 32 / (3 * 12 + 20), 1)} for B in (128, 64, 32)}

# ---------- 표본 오차 (표 1, 2 : 문항 수는 논문에 없고 공개 벤치마크의 일반적 크기를 가정) ----------
N = {"GQA": 12578, "SQA": 2017, "VQAT": 5000, "POPE": 9000, "VQAv2": 107394, "MMB": 4377, "MMBCN": 4377}
def se_diff(p1, p2, n):
    p1, p2 = p1 / 100, p2 / 100
    return 100 * math.sqrt(p1 * (1 - p1) / n + p2 * (1 - p2) / n)
def se_paired(n, disc):  # 불일치율 disc(두 모델이 다르게 맞히는 문항 비율)로 McNemar 근사
    return 100 * math.sqrt(disc / n)
def zcells(T, bench, budgets, opp_methods, label):
    van_idx = {b: i for i, b in enumerate(bench)}
    out = []
    for budget in budgets:
        lp = T[budget]["LearnPruner"][0]
        for m in opp_methods:
            if m not in T[budget]:
                continue
            o = T[budget][m][0]
            for b, i in van_idx.items():
                if b == "MME" or o[i] is None or lp[i] is None:
                    continue
                d = lp[i] - o[i]
                z_un = d / se_diff(lp[i], o[i], N[b])
                z_p20 = d / se_paired(N[b], 0.20)
                z_p10 = d / se_paired(N[b], 0.10)
                out.append({"t": label, "budget": budget, "vs": m, "bench": b, "diff": round(d, 2), "z_unpaired": round(z_un, 2),
                            "z_paired_disc20": round(z_p20, 2), "z_paired_disc10": round(z_p10, 2)})
    return out
cells = zcells(T1, B1, [128, 64, 32], ["VisPruner", "DivPrune", "VisionZip", "TwigVLM", "VisionZip‡", "FastV"], "T1") + \
        zcells(T2, B2, [640, 320, 160], ["DivPrune", "VisionZip", "VisionZip‡", "TwigVLM"], "T2")
res["sig_cells"] = cells
def summarize(vs, label, key="z_unpaired", thr=1.96):
    c = [x for x in cells if x["vs"] == vs and x["t"] == label]
    return {"n": len(c), "lp_better_sig": sum(1 for x in c if x[key] > thr), "lp_worse_sig": sum(1 for x in c if x[key] < -thr),
            "indistinct": sum(1 for x in c if abs(x[key]) <= thr)}
summ = {}
for lab, vss in [("T1", ["FastV", "VisPruner", "DivPrune", "VisionZip", "VisionZip‡", "TwigVLM"]), ("T2", ["DivPrune", "VisionZip", "VisionZip‡", "TwigVLM"])]:
    for vs in vss:
        summ[f"{lab}_{vs}"] = {"unpaired": summarize(vs, lab, "z_unpaired"), "paired_d20": summarize(vs, lab, "z_paired_disc20"), "paired_d10": summarize(vs, lab, "z_paired_disc10")}
res["sig_summary"] = summ
# 최소 검출 차이(독립, p=0.6 부근 정확도)
res["min_detectable_diff_pts_unpaired_p60"] = {b: round(1.96 * se_diff(60, 60, n), 2) for b, n in N.items()}
res["min_detectable_diff_pts_paired_disc10"] = {b: round(1.96 * se_paired(n, 0.10), 2) for b, n in N.items()}
# MME: 인쇄 점수 차이는 SE를 못 구함. 2,374문항(문항 쌍 1,187)로 거칠게 단순 환산 -> 보고만
res["MME_note"] = "MME는 정확도+정확도+ 합산 점수(만점 2800)라 표본 오차를 이항으로 구하지 못함. 문항 2,374 가정은 생략"

# 핵심 비교: 128토큰 LearnPruner vs TwigVLM, 64토큰 vs VisPruner/DivPrune, 32토큰 vs DivPrune
res["headline_pairs_T1"] = [x for x in cells if (x["budget"], x["vs"]) in {(128, "TwigVLM"), (64, "TwigVLM"), (64, "VisPruner"), (32, "DivPrune")}]

# ---------- 표 3 영상: n=1000, GPT 판정 정확도 ----------
V = {"TGIF": {"van": 18.1, 456: (16.4, 17.5), 228: (12.4, 16.3)}, "MSVD": {"van": 64.1, 456: (60.3, 63.6), 228: (55.1, 61.5)},
     "MSRVTT": {"van": 56.1, 456: (53.0, 55.3), 228: (50.4, 53.8)}}
vid = []
for ds, d in V.items():
    for bud in (456, 228):
        f, l = d[bud]
        se = se_diff(f, l, 1000)
        vid.append({"ds": ds, "budget": bud, "fastv": f, "lp": l, "diff": round(l - f, 2), "se_unpaired": round(se, 2), "z_unpaired": round((l - f) / se, 2),
                    "z_paired_disc20": round((l - f) / se_paired(1000, 0.2), 2)})
res["video"] = vid
res["video_vs_vanilla"] = [{"ds": ds, "budget": bud, "lp_minus_vanilla": round(d[bud][1] - d["van"], 2),
                            "z_unpaired": round((d[bud][1] - d["van"]) / se_diff(d["van"], d[bud][1], 1000), 2)} for ds, d in V.items() for bud in (456, 228)]
res["video_avg_check"] = {"fastv456": round((16.4 + 60.3 + 53.0) / 3, 1), "lp456": round((17.5 + 63.6 + 55.3) / 3, 1), "van": round((18.1 + 64.1 + 56.1) / 3, 1),
                          "fastv228": round((12.4 + 55.1 + 50.4) / 3, 1), "lp228": round((16.3 + 61.5 + 53.8) / 3, 1), "printed": {"van": 46.1, "fastv456": 43.2, "lp456": 45.5, "fastv228": 39.3, "lp228": 43.9}}

# ---------- 표 6 ----------
res["table6"] = {"cls_only": 94.6, "lpm_only": 96.1, "lpm_plus_stage2": 96.9, "diff_lpm_vs_cls": round(96.1 - 94.6, 2), "text_says": 1.7,
                 "stage2_gain_over_lpm_only": round(96.9 - 96.1, 2)}
# 표 6 차이(+1.5)의 표본 오차: 표 1의 8개 벤치마크 비율 평균, 벤치마크 독립, 단일 모델 정확도 p=0.6 가정, MME는 n=2,374 가정
nn = [N[b] for b in ["GQA", "SQA", "VQAT", "POPE", "VQAv2", "MMB", "MMBCN"]] + [2374]
ses = [100 * math.sqrt(0.6 * 0.4 / n) / 0.6 for n in nn]
se_avg = math.sqrt(sum(x * x for x in ses)) / len(ses)
res["relacc_se_single_model_pts_approx"] = round(se_avg, 3)
res["relacc_se_diff_unpaired_pts_approx"] = round(se_avg * math.sqrt(2), 3)
res["relacc_se_diff_paired_disc10_pts_approx"] = round(math.sqrt(sum((100 * math.sqrt(0.10 / n) / 0.6) ** 2 for n in nn)) / len(nn), 3)
res["relacc_all_diffs"] = [(r["table"], r["budget"], r["method"], r["printed"], r["mean_ratio"], r["diff_mean_ratio"]) for r in rows]


# 같은 7개 벤치마크(MMBCN 제외)로 맞춘 LearnPruner 상대 정확도 (VisionZip‡, TwigVLM과 비교용)
van7 = T1["Vanilla"][0][:7]
res["lp_7bench_relacc"] = {b: round(100 * sum(T1[b]["LearnPruner"][0][i] / van7[i] for i in range(7)) / 7, 2) for b in (128, 64)}
res["lp_vs_7bench_peers"] = {b: {m: round(100 * sum(T1[b][m][0][i] / van7[i] for i in range(7)) / 7, 2) for m in ("VisionZip‡", "TwigVLM", "VisPruner", "DivPrune")} for b in (128, 64)}

OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1))
print("written", OUT)
