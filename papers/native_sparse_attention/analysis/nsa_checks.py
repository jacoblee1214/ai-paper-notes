"""NSA(arXiv:2502.11089v2) 설정값 산술과 표 재계산. numpy, scipy만 쓴다. CPU 1초 미만.

  §1 표 4(디코딩 메모리 접근량) 재계산과 기대 가속 배수
  §2 KV 캐시 크기, 디코딩 지연에서 attention 비중과 Amdahl 상한
  §3 그림 6 가속 배수 대 연산량(attention 쌍 수) 비율, 같은 배치 가정의 효율
  §4 표 1·2·3 재계산과 통계 점검 (Wilson식 상한 분산, Holm)
  §5 27B·3B 파라미터 산술
  §6 식 9의 인덱스 규약을 토큰 겹침으로 확인

실행: python3 -I analysis/nsa_checks.py   (결과는 analysis/nsa_checks_results.json)
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
I = json.loads((ROOT / "analysis" / "inputs.json").read_text())
FIG = json.loads((ROOT / "analysis" / "fig_reads.json").read_text())
N = I["nsa"]
l, d, lp, n, w = N["l"], N["d"], N["lprime"], N["n"], N["w"]
C = I["config"]
R = {}


# ---------------------------------------------------------------- §1 표 4
def tok_paper(s):
    """논문 식: 압축 s/d(근사), 선택 n*l', 윈도 w"""
    return s / d + n * lp + w


def tok_exact(s):
    """압축 토큰 수를 식 7 그대로 floor((s-l)/d)+1로 센 값"""
    return (math.floor((s - l) / d) + 1) + min(s, n * lp) + min(s, w)


t4 = {"ctx": [], "paper_nsa": [], "recalc_s_over_d": [], "recalc_exact": [], "expected_paper": [], "expected_recalc": [], "expected_exact": [], "density_pct": []}
for s, nsa, ex in zip(I["table4"]["ctx"], I["table4"]["nsa"], I["table4"]["expected"]):
    t4["ctx"].append(s)
    t4["paper_nsa"].append(nsa)
    t4["recalc_s_over_d"].append(tok_paper(s))
    t4["recalc_exact"].append(tok_exact(s))
    t4["expected_paper"].append(ex)
    t4["expected_recalc"].append(round(s / tok_paper(s), 3))
    t4["expected_exact"].append(round(s / tok_exact(s), 3))
    t4["density_pct"].append(round(100 * tok_paper(s) / s, 2))
R["table4"] = t4
# 표 4가 요구하는 일관성: 모든 칸이 s/d + 1536과 2토큰 이내로 일치
R["table4_max_abs_diff_tokens"] = max(abs(a - b) for a, b in zip(t4["paper_nsa"], t4["recalc_s_over_d"]))
# 질의 위치 평균(학습·prefill): LongBench 예산 2560 설명 확인
avg32k = np.mean([(math.floor((t - l) / d) + 1 if t >= l else 0) + min(t, n * lp) + min(t, w) for t in range(1, 32769)])
R["avg_tokens_per_query_at_32k_sequence"] = round(float(avg32k), 1)

# ---------------------------------------------------------------- §2 KV 캐시와 디코딩 시간 비중
dk, dv, g, L = C["dk"], C["dv"], C["kv_groups"], C["layers"]
bytes_per_tok_layer = g * (dk + dv) * 2  # bf16 K와 V
kv = {"bytes_per_token_per_layer": bytes_per_tok_layer, "bytes_per_token_all_layers": bytes_per_tok_layer * L}
kv["full_cache_GB_64k"] = round(bytes_per_tok_layer * L * 65536 / 1e9, 3)
# 가지별 독립 K,V(§3.3.3): 선택 가지 s개, 압축 가지 s/d개(식 7, stride d), 윈도 가지 w개
for s in (8192, 32768, 65536):
    nsa_tokens = s + s / d + w
    kv[f"nsa_cache_ratio_vs_full_{s}"] = round(nsa_tokens / s, 4)
kv["nsa_cache_GB_64k"] = round(bytes_per_tok_layer * L * (65536 + 65536 / d + w) / 1e9, 3)
R["kv"] = kv
# 디코딩 한 스텝의 메모리 읽기: KV(배치 B)와 가중치. 활성 3B 가중치는 B=1일 때의 하한, 모든 전문가가 읽히면 27B가 상한
W_lo, W_hi = 3e9 * 2 / 1e9, 27e9 * 2 / 1e9
frac = {}
for B in (1, 2, 4, 8, 16, 32, 64):
    kvGB = B * kv["full_cache_GB_64k"]
    frac[B] = {"kv_GB": round(kvGB, 2), "attn_share_if_W6GB": round(kvGB / (kvGB + W_lo), 3), "attn_share_if_W54GB": round(kvGB / (kvGB + W_hi), 3)}
R["decode_attn_share_64k"] = frac
amd = {}
for f in (0.5, 0.7, 0.8, 0.9):
    amd[f] = round(1 / ((1 - f) + f / (65536 / tok_paper(65536))), 2)
R["amdahl_decode_64k_total_speedup_if_attention_share"] = amd
# 배치 B에서 70%를 넘는 최소 배치(가중치 6GB와 54GB 가정)
R["min_batch_for_70pct_attn_share"] = {"W6GB": round(0.7 / 0.3 * W_lo / kv["full_cache_GB_64k"], 2), "W54GB": round(0.7 / 0.3 * W_hi / kv["full_cache_GB_64k"], 2)}
R["decode_ms_per_layer_stack_attn_full_64k_batch1_A100_80GB"] = round(kv["full_cache_GB_64k"] / I["hardware"]["A100_80GB_HBM_TBps"], 3)


# ---------------------------------------------------------------- §3 그림 6 대 연산량
def pairs_full(s):
    return s * (s + 1) / 2


def pairs_nsa(s):
    t = np.arange(1, s + 1)
    cmp_ = np.where(t >= l, np.floor((t - l) / d) + 1, 0)
    slc = np.minimum(t, n * lp)
    win = np.minimum(t, w)
    return float((cmp_ + slc + win).sum()), float(cmp_.sum()), float(slc.sum()), float(win.sum())


fig6 = {}
heads = C["q_heads"]
per_pair_flops = 2 * (dk + dv)
for key, name in (("forward_ms", "forward"), ("backward_ms", "backward")):
    fig6[name] = {}
    for Ls, s in (("8k", 8192), ("16k", 16384), ("32k", 32768), ("64k", 65536)):
        tot, cm, sl, wi = pairs_nsa(s)
        ratio = pairs_full(s) / tot
        read = FIG["fig6"][key][Ls]
        entry = {"pair_ratio_upper_bound": round(ratio, 2), "speedup_read_from_fig": read["speedup"], "speedup_label_in_paper": I["fig6_speedup_labels"][name][Ls],
                 "efficiency_vs_FLOP_ratio": round(read["speedup"] / ratio, 3), "FA2_ms": read["FA2"], "NSA_ms": read["NSA_total"],
                 "cmp_pairs_share": round(cm / tot, 3), "slc_pairs_share": round(sl / tot, 3), "win_pairs_share": round(wi / tot, 3)}
        if name == "forward":
            # 배치 1, 한 층, 헤드 64개 가정 시 달성 연산 속도(배치 크기는 논문에 없다)
            fl_full = pairs_full(s) * per_pair_flops * heads
            fl_nsa = tot * per_pair_flops * heads
            entry["implied_TFLOPs_FA2_batch1"] = round(fl_full / (read["FA2"] / 1e3) / 1e12, 1)
            entry["implied_TFLOPs_NSA_batch1"] = round(fl_nsa / (read["NSA_total"] / 1e3) / 1e12, 1)
            entry["implied_util_FA2_pct_of_312"] = round(100 * entry["implied_TFLOPs_FA2_batch1"] / I["hardware"]["A100_bf16_dense_TFLOPs"], 1)
        fig6[name][Ls] = entry
R["fig6_vs_flops"] = fig6
# FA2 시간의 길이 배율(제곱 척도 확인)과 NSA 시간의 배율
R["fig6_time_scaling_8k_to_64k"] = {"FA2_fwd": round(FIG["fig6"]["forward_ms"]["64k"]["FA2"] / FIG["fig6"]["forward_ms"]["8k"]["FA2"], 1),
                                    "NSA_fwd": round(FIG["fig6"]["forward_ms"]["64k"]["NSA_total"] / FIG["fig6"]["forward_ms"]["8k"]["NSA_total"], 1),
                                    "pairs_full": round(pairs_full(65536) / pairs_full(8192), 1), "pairs_nsa": round(pairs_nsa(65536)[0] / pairs_nsa(8192)[0], 1)}

# ---------------------------------------------------------------- §4 통계
def z_diff(p1, p2, n1, n2, rho=0.0):
    """[0,1] 값의 평균 차이. Bhatia-Davis 상한 분산 p(1-p). rho는 문항별 상관 가정(짝지음), 0이면 독립 가정"""
    v = p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2 - 2 * rho * math.sqrt(p1 * (1 - p1) / n1 * p2 * (1 - p2) / n2)
    se = math.sqrt(max(v, 1e-12))
    z = (p2 - p1) / se
    return se, z, 2 * (1 - stats.norm.cdf(abs(z)))


def holm(ps):
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for rank, idx in enumerate(order):
        run = max(run, (m - rank) * ps[idx])
        adj[idx] = min(1.0, run)
    return adj.tolist()


t1 = {}
names = [k for k in I["table1"]["Full"] if k != "Avg"]
for rho in (0.0, 0.5):
    rows, ps = [], []
    for k in names:
        pf, pn, nn = I["table1"]["Full"][k], I["table1"]["NSA"][k], I["table1_n"][k]
        se, z, p = z_diff(pf, pn, nn, nn, rho)
        rows.append({"bench": k, "diff": round(pn - pf, 3), "n": nn, "se": round(se, 4), "z": round(z, 2), "p": round(p, 4)})
        ps.append(p)
    for r, a in zip(rows, holm(ps)):
        r["p_holm"] = round(a, 4)
    # 평균 차이와 SE
    ses = np.array([r["se"] for r in rows])
    diffs = np.array([r["diff"] for r in rows])
    avg = diffs.mean()
    se_avg = math.sqrt((ses ** 2).sum()) / len(rows)
    t1[f"rho_{rho}"] = {"rows": rows, "avg_diff_recalc": round(float(avg), 4), "avg_se": round(se_avg, 4), "avg_z": round(float(avg / se_avg), 2),
                        "avg_ci95": [round(float(avg - 1.96 * se_avg), 4), round(float(avg + 1.96 * se_avg), 4)]}
t1["avg_recomputed"] = {"Full": round(float(np.mean([I["table1"]["Full"][k] for k in names])), 4), "NSA": round(float(np.mean([I["table1"]["NSA"][k] for k in names])), 4)}
t1["wins"] = int(sum(I["table1"]["NSA"][k] > I["table1"]["Full"][k] for k in names))
t1["sign_test_two_sided_p"] = round(float(stats.binomtest(t1["wins"], len(names), 0.5).pvalue), 4)
R["table1"] = t1

cols = I["table2_cols"][:-1]
nn = I["table2_n"]
t2 = {"avg_recomputed": {m: round(float(np.mean(v[:-1])), 4) for m, v in I["table2"].items()}, "avg_in_paper": {m: v[-1] for m, v in I["table2"].items()}}
for rho in (0.0, 0.5):
    for ref in ("Full", "Exact-Top"):
        rows, ps = [], []
        for j, c in enumerate(cols):
            pf, pn = I["table2"][ref][j], I["table2"]["NSA"][j]
            se, z, p = z_diff(pf, pn, nn[j], nn[j], rho)
            rows.append({"subset": c, "diff": round(pn - pf, 3), "n": nn[j], "se": round(se, 4), "z": round(z, 2), "p": round(p, 4)})
            ps.append(p)
        for r, a in zip(rows, holm(ps)):
            r["p_holm"] = round(a, 4)
        ses = np.array([r["se"] for r in rows])
        diffs = np.array([r["diff"] for r in rows])
        avg = diffs.mean()
        se_avg = math.sqrt((ses ** 2).sum()) / len(rows)
        t2[f"NSA_vs_{ref}_rho_{rho}"] = {"rows": rows, "avg_diff_recalc": round(float(avg), 4), "avg_se": round(se_avg, 4), "avg_z": round(float(avg / se_avg), 2),
                                         "avg_ci95": [round(float(avg - 1.96 * se_avg), 4), round(float(avg + 1.96 * se_avg), 4)]}
t2["Exact-Top_minus_Full_avg"] = round(I["table2"]["Exact-Top"][-1] - I["table2"]["Full"][-1], 3)
t2["subsets_nsa_above_full"] = int(sum(I["table2"]["NSA"][j] > I["table2"]["Full"][j] for j in range(10)))
R["table2"] = t2

# 표 3: 30문항 x 16샘플. 값이 k/480인지, 문항 수준(30) 표본 오차
t3 = {}
for m, dct in I["table3"].items():
    for k, v in dct.items():
        t3[f"{m}_{k}"] = {"value": v, "k_of_480": round(v * 480, 2), "nearest_k": round(v * 480), "k_over_480": round(round(v * 480) / 480, 4)}
for lim in ("8192", "16384"):
    pf, pn = I["table3"]["Full-R"][lim], I["table3"]["NSA-R"][lim]
    out = {}
    for rho in (0.0, 0.5):
        se, z, p = z_diff(pf, pn, 30, 30, rho)  # 문항 수준 평균, 문항 30개
        out[f"rho_{rho}"] = {"diff": round(pn - pf, 3), "se_upper": round(se, 4), "z": round(z, 2), "p": round(p, 4)}
    # 샘플 수준(480)으로 오해해서 독립이라 가정하면 얼마나 과대한가
    se480, z480, p480 = z_diff(pf, pn, 480, 480, 0.0)
    out["if_480_independent_samples"] = {"se": round(se480, 4), "z": round(z480, 2), "p": round(p480, 4)}
    t3[f"diff_{lim}"] = out
R["table3"] = t3

# NIAH 그림 5: 10x10 칸이 모두 1.0
R["niah_fig5"] = {"cells": 100, "all_correct": True, "wilson95_lower_bound_if_100_trials": round(float(stats.binomtest(100, 100).proportion_ci(0.95, method="wilson").low), 4)}

# ---------------------------------------------------------------- §5 27B·3B
H, dq_, dv_ = C["hidden"], C["dq"], C["dv"]
attn = H * C["q_heads"] * dq_ + 2 * H * C["kv_groups"] * dq_ * 0 + H * C["kv_groups"] * dk + H * C["kv_groups"] * dv_ + C["q_heads"] * dv_ * H
attn_all = attn * L
n_moe = L - 1  # 첫 층은 SwiGLU MLP(폭 미공개)
E_tot, E_act = C["routed_experts"] + C["shared_experts"], C["topk"] + C["shared_experts"]
# 총 27B에서 전문가 폭 I를 역산 (임베딩, 첫 층 MLP, 라우터를 0으로 두면 I는 상한)
I_implied = (C["total_params_B"] * 1e9 - attn_all) / (n_moe * E_tot * 3 * H)
ex_tot = n_moe * E_tot * 3 * H * I_implied
ex_act = n_moe * E_act * 3 * H * I_implied
p5 = {"attn_params_per_layer_M": round(attn / 1e6, 2), "attn_params_all_layers_B": round(attn_all / 1e9, 3), "implied_expert_width_I": round(I_implied, 1),
      "experts_total_B": round(ex_tot / 1e9, 2), "experts_active_B": round(ex_act / 1e9, 2),
      "active_incl_attn_B": round((ex_act + attn_all) / 1e9, 2), "active_excl_attn_B": round(ex_act / 1e9, 2)}
# I=1536이라면
for Iw in (1536,):
    ex_t = n_moe * E_tot * 3 * H * Iw
    ex_a = n_moe * E_act * 3 * H * Iw
    p5[f"if_I_{Iw}"] = {"total_B_excl_emb": round((ex_t + attn_all) / 1e9, 3), "active_incl_attn_B": round((ex_a + attn_all) / 1e9, 3), "active_experts_only_B": round(ex_a / 1e9, 3)}
# 활성 3B를 맞추려면 (attn 포함) 전문가 폭이 얼마여야 하고 그때 총 파라미터는
I_for3 = (3e9 - attn_all) / (n_moe * E_act * 3 * H)
p5["I_needed_for_active_3B_incl_attn"] = round(I_for3, 1)
p5["total_B_if_active_3B_incl_attn"] = round((n_moe * E_tot * 3 * H * I_for3 + attn_all) / 1e9, 2)
R["params_27B_3B"] = p5

# ---------------------------------------------------------------- §6 식 9
def overlap_weights(j, l_=l, d_=d, lp_=lp, T=10**6):
    """선택 블록 j(토큰 j*l'+1..(j+1)*l')와 겹치는 압축 블록 i(토큰 i*d+1..i*d+l)의 겹친 토큰 수 / d"""
    res = {}
    sel = set(range(j * lp_ + 1, (j + 1) * lp_ + 1))
    for i in range(0, (T - l_) // d_ + 1):
        if i * d_ > (j + 1) * lp_:
            break
        cmp_tokens = set(range(i * d_ + 1, i * d_ + l_ + 1))
        ov = len(sel & cmp_tokens)
        if ov:
            res[i] = ov / d_
    return res


def eq9_weights(j, l_=l, d_=d, lp_=lp):
    res = {}
    for m in range(lp_ // d_):
        for n_ in range(l_ // d_):
            idx = (lp_ // d_) * j - m - n_
            res[idx] = res.get(idx, 0) + 1
    return res


e9 = {}
for j in (0, 1, 5):
    e9[f"j={j}"] = {"overlap_by_tokens": overlap_weights(j), "eq9_as_printed": eq9_weights(j)}
    ow, ew = e9[f"j={j}"]["overlap_by_tokens"], e9[f"j={j}"]["eq9_as_printed"]
    e9[f"j={j}"]["same_pattern_shifted_by"] = sorted({min(ow) - min(ew)}) if sorted(ow.values()) == sorted(v for k, v in ew.items() if k >= 0) or j > 0 else None
    e9[f"j={j}"]["max_index_eq9_vs_overlap"] = [max(ew), max(ow)]
R["eq9_check"] = {k: {kk: (vv if not isinstance(vv, dict) else {str(a): b for a, b in vv.items()}) for kk, vv in v.items()} for k, v in e9.items()}

(ROOT / "analysis" / "nsa_checks_results.json").write_text(json.dumps(R, indent=1, ensure_ascii=False))
print(json.dumps(R, indent=1, ensure_ascii=False))
