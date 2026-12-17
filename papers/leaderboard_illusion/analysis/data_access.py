"""자료 접근 비대칭과 퇴출 수치 재계산(논문 표·그림에 인쇄된 값만 사용, 시뮬레이션 없음).
1) 표 5(모델별 최대 일일 샘플링률) 파싱, Wilson 구간, 비율비 구간, 공급자별 요약
2) 그림 3·4와 본문 점유율 산술(62.8%, 68배, 61.4+29.7+8.9)
3) 그림 13·19와 부록 K에서 퇴출 개수 복원(정수 탐색)과 Fisher 정확 검정
4) ArenaHard 7B 미세조정(23.5, 42.7, 49.9)의 상대 이득과 이항 구간, MMLU 차이
실행: python3 -I analysis/data_access.py
"""
import json
import math
import re
from itertools import product
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
TXT = (HERE.parent / "paper" / "paper.txt").read_text().splitlines()
out = {}


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


# ---- 1) 표 5 파싱
start = next(i for i, l in enumerate(TXT) if l.startswith("E.5") and "Sampling Rates" in l)
end = next(i for i, l in enumerate(TXT) if l.startswith("F ") and "License Categories" in l)
PROV = ["Nvidia", "Meta", "Amazon", "OpenAI", "Cohere", "Google", "Alibaba", "Mistral", "Allen AI", "xAI",
        "Anthropic", "Tencent", "IBM", "DeepSeek", "Reka", "StepFun", "Zhipu", "NexusFlow", "Microsoft"]
rows, cur = [], None
rx = re.compile(r"(\d+)\s+(\d+)\s+(2025-\d\d-\d\d)\s+([\d.]+)%")
for l in TXT[start:end]:
    s = l.strip()
    for p in PROV:
        if s.startswith(p + " ") and p != "":
            cur = p
            break
    m = rx.search(l)
    if m:
        k, n = int(m.group(1)), int(m.group(2))
        rows.append({"provider": cur, "k": k, "n": n, "date": m.group(3), "rate_printed": float(m.group(4)),
                     "rate_calc": round(100 * k / n, 2)})
out["table5_rows"] = len(rows)
bad = [r for r in rows if abs(r["rate_printed"] - r["rate_calc"]) > 0.02]
out["table5_printed_vs_calc_mismatch"] = bad
by = {}
for r in rows:
    by.setdefault(r["provider"], []).append(r)
summ = {}
for p, rs in by.items():
    rates = [r["rate_calc"] for r in rs]
    top = max(rs, key=lambda r: r["rate_calc"])
    lo, hi = wilson(top["k"], top["n"])
    summ[p] = {"rows": len(rs), "max_rate": top["rate_calc"], "max_k": top["k"], "max_n": top["n"],
               "wilson95_of_max_row": [round(100 * lo, 1), round(100 * hi, 1)],
               "median_of_model_max_rates": float(np.median(rates)),
               "mean_of_model_max_rates": float(np.mean(rates))}
out["table5_by_provider"] = summ
# 가장 높은 두 값과 가장 낮은 공급자의 비율비 구간 (로그 비율 정규근사)
def rr(k1, n1, k2, n2):
    r = (k1 / n1) / (k2 / n2)
    se = math.sqrt(1 / k1 - 1 / n1 + 1 / k2 - 1 / n2)
    return r, math.exp(math.log(r) - 1.96 * se), math.exp(math.log(r) + 1.96 * se)
oa = next(r for r in rows if r["provider"] == "OpenAI" and r["rate_calc"] == 34.0)
al = min(by["Allen AI"], key=lambda r: r["rate_calc"])
al_max = max(by["Allen AI"], key=lambda r: r["rate_calc"])
out["ratio_openai_max_vs_allen_max"] = dict(zip(("ratio", "lo", "hi"), rr(oa["k"], oa["n"], al_max["k"], al_max["n"])))
out["ratio_openai_max_vs_allen_max"]["rows"] = [oa, al_max]
# 논문 그림 5 '10배'(34.0/3.4)는 Allen AI 최대 행 3.43%와 비교한 값
# 균일 표집이면 모델 하나의 기대 비율 = 2/M (한 대결에 두 모델). 같은 날 활성 모델 수는 자료에 없음
out["note_two_models_per_battle"] = "한 대결에 모델 둘이 들어가므로 모델별 샘플링률의 합은 200%"
# 공급자별 행 수(=관측된 모델 수)가 최댓값에 미치는 영향: 행 수와 최대 비율의 순위상관
ks = [(s["rows"], s["max_rate"]) for s in summ.values()]
rho = stats.spearmanr([a for a, _ in ks], [b for _, b in ks])
out["spearman_rows_vs_max_rate"] = {"rho": float(rho.statistic), "p": float(rho.pvalue), "n_providers": len(ks)}
# 같은 공급자 안에서 행(모델·날) 간 이질성: 카이제곱(균일 비율 귀무)
het = {}
for p in ("Meta", "Google", "OpenAI"):
    rs = by[p]
    K = sum(r["k"] for r in rs)
    N = sum(r["n"] for r in rs)
    exp = [r["n"] * K / N for r in rs]
    chi = sum((r["k"] - e) ** 2 / e for r, e in zip(rs, exp))
    het[p] = {"rows": len(rs), "pooled_rate": 100 * K / N, "chi2": chi, "df": len(rs) - 1,
              "p": float(stats.chi2.sf(chi, len(rs) - 1))}
out["within_provider_heterogeneity"] = het

# ---- 2) 그림 4와 본문 점유율
fig4 = {"OpenAI": 1240, "Google": 1170, "Anthropic": 741, "Meta": 671, "Mistral": 370, "Alibaba": 325, "Cohere": 206,
        "xAI": 151, "Microsoft": 141, "DeepSeek": 132, "Allen AI": 22, "UC Berkeley": 17, "Princeton": 11, "Stanford": 6}
tot = sum(fig4.values())
big4 = sum(fig4[k] for k in ("OpenAI", "Google", "Meta", "Anthropic"))
acad = sum(fig4[k] for k in ("Allen AI", "Stanford", "Princeton", "UC Berkeley"))
sh = {"sum_fig4_K": tot, "big4_K": big4, "academic_K": acad, "ratio_big4_over_academic": big4 / acad,
      "share_big4_of_sum": 100 * big4 / tot, "share_big4_of_6M": 100 * big4 / 6000, "share_big4_of_5M": 100 * big4 / 5000,
      "openai_share_if_denominator_6.08M": 100 * 1240 / 6080, "google_share_if_denominator_6.09M": 100 * 1170 / 6090,
      "implied_denominator_openai_20.4pct_K": 1240 / 0.204, "implied_denominator_google_19.2pct_K": 1170 / 0.192,
      "implied_denominator_big4_62.8pct_K": big4 / 0.628,
      "shares_sum_61.4_29.7_8.9": 61.4 + 29.7 + 8.9}
out["data_share_arithmetic"] = sh
q = {"2024Q1": (69.5, 17.3, 13.1), "2024Q2": (54.3, 33.3, 12.4), "2024Q3": (60.1, 35.0, 4.9),
     "2024Q4": (70.1, 27.8, 2.1), "2025Q1": (67.7, 23.1, 9.2)}
out["fig3_row_sums"] = {k: round(sum(v), 1) for k, v in q.items()}
# 5.9% -> 19.4% (변형 1개 -> 3개)
out["variants_prompt_share_ratio"] = 19.4 / 5.9

# ---- 3) 퇴출 복원
# 입력: 총 243, 그림 19(공식/조용한 %), 그림 13(합계 %), 본문 64%, 205, 공개 모델 수 83(OW)·41(OS)
tol = 0.06
sols = []
for n_p, n_w, n_o in product(range(100, 150), range(70, 90), range(35, 47)):
    if n_p + n_w + n_o != 243:
        continue
    for off_p, sil_p in product(range(0, n_p + 1), repeat=2) if False else []:
        pass
    # 공식/조용한 개수 후보: 퍼센트에서 역산
    def cands(n, pct):
        return [k for k in range(n + 1) if abs(100 * k / n - pct) <= 0.06]
    for off_p in cands(n_p, 30.0):
        for sil_p in cands(n_p, 50.0):
            for off_w in cands(n_w, 2.4):
                for sil_w in cands(n_w, 86.6):
                    for sil_o in cands(n_o, 87.8):
                        silent = sil_p + sil_w + sil_o
                        total = silent + off_p + off_w
                        if total != 205:
                            continue
                        share_open = (sil_w + sil_o) / silent * 100
                        if abs(share_open - 64) <= 0.5:
                            sols.append({"n_prop": n_p, "n_ow": n_w, "n_os": n_o, "off_prop": off_p, "sil_prop": sil_p,
                                         "off_ow": off_w, "sil_ow": sil_w, "sil_os": sil_o, "silent_total": silent,
                                         "official_total": off_p + off_w, "open_share_of_silent": share_open})
out["deprecation_reconstruction_solutions"] = sols
if sols:
    s = sols[0]
    dep_p = s["off_prop"] + s["sil_prop"]
    dep_w = s["off_ow"] + s["sil_ow"]
    dep_o = s["sil_os"]
    out["deprecation_rates_from_solution"] = {
        "prop": 100 * dep_p / s["n_prop"], "ow": 100 * dep_w / s["n_ow"], "os": 100 * dep_o / s["n_os"]}
    open_dep, open_n = dep_w + dep_o, s["n_ow"] + s["n_os"]
    tab2 = [[dep_p, s["n_prop"] - dep_p], [open_dep, open_n - open_dep]]
    o, pv = stats.fisher_exact(tab2)
    out["total_inactive_prop_vs_open"] = {"table": tab2, "rate_prop": 100 * dep_p / s["n_prop"],
                                           "rate_open": 100 * open_dep / open_n, "odds_ratio": o, "p_fisher": pv,
                                           "wilson_prop": wilson(dep_p, s["n_prop"]), "wilson_open": wilson(open_dep, open_n)}
    sil_open = s["sil_ow"] + s["sil_os"]
    tab3 = [[s["sil_prop"], s["n_prop"] - s["sil_prop"]], [sil_open, open_n - sil_open]]
    o3, p3 = stats.fisher_exact(tab3)
    out["silent_only_prop_vs_open"] = {"table": tab3, "rate_prop": 100 * s["sil_prop"] / s["n_prop"],
                                        "rate_open": 100 * sil_open / open_n, "p_fisher": p3}
    # 논문 쪽 수 '205 조용히 퇴출'이 합계(공식+조용)인지: 205 = silent + official
    out["claim_205_silent_vs_reconstructed"] = {"paper_silent_claim": 205, "reconstructed_silent": s["silent_total"],
                                                  "reconstructed_official_in_243": s["official_total"],
                                                  "paper_official_claim": 47}
# 그림 13의 열린 쪽 값이 그림 19 합과 뒤바뀜
out["fig13_vs_fig19_labels"] = {"fig13": {"ow": 87.8, "os": 89.0}, "fig19_sum": {"ow": 2.4 + 86.6, "os": 87.8}}

# ---- 4) ArenaHard 미세조정
w = {"0": 23.5, "30": 42.7, "70": 49.9}
n = 500
res = {"relative_gain_30_pct": 100 * (w["30"] / w["0"] - 1), "relative_gain_70_pct": 100 * (w["70"] / w["0"] - 1),
       "abs_gain_30_pp": w["30"] - w["0"], "abs_gain_70_pp": w["70"] - w["0"]}
for k, v in w.items():
    lo, hi = wilson(round(v / 100 * n), n)
    res[f"wilson95_{k}"] = [round(100 * lo, 1), round(100 * hi, 1)]
# 30 -> 70 차이: 짝 정보 없음 -> 독립 가정(보수적 상한 p)
p1, p2 = w["30"] / 100, w["70"] / 100
z = (p2 - p1) / math.sqrt(p1 * (1 - p1) / n + p2 * (1 - p2) / n)
res["diff_30_vs_70_z_unpaired"] = z
res["diff_30_vs_70_p_unpaired"] = 2 * stats.norm.sf(z)
p0 = w["0"] / 100
z0 = (p1 - p0) / math.sqrt(p0 * (1 - p0) / n + p1 * (1 - p1) / n)
res["diff_0_vs_30_z_unpaired"] = z0
# MMLU: 표본 수 14,042(공개 시험 문항 수, 논문에는 없음) 가정
nm = 14042
m = {"0": 66.5, "30": 64.4, "70": 65.9}
res["mmlu_assumed_n"] = nm
res["mmlu_se_pp"] = 100 * math.sqrt(0.66 * 0.34 / nm)
res["mmlu_diff_0_vs_30_z_unpaired"] = (m["30"] - m["0"]) / (100 * math.sqrt(2 * 0.66 * 0.34 / nm))
res["mmlu_diff_0_vs_70_z_unpaired"] = (m["70"] - m["0"]) / (100 * math.sqrt(2 * 0.66 * 0.34 / nm))
out["arenahard_finetune"] = res

(HERE / "data_access_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
print(json.dumps({k: out[k] for k in out if k not in ("table5_by_provider",)}, ensure_ascii=False, indent=1, default=float)[:9000])
print({p: (s["rows"], s["max_rate"], s["median_of_model_max_rates"]) for p, s in out["table5_by_provider"].items()})
