"""논문 표 3-7의 정수 정합, 표본 오차, 기준선 비교, SWE-bench Lite 짝지은 비교, 비용 산술을 다시 계산한다.

입력: ../data/lite/*/results.json (SWE-bench/experiments의 Lite 제출 10개, 합계 0.2 MB)
      ../data/oh18/trajs 의 파일 이름 (Lite 300문항 id)
출력: recompute_results.json
실행: python3 -I recompute.py   (numpy, scipy. 부트스트랩 포함 수 초, 메모리 수십 MB)

모델 호출이나 에이전트 실행은 없다.
"""
import json
from math import comb
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, fisher_exact

HERE = Path(__file__).resolve().parent
D = HERE.parent / "data"
RNG = np.random.default_rng(20261205)


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / den
    return [c - h, c + h]


def feasible(pct, n, dec=1):
    """보고 비율(%)을 소수 dec자리 반올림으로 만드는 정수 k 목록."""
    out = []
    for k in range(n + 1):
        v = 100 * k / n
        if abs(round(v + 1e-9, dec) - pct) < 1e-9 or abs(round(v - 1e-9, dec) - pct) < 1e-9:
            out.append(k)
    return out


def holm(ps):
    idx = sorted(range(len(ps)), key=lambda i: ps[i])
    m = len(ps)
    adj = [None] * m
    run = 0.0
    for r, i in enumerate(idx):
        run = max(run, (m - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj


# ---------------------------------------------------------------- 1) 표 행의 정수 정합
# (표, 벤치마크, n, 행 이름, 보고 %, 비용 또는 None, 종류)  종류: OH = OpenHands 행, BASE = 다른 보고에서 가져온 기준선
ROWS = [
    # 표 4 소프트웨어
    ("T4", "SWE-bench Lite", 300, "SWE-Agent gpt-4-1106", 18.0, 1.67, "BASE"),
    ("T4", "SWE-bench Lite", 300, "AutoCodeRover gpt-4-0125", 19.0, None, "BASE"),
    ("T4", "SWE-bench Lite", 300, "Aider gpt-4o & claude-3-opus", 26.3, None, "BASE"),
    ("T4", "SWE-bench Lite", 300, "OH CodeAct v1.8 gpt-4o-mini", 7.0, 0.01, "OH"),
    ("T4", "SWE-bench Lite", 300, "OH CodeAct v1.8 gpt-4o", 22.0, 1.72, "OH"),
    ("T4", "SWE-bench Lite", 300, "OH CodeAct v1.8 claude-3.5-sonnet", 26.0, 1.10, "OH"),
    ("T3", "SWE-bench Lite", 300, "OH CodeAct v1.8 gpt-4o-mini (표 3)", 6.3, None, "OH"),
    ("T3", "SWE-bench Lite", 300, "Moatless claude-3.5-sonnet", 26.7, None, "BASE"),
    ("T3", "SWE-bench Lite", 300, "Agentless gpt-4o", 27.3, None, "BASE"),
    ("T4", "HumanEvalFix", 164, "SWE-agent 1-shot gpt-4-turbo", 87.7, None, "BASE"),
    ("T4", "HumanEvalFix", 164, "OH CodeAct v1.5 gpt-3.5", 20.1, 0.11, "OH"),
    ("T4", "HumanEvalFix", 164, "OH CodeAct v1.5 gpt-4o", 79.3, 0.14, "OH"),
    ("T4", "BIRD", 300, "OH v1.5 gpt-4-1106", 42.7, 0.19, "OH"),
    ("T4", "BIRD", 300, "OH v1.5 gpt-4o", 47.3, 0.11, "OH"),
    ("T4", "ML-Bench", 68, "SWE-Agent gpt-4-1106", 42.6, 1.91, "BASE"),
    ("T4", "ML-Bench", 68, "Aider gpt-4o", 64.4, None, "BASE"),
    ("T4", "ML-Bench", 68, "OH v1.5 gpt-4o", 76.5, 0.25, "OH"),
    ("T4", "ML-Bench", 68, "OH v1.5 gpt-4-1106", 58.8, 1.22, "OH"),
    ("T4", "ML-Bench", 68, "OH v1.5 gpt-3.5-16k", 13.2, 0.12, "OH"),
    ("T4", "ML-Bench", 68, "prompting+BM25 gpt-4o", 26.2, None, "BASE"),
    ("T4", "BioCoder (Python)", 157, "OH v1.5 gpt-4o", 27.5, 0.13, "OH"),
    ("T4", "BioCoder (Python)", 157, "prompting gpt-4-1106", 12.7, None, "BASE"),
    ("T4", "Gorilla APIBench", 1775, "OH v1.5 gpt-4o", 36.4, 0.04, "OH"),
    ("T4", "Gorilla APIBench", 1775, "OH v1.5 gpt-3.5-0125", 21.6, 0.002, "OH"),
    ("T4", "ToolQA (easy)", 800, "OH v1.5 gpt-4o", 47.2, 0.91, "OH"),
    ("T4", "ToolQA (easy)", 800, "OH v1.5 gpt-3.5-0125", 2.3, 0.03, "OH"),
    # 표 5 웹
    ("T5", "WebArena", 812, "WebArena Agent gpt-4-turbo", 14.4, None, "BASE"),
    ("T5", "WebArena", 812, "Auto Eval & Refine GPT-4+Reflexion", 20.2, None, "BASE"),
    ("T5", "WebArena", 812, "AutoWebGLM 7B", 18.2, None, "BASE"),
    ("T5", "WebArena", 812, "OH BrowsingAgent gpt-4o-mini", 8.5, 0.01, "OH"),
    ("T5", "WebArena", 812, "OH BrowsingAgent gpt-4o", 14.8, 0.15, "OH"),
    ("T5", "WebArena", 812, "OH BrowsingAgent claude-3.5", 15.5, 0.10, "OH"),
    ("T5", "WebArena", 812, "OH CodeAct->Browsing gpt-4o-mini", 8.3, None, "OH"),
    ("T5", "WebArena", 812, "OH CodeAct->Browsing gpt-4o", 14.5, None, "OH"),
    ("T5", "WebArena", 812, "OH CodeAct->Browsing claude-3.5", 15.3, None, "OH"),
    ("T5", "MiniWoB++", 125, "CC-NET (RL+BC)", 91.1, None, "BASE"),
    ("T5", "MiniWoB++", 125, "OH BrowsingAgent gpt-4o", 40.8, 0.05, "OH"),
    ("T5", "MiniWoB++", 125, "OH BrowsingAgent gpt-3.5", 27.2, 0.01, "OH"),
    ("T5", "MiniWoB++", 125, "OH CodeAct->Browsing gpt-4o", 39.8, None, "OH"),
    # 표 6 기타
    ("T6", "GAIA L1 val", 53, "AutoGPT gpt-4-turbo", 13.2, None, "BASE"),
    ("T6", "GAIA L1 val", 53, "OH GPTSwarm gpt-4-0125", 30.2, 0.110, "OH"),
    ("T6", "GAIA L1 val", 53, "OH GPTSwarm gpt-4o", 32.1, 0.050, "OH"),
    ("T6", "GPQA diamond", 198, "GPT-4 few-shot CoT", 38.8, None, "BASE"),
    ("T6", "GPQA diamond", 198, "OH CodeAct v1.8 claude-3.5", 52.0, 0.065, "OH"),
    ("T7", "GPQA diamond", 198, "OH CodeAct v1.5 gpt-4o", 53.1, 0.054, "OH"),
    ("T7", "GPQA diamond", 198, "OH CodeAct v1.5 gpt-4-turbo", 51.8, 0.501, "OH"),
    ("T7", "GPQA diamond", 198, "OH CodeAct v1.5 gpt-3.5", 27.9, 0.012, "OH"),
    ("T6", "AgentBench OS", 144, "AgentBench baseline gpt-4", 42.4, None, "BASE"),
    ("T6", "AgentBench OS", 144, "OH v1.5 gpt-4o", 57.6, 0.085, "OH"),
    ("T6", "AgentBench OS", 144, "OH v1.5 gpt-3.5-0125", 11.8, 0.006, "OH"),
    ("T6", "MINT math", 225, "MINT baseline gpt-4-0613", 65.8, None, "BASE"),
    ("T6", "MINT math", 225, "OH v1.5 gpt-4o", 77.3, 0.070, "OH"),
    ("T6", "MINT code", 136, "MINT baseline gpt-4-0613", 59.6, None, "BASE"),
    ("T6", "MINT code", 136, "OH v1.5 gpt-4o", 50.0, 0.087, "OH"),
    ("T6", "ProofWriter", 600, "Logic-LM gpt4+solver", 79.6, None, "BASE"),
    ("T6", "ProofWriter", 600, "OH v1.5 gpt-4o", 78.8, None, "OH"),
    ("T6", "Entity Deduction Arena", 200, "zero-shot gpt-4-0314", 40.0, None, "BASE"),
    ("T6", "Entity Deduction Arena", 200, "OH v1.5 gpt-4o", 38.0, None, "OH"),
    ("T6", "Entity Deduction Arena", 200, "zero-shot gpt-3.5-0613", 27.0, None, "BASE"),
    ("T6", "Entity Deduction Arena", 200, "OH v1.5 gpt-3.5-16k", 24.0, None, "OH"),
]
table_rows = []
for tab, bench, n, name, pct, cost, kind in ROWS:
    ks = feasible(pct, n)
    row = dict(table=tab, bench=bench, n=n, name=name, pct=pct, cost=cost, kind=kind, feasible_k=ks[:3], integer_ok=bool(ks))
    if True:
        k = ks[0] if ks else int(round(pct * n / 100))  # 정수로 안 맞으면 가장 가까운 정수로 근사
        row["k"] = k
        row["wilson95"] = [round(100 * x, 1) for x in wilson(k, n)]
        row["halfwidth_pp"] = round(50 * (wilson(k, n)[1] - wilson(k, n)[0]), 1)
    table_rows.append(row)
non_int = [r for r in table_rows if not r["integer_ok"]]

# ---------------------------------------------------------------- 2) 기준선 대비 차이(비짝지음 근사, Fisher) + Holm
# OH 최고 행 대 같은 벤치마크의 가장 높은 기준선 행. 기준선 값은 다른 저자가 다른 조건에서 낸 것이라 짝지음이 없다.
BENCH_PAIRS = [
    ("SWE-bench Lite", "OH CodeAct v1.8 claude-3.5-sonnet", "Agentless gpt-4o"),
    ("HumanEvalFix", "OH CodeAct v1.5 gpt-4o", "SWE-agent 1-shot gpt-4-turbo"),
    ("ML-Bench", "OH v1.5 gpt-4o", "Aider gpt-4o"),
    ("WebArena", "OH BrowsingAgent claude-3.5", "Auto Eval & Refine GPT-4+Reflexion"),
    ("MiniWoB++", "OH BrowsingAgent gpt-4o", "CC-NET (RL+BC)"),
    ("GAIA L1 val", "OH GPTSwarm gpt-4o", "AutoGPT gpt-4-turbo"),
    ("GPQA diamond", "OH CodeAct v1.5 gpt-4o", "GPT-4 few-shot CoT"),
    ("AgentBench OS", "OH v1.5 gpt-4o", "AgentBench baseline gpt-4"),
    ("MINT math", "OH v1.5 gpt-4o", "MINT baseline gpt-4-0613"),
    ("MINT code", "OH v1.5 gpt-4o", "MINT baseline gpt-4-0613"),
    ("ProofWriter", "OH v1.5 gpt-4o", "Logic-LM gpt4+solver"),
    ("Entity Deduction Arena", "OH v1.5 gpt-4o", "zero-shot gpt-4-0314"),
]
byk = {(r["bench"], r["name"]): r for r in table_rows}
# 표 3의 Agentless/Moatless 행은 bench 이름이 같다
cmp_rows = []
for bench, oh, base in BENCH_PAIRS:
    a, b = byk[(bench, oh)], byk[(bench, base)]
    n = a["n"]
    ka, kb = a["k"], b["k"]
    p = fisher_exact([[ka, n - ka], [kb, n - kb]])[1]
    diff = 100 * (ka - kb) / n
    # 차이의 Wald 95% 구간(비짝지음)
    se = 100 * (ka / n * (1 - ka / n) / n + kb / n * (1 - kb / n) / n) ** 0.5
    cmp_rows.append(dict(bench=bench, oh=oh, base=base, n=n, oh_pct=a["pct"], base_pct=b["pct"], diff_pp=round(diff, 1), ci95_pp=[round(diff - 1.96 * se, 1), round(diff + 1.96 * se, 1)], p=float(p)))
adj = holm([c["p"] for c in cmp_rows])
for c, q in zip(cmp_rows, adj):
    c["p_holm"] = q
    c["verdict"] = "OH 높음(유의)" if (q < 0.05 and c["diff_pp"] > 0) else ("OH 낮음(유의)" if (q < 0.05 and c["diff_pp"] < 0) else "표본 오차 안")
# 최소 검출 차이(MDE): 두 비율이 p=0.3 근처일 때 80% 검정력, 5% 양측, 같은 n
from scipy.stats import norm
def mde(n, p=0.3):
    z = norm.ppf(0.975) + norm.ppf(0.8)
    return 100 * z * (2 * p * (1 - p) / n) ** 0.5
mde_rows = {str(n): round(mde(n), 1) for n in (53, 68, 125, 136, 144, 164, 198, 225, 300, 600, 800, 812, 1775)}

# ---------------------------------------------------------------- 3) SWE-bench Lite 짝지은 비교
ids = sorted(p.stem for p in (D / "oh18" / "trajs").glob("*.traj"))
assert len(ids) == 300
subs = {}
for p in sorted((D / "lite").glob("*/results.json")):
    subs[p.parent.name] = set(json.loads(p.read_text())["resolved"])
    assert subs[p.parent.name] <= set(ids), p.parent.name
OH = "20240725_opendevin_codeact_v1.8_claude35sonnet"
LABEL = {
    "20240725_opendevin_codeact_v1.8_claude35sonnet": "OpenHands CodeAct v1.8 (sonnet)",
    "20240620_sweagent_claude3.5sonnet": "SWE-agent + claude-3.5-sonnet (같은 모델)",
    "20240623_moatless_claude35sonnet": "Moatless + claude-3.5-sonnet (같은 모델)",
    "20240630_agentless_gpt4o": "Agentless gpt-4o",
    "20240523_aider": "Aider gpt-4o & opus",
    "20240530_autocoderover-v20240408": "AutoCodeRover (gpt-4)",
    "20240402_sweagent_gpt4": "SWE-agent gpt-4-1106",
    "20240728_sweagent_gpt4o": "SWE-agent gpt-4o",
    "20240617_moatless_gpt4o": "Moatless gpt-4o",
    "20241025_OpenHands-CodeAct-2.1-sonnet-20241022": "OpenHands CodeAct 2.1 (sonnet-20241022)",
}
Xoh = np.array([i in subs[OH] for i in ids])
paired = []
for name, S in subs.items():
    if name == OH:
        continue
    X = np.array([i in S for i in ids])
    b = int((Xoh & ~X).sum())  # OH만 해결
    c = int((~Xoh & X).sum())  # 상대만 해결
    p = float(binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0
    d = Xoh.astype(float) - X.astype(float)
    boots = [d[RNG.integers(0, 300, 300)].mean() for _ in range(4000)]
    paired.append(dict(sub=name, label=LABEL[name], their_resolved=int(X.sum()), oh_resolved=int(Xoh.sum()), both=int((Xoh & X).sum()), oh_only=b, other_only=c, neither=int((~Xoh & ~X).sum()), diff_pp=round(100 * d.mean(), 2), boot_ci95_pp=[round(100 * float(np.percentile(boots, 2.5)), 1), round(100 * float(np.percentile(boots, 97.5)), 1)], p_mcnemar_exact=p, jaccard_of_solved=round(float((Xoh & X).sum() / (Xoh | X).sum()), 3)))
# Holm은 OH v1.8 대 같은 시기 8개(2.1 제외)
pool = [r for r in paired if "2.1" not in r["label"]]
adj = holm([r["p_mcnemar_exact"] for r in pool])
for r, q in zip(pool, adj):
    r["p_holm"] = q
    r["verdict"] = "OH 많음(유의)" if (q < 0.05 and r["diff_pp"] > 0) else ("OH 적음(유의)" if (q < 0.05 and r["diff_pp"] < 0) else "구분 안 됨")
for r in paired:
    r.setdefault("p_holm", None)
    r.setdefault("verdict", "(참고, 4개월 뒤 제출)")

# 해결 목록의 합집합, 모든 제출이 푼 문항
core = set(ids)
union = set()
for n, S in subs.items():
    if "2.1" in n:
        continue
    union |= S
    core &= S
pool_names = [n for n in subs if "2.1" not in n]
solved_by_count = {}
for i in ids:
    solved_by_count[i] = sum(i in subs[n] for n in pool_names)
hist = {}
for v in solved_by_count.values():
    hist[v] = hist.get(v, 0) + 1

# 논문 표 4(78개, 26.0%)와 제출 목록(80개)의 차이
paper_vs_submission = {
    "paper_table4_pct": 26.0,
    "paper_table4_k": 78,
    "submission_k": len(subs[OH]),
    "submission_pct": round(100 * len(subs[OH]) / 300, 2),
    "feasible_k_for_26.0": feasible(26.0, 300),
    "moatless_pct_in_table3": 26.7,
    "moatless_k": len(subs["20240623_moatless_claude35sonnet"]),
}

# 비용 산술
cost = {
    "footnote2_2294x3": 2294 * 3,
    "footnote2_claimed_k": 6900,
    "footnote4_claimed_usd": 600,
    "lite_gpt4o_300x1.72": round(300 * 1.72, 1),
    "lite_sonnet_300x1.10": round(300 * 1.10, 1),
    "lite_mini_300x0.01": 3.0,
    "full_2294_at_sonnet_1.10": round(2294 * 1.10),
    "full_2294_at_gpt4o_1.72": round(2294 * 1.72),
    "usd_per_resolved": {
        "sonnet (표 4: 1.10/0.26)": round(1.10 / 0.26, 2),
        "gpt-4o (1.72/0.22)": round(1.72 / 0.22, 2),
        "gpt-4o-mini (0.01/0.07)": round(0.01 / 0.07, 2),
        "SWE-agent gpt-4 (1.67/0.18)": round(1.67 / 0.18, 2),
    },
    "mini_share_of_gpt4o_cost_pct": round(100 * 0.01 / 1.72, 2),
    "mini_share_of_sonnet_cost_pct": round(100 * 0.01 / 1.10, 2),
}

out = dict(
    table_rows=table_rows,
    non_integer_rows=[(r["table"], r["bench"], r["name"], r["pct"], r["n"]) for r in non_int],
    n_rows=len(table_rows),
    oh_rows=sum(r["kind"] == "OH" for r in table_rows),
    oh_non_integer=sum((not r["integer_ok"]) and r["kind"] == "OH" for r in table_rows),
    baseline_comparisons=cmp_rows,
    mde_pp_p03_80power=mde_rows,
    lite_paired=paired,
    lite_solved_count_hist=hist,
    lite_union_pre_oh21=len(union),
    lite_core_all_solved=sorted(core),
    paper_vs_submission=paper_vs_submission,
    cost=cost,
)
(HERE / "recompute_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
print("rows", len(table_rows), "non-integer", len(non_int))
for r in non_int:
    print("  non-int:", r["table"], r["bench"], r["name"], r["pct"], r["n"])
for c in cmp_rows:
    print(c["bench"], c["oh_pct"], c["base_pct"], c["diff_pp"], c["ci95_pp"], round(c["p"], 4), round(c["p_holm"], 4), c["verdict"])
for r in paired:
    print(r["label"], r["their_resolved"], r["oh_only"], r["other_only"], r["diff_pp"], r["boot_ci95_pp"], round(r["p_mcnemar_exact"], 4), r["p_holm"] and round(r["p_holm"], 4), r["verdict"])
print(hist, len(union), len(core))
print(paper_vs_submission)
