"""Agentless 논문(arXiv:2407.01489 v2)의 표 1-6 정수 정합, 공개 제출 결과로 짝지은 비교, Lite-S 재계산, 비용 산술을 다시 계산한다.

입력(모두 data/, gitignore):
  data/swebench_lite_classifications.csv   저자 공개 문항별 분류(300행)
  data/lite/<제출>/results.json            SWE-bench/experiments의 Lite 제출 해결 목록
  data/verified/<제출>/results.json        같은 저장소의 Verified 제출 해결 목록
출력: recompute_results.json
실행: python3 -I recompute.py   (numpy, scipy. 부트스트랩 포함 수 초, 메모리 수십 MB)

모델 호출이나 에이전트 실행은 없다.
"""
import csv
import json
from math import comb
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, fisher_exact, wilcoxon, spearmanr, kendalltau

HERE = Path(__file__).resolve().parent
D = HERE.parent / "data"
RNG = np.random.default_rng(20261205)
csv.field_size_limit(10**9)


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / den
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


def holm(ps):
    idx = sorted(range(len(ps)), key=lambda i: ps[i])
    m = len(ps)
    adj = [None] * m
    run = 0.0
    for r, i in enumerate(idx):
        run = max(run, (m - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def feasible(pct, n, dec=2):
    out = []
    for k in range(n + 1):
        if abs(round(100 * k / n + 1e-9, dec) - pct) < 1e-9 or abs(round(100 * k / n - 1e-9, dec) - pct) < 1e-9:
            out.append(k)
    return out


def mcnemar(a_only, b_only):
    n = a_only + b_only
    return float(binomtest(a_only, n, 0.5).pvalue) if n else 1.0


# ------------------------------------------------------------------ 데이터
rows = list(csv.DictReader(open(D / "swebench_lite_classifications.csv")))
IDS = sorted(r["instance_id"] for r in rows)
assert len(IDS) == 300 and len(set(IDS)) == 300
CLS = {r["instance_id"]: r for r in rows}
S_IDS = [i for i in IDS if CLS[i]["description quality"] != "Not enough info" and CLS[i]["solution in description"] not in ("Misleading", "Exact patch")]
REM_IDS = [i for i in IDS if i not in set(S_IDS)]
IDX = {i: k for k, i in enumerate(IDS)}
MASK_S = np.array([i in set(S_IDS) for i in IDS])


def load(split, folder):
    r = json.loads((D / split / folder / "results.json").read_text())
    res = set(r["resolved"])
    return res


# (표 이름, LLM 열, Lite 논문 표기 해결 수, Lite-S 논문 표기, 논문 순위 Lite, 순위 Lite-S, 제출 폴더 또는 None, 모델 군)
T5 = [
    ("CodeStory Aide", "GPT-4o+Claude 3.5 S", 129, 114, "1", "1", "20240702_codestory_aide_mixed", "mixed"),
    ("Bytedance MarsCode", "NA", 118, 106, "2", "2", "20240912_marscode-agent-dev", "NA"),
    ("Honeycomb", "NA", 115, 98, "3", "3", "20240820_honeycomb", "NA"),
    ("MentatBot", "GPT-4o", 114, 96, "4", "4", "20240627_abanteai_mentatbot_gpt4o", "gpt4o"),
    ("Gru", "NA", 107, 94, "5", "5", "20240811_gru", "NA"),
    ("Isoform", "NA", 105, 91, "6", "6", "20240829_Isoform", "NA"),
    ("SuperCoder2.0", "NA", 102, 87, "7", "7", "20240806_SuperCoder2.0", "NA"),
    ("Alibaba Lingma Agent", "GPT-4o+Claude 3.5 S", 99, 86, "8", "8", "20240622_Lingma_Agent", "mixed"),
    ("Factory Code Droid", "NA", 94, 82, "10", "10", "20240617_factory_code_droid", "NA"),
    ("Amazon Q Developer-v2", "NA", 89, 76, "12*", "13", "20240721_amazon-q-developer-agent-20240719-dev", "NA"),
    ("CodeR", "GPT-4", 85, 71, "14", "14*", "20240604_CodeR", "gpt4"),
    ("MASAI", "NA", 84, 70, "15", "16", "20240612_MASAI_gpt4o", "NA"),
    ("SIMA", "GPT-4o", 83, 71, "16", "14*", "20240706_sima_gpt4o", "gpt4o"),
    ("IBM Research Agent-101", "NA", 80, 66, "17*", "18*", "20240612_IBM_Research_Agent101", "NA"),
    ("OpenCSG StarShip", "GPT-4", 71, 56, "22", "23*", "20240524_opencsg_starship_gpt4", "gpt4"),
    ("Amazon Q Developer", "NA", 61, 51, "26", "25*", "20240509_amazon-q-developer-agent-20240430-dev", "NA"),
    ("RepoUnderstander", "GPT-4", 64, 51, "25", "25*", None, "gpt4"),
    ("AutoCodeRover-v2", "GPT-4o", 92, 79, "11", "11", "20240621_autocoderover-v20240620", "gpt4o"),
    ("RepoGraph", "GPT-4o", 89, 77, "12*", "12", "20240808_RepoGraph_gpt4o", "gpt4o"),
    ("Moatless claude-3.5", "Claude 3.5 S", 80, 67, "17*", "17", "20240623_moatless_claude35sonnet", "claude"),
    ("Moatless gpt-4o", "GPT-4o", 74, 62, "21", "21", "20240617_moatless_gpt4o", "gpt4o"),
    ("OpenDevin CodeAct v1.8", "Claude 3.5 S", 80, 65, "17*", "20", "20240725_opendevin_codeact_v1.8_claude35sonnet", "claude"),
    ("Aider", "GPT-4o+Claude 3.5 S", 79, 66, "20", "18*", "20240523_aider", "mixed"),
    ("SWE-agent claude-3.5", "Claude 3.5 S", 69, 58, "23", "22", "20240620_sweagent_claude3.5sonnet", "claude"),
    ("SWE-agent gpt-4o", "GPT-4o", 55, 45, "28", "27*", "20240728_sweagent_gpt4o", "gpt4o"),
    ("SWE-agent gpt-4", "GPT-4", 54, 42, "29", "29", "20240402_sweagent_gpt4", "gpt4"),
    ("AppMap Navie", "GPT-4o", 65, 56, "24", "23*", "20240615_appmap-navie_gpt4o", "gpt4o"),
    ("AutoCodeRover", "GPT-4", 57, 45, "27", "27*", "20240530_autocoderover-v20240408", "gpt4"),
    ("RAG claude-3-opus", "Claude 3 Opus", 13, 10, "30", "30", "20240402_rag_claude3opus", "claude"),
    ("RAG gpt-4", "GPT-4", 8, 5, "32", "32", "20240402_rag_gpt4", "gpt4"),
    ("RAG claude-2", "Claude-2", 9, 6, "31", "31", "20231010_rag_claude2", "claude"),
    ("RAG gpt-3.5", "GPT-3.5", 1, 0, "33", "33", "20231010_rag_gpt35", "gpt35"),
    ("Agentless (논문 v2, 1.5)", "GPT-4o", 96, 84, "9", "9", "20241028_agentless-1.5_gpt4o", "gpt4o"),
]
# 표 1의 비용(달러/문항), 표에 비용이 있는 행만
T1_COST = {
    "SpecRover": (31.00, 0.65, "GPT-4o+Claude 3.5 S"),
    "CodeR": (28.33, 3.34, "GPT-4"),
    "SIMA": (27.67, 0.82, "GPT-4o"),
    "Moatless claude-3.5": (26.67, 0.17, "Claude 3.5 S"),
    "Moatless gpt-4o": (24.67, 0.14, "GPT-4o"),
    "OpenDevin CodeAct v1.8": (26.67, 1.14, "Claude 3.5 S"),
    "SWE-agent claude-3.5": (23.00, 1.62, "Claude 3.5 S"),
    "SWE-agent gpt-4o": (18.33, 2.53, "GPT-4o"),
    "SWE-agent gpt-4": (18.00, 2.51, "GPT-4"),
    "AutoCodeRover": (19.00, 0.45, "GPT-4"),
    "RAG claude-3-opus": (4.33, 0.25, "Claude 3 Opus"),
    "RAG gpt-4": (2.67, 0.13, "GPT-4"),
    "Agentless (논문 v2, 1.5)": (32.00, 0.70, "GPT-4o"),
}

SUB = {}
for t in T5:
    if t[6]:
        SUB[t[0]] = load("lite", t[6])
        assert SUB[t[0]] <= set(IDS), t[0]
A15 = "Agentless (논문 v2, 1.5)"
A10 = load("lite", "20240630_agentless_gpt4o")  # 논문 v1과 리더보드의 v1.0 제출
assert A10 <= set(IDS)
vec = lambda S: np.array([i in S for i in IDS])
V = {k: vec(S) for k, S in SUB.items()}
V10 = vec(A10)

# ------------------------------------------------------------------ 1) 표 1·5 정수와 퍼센트, 순위 재계산
tab = []
for name, llm, k_l, k_s, rl, rs, folder, fam in T5:
    pct_l = round(100 * k_l / 300, 2)
    pct_s = round(100 * k_s / 249, 2)
    row = dict(name=name, llm=llm, lite_k=k_l, lite_s_k=k_s, lite_pct=pct_l, lite_s_pct=pct_s, rank_lite_paper=rl, rank_s_paper=rs, folder=folder, family=fam)
    if folder:
        row["submission_lite_k"] = int(V[name].sum())
        row["submission_lite_s_k"] = int((V[name] & MASK_S).sum())
        row["lite_match"] = row["submission_lite_k"] == k_l
        row["lite_s_match"] = row["submission_lite_s_k"] == k_s
    tab.append(row)


def ranks(counts):
    order = sorted(counts, reverse=True)
    out = []
    for c in counts:
        r = 1 + sum(1 for x in counts if x > c)
        tie = sum(1 for x in counts if x == c) > 1
        out.append(f"{r}*" if tie else str(r))
    return out


rl = ranks([t["lite_k"] for t in tab])
rs = ranks([t["lite_s_k"] for t in tab])
for t, a, b in zip(tab, rl, rs):
    t["rank_lite_recomputed"], t["rank_s_recomputed"] = a, b
    t["rank_lite_ok"], t["rank_s_ok"] = (a == t["rank_lite_paper"]), (b == t["rank_s_paper"])

# 표 5의 퍼센트 표기 재계산(보고 문자열은 논문 표 5와 같은 값)
PAPER_PCT = {  # (이름) -> (Lite %, Lite-S %)
    "CodeStory Aide": (43.00, 45.78), "Bytedance MarsCode": (39.33, 42.57), "Honeycomb": (38.33, 39.36), "MentatBot": (38.00, 38.55),
    "Gru": (35.67, 37.75), "Isoform": (35.00, 36.55), "SuperCoder2.0": (34.00, 34.94), "Alibaba Lingma Agent": (33.00, 34.54),
    "Factory Code Droid": (31.33, 32.93), "Amazon Q Developer-v2": (29.67, 30.52), "CodeR": (28.33, 28.51), "MASAI": (28.00, 28.11),
    "SIMA": (27.67, 28.51), "IBM Research Agent-101": (26.67, 26.51), "OpenCSG StarShip": (23.67, 22.49), "Amazon Q Developer": (20.33, 20.48),
    "RepoUnderstander": (21.33, 20.48), "AutoCodeRover-v2": (30.67, 31.73), "RepoGraph": (29.67, 30.92), "Moatless claude-3.5": (26.67, 26.91),
    "Moatless gpt-4o": (24.67, 24.90), "OpenDevin CodeAct v1.8": (26.67, 26.10), "Aider": (26.33, 26.51), "SWE-agent claude-3.5": (23.00, 23.29),
    "SWE-agent gpt-4o": (18.33, 18.07), "SWE-agent gpt-4": (18.00, 16.87), "AppMap Navie": (21.67, 22.49), "AutoCodeRover": (19.00, 18.07),
    "RAG claude-3-opus": (4.33, 4.02), "RAG gpt-4": (2.67, 2.01), "RAG claude-2": (3.00, 2.41), "RAG gpt-3.5": (0.33, 0.00), A15: (32.00, 33.73),
}
pct_bad = []
for t in tab:
    pl, ps = PAPER_PCT[t["name"]]
    if abs(pl - t["lite_pct"]) > 0.0051:
        pct_bad.append((t["name"], "Lite", pl, t["lite_pct"]))
    if abs(ps - t["lite_s_pct"]) > 0.0051:
        pct_bad.append((t["name"], "Lite-S", ps, t["lite_s_pct"]))

# 제출 결과와 표 1/5 수치 불일치
mismatch = [(t["name"], t["lite_k"], t["submission_lite_k"], t["lite_s_k"], t["submission_lite_s_k"]) for t in tab if t.get("folder") and not (t["lite_match"] and t["lite_s_match"])]
n_with_data = sum(1 for t in tab if t["folder"])

# Lite와 Lite-S 순위의 일치(순위 상관). 같은 순위는 평균 순위로 처리
sp_rho = spearmanr([t["lite_k"] / 300 for t in tab], [t["lite_s_k"] / 249 for t in tab])
kt = kendalltau([t["lite_k"] / 300 for t in tab], [t["lite_s_k"] / 249 for t in tab])

# ------------------------------------------------------------------ 2) Lite-S 필터가 무엇을 걸렀나
cats = {
    "description_not_enough_info": [i for i in IDS if CLS[i]["description quality"] == "Not enough info"],
    "solution_misleading": [i for i in IDS if CLS[i]["solution in description"] == "Misleading"],
    "solution_exact_patch": [i for i in IDS if CLS[i]["solution in description"] == "Exact patch"],
}
cat_counts = {k: len(v) for k, v in cats.items()}
overlap_total = sum(cat_counts.values()) - len(REM_IDS)
# 논문 그림 8의 분포 재계산(퍼센트)
fig8 = {}
for col in ["description quality", "solution in description", "line location", "function location", "file location"]:
    cnt = {}
    for r in rows:
        cnt[r[col]] = cnt.get(r[col], 0) + 1
    fig8[col] = {k: [v, round(100 * v / 300, 1)] for k, v in sorted(cnt.items(), key=lambda x: -x[1])}

# 제외된 51문항 대 남은 249문항의 시스템별 해결률(문항별 결과로)
rem_mask = ~MASK_S
rem_vs_kept = []
for name in SUB:
    k_rem = int((V[name] & rem_mask).sum())
    k_kept = int((V[name] & MASK_S).sum())
    p = float(fisher_exact([[k_rem, 51 - k_rem], [k_kept, 249 - k_kept]])[1])
    rem_vs_kept.append(dict(name=name, removed_k=k_rem, removed_pct=round(100 * k_rem / 51, 1), kept_k=k_kept, kept_pct=round(100 * k_kept / 249, 1), p_fisher=p))
diffs = [r["removed_pct"] - r["kept_pct"] for r in rem_vs_kept if r["name"] not in ("RAG gpt-3.5",)]
w = wilcoxon(diffs)
n_lower = sum(1 for d in diffs if d < 0)
# 범주별: 모든 시스템(RAG 제외)을 합친 평균 해결률
non_rag = [n for n in SUB if not n.startswith("RAG")]
cat_rates = {}
for cname, ids in cats.items():
    m = np.array([i in set(ids) for i in IDS])
    rates = [float((V[n] & m).sum() / m.sum()) for n in non_rag]
    cat_rates[cname] = dict(n=int(m.sum()), mean_rate_pct=round(100 * float(np.mean(rates)), 1), agentless_pct=round(100 * float((V[A15] & m).sum() / m.sum()), 1), agentless_k=int((V[A15] & m).sum()))
m_all = MASK_S
cat_rates["kept_249"] = dict(n=249, mean_rate_pct=round(100 * float(np.mean([(V[n] & m_all).sum() / 249 for n in non_rag])), 1), agentless_pct=round(100 * float((V[A15] & m_all).sum() / 249), 1), agentless_k=int((V[A15] & m_all).sum()))
# 해결 문항 수가 0인 범주 (아무도 못 푼 문항)
solved_cnt = np.sum([V[n] for n in non_rag], axis=0)
never = [IDS[k] for k in range(300) if solved_cnt[k] == 0]
never_in_removed = [i for i in never if i not in set(S_IDS)]
cat_never = {c: sum(1 for i in ids if i in set(never)) for c, ids in cats.items()}

# ------------------------------------------------------------------ 3) 짝지은 비교 (Lite 300, Lite-S 249)
paired = []
for name in SUB:
    if name == A15:
        continue
    X = V[name]
    a = V[A15]
    row = dict(name=name, family=[t[7] for t in tab if t[0] == name][0] if False else [t["family"] for t in tab if t["name"] == name][0], llm=[t["llm"] for t in tab if t["name"] == name][0])
    for lab, m, n in (("lite", np.ones(300, bool), 300), ("lite_s", MASK_S, 249)):
        aa, xx = a[m], X[m]
        b = int((aa & ~xx).sum())
        c = int((~aa & xx).sum())
        d = aa.astype(float) - xx.astype(float)
        boots = [d[RNG.integers(0, n, n)].mean() for _ in range(3000)]
        row[lab] = dict(n=n, agentless_k=int(aa.sum()), other_k=int(xx.sum()), both=int((aa & xx).sum()), agentless_only=b, other_only=c, discordant=b + c, diff_pp=round(100 * float(d.mean()), 2), boot95_pp=[round(100 * float(np.percentile(boots, 2.5)), 1), round(100 * float(np.percentile(boots, 97.5)), 1)], p_mcnemar=mcnemar(b, c))
    paired.append(row)
fams = {
    "same_model_gpt4o": [r for r in paired if r["family"] == "gpt4o"],
    "all_rivals": paired,
}
for fname, pool in fams.items():
    for lab in ("lite", "lite_s"):
        adj = holm([r[lab]["p_mcnemar"] for r in pool])
        for r, q in zip(pool, adj):
            r[lab][f"p_holm_{fname}"] = q
for r in paired:
    for lab in ("lite", "lite_s"):
        q = r[lab]["p_holm_all_rivals"]
        r[lab]["verdict"] = ("Agentless 많음(유의)" if (q < 0.05 and r[lab]["diff_pp"] > 0) else ("Agentless 적음(유의)" if (q < 0.05 and r[lab]["diff_pp"] < 0) else "구분 안 됨"))
mean_disc = float(np.mean([r["lite"]["discordant"] for r in paired if not r["name"].startswith("RAG")]))
disc_rate = [r["lite"]["discordant"] / 300 for r in paired if not r["name"].startswith("RAG")]

# v1.0 대 v1.5, 그리고 v1.0이 다른 시스템과 어땠는지(openhands 폴더 분석과 맞추기)
a10 = V10
v10_v15 = dict(v10_k=int(a10.sum()), v15_k=int(V[A15].sum()), both=int((a10 & V[A15]).sum()), v10_only=int((a10 & ~V[A15]).sum()), v15_only=int((~a10 & V[A15]).sum()))
v10_v15["p_mcnemar"] = mcnemar(v10_v15["v10_only"], v10_v15["v15_only"])
v10_v15["discordant"] = v10_v15["v10_only"] + v10_v15["v15_only"]
v10_v15["jaccard"] = round(v10_v15["both"] / (v10_v15["both"] + v10_v15["discordant"]), 3)
recon = []
for name in ["OpenDevin CodeAct v1.8", "Moatless claude-3.5", "Aider", "SWE-agent claude-3.5", "AutoCodeRover", "Moatless gpt-4o", "SWE-agent gpt-4o"]:
    X = V[name]
    for lab, a in (("v1.0", a10), ("v1.5", V[A15])):
        b = int((a & ~X).sum())
        c = int((~a & X).sum())
        recon.append(dict(other=name, agentless=lab, agentless_only=b, other_only=c, diff_pp=round(100 * (b - c) / 300, 2), p=mcnemar(b, c)))
# 재검증: openhands 폴더의 같은 제출 파일과 같은가
oh_dir = HERE.parent.parent / "openhands" / "data" / "lite"
same_as_openhands = {}
if oh_dir.exists():
    for p in sorted(oh_dir.glob("*/results.json")):
        q = D / "lite" / p.parent.name / "results.json"
        if q.exists():
            same_as_openhands[p.parent.name] = (set(json.loads(p.read_text())["resolved"]) == set(json.loads(q.read_text())["resolved"]))

# 순위 부트스트랩(데이터가 있는 32개 시스템 + v1.0): Agentless v1.5의 Lite·Lite-S 순위 구간
names = list(SUB.keys())
M = np.array([V[n] for n in names]).astype(int)  # (32, 300)
ai = names.index(A15)
rank_boot = {"lite": [], "lite_s": []}
sidx = np.where(MASK_S)[0]
for _ in range(2000):
    s = RNG.integers(0, 300, 300)
    cnt = M[:, s].sum(1)
    rank_boot["lite"].append(1 + int((cnt > cnt[ai]).sum()))
    s2 = sidx[RNG.integers(0, len(sidx), len(sidx))]
    cnt2 = M[:, s2].sum(1)
    rank_boot["lite_s"].append(1 + int((cnt2 > cnt2[ai]).sum()))
rank_ci = {k: [int(np.percentile(v, 2.5)), int(np.percentile(v, 50)), int(np.percentile(v, 97.5))] for k, v in rank_boot.items()}
# Lite와 Lite-S 사이에서 순위가 뒤집힌 인접 쌍이 유의한 차이인가: 모든 쌍에서 Lite에서의 우열과 Lite-S에서의 우열이 반대인 쌍을 센다
flips = []
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        a_l, b_l = int((V[names[i]]).sum()), int((V[names[j]]).sum())
        a_s, b_s = int((V[names[i]] & MASK_S).sum()), int((V[names[j]] & MASK_S).sum())
        if (a_l - b_l) * (a_s - b_s) < 0:
            xi, xj = V[names[i]], V[names[j]]
            bl = int((xi & ~xj).sum()); cl = int((~xi & xj).sum())
            bs = int((xi & ~xj & MASK_S).sum()); cs = int((~xi & xj & MASK_S).sum())
            flips.append(dict(a=names[i], b=names[j], lite=[a_l, b_l], lite_s=[a_s, b_s], p_lite=mcnemar(bl, cl), p_lite_s=mcnemar(bs, cs)))
n_flips = len(flips)
n_flips_sig = sum(1 for f in flips if f["p_lite"] < 0.05 or f["p_lite_s"] < 0.05)
n_pairs = len(names) * (len(names) - 1) // 2

others_union = set()
for n_, S_ in SUB.items():
    if n_ != A15:
        others_union |= S_
unique_all = sorted(SUB[A15] - others_union)
rag_names = [n_ for n_ in SUB if n_.startswith("RAG")]
OSS_GUESS = ["RepoGraph", "Moatless claude-3.5", "Moatless gpt-4o", "OpenDevin CodeAct v1.8", "Aider", "SWE-agent claude-3.5", "SWE-agent gpt-4o", "SWE-agent gpt-4", "AutoCodeRover", "AppMap Navie"] + rag_names
oss_union = set()
for n_ in OSS_GUESS:
    oss_union |= SUB[n_]
unique_vs_oss_guess = sorted(SUB[A15] - oss_union)
v10_on_lite_s = int((V10 & MASK_S).sum())
v1_vs_v2 = dict(v1=dict(resolved=82, cost=0.34, patches="2 위치 집합 x 21(1+20)=42", lite_s_n=252, lite_s_agentless="71 (28.17%)", ablation="단일 표본 70, +다중 표본·다수결 78, +회귀 테스트 필터 82", oracle="123 (41.0%)", classification_pct=dict(exact_patch=4.3, not_enough_info=9.3, misleading=4.3)),
                v2=dict(resolved=96, cost=0.70, patches="4 위치 집합 x 10(1+9)=40, 재현 테스트 40개 추가", lite_s_n=249, lite_s_agentless="84 (33.73%)", ablation="다수결 77, +회귀 81, +재현 96", oracle="126 (42.0%)", classification_pct=dict(exact_patch=4.3, not_enough_info=10.0, misleading=5.0)),
                v1_submission_on_v2_lite_s=v10_on_lite_s)

# ------------------------------------------------------------------ 4) 절제 표: 정수 정합과 비짝지음 검정
def fisher_p(k1, k2, n=300):
    return float(fisher_exact([[k1, n - k1], [k2, n - k2]])[1])


def max_discordant_for_sig(d, alpha=0.05):
    """순증 d개 차이(b-c=d)가 정확 McNemar에서 p<alpha가 되는 불일치 쌍 수(b+c)의 최댓값."""
    best = 0
    for nd in range(d, 400):
        if (nd + d) % 2:
            continue
        b = (nd + d) // 2
        if binomtest(b, nd, 0.5).pvalue < alpha:
            best = nd
    return best


T2 = [("파일 수준", "프롬프트만", 78.67), ("파일 수준", "임베딩(무필터)", 67.67), ("파일 수준", "임베딩(필터)", 70.33), ("파일 수준", "결합", 81.67),
      ("관련 요소", "전체 파일", 53.67), ("관련 요소", "스켈레톤", 58.33),
      ("편집 위치", "Greedy", 50.67), ("편집 위치", "파일 수준에서 직접", 47.00), ("편집 위치", "다중 표본 병합", 56.33),
      ("편집 위치", "다중 표본1", 49.67), ("편집 위치", "다중 표본2", 49.33), ("편집 위치", "다중 표본3", 49.33), ("편집 위치", "다중 표본4", 48.33)]
t2 = [dict(stage=a, method=b, pct=p, feasible_k=feasible(p, 300)[:2], integer_ok=bool(feasible(p, 300)), wilson95=wilson(feasible(p, 300)[0], 300) if feasible(p, 300) else None) for a, b, p in T2]
T3 = [("Greedy 위치 (40 표본)", 88, 0.22), ("다중 표본 병합 (40)", 85, 0.24), ("다중 표본 (4x10)", 96, 0.29)]
T4 = [("다수결만", 77, 0.00), ("+회귀 테스트", 81, 0.01), ("+재현 테스트", 96, 0.25)]
abl = []
for lab, rows_ in (("T3 repair", T3), ("T4 selection", T4)):
    for i in range(len(rows_)):
        for j in range(i + 1, len(rows_)):
            n1, k1, _ = rows_[i]
            n2, k2, _ = rows_[j]
            d = abs(k1 - k2)
            abl.append(dict(table=lab, a=n1, b=n2, ka=k1, kb=k2, diff_k=d, diff_pp=round(100 * d / 300, 2), p_fisher_unpaired=fisher_p(k1, k2), max_discordant_for_mcnemar_sig=max_discordant_for_sig(d) if d else None))
abl_wilson = {n: wilson(k, 300) for _, k, _ in T3 + T4 for n in [k]}
# 그림 6, 7에서 읽은 값: 샘플 수 4에서 80, 40에서 96, 모든 표본 중 하나라도 맞는 문항 126
curve = dict(k_at_4_samples=80, k_final=96, k_oracle_any_sample=126, oracle_pct=round(100 * 126 / 300, 2), selection_gap_k=126 - 96, wilson95_final=wilson(96, 300), wilson95_oracle=wilson(126, 300))
# 재현 테스트 품질
repro = dict(produced=213, plausible=94, of=300, produced_pct=round(100 * 213 / 300, 1), plausible_of_produced_pct=round(100 * 94 / 213, 1), plausible_of_all_pct=round(100 * 94 / 300, 1), wilson95_plausible_of_produced=wilson(94, 213), wilson95_produced=wilson(213, 300))
# 정수 정합: 표 2/3/4 및 본문 퍼센트
other_pct = [("본문 32.00% = 96/300", 32.00, 300), ("본문 27.33% = 82/300(논문 v1)", 27.33, 300), ("본문 126/300=42.0%", 42.0, 300),
             ("표 6 Agentless 38.80% = 194/500", 38.80, 500), ("그림 7 선택 재현 테스트 100개", None, None)]
int_checks = []
for lab, p, n in other_pct:
    if p is not None:
        int_checks.append(dict(item=lab, feasible_k=feasible(p, n, dec=2 if p != 42.0 else 1)[:3]))

# ------------------------------------------------------------------ 5) 비용
cost_parts = dict(file_localization=0.06, related_elements=0.02, edit_location=0.07, repair=0.29, regression_tests=0.01, reproduction_tests=0.25)
cost_sum_regression_separate = round(sum(cost_parts.values()), 2)
cost_sum_repro_includes_regression = round(sum(v for k, v in cost_parts.items() if k != "regression_tests"), 2)
cost_rows = []
for name, (pct, cost, llm) in T1_COST.items():
    cost_rows.append(dict(name=name, llm=llm, pct=pct, cost=cost, usd_per_resolved=round(cost / (pct / 100), 2), total_300=round(cost * 300, 1)))
agentless_cost = 0.70
same_model_costs = [r for r in cost_rows if r["llm"] == "GPT-4o" and r["name"] != A15]
cheaper_than_agentless = [r["name"] for r in cost_rows if r["cost"] < agentless_cost and r["name"] != A15]
costlier = [r["name"] for r in cost_rows if r["cost"] > agentless_cost and r["name"] != A15]
agent_rows = [r for r in cost_rows if not r["name"].startswith("RAG") and r["name"] != A15]
v10 = dict(resolved=82, pct=round(100 * 82 / 300, 2), cost=0.34, usd_per_resolved=round(0.34 / (82 / 300), 2))
v15 = dict(resolved=96, pct=32.00, cost=0.70, usd_per_resolved=round(0.70 / 0.32, 2))
marginal = dict(extra_resolved=96 - 82, extra_cost_per_issue=round(0.70 - 0.34, 2), extra_cost_total_300=round((0.70 - 0.34) * 300, 1), usd_per_additional_resolved=round((0.70 - 0.34) * 300 / (96 - 82), 2))
# 가격: 코드의 cost.py가 쓰는 gpt-4o-2024-05-13 가격 5/15 달러(백만 토큰)에서 문항당 토큰으로 되돌린 환산
tokens = dict(avg_tokens_table1=78166, if_all_input=round(78166 * 5 / 1e6, 3), if_all_output=round(78166 * 15 / 1e6, 3), implied_blend_usd_per_Mtok=round(0.70 / 78166 * 1e6, 2))

# ------------------------------------------------------------------ 6) Verified (표 6)
VER = {
    "Tools claude-3.5-sonnet-20241022": ("20241022_tools_claude-3-5-sonnet-updated", 245, "claude"),
    "Tools claude-3.5-haiku": ("20241022_tools_claude-3-5-haiku", 203, "claude"),
    "Solver": ("20240924_solver", 227, "NA"),
    "Gru": ("20240824_gru", 226, "NA"),
    "Honeycomb": ("20240820_honeycomb", 203, "NA"),
    "Amazon Q Developer-v2": ("20240721_amazon-q-developer-agent-20240719-dev", 194, "NA"),
    "Factory Code Droid": ("20240617_factory_code_droid", 185, "NA"),
    "Amazon Q Developer": ("20240509_amazon-q-developer-agent-20240430-dev", 128, "NA"),
    "Composio SWEkit": ("20241016_composio_swekit", 203, "claude"),
    "AutoCodeRover-v2 gpt-4o": ("20240628_autocoderover-v20240620", 192, "gpt4o"),
    "SWE-agent claude-3.5": ("20240620_sweagent_claude3.5sonnet", 168, "claude"),
    "SWE-agent gpt-4o": ("20240728_sweagent_gpt4o", 116, "gpt4o"),
    "SWE-agent gpt-4": ("20240402_sweagent_gpt4", 112, "gpt4"),
    "Lingma SWE-GPT 72b": ("20241002_lingma-agent_lingma-swe-gpt-72b", 144, "other"),
    "AppMap Navie gpt-4o": ("20240615_appmap-navie_gpt4o", 131, "gpt4o"),
    "Agentless gpt-4o": ("20241028_agentless-1.5_gpt4o", 194, "gpt4o"),
}
VS = {k: load("verified", v[0]) for k, v in VER.items()}
ver_check = [dict(name=k, paper_k=VER[k][1], submission_k=len(VS[k]), match=len(VS[k]) == VER[k][1]) for k in VER]
AV = VS["Agentless gpt-4o"]
ver_pairs = []
for k, S in VS.items():
    if k == "Agentless gpt-4o":
        continue
    b, c = len(AV - S), len(S - AV)
    ver_pairs.append(dict(name=k, family=VER[k][2], other_k=len(S), agentless_only=b, other_only=c, discordant=b + c, diff_pp=round(100 * (b - c) / 500, 2), p=mcnemar(b, c)))
g4o = [r for r in ver_pairs if r["family"] == "gpt4o"]
for r, q in zip(g4o, holm([r["p"] for r in g4o])):
    r["p_holm_gpt4o_family"] = q
adj_all = holm([r["p"] for r in ver_pairs])
for r, q in zip(ver_pairs, adj_all):
    r["p_holm_all"] = q
ver_wilson = wilson(194, 500)

# ------------------------------------------------------------------ 8) 이후 제출(맥락): 같은 모델 군의 후속 Agentless와 OpenHands 2.1
later = {}
LATER = {"agentless15_claude": "20241202_agentless-1.5_claude-3.5-sonnet-20241022", "agentless_lite_o3mini": "20250214_agentless_lite_o3_mini", "openhands21_sonnet": "20241025_OpenHands-CodeAct-2.1-sonnet-20241022"}
LS = {k: load("lite", v) for k, v in LATER.items()}
for k, S in LS.items():
    later[k] = dict(lite_k=len(S), lite_pct=round(100 * len(S) / 300, 2), wilson95=wilson(len(S), 300))
b = len(LS["agentless15_claude"] - LS["openhands21_sonnet"]); c = len(LS["openhands21_sonnet"] - LS["agentless15_claude"])
later["agentless15_claude_vs_openhands21"] = dict(agentless_only=b, other_only=c, diff_pp=round(100 * (b - c) / 300, 2), p_mcnemar=mcnemar(b, c))
later["agentless15_claude_vs_gpt4o"] = dict(claude_only=len(LS["agentless15_claude"] - SUB[A15]), gpt4o_only=len(SUB[A15] - LS["agentless15_claude"]), p_mcnemar=mcnemar(len(LS["agentless15_claude"] - SUB[A15]), len(SUB[A15] - LS["agentless15_claude"])))
later["verified_counts"] = {"agentless15_claude": len(load("verified", "20241202_agentless-1.5_claude-3.5-sonnet-20241022")), "agentless_lite_o3mini": len(load("verified", "20250214_agentless_lite_o3_mini")), "agentless_gpt4o": len(AV)}

# ------------------------------------------------------------------ 9) 그림 9(문항 유형별 해결률) 재집계: Lite-S 249문항
repro_mask = np.array([CLS[i]["description quality"] == "Contains reproducible example" and i in set(S_IDS) for i in IDS])
nonrepro_mask = np.array([CLS[i]["description quality"] != "Contains reproducible example" and i in set(S_IDS) for i in IDS])
fileloc_none = np.array([CLS[i]["file location"] == "None" and i in set(S_IDS) for i in IDS])
fileloc_some = np.array([CLS[i]["file location"] != "None" and i in set(S_IDS) for i in IDS])
CLOSED3 = ["CodeStory Aide", "Bytedance MarsCode", "Honeycomb"]
fig9 = dict(n_repro=int(repro_mask.sum()), n_nonrepro=int(nonrepro_mask.sum()), n_fileloc_none=int(fileloc_none.sum()), n_fileloc_some=int(fileloc_some.sum()), systems={})
for n_ in non_rag:
    v_ = V[n_]
    fig9["systems"][n_] = dict(repro=round(100 * float((v_ & repro_mask).sum() / repro_mask.sum()), 1), nonrepro=round(100 * float((v_ & nonrepro_mask).sum() / nonrepro_mask.sum()), 1), fileloc_none=round(100 * float((v_ & fileloc_none).sum() / fileloc_none.sum()), 1), fileloc_some=round(100 * float((v_ & fileloc_some).sum() / fileloc_some.sum()), 1))
d_rep = [fig9["systems"][n_]["repro"] - fig9["systems"][n_]["nonrepro"] for n_ in non_rag if n_ != A15]
w9 = wilcoxon(d_rep)
fig9["others_repro_minus_nonrepro_median_pp"] = round(float(np.median(d_rep)), 1)
fig9["others_n_lower_on_repro"] = int(sum(1 for x in d_rep if x < 0))
fig9["others_n"] = len(d_rep)
fig9["others_wilcoxon_p"] = float(w9.pvalue)
fig9["agentless_repro_minus_nonrepro_pp"] = round(fig9["systems"][A15]["repro"] - fig9["systems"][A15]["nonrepro"], 1)
kr = int((V[A15] & repro_mask).sum()); kn = int((V[A15] & nonrepro_mask).sum())
fig9["agentless_repro_fisher_p"] = float(fisher_exact([[kr, int(repro_mask.sum()) - kr], [kn, int(nonrepro_mask.sum()) - kn]])[1])
fig9["agentless_k"] = dict(repro=kr, nonrepro=kn)
for lab, m in (("fileloc_none", fileloc_none), ("fileloc_some", fileloc_some)):
    ka = int((V[A15] & m).sum())
    row_ = dict(n=int(m.sum()), agentless_k=ka)
    for c_ in CLOSED3:
        kc = int((V[c_] & m).sum())
        b_ = int((V[A15] & ~V[c_] & m).sum()); cc_ = int((~V[A15] & V[c_] & m).sum())
        row_[c_] = dict(k=kc, agentless_only=b_, other_only=cc_, p=mcnemar(b_, cc_))
    fig9[lab] = row_

# ------------------------------------------------------------------ 7) 표본 오차 요약
headline = dict(
    v15_96=dict(k=96, n=300, pct=32.0, wilson95=wilson(96, 300)),
    v10_82=dict(k=82, n=300, pct=27.33, wilson95=wilson(82, 300), reported_denominator_292=round(100 * 82 / 292, 2), no_generation_in_submission=8),
    v15_no_generation=4,
    paired_halfwidth_pp=round(1.96 * 100 * (np.mean(disc_rate) / 300) ** 0.5, 1),
    mean_discordant_rate_vs_rivals=round(float(np.mean(disc_rate)), 3),
    mean_discordant_k=round(mean_disc, 1),
)

out = dict(
    table=tab,
    pct_mismatch=pct_bad,
    submission_mismatch=mismatch,
    n_with_submission_data=n_with_data,
    rank_mismatch_lite=[(t["name"], t["rank_lite_paper"], t["rank_lite_recomputed"]) for t in tab if not t["rank_lite_ok"]],
    rank_mismatch_lite_s=[(t["name"], t["rank_s_paper"], t["rank_s_recomputed"]) for t in tab if not t["rank_s_ok"]],
    lite_vs_lite_s_rank_corr=dict(spearman=round(float(sp_rho.statistic), 4), kendall=round(float(kt.statistic), 4)),
    classification=dict(n=len(rows), lite_s_n=len(S_IDS), removed_n=len(REM_IDS), category_counts=cat_counts, overlap_removed=overlap_total, fig8=fig8, category_rates=cat_rates, never_solved_by_any=len(never), never_solved_in_removed=len(never_in_removed), never_by_category=cat_never, never_solved_removed_ids=never_in_removed),
    removed_vs_kept=rem_vs_kept,
    removed_vs_kept_summary=dict(n_systems=len(diffs), n_lower_on_removed=n_lower, wilcoxon_stat=float(w.statistic), wilcoxon_p=float(w.pvalue), median_diff_pp=round(float(np.median(diffs)), 1)),
    paired=paired,
    v10_vs_v15=v10_v15,
    reconcile_openhands=recon,
    same_submission_files_as_openhands=same_as_openhands,
    rank_bootstrap_agentless=rank_ci,
    rank_flips=dict(n_pairs=n_pairs, n_flipped=n_flips, n_flipped_with_p05=n_flips_sig),
    table2=t2,
    ablation=abl,
    ablation_wilson=abl_wilson,
    sampling_curve=curve,
    reproduction=repro,
    integer_checks=int_checks,
    cost=dict(parts=cost_parts, sum_regression_separate=cost_sum_regression_separate, sum_if_repro_includes_regression=cost_sum_repro_includes_regression, rows=cost_rows, cheaper_than_agentless=cheaper_than_agentless, costlier=costlier, v10=v10, v15=v15, marginal=marginal, tokens=tokens),
    verified=dict(check=ver_check, paired=ver_pairs, wilson95_agentless=ver_wilson),
    headline=headline,
    unique_fixes=dict(unique_vs_all_31_others=unique_all, n_unique_vs_all=len(unique_all), unique_vs_open_source_guess=unique_vs_oss_guess, n_unique_vs_oss_guess=len(unique_vs_oss_guess), paper_fig5_open_source=2, paper_fig5_closed=1),
    v1_vs_v2=v1_vs_v2,
    later=later,
    fig9=fig9,
)
(HERE / "recompute_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))

# ------------------------------------------------------------------ 콘솔 요약
print("표 5 퍼센트 불일치:", pct_bad)
print("제출 결과 대 표 불일치:", mismatch, "(데이터 있는 시스템", n_with_data, ")")
print("순위 불일치 Lite:", out["rank_mismatch_lite"], " Lite-S:", out["rank_mismatch_lite_s"])
print("순위 상관", out["lite_vs_lite_s_rank_corr"])
print("분류:", len(S_IDS), cat_counts, "겹침", overlap_total)
print("제외 51 vs 남은 249:", out["removed_vs_kept_summary"])
print("범주별 평균 해결률:", cat_rates)
print("아무도 못 푼:", len(never), "그중 제외군", len(never_in_removed), cat_never)
for r in paired:
    if r["family"] == "gpt4o" or r["name"] in ("OpenDevin CodeAct v1.8", "Moatless claude-3.5", "Aider", "SWE-agent claude-3.5", "MASAI", "AutoCodeRover"):
        L = r["lite"]
        print(f'{r["name"]:28s} A{L["agentless_k"]} O{L["other_k"]} a_only={L["agentless_only"]} o_only={L["other_only"]} diff={L["diff_pp"]} {L["boot95_pp"]} p={L["p_mcnemar"]:.4f} holm_fam={L.get("p_holm_same_model_gpt4o")} holm_all={L["p_holm_all_rivals"]:.4f}')
print("v1.0 vs v1.5", v10_v15)
for r in recon:
    print(r)
print("openhands 파일 동일:", same_as_openhands)
print("순위 부트스트랩", rank_ci, "뒤집힌 쌍", n_flips, "/", n_pairs, "유의", n_flips_sig)
for a in abl:
    print(a)
print("헤드라인", headline)
print("이후", later)
print("fig9", json.dumps(fig9, ensure_ascii=False)[:2500])
print("고유 해결", unique_all, unique_vs_oss_guess, "v1.0 on Lite-S", v10_on_lite_s)
print("비용 합", cost_sum_regression_separate, cost_sum_repro_includes_regression, "더 싼 것", cheaper_than_agentless)
print("한계 증분", marginal)
for r in ver_check:
    if not r["match"]:
        print("Verified 불일치", r)
for r in ver_pairs:
    print(r)
