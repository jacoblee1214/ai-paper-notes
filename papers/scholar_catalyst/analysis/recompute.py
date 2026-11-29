"""ScholarCatalyst: Table 3 재계산, 공개 라벨(rels) 통계, R@20 차이의 표본 오차 계산.

입력: data/queries.jsonl, data/rels/*.jsonl (HF 데이터셋의 작은 메타데이터 파일, 약 1.5 MB)
출력: analysis/recompute_results.json
시스템별 쿼리 단위 결과는 공개되지 않아서, 쌍체 부트스트랩 대신
(1) 공개 라벨의 구조(쿼리당 정답 수, 논문 군집)와 (2) 논문 Table 3의 비율로
차이의 표준오차를 해석적으로 계산한다. 계산은 numpy만 쓰고 수 초에 끝난다.
"""
import json, math, collections, pathlib
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
D = ROOT / "data"
OUT = ROOT / "analysis" / "recompute_results.json"

def jl(p):
    return [json.loads(l) for l in open(p)]

queries = {q["id"]: q for q in jl(D / "queries.jsonl")}
core = jl(D / "rels/core_query.jsonl")
sub = jl(D / "rels/subfield_query.jsonl")
res = {}

# ---------- A. 데이터 통계 (Table 2, Table 26의 4,845와 대조) ----------
def stats(rows, kind):
    kpos = [len(r["positive_docs"]) for r in rows]
    kneg = [len(r["hard_negatives"]) for r in rows]
    return {"n": len(rows), "avg_pos": float(np.mean(kpos)), "avg_neg": float(np.mean(kneg)),
            "min_pos": int(min(kpos)), "max_pos": int(max(kpos)),
            "median_pos": float(np.median(kpos)), "total_pos": int(sum(kpos)),
            "queries_with_1_pos": int(sum(k == 1 for k in kpos))}
res["table2"] = {"core": stats(core, "core"), "sub": stats(sub, "sub")}
res["total_positive_pairs"] = res["table2"]["core"]["total_pos"] + res["table2"]["sub"]["total_pos"]
qlen = collections.defaultdict(list)
for q in queries.values():
    qlen[q["type"]].append(len(q["question"].split()))
res["query_words_mean"] = {k: float(np.mean(v)) for k, v in qlen.items()}

papers = collections.defaultdict(list)
for q in queries.values():
    papers[q["paper_id"]].append(q["id"])
res["n_source_papers"] = len(papers)
res["queries_per_paper_mean"] = float(np.mean([len(v) for v in papers.values()]))
res["domain_counts"] = dict(collections.Counter(
    q["paper_domain"] for q in queries.values() if q["type"] == "core_query"))

# ---------- B. 정답 문서의 중복·충돌 ----------
def pos_ids(r):
    return [d["id"] if isinstance(d, dict) else d for d in r["positive_docs"]]
pos_by_q = {r["query_id"]: set(pos_ids(r)) for r in core + sub}
neg_by_q = {r["query_id"]: set(r["hard_negatives"]) for r in core + sub}
all_pos = collections.Counter(d for s in pos_by_q.values() for d in s)
res["unique_positive_docs"] = len(all_pos)
res["positive_docs_in_>=2_queries"] = sum(c >= 2 for c in all_pos.values())
paper_of = {q["id"]: q["paper_id"] for q in queries.values()}
# 같은 논문 안에서 core 정답이 subfield 정답에 포함되는 비율
cov = []
for pid, qs in papers.items():
    cs = [q for q in qs if "core_query" in q]
    ss = [q for q in qs if "subfield_query" in q]
    if cs and ss:
        cp = pos_by_q[cs[0]]
        sp = set().union(*[pos_by_q[q] for q in ss])
        cov.append(len(cp & sp) / max(1, len(cp)))
res["core_pos_also_in_some_subq_frac"] = float(np.mean(cov))
# 한 질의에서 정답, 다른 질의에서 hard negative인 문서(같은 논문 안/밖)
same, cross = 0, 0
negs_all = collections.defaultdict(set)
for q, s in neg_by_q.items():
    for d in s:
        negs_all[d].add(q)
for d in all_pos:
    for q in negs_all.get(d, ()):
        if any(paper_of[p] == paper_of[q] for p in pos_by_q if d in pos_by_q[p]):
            same += 1
        else:
            cross += 1
res["pos_doc_is_hardneg_elsewhere"] = {"same_source_paper": same, "other_paper": cross}
srcs = {p.replace("arxiv_", "") for p in papers}
res["source_paper_in_own_positives"] = sum(
    any(d == paper_of[q] for d in pos_by_q[q]) for q in pos_by_q)

# ---------- C. 인기도 기준선 (leave-one-source-paper-out) ----------
# 다른 논문들의 정답에 자주 나온 문서를 그대로 내놓는 무정보 기준선.
# 쿼리 내용을 전혀 보지 않으므로, 이것이 높으면 정답이 소수 문서에 몰려 있다는 뜻이다.
cnt_by_paper = collections.defaultdict(collections.Counter)
for q, s in pos_by_q.items():
    for d in s:
        cnt_by_paper[paper_of[q]][d] += 1
total = collections.Counter()
for c in cnt_by_paper.values():
    total.update(c)
def pop_recall(k, kind):
    rs = []
    for q, s in pos_by_q.items():
        if kind not in q: continue
        own = cnt_by_paper[paper_of[q]]
        scored = [(total[d] - own.get(d, 0), d) for d in total if total[d] - own.get(d, 0) > 0]
        top = {d for _, d in sorted(scored, reverse=True)[:k]}
        rs.append(len(top & s) / len(s))
    return float(np.mean(rs))
res["popularity_baseline_R@20"] = {"core": pop_recall(20, "core_query"), "sub": pop_recall(20, "subfield_query")}

# ---------- D. Table 3 재계산: 0.42 / 0.48 / 0.44 / 0.51 ----------
T3 = {  # (CoreQ R@20, SubQ R@20) 논문 Table 3, 소수 둘째 자리 반올림값
    "Qwen3-Emb-8B": (0.37, 0.51), "Gemini-Emb-2": (0.38, 0.46), "Qwen3-Emb-4B": (0.39, 0.44),
    "GPT-4.1 tool-calling": (0.37, 0.43), "o3 deep research": (0.33, 0.38), "GPT-4.1 grep": (0.06, 0.09),
    "Fable5.1 grep": (0.52, 0.48), "Fable5.1 tool-calling": (0.51, 0.49), "Fable5.1 deep research": (0.53, 0.50)}
nC, nS = 207, 687
kC, kS = res["table2"]["core"]["total_pos"], res["table2"]["sub"]["total_pos"]
agg = {}
for m, (c, s) in T3.items():
    macro = (nC * c + nS * s) / (nC + nS)
    micro = (kC * c + kS * s) / (kC + kS)  # 쿼리가 아니라 정답 쌍 가중(참고)
    lo = (nC * (c - .005) + nS * (s - .005)) / (nC + nS)
    hi = (nC * (c + .005) + nS * (s + .005)) / (nC + nS)
    agg[m] = {"macro_by_query": round(macro, 4), "round_range": [round(lo, 4), round(hi, 4)],
              "micro_by_positive": round(micro, 4)}
res["table3_aggregate_R@20"] = agg

# ---------- E. R@20 차이의 표준오차 (해석적, 쌍체 가정을 격자로) ----------
kq = {"core": np.array([len(r["positive_docs"]) for r in core], float),
      "sub": np.array([len(r["positive_docs"]) for r in sub], float)}

def se_diff(p1, p2, phi, deff):
    """쿼리 평균 recall 차이의 SE. 정답마다 두 시스템의 적중이 상관 phi인 베르누이.
    p1, p2 = (core, sub) 적중률. deff는 같은 논문 쿼리끼리의 군집 효과(분산 배수).
    쿼리별 이질성은 넣지 않은 하한이므로 deff로 보정한다."""
    var = 0.0
    for t, (a, b) in zip(("core", "sub"), zip(p1, p2)):
        v = (a * (1 - a) + b * (1 - b) - 2 * phi * math.sqrt(a * (1 - a) * b * (1 - b)))
        var += np.sum(v / kq[t])
    return math.sqrt(var * deff) / (nC + nS)

def z_row(name1, name2):
    p1, p2 = T3[name1], T3[name2]
    d = sum(w * (a - b) for w, a, b in zip((nC, nS), p1, p2)) / (nC + nS)
    grid = {}
    for phi in (0.3, 0.5, 0.7, 0.9):
        for deff in (1, 2, 4):
            se = se_diff(p1, p2, phi, deff)
            grid[f"phi{phi}_deff{deff}"] = {"se": round(se, 4), "z": round(d / se, 2),
                                           "ci95": [round(d - 1.96 * se, 3), round(d + 1.96 * se, 3)]}
    return {"diff": round(d, 4), "grid": grid}
res["diff_tests"] = {
    "toolcall(GPT-4.1) - Qwen3-8B (abstract's 0.42 vs 0.48)": z_row("GPT-4.1 tool-calling", "Qwen3-Emb-8B"),
    "toolcall(GPT-4.1) - Gemini-Emb-2 (same retriever)": z_row("GPT-4.1 tool-calling", "Gemini-Emb-2"),
    "Fable5.1 deep research - Qwen3-8B": z_row("Fable5.1 deep research", "Qwen3-Emb-8B"),
    "Fable5.1 deep research - Gemini-Emb-2": z_row("Fable5.1 deep research", "Gemini-Emb-2"),
}

# Table 25 부분집합(50 CoreQ + 50 SubQ, GPT-4.1 tool-calling vs Gemini-Emb-2)
def sub_se(n, k, a, b, phi):
    v = a * (1 - a) + b * (1 - b) - 2 * phi * math.sqrt(a * (1 - a) * b * (1 - b))
    return math.sqrt(v / k / n)
t25 = {}
for phi in (0.3, 0.5, 0.7):
    se = sub_se(50, 6.09, 0.55, 0.46, phi)
    t25[f"SubQ_phi{phi}"] = {"diff": -0.09, "se": round(se, 3), "z": round(-0.09 / se, 2)}
    se = sub_se(50, 3.19, 0.35, 0.35, phi)
    t25[f"CoreQ_phi{phi}"] = {"diff": 0.0, "se": round(se, 3)}
res["table25_subset_50q"] = t25

# ---------- F. 쌍 단위 Wilson (정답 쌍이 독립이라는 낙관적 가정) ----------
def wilson(p, n, z=1.96):
    c = (p + z * z / 2 / n) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
    return round(c - h, 3), round(c + h, 3)
npair = res["total_positive_pairs"]
res["wilson_pair_level"] = {"n_pairs": npair,
    "agent_0.41": wilson(0.41, npair),   # Table 26: 40%+1%
    "wilson_0.42": wilson(0.42, npair), "wilson_0.48": wilson(0.48, npair)}

# ---------- G. 풀링 편향: 후보 10개 중 인간이 본 비율 ----------
# SubQ에서 정답 비율 = 정답 / (정답 + hard negative)
res["sub_pos_share_of_judged"] = float(res["table2"]["sub"]["avg_pos"] /
    (res["table2"]["sub"]["avg_pos"] + res["table2"]["sub"]["avg_neg"]))
res["core_pos_share_of_judged"] = float(res["table2"]["core"]["avg_pos"] /
    (res["table2"]["core"]["avg_pos"] + res["table2"]["core"]["avg_neg"]))


# ---------- H. 정답 문서의 출처·연도 분포 vs 코퍼스 기저율 (구성 편향 점검) ----------
import re
def doc_year(d):
    m = re.match(r"arxiv_(\d{2})(\d{2})\.", d)
    if m: return 2000 + int(m.group(1))
    m = re.match(r"arxiv_[a-z\-]+/(\d{2})", d)
    if m:
        y = int(m.group(1)); return 1900 + y if y > 90 else 2000 + y
    return None
def bucket(d):
    y = doc_year(d)
    if y is None: return "non_arxiv"
    return "pre2020" if y < 2020 else ("2025plus" if y >= 2025 else "2020_2024")
def dist(rows_ids):
    c = collections.Counter(bucket(d) for d in rows_ids)
    n = sum(c.values())
    return {k: round(c[k] / n, 4) for k in ("non_arxiv", "pre2020", "2020_2024", "2025plus")} | {"n": n}
pos_core = [d for r in core for d in pos_ids(r)]
pos_sub = [d for r in sub for d in pos_ids(r)]
neg_all = [d for r in core + sub for d in r["hard_negatives"]]
corpus_base = {"non_arxiv": 1600 / 190896, "pre2020": 1783 / 190896,
               "2020_2024": (28570 + 34894 + 33956 + 42091 + 47029) / 190896, "2025plus": 2573 / 190896}
res["source_year_mix"] = {"pos_core": dist(pos_core), "pos_sub": dist(pos_sub), "hard_neg": dist(neg_all),
    "corpus_base_rate_(paper Tables 9,10)": {k: round(v, 4) for k, v in corpus_base.items()}}
res["enrichment_vs_corpus"] = {
    k: {t: round(res["source_year_mix"][t][k] / corpus_base[k], 1) for t in ("pos_core", "pos_sub", "hard_neg")}
    for k in corpus_base}
# 후보(정답+hard negative) 안에서의 정답률: 출처 버킷별
cand = collections.defaultdict(lambda: [0, 0])
for r in core + sub:
    for d in pos_ids(r): cand[bucket(d)][0] += 1
    for d in r["hard_negatives"]: cand[bucket(d)][1] += 1
res["pos_rate_among_judged_by_bucket"] = {k: round(v[0] / (v[0] + v[1]), 3) for k, v in cand.items()}
res["pos_rate_among_judged_overall"] = round(sum(v[0] for v in cand.values()) / sum(v[0] + v[1] for v in cand.values()), 3)

OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1))
print(json.dumps({k: res[k] for k in ("source_year_mix","enrichment_vs_corpus","pos_rate_among_judged_by_bucket","pos_rate_among_judged_overall")}, ensure_ascii=False, indent=1))
for k, v in res["diff_tests"].items():
    print(k, v["diff"], {g: x["z"] for g, x in v["grid"].items() if g.endswith("deff2")})
