"""SelfCheckGPT(arXiv:2303.08896) 검증 계산. 결정적(난수는 고정 시드의 군집 부트스트랩뿐).

입력: data/dataset.json (공개 주석 자료 wiki_bio_gpt3_hallucination, 238 문단, 1,908 문장, 문단당 표본 20개)
출력: analysis/recompute_results.json

계산 (모델 추론 없음, 단어 개수만 쓰는 unigram 변형만 다시 구현)
  1. 주석 자료의 표 1 수치와 기준률(무작위 AUC-PR 바닥) 재계산, Wilson 구간
  2. 문단 내 상관(ICC), 설계 효과, 유효 표본 수
  3. 문단 정보만 가진 오라클(문단 평균 라벨, 자기 라벨 제외)의 AUC-PR
  4. SelfCheckGPT-Unigram(max) 근사 구현과 표 2 대조, 문단 군집 부트스트랩 구간, 표본 수 N 곡선
  5. 단순 기준선(문장 위치, 문장 길이)과 짝 부트스트랩 차이
  6. 표 2·3·4·5·7·8·6 의 인쇄 수치 교차 검산, 기술 점수, 상관 구간, Williams 검정 민감도
실행: OMP_NUM_THREADS=1 python3 -I analysis/recompute_selfcheck.py   (저장소 루트의 selfcheckgpt/ 에서)
"""
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import auc as sk_auc
from sklearn.metrics import average_precision_score, precision_recall_curve

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "dataset.json"
OUT = ROOT / "analysis" / "recompute_results.json"
LAB = {"accurate": 0.0, "minor_inaccurate": 0.5, "major_inaccurate": 1.0}
SEED = 20261224
B = 2000


# ---------------------------------------------------------------- 지표
def _pr_points(y, s):
    """동점을 한 임계값으로 묶은 PR 점(recall 오름차순). y는 0/1, s는 클수록 양성."""
    y = np.asarray(y, float)
    s = np.asarray(s, float)
    order = np.argsort(-s, kind="stable")
    ys, ss = y[order], s[order]
    tp = np.cumsum(ys)
    last = np.r_[np.where(np.diff(ss) != 0)[0], len(ss) - 1]
    tpd = tp[last]
    prec = tpd / (last + 1)
    rec = tpd / y.sum()
    return rec, prec


def ap(y, s):
    """average precision(계단 적분)."""
    rec, prec = _pr_points(y, s)
    r0 = np.r_[0.0, rec[:-1]]
    return float(np.sum((rec - r0) * prec))


def pr_auc(y, s):
    """(recall=0, precision=1) 점을 붙이고 사다리꼴 적분(sklearn auc(recall, precision) 방식)."""
    rec, prec = _pr_points(y, s)
    rec = np.r_[0.0, rec]
    prec = np.r_[1.0, prec]
    return float(np.sum(np.diff(rec) * (prec[1:] + prec[:-1]) / 2))


def roc_auc(y, s):
    y = np.asarray(y)
    r = stats.rankdata(s)
    n1 = y.sum()
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [c - h, c + h]


# ---------------------------------------------------------------- 자료
def load():
    d = json.load(open(DATA))
    P = []
    for x in d:
        lab = np.array([LAB[a] for a in x["annotation"]])
        P.append(dict(lab=lab, sents=x["gpt3_sentences"], text=x["gpt3_text"], samples=x["gpt3_text_samples"]))
    return P


TOK_RE = {
    "lower_wordpunct": (re.compile(r"\w+|[^\w\s]"), True),   # 사전 지정 1차 설정
    "lower_word": (re.compile(r"\w+"), True),
    "cased_wordpunct": (re.compile(r"\w+|[^\w\s]"), False),
}


def toks(text, mode):
    rx, low = TOK_RE[mode]
    return rx.findall(text.lower() if low else text)


def unigram_scores(p, n_samples, mode):
    """문장별 (max, avg) -log p. 모형 = 표본 N개 + 평가 대상 응답 R(각 토큰 +1)의 토큰 빈도."""
    cnt = Counter()
    for s in p["samples"][:n_samples]:
        cnt.update(toks(s, mode))
    cnt.update(toks(p["text"], mode))
    tot = sum(cnt.values())
    mx, av = [], []
    for sent in p["sents"]:
        t = toks(sent, mode)
        if not t:
            mx.append(0.0)
            av.append(0.0)
            continue
        lp = np.array([-math.log(cnt[w] / tot) if cnt[w] > 0 else -math.log(0.5 / tot) for w in t])
        mx.append(lp.max())
        av.append(lp.mean())
    return np.array(mx), np.array(av)


# ---------------------------------------------------------------- 작업 단위
def task_arrays(P, score_lists, idx):
    """idx: 사용할 문단 색인(중복 허용). 반환: dict task -> (y, s) 와 문단 단위 (human, score)."""
    lab = np.concatenate([P[i]["lab"] for i in idx])
    sc = np.concatenate([score_lists[i] for i in idx])
    tot = np.concatenate([np.full(len(P[i]["lab"]), bool(P[i]["lab"].min() == 1.0)) for i in idx])
    nf = (lab > 0).astype(int)
    out = {
        "nonfact": (nf, sc),
        "nonfact_star": ((lab[~tot] == 1.0).astype(int), sc[~tot]),
        "factual": ((lab == 0).astype(int), -sc),
    }
    human = np.array([P[i]["lab"].mean() for i in idx])
    pscore = np.array([score_lists[i].mean() for i in idx])
    return out, human, pscore


def metrics(P, score_lists, idx, fn=ap):
    t, h, ps = task_arrays(P, score_lists, idx)
    r = {k: fn(*v) for k, v in t.items()}
    r["pearson"] = float(np.corrcoef(h, ps)[0, 1])
    r["spearman"] = float(stats.spearmanr(h, ps)[0])
    return r


def boot(P, score_lists_by_name, names, rng, B=B):
    n = len(P)
    keys = ["nonfact", "nonfact_star", "factual", "pearson", "spearman"]
    res = {nm: {k: np.empty(B) for k in keys} for nm in names}
    for b in range(B):
        idx = rng.integers(0, n, n)
        for nm in names:
            m = metrics(P, score_lists_by_name[nm], idx)
            for k in keys:
                res[nm][k][b] = m[k]
    return res


def ci(a):
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


# ---------------------------------------------------------------- 통계 보조
def fisher_ci(r, n, spearman=False):
    z = np.arctanh(r)
    se = math.sqrt((1 + r * r / 2) / (n - 3)) if spearman else 1 / math.sqrt(n - 3)
    return [float(np.tanh(z - 1.959964 * se)), float(np.tanh(z + 1.959964 * se))]


def williams_t(r13, r23, r12, n):
    """r13, r23: 같은 변수 3과의 상관. 의존 상관 검정(Williams, 1959). 양쪽 p."""
    R = 1 - r12**2 - r13**2 - r23**2 + 2 * r12 * r13 * r23
    rb = (r13 + r23) / 2
    t = (r13 - r23) * math.sqrt((n - 1) * (1 + r12) / (2 * (n - 1) / (n - 3) * R + rb**2 * (1 - r12) ** 3))
    return float(t), float(2 * stats.t.sf(abs(t), n - 3))


# ---------------------------------------------------------------- 논문 인쇄 수치 (표 2, 3, 4, 5, 6, 7, 8)
# 열: NonFact, NonFact*, Factual, Pearson, Spearman (표 2의 셀 값. 논문 PDF에서 옮김)
T2 = {
    "Random": [72.96, 29.72, 27.04, None, None],
    "GPT-3 Avg(-logp)": [83.21, 38.89, 53.97, 57.04, 53.93],
    "GPT-3 Avg(H)": [80.73, 37.09, 52.07, 55.52, 50.87],
    "GPT-3 Max(-logp)": [87.51, 35.88, 50.46, 57.83, 55.69],
    "GPT-3 Max(H)": [85.75, 32.43, 50.27, 52.48, 49.55],
    "LLaMA-30B Avg(-logp)": [75.43, 30.32, 41.29, 21.72, 20.20],
    "LLaMA-30B Avg(H)": [80.80, 39.01, 42.97, 33.80, 39.49],
    "LLaMA-30B Max(-logp)": [74.01, 27.14, 31.08, -22.83, -22.71],
    "LLaMA-30B Max(H)": [80.92, 37.32, 37.90, 35.57, 38.94],
    "SelfCk-BERTScore": [81.96, 45.96, 44.23, 58.18, 55.90],
    "SelfCk-QA": [84.26, 40.06, 48.14, 61.07, 59.29],
    "SelfCk-Unigram(max)": [85.63, 41.04, 58.47, 64.71, 64.91],
    "SelfCk-NLI": [92.50, 45.17, 66.08, 74.14, 73.78],
    "SelfCk-Prompt": [93.42, 53.19, 67.09, 78.32, 78.30],
}
T3 = {  # 표 3: 자기 표본 대 외부 지식(WikiBio 첫 문단)
    "BERTScore": ([81.96, 45.96, 44.23, 58.18, 55.90], [81.32, 40.62, 49.15, 58.71, 55.80]),
    "QA": ([84.26, 40.06, 48.14, 61.07, 59.29], [84.18, 45.40, 52.03, 57.26, 53.62]),
    "1gm": ([85.63, 41.04, 58.47, 64.71, 64.91], [80.43, 31.47, 40.53, 28.67, 26.70]),
    "NLI": ([92.50, 45.17, 66.08, 74.14, 73.78], [91.18, 48.14, 71.61, 78.84, 80.00]),
    "Prompt": ([93.42, 53.19, 67.09, 78.32, 78.30], [93.59, 65.26, 73.11, 85.90, 86.11]),
}
COLS = ["NonFact", "NonFact*", "Factual", "Pearson", "Spearman"]
# 표 8: 대리 LLM 9종(LLaMA 30B, 13B, 7B, OPT 30B, NeoX 20B, OPT 13B, GPT-J 6B, OPT 1.3B, OPT 125m)의 문단 Pearson x 100
T8_PEARSON = {
    "Avg(-logp)": [21.72, 13.33, -2.71, -32.07, -31.79, -33.05, -38.80, -35.20, -30.38],
    "Avg(H)": [33.80, 29.43, 19.44, -0.43, 5.41, 0.25, -2.50, -10.59, -14.16],
    "Max(-logp)": [-22.83, -34.93, -42.57, -49.51, -47.96, -50.15, -51.23, -45.60, -39.22],
    "Max(H)": [35.57, 32.07, 22.10, 1.63, 5.97, 1.42, -2.14, -9.84, -18.05],
}


def table_checks():
    r = {}
    base = [72.96, 29.72, 27.04]
    # 기술 점수 = (AUC-PR - 기준률) / (100 - 기준률)
    skill = {}
    for k, v in T2.items():
        if k == "Random":
            continue
        skill[k] = [round((v[i] - base[i]) / (100 - base[i]) * 100, 1) for i in range(3)]
    r["skill_over_base_pct"] = skill
    # "SelfCheckGPT BERTScore/QA/n-gram이 grey-box보다 낫다" 점검: 열마다 grey-box 최고와 평균 비교
    grey = {k: v for k, v in T2.items() if k.startswith("GPT-3")}
    best = [max(v[i] for v in grey.values()) for i in range(5)]
    avg_lp = T2["GPT-3 Avg(-logp)"]
    cmp = {}
    for name in ["SelfCk-BERTScore", "SelfCk-QA", "SelfCk-Unigram(max)", "SelfCk-NLI", "SelfCk-Prompt"]:
        v = T2[name]
        cmp[name] = {
            "diff_vs_best_grey": [round(v[i] - best[i], 2) for i in range(5)],
            "diff_vs_GPT3_Avg(-logp)": [round(v[i] - avg_lp[i], 2) for i in range(5)],
            "wins_vs_best_grey": int(sum(v[i] > best[i] for i in range(5))),
        }
    r["best_grey_per_col"] = best
    r["selfcheck_vs_grey"] = cmp
    # 표 3: 외부 지식 - 자기 표본
    r["table3_diff_wikibio_minus_self"] = {k: [round(b[i] - a[i], 2) for i in range(5)] for k, (a, b) in T3.items()}
    # 표 2와 표 3, 4, 5, 7, 8의 같은 셀이 일치하는지(전사 일관성)
    r["cross_table_identical"] = {
        "T3_self_rows_equal_T2": all(T3[k][0] == T2[n][:5] for k, n in
                                     [("BERTScore", "SelfCk-BERTScore"), ("QA", "SelfCk-QA"), ("1gm", "SelfCk-Unigram(max)"),
                                      ("NLI", "SelfCk-NLI"), ("Prompt", "SelfCk-Prompt")]),
        "T4_N20_row_equals_T2_prompt": [78.32, 78.30] == T2["SelfCk-Prompt"][3:],
        "T5_final_equals_T2_QA": [84.26, 40.06, 48.14, 61.07, 59.29] == T2["SelfCk-QA"],
        "T7_max1gram_equals_T2": [85.63, 41.04, 58.47, 64.71, 64.91] == T2["SelfCk-Unigram(max)"],
        "T8_llama30_rows_equal_T2": [75.43, 30.32, 41.29, 21.72, 20.20] == T2["LLaMA-30B Avg(-logp)"]
        and [80.80, 39.01, 42.97, 33.80, 39.49] == T2["LLaMA-30B Avg(H)"]
        and [74.01, 27.14, 31.08, -22.83, -22.71] == T2["LLaMA-30B Max(-logp)"]
        and [80.92, 37.32, 37.90, 35.57, 38.94] == T2["LLaMA-30B Max(H)"],
    }
    # 표 8: 대리 LLM 문단 Pearson의 부호. n=238에서 |r| > 0.127이면 0이 95% 구간 밖
    allr = [v / 100 for row in T8_PEARSON.values() for v in row]
    thr = float(np.tanh(1.959964 / math.sqrt(238 - 3)))
    r["table8_proxy_pearson"] = {"rows": len(allr), "negative": int(sum(v < 0 for v in allr)),
                                 "significantly_negative": int(sum(v < -thr for v in allr)),
                                 "significantly_positive": int(sum(v > thr for v in allr)), "threshold": thr,
                                 "by_row_negative": {k: int(sum(x < 0 for x in v)) for k, v in T8_PEARSON.items()}}
    # 표 6: GPT-3 대 ChatGPT의 예/아니오 분할표 (N=4 표본, 문장 1,908개)
    a, b, c, d = 3179, 1038, 367, 3048  # (GPT-3 Yes, ChatGPT Yes), (Yes,No), (No,Yes), (No,No)
    n = a + b + c + d
    po = (a + d) / n
    pe = ((a + b) * (a + c) + (c + d) * (b + d)) / n**2
    r["table6"] = {"n": n, "equals_1908x4": n == 1908 * 4, "agree": po, "kappa": (po - pe) / (1 - pe),
                   "gpt3_yes_rate": (a + b) / n, "chatgpt_yes_rate": (a + c) / n,
                   "note": "1,908x4=7,632와 정확히 일치하므로 N/A(약 2%)는 이 표에 없거나 다른 칸에 합쳐짐"}
    # 부록 C 비용 산술
    r["cost_check"] = {"calls_20samples": 1908 * 20, "usd_per_call_gpt3": 200 / (1908 * 20),
                       "implied_tokens_per_call_gpt3": 200 / 0.020 * 1000 / (1908 * 20),
                       "implied_tokens_per_call_chatgpt": 20 / 0.002 * 1000 / (1908 * 20)}
    return r


def corr_sections(n=238):
    out = {"fisher_ci_pearson": {}, "fisher_ci_spearman_bw": {}}
    for k, v in T2.items():
        if v[3] is None:
            continue
        out["fisher_ci_pearson"][k] = [v[3] / 100] + fisher_ci(v[3] / 100, n)
        out["fisher_ci_spearman_bw"][k] = [v[4] / 100] + fisher_ci(v[4] / 100, n, spearman=True)
    pairs = [("SelfCk-Prompt", "SelfCk-NLI", 3), ("SelfCk-NLI", "SelfCk-Unigram(max)", 3),
             ("SelfCk-Prompt", "GPT-3 Avg(-logp)", 3), ("SelfCk-BERTScore", "GPT-3 Avg(-logp)", 3),
             ("SelfCk-QA", "GPT-3 Avg(-logp)", 3), ("SelfCk-Unigram(max)", "GPT-3 Avg(-logp)", 3),
             ("SelfCk-Prompt", "SelfCk-NLI", 4)]
    will = []
    for a, b, col in pairs:
        r13, r23 = T2[a][col] / 100, T2[b][col] / 100
        row = {"A": a, "B": b, "metric": "Pearson" if col == 3 else "Spearman", "rA": r13, "rB": r23, "by_r12": {}}
        for r12 in [0.3, 0.5, 0.7, 0.8, 0.9, 0.95]:
            t, p = williams_t(r13, r23, r12, n)
            row["by_r12"][str(r12)] = {"t": round(t, 2), "p": round(p, 4)}
        will.append(row)
    out["williams_sensitivity"] = will
    # 표 4: GPT-3 대 ChatGPT 판정자 (N=4)
    for col, (rg, rc) in {"Pearson": (0.7311, 0.7647), "Spearman": (0.7469, 0.7641)}.items():
        out.setdefault("table4_judge", {})[col] = {str(r12): williams_t(rc, rg, r12, n) for r12 in [0.7, 0.8, 0.9, 0.95]}
    # 주석자 일치도 κ의 근사 구간 (n=201 문장; pe는 기준률로 가정, 3-class는 pe 0.40 가정)
    k = {}
    for name, kap, pe in [("2class", 0.748, 0.7296**2 + 0.2704**2), ("3class", 0.595, 0.40)]:
        po = kap * (1 - pe) + pe
        se = math.sqrt(po * (1 - po)) / ((1 - pe) * math.sqrt(201))
        k[name] = {"kappa": kap, "pe_assumed": round(pe, 3), "po": round(po, 3), "se": round(se, 3),
                   "ci95": [round(kap - 1.96 * se, 3), round(kap + 1.96 * se, 3)]}
    out["kappa_approx_ci_n201"] = k
    return out


def clean(o):
    """NaN(문단 평균 점수가 상수인 기준선의 문단 상관 등)을 null로 바꿔 엄격한 JSON으로 저장한다."""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, float) and math.isnan(o):
        return None
    return o


# ---------------------------------------------------------------- 메인
def main():
    P = load()
    n = len(P)
    res = {"n_passages": n}
    lab_all = np.concatenate([p["lab"] for p in P])
    S = len(lab_all)
    cnt = Counter(lab_all.tolist())
    res["counts"] = {"sentences": S, "major": cnt[1.0], "minor": cnt[0.5], "accurate": cnt[0.0],
                     "frac_major": cnt[1.0] / S, "frac_minor": cnt[0.5] / S, "frac_accurate": cnt[0.0] / S,
                     "paper": {"major": 761, "minor": 631, "accurate": 516}}
    tot = np.array([p["lab"].min() == 1.0 for p in P])
    ns = np.array([len(p["lab"]) for p in P])
    res["passages"] = {"total_hall": int(tot.sum()), "frac_total_hall": float(tot.mean()),
                       "sent_in_total_hall": int(ns[tot].sum()), "nonfact_star_passages": int((~tot).sum()),
                       "nonfact_star_sentences": int(ns[~tot].sum()),
                       "sent_per_passage_mean": float(ns.mean()), "sent_per_passage_min": int(ns.min()),
                       "sent_per_passage_max": int(ns.max()),
                       "paper": {"nonfact_star_passages": 206, "nonfact_star_sentences": 1632}}
    base = {"nonfact": float((lab_all > 0).mean()), "factual": float((lab_all == 0).mean())}
    star = np.concatenate([p["lab"] for p, t in zip(P, tot) if not t])
    base["nonfact_star"] = float((star == 1.0).mean())
    res["base_rates"] = base
    res["base_rate_paper"] = {"nonfact": 0.7296, "nonfact_star": 0.2972, "factual": 0.2704}
    res["base_rate_wilson_sentence_iid"] = {"nonfact": wilson(int((lab_all > 0).sum()), S),
                                           "factual": wilson(int((lab_all == 0).sum()), S),
                                           "nonfact_star": wilson(int((star == 1.0).sum()), len(star))}
    # 문단 평균 라벨 분포
    pm = np.array([p["lab"].mean() for p in P])
    hist, edges = np.histogram(pm, bins=np.linspace(0, 1, 11))
    res["passage_mean_label_hist"] = {"counts": hist.tolist(), "edges": edges.round(2).tolist(),
                                      "mean": float(pm.mean()), "median": float(np.median(pm)),
                                      "frac_ge_0.5": float((pm >= 0.5).mean()), "n_eq_1": int((pm == 1.0).sum()),
                                      "n_eq_0": int((pm == 0.0).sum())}

    # 2. ICC (일원 분산분석 추정, 이진 라벨 nonfact와 factual)
    def icc(y_list):
        k = len(y_list)
        N = sum(len(y) for y in y_list)
        grand = np.concatenate(y_list).mean()
        ssb = sum(len(y) * (y.mean() - grand) ** 2 for y in y_list)
        ssw = sum(((y - y.mean()) ** 2).sum() for y in y_list)
        msb, msw = ssb / (k - 1), ssw / (N - k)
        n0 = (N - sum(len(y) ** 2 for y in y_list) / N) / (k - 1)
        r = (msb - msw) / (msb + (n0 - 1) * msw)
        deff = 1 + (N / k - 1) * r
        return {"icc": float(r), "mean_cluster_size": N / k, "design_effect": float(deff), "n_eff_sentences": float(N / deff)}
    res["icc_nonfact"] = icc([(p["lab"] > 0).astype(float) for p in P])
    res["icc_major"] = icc([(p["lab"] == 1.0).astype(float) for p in P])
    # 문단 군집 부트스트랩으로 기준률 구간
    rng = np.random.default_rng(SEED)
    bb = {"nonfact": [], "factual": [], "nonfact_star": []}
    for _ in range(B):
        idx = rng.integers(0, n, n)
        lab = np.concatenate([P[i]["lab"] for i in idx])
        t = np.concatenate([np.full(len(P[i]["lab"]), bool(tot[i])) for i in idx])
        bb["nonfact"].append((lab > 0).mean())
        bb["factual"].append((lab == 0).mean())
        bb["nonfact_star"].append((lab[~t] == 1.0).mean())
    res["base_rate_cluster_boot_ci"] = {k: ci(np.array(v)) for k, v in bb.items()}

    # 3. 문단 정보만 가진 오라클 (문단 평균 라벨, 자기 제외 / 포함)
    loo = [(p["lab"].sum() - p["lab"]) / max(len(p["lab"]) - 1, 1) for p in P]
    incl = [np.full(len(p["lab"]), p["lab"].mean()) for p in P]
    allidx = np.arange(n)
    res["oracle_passage_only_LOO"] = metrics(P, loo, allidx)
    res["oracle_passage_only_incl_self"] = metrics(P, incl, allidx)

    # 4. unigram 변형 근사
    uni = {}
    for mode in TOK_RE:
        mx, av = zip(*[unigram_scores(p, 20, mode) for p in P])
        uni[mode] = {"max": list(mx), "avg": list(av)}
    res["unigram_replicate"] = {}
    for mode in TOK_RE:
        for var in ["max", "avg"]:
            m_ap = metrics(P, uni[mode][var], allidx, ap)
            m_tr = metrics(P, uni[mode][var], allidx, pr_auc)
            res["unigram_replicate"][f"{mode}/{var}"] = {"ap": m_ap, "trapz_pr_auc": {k: m_tr[k] for k in ["nonfact", "nonfact_star", "factual"]}}
    # sklearn과 일치 확인 (사전 지정 설정 하나)
    sc = np.concatenate(uni["lower_wordpunct"]["max"])
    y = (lab_all > 0).astype(int)
    pre, rec, _ = precision_recall_curve(y, sc)
    res["metric_impl_check"] = {"ap_mine": ap(y, sc), "ap_sklearn": float(average_precision_score(y, sc)),
                                "trapz_mine": pr_auc(y, sc), "trapz_sklearn": float(sk_auc(rec, pre))}
    res["paper_unigram_max"] = {"nonfact": 85.63, "nonfact_star": 41.04, "factual": 58.47, "pearson": 64.71, "spearman": 64.91}

    main_scores = uni["lower_wordpunct"]["max"]
    # 표본 수 N 곡선 (처음 N개 표본)
    curve = {}
    for N in [1, 2, 3, 4, 6, 8, 10, 15, 20]:
        sN = [unigram_scores(p, N, "lower_wordpunct")[0] for p in P]
        m = metrics(P, sN, allidx)
        curve[N] = {k: round(v, 4) for k, v in m.items()}
    res["unigram_N_curve"] = curve
    # 총 환각 문단 제외 후의 문단 상관, 총 환각 문단 탐지
    keep = np.where(~tot)[0]
    m_keep = metrics(P, main_scores, keep)
    res["unigram_excl_total_hall_passages"] = {"pearson": m_keep["pearson"], "spearman": m_keep["spearman"], "n": int(len(keep))}
    psc = np.array([np.mean(main_scores[i]) for i in range(n)])
    res["unigram_total_hall_passage_auroc"] = roc_auc(tot.astype(int), psc)
    # 문단 내/문단 간 분해: 문단 안 ROC AUC 평균 (두 클래스가 모두 있는 문단)
    def within_auc(score_lists):
        v = []
        for i, p in enumerate(P):
            y = (p["lab"] > 0).astype(int)
            if 0 < y.sum() < len(y):
                v.append(roc_auc(y, score_lists[i]))
        return float(np.mean(v)), len(v)
    pooled = roc_auc((lab_all > 0).astype(int), np.concatenate(main_scores))
    wa, wn = within_auc(main_scores)
    res["unigram_pooled_vs_within_auroc"] = {"pooled": pooled, "within_mean": wa, "within_n_passages": wn}
    res["oracle_LOO_pooled_vs_within_auroc"] = {"pooled": roc_auc((lab_all > 0).astype(int), np.concatenate(loo)),
                                              "within_mean": within_auc(loo)[0]}

    # 5. 단순 기준선 (사전 지정: 뒤쪽 문장과 긴 문장이 더 환각일 것)
    posn = [np.arange(len(p["lab"])) / max(len(p["lab"]) - 1, 1) for p in P]
    lens = [np.array([len(toks(s, "lower_wordpunct")) for s in p["sents"]], float) for p in P]
    base_scores = {"unigram_max": main_scores, "position": posn, "length": lens, "oracle_LOO": loo}
    res["trivial_baselines"] = {k: metrics(P, v, allidx) for k, v in base_scores.items() if k in ("position", "length")}

    # 부트스트랩 (문단 군집, 짝)
    rng = np.random.default_rng(SEED + 1)
    names = list(base_scores)
    bs = boot(P, base_scores, names, rng)
    res["cluster_bootstrap"] = {"B": B, "seed": SEED + 1}
    full = {nm: metrics(P, base_scores[nm], allidx) for nm in names}
    res["cluster_bootstrap"]["point"] = full
    res["cluster_bootstrap"]["ci"] = {nm: {k: ci(v) for k, v in bs[nm].items()} for nm in names}
    keys = ["nonfact", "nonfact_star", "factual", "pearson", "spearman"]
    paired = {}
    for other in ["position", "length", "oracle_LOO"]:
        paired[f"unigram_max - {other}"] = {k: {"diff": full["unigram_max"][k] - full[other][k],
                                               "ci": ci(bs["unigram_max"][k] - bs[other][k])} for k in keys}
    res["cluster_bootstrap"]["paired"] = paired
    # 문장 독립 가정과의 비교: 같은 AP를 문장 단위 부트스트랩으로
    rng2 = np.random.default_rng(SEED + 2)
    y_nf = (lab_all > 0).astype(int)
    s_all = np.concatenate(main_scores)
    iid = []
    for _ in range(B):
        j = rng2.integers(0, S, S)
        iid.append(ap(y_nf[j], s_all[j]))
    res["sentence_iid_bootstrap_nonfact_ap_ci"] = ci(np.array(iid))
    res["cluster_vs_iid_width_ratio_nonfact"] = (res["cluster_bootstrap"]["ci"]["unigram_max"]["nonfact"][1]
                                                 - res["cluster_bootstrap"]["ci"]["unigram_max"]["nonfact"][0]) / (
        res["sentence_iid_bootstrap_nonfact_ap_ci"][1] - res["sentence_iid_bootstrap_nonfact_ap_ci"][0])

    # 표본 오차 대 변형 간 격차 (표 2의 인접 변형 격차)
    ci_w = {k: (res["cluster_bootstrap"]["ci"]["unigram_max"][k][1] - res["cluster_bootstrap"]["ci"]["unigram_max"][k][0]) / 2
            for k in keys}
    res["half_width_unigram_proxy"] = ci_w
    gaps = {}
    order = ["SelfCk-BERTScore", "SelfCk-QA", "SelfCk-Unigram(max)", "SelfCk-NLI", "SelfCk-Prompt"]
    for a, b in zip(order[:-1], order[1:]):
        gaps[f"{b} - {a}"] = [round(T2[b][i] - T2[a][i], 2) for i in range(5)]
    gaps["SelfCk-Prompt - GPT-3 Avg(-logp)"] = [round(T2["SelfCk-Prompt"][i] - T2["GPT-3 Avg(-logp)"][i], 2) for i in range(5)]
    res["adjacent_variant_gaps_table2"] = gaps

    res["table_checks"] = table_checks()
    res["correlation_sections"] = corr_sections(n)
    OUT.write_text(json.dumps(clean(res), indent=1, ensure_ascii=False))
    print("saved", OUT)


if __name__ == "__main__":
    main()
