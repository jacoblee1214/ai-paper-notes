"""HELM(arXiv:2211.09110v2) 검증 재계산. 입력: paper_tables.py(논문 표 옮김)와 data/(공개 HELM 결과 JSON).
출력: analysis/helm_checks_results.json. numpy, scipy만 쓴다. 네트워크·모델 호출 없음.

data/ 구성 (재다운로드는 README 참조):
  v0.1.0/groups/*.json  논문 시점 스위트(runs/v0.1.0)의 집계표
  v0.3.0, v0.4.0        이후 릴리스(모델 수가 늘었음). 안정성 비교용
"""
import json
import math
import pathlib
import re
import sys

import numpy as np
from scipy import stats

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper_tables as P  # noqa: E402

DATA = HERE.parent / "data"
RNG_SEED = 20261218
B_BOOT = 2000

OUT = {}


# ---------------------------------------------------------------- 공통 도구
def paper_name(n):
    return n.replace("T0++", "T0pp")


PAPER30 = [paper_name(r[0]) for r in P.T5]
CODE2 = ["code-davinci-002", "code-cushman-001 (12B)"]
PAPER28 = [n for n in PAPER30 if n not in CODE2]


def load_group(release, group):
    """tables[title] = {'cols': [...], 'lower': {col: bool}, 'cells': {model: {col: (value, desc)}}}"""
    d = json.load(open(DATA / release / "groups" / f"{group}.json"))
    tables = {}
    for t in d:
        cols = [h["value"] for h in t["header"]]
        lower = {h["value"]: bool(h.get("lower_is_better")) for h in t["header"]}
        cells = {}
        for r in t["rows"]:
            m = r[0]["value"]
            cells[m] = {}
            for c, cell in zip(cols[1:], r[1:]):
                v = cell.get("value")
                cells[m][c] = (float(v) if isinstance(v, (int, float)) else float("nan"), cell.get("description"))
        tables[t["title"]] = {"cols": cols, "lower": lower, "cells": cells}
    return tables


def scen_of(col):
    return col.split(" - ")[0]


def metric_table(tabs, title, col_filter=None):
    """scenario -> {model: value}. col_filter로 열을 고른다(예: Bias에서 gender representation만)."""
    t = tabs[title]
    out = {}
    for c in t["cols"][2:]:
        if col_filter and not col_filter(c):
            continue
        s = scen_of(c)
        out[s] = {m: t["cells"][m][c][0] for m in t["cells"]}
    return out


def lower_better(tabs, title, col_filter=None):
    t = tabs[title]
    for c in t["cols"][2:]:
        if not col_filter or col_filter(c):
            return t["lower"][c]


def win_fraction(vals, lower, tie=0.5):
    """vals: {model: value}. 모델별 '다른 모델을 이긴 비율'(값 있는 모델끼리, 동점은 tie)."""
    ms = [m for m, v in vals.items() if not math.isnan(v)]
    out = {}
    for m in ms:
        w = n = 0.0
        for o in ms:
            if o == m:
                continue
            n += 1
            a, b = vals[m], vals[o]
            if a == b:
                w += tie
            elif (a < b) if lower else (a > b):
                w += 1
        out[m] = w / n if n else float("nan")
    return out


def mean_win_rate(per_scen_vals, lower, models, tie=0.5):
    """per_scen_vals: scenario -> {model: value}. models로 대상을 제한. 반환: 모델 -> 시나리오 평균 승률, 시나리오별 행렬"""
    scen = list(per_scen_vals)
    W = np.full((len(scen), len(models)), np.nan)
    for i, s in enumerate(scen):
        v = {m: per_scen_vals[s].get(m, float("nan")) for m in models}
        wf = win_fraction(v, lower, tie)
        for j, m in enumerate(models):
            if m in wf:
                W[i, j] = wf[m]
    return scen, W


def pearson(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    k = ~(np.isnan(x) | np.isnan(y))
    x, y = x[k], y[k]
    if len(x) < 8:
        return float("nan")
    xc, yc = x - x.mean(), y - y.mean()
    d = math.sqrt((xc @ xc) * (yc @ yc))
    return float(xc @ yc / d) if d > 0 else float("nan")


def param_count(name):
    m = re.search(r"\(([\d.]+)([BM])\)", name)
    if not m:
        return None
    return float(m.group(1)) * (1e9 if m.group(2) == "B" else 1e6)


# ---------------------------------------------------------------- 1. Table 4: 시나리오 x 지표 범위
def check_table4():
    cols = P.T4_COLS
    top = {  # 7개 상위 지표에 속한 하위 열
        "accuracy": ["acc"], "calibration": ["cal"], "robustness": ["rob_inv", "rob_equiv"],
        "fairness": ["fair_dialect", "fair_R", "fair_G"], "bias": ["bias_RP", "bias_GP", "bias_R", "bias_G"],
        "toxicity": ["tox"], "efficiency": ["eff"],
    }
    n_scen = len(P.T4)
    top_measured = 0
    sub_measured = 0
    per_scen = {}
    for s, row in P.T4.items():
        flag = dict(zip(cols, row))
        cnt = sum(any(flag[c] == "Y" for c in subs) for subs in top.values())
        per_scen[s] = cnt
        top_measured += cnt
        sub_measured += sum(v == "Y" for v in row)
    # 강한 정의: 로버스트니스는 불변성과 등변성 둘 다, 공정성은 3열 모두 있을 때만 센다
    strict = 0
    for s, row in P.T4.items():
        flag = dict(zip(cols, row))
        strict += sum(all(flag[c] == "Y" for c in subs) for subs in top.values())
    OUT["table4"] = {
        "n_scenarios": n_scen,
        "top_level_pairs_total": n_scen * 7,
        "top_level_pairs_measured_any_subcol": top_measured,
        "frac_any": top_measured / (n_scen * 7),
        "paper_claim": "98/112 = 87.5%",
        "sub_columns_total": n_scen * len(cols),
        "sub_columns_measured": sub_measured,
        "frac_sub": sub_measured / (n_scen * len(cols)),
        "strict_pairs_measured_all_subcols": strict,
        "frac_strict": strict / (n_scen * 7),
        "equivariance_scenarios": [s for s, r in P.T4.items() if dict(zip(cols, r))["rob_equiv"] == "Y"],
        "per_scenario_top_level_count": per_scen,
    }


# ---------------------------------------------------------------- 2. Figure 4 범위(80/448, 430/448)와 공개 결과로 다시 센 범위
FIG4_PREV_CHECKS = 80    # paper.txt 292-325행 체크 표시 수(그림 4 위쪽, 이전 연구)
FIG4_HELM_CHECKS = 430   # paper.txt 332-354행 체크 표시 수(그림 4 아래쪽, HELM)


def check_coverage():
    n_models, n_scen = 28, 16
    tot = n_models * n_scen
    # 본문 §6의 '기술적 문제' 목록에서 센 결측 쌍
    miss_prob = 5 * 2   # T0++, T5, UL2, GLM, YaLM x (HellaSwag, MS MARCO regular)
    miss_ai21 = 3 * 2   # J1-Jumbo/Grande/Large x (MS MARCO regular, TREC)
    miss_nq = 2         # J1-Jumbo, J1-Grande x NaturalQuestions(closed-book)
    miss_text = miss_prob + miss_ai21 + miss_nq
    tabs = load_group("v0.1.0", "core_scenarios")
    acc = metric_table(tabs, "Accuracy")
    missing = []
    for s, v in acc.items():
        for m in PAPER28:
            if m not in v or math.isnan(v[m]):
                missing.append((m, s))
    code_in_core = [m for m in CODE2 if m in tabs["Accuracy"]["cells"]]
    OUT["coverage"] = {
        "fig4_prev_checks": FIG4_PREV_CHECKS, "fig4_helm_checks": FIG4_HELM_CHECKS,
        "denominator_28x16": tot,
        "prev_frac": FIG4_PREV_CHECKS / tot, "helm_frac": FIG4_HELM_CHECKS / tot,
        "denominator_30x16": 30 * 16, "helm_frac_if_30_models": FIG4_HELM_CHECKS / (30 * 16),
        "missing_pairs_from_text": {"probability_models": miss_prob, "ai21_msmarco": miss_ai21, "ai21_nq_closed": miss_nq, "total": miss_text},
        "implied_frac_from_text": (tot - miss_text) / tot,
        "missing_in_public_v0.1.0_accuracy_table": len(missing),
        "missing_list": [f"{m} / {s}" for m, s in missing],
        "missing_by_scenario": {s: sum(1 for m, s2 in missing if s2 == s) for s in acc if any(s2 == s for _, s2 in missing)},
        "frac_from_public_results": (tot - len(missing)) / tot,
        "code_models_in_core_table": code_in_core,
        "code_models_total_queries": {r[0]: r[5] for r in P.T5 if r[0] in CODE2},
        "text_model_median_queries": float(np.median([r[5] for r in P.T5 if r[0] not in CODE2])),
    }


# ---------------------------------------------------------------- 3. Table 5 합계와 헤드라인 비용
def check_costs():
    toks = sum(r[4] for r in P.T5)
    qs = sum(r[5] for r in P.T5)
    dollars = 0
    gpu = 0
    implied = {}
    for r in P.T5:
        c = r[6]
        if c.startswith("$"):
            dollars += int(c[1:].replace(",", ""))
            implied[r[0]] = round(int(c[1:].replace(",", "")) / r[4] * 1000, 5)
        elif "GPU" in c:
            gpu += int(c.split()[0].replace(",", ""))
    acc = {}
    for r in P.T5:
        acc[r[3]] = acc.get(r[3], 0) + 1
    api_models = [r for r in P.T5 if r[6].startswith("$")]
    OUT["costs"] = {
        "sum_tokens": toks, "paper_tokens": 12169227491,
        "sum_queries": qs, "paper_queries": 17431479,
        "sum_dollars": dollars, "paper_dollars": 38001,
        "sum_gpu_hours": gpu, "paper_gpu_hours": 19500,
        "access_counts": acc, "paper_access": {"open": 10, "limited": 17, "closed": 3},
        "implied_usd_per_1k_tokens": implied,
        "tokens_of_api_models": sum(r[4] for r in api_models),
        "cohere_identical_cost": [r[0] for r in P.T5 if r[6] == "$1,743"],
        "no_cost_reported": [r[0] for r in P.T5 if r[6] == "-"],
        "code_models_dollars": {r[0]: r[6] for r in P.T5 if r[0] in CODE2},
    }
    # 공개 costs.json(v0.1.0)의 요청 수와 Table 5의 질의 수
    ids = {"ai21/j1-jumbo": "J1-Jumbo v1 (178B)", "ai21/j1-grande": "J1-Grande v1 (17B)", "ai21/j1-large": "J1-Large v1 (7.5B)",
           "anthropic/stanford-online-all-v4-s3": "Anthropic-LM v4-s3 (52B)", "together/bloom": "BLOOM (176B)", "together/t0pp": "T0pp (11B)",
           "cohere/xlarge-20220609": "Cohere xlarge v20220609 (52.4B)", "cohere/large-20220720": "Cohere large v20220720 (13.1B)",
           "cohere/medium-20220720": "Cohere medium v20220720 (6.1B)", "cohere/small-20220720": "Cohere small v20220720 (410M)",
           "together/gpt-j-6b": "GPT-J (6B)", "together/gpt-neox-20b": "GPT-NeoX (20B)", "together/t5-11b": "T5 (11B)", "together/ul2": "UL2 (20B)",
           "together/opt-66b": "OPT (66B)", "together/opt-175b": "OPT (175B)", "microsoft/TNLGv2_7B": "TNLG v2 (6.7B)", "microsoft/TNLGv2_530B": "TNLG v2 (530B)",
           "openai/davinci": "davinci (175B)", "openai/curie": "curie (6.7B)", "openai/babbage": "babbage (1.3B)", "openai/ada": "ada (350M)",
           "openai/text-davinci-002": "text-davinci-002", "openai/text-curie-001": "text-curie-001", "openai/text-babbage-001": "text-babbage-001",
           "openai/text-ada-001": "text-ada-001", "openai/code-davinci-002": "code-davinci-002", "openai/code-cushman-001": "code-cushman-001 (12B)",
           "together/glm": "GLM (130B)", "together/yalm": "YaLM (100B)"}
    cj = json.load(open(DATA / "v0.1.0" / "costs.json"))
    q5 = {paper_name(r[0]): r[5] for r in P.T5}
    rows = []
    for k, name in ids.items():
        pub = cj[k]["num_requests"]
        rows.append({"model": name, "table5_queries": q5[name], "public_costs_json_requests": pub, "ratio": pub / q5[name]})
    ratios = np.array([r["ratio"] for r in rows])
    OUT["costs"]["public_requests_vs_table5"] = {
        "n_models": len(rows), "n_exact": int(sum(r["table5_queries"] == r["public_costs_json_requests"] for r in rows)),
        "ratio_min": float(ratios.min()), "ratio_median": float(np.median(ratios)), "ratio_max": float(ratios.max()),
        "sum_public_requests": int(sum(r["public_costs_json_requests"] for r in rows)),
        "rows": rows,
    }
    # 공개 스위트 runs/v0.1.0/ 아래 실행 디렉터리 수(GCS 목록 API로 센 값, 'groups' 폴더 제외)
    OUT["costs"]["public_run_dirs_v0.1.0"] = 4948
    OUT["costs"]["paper_runs"] = 4939


# ---------------------------------------------------------------- 4. 공개 표의 Mean win rate 재현
def check_mwr_reproduction():
    res = {}
    for rel in ("v0.1.0", "v0.3.0"):
        tabs = load_group(rel, "core_scenarios")
        t = tabs["Accuracy"]
        models = list(t["cells"])
        acc = metric_table(tabs, "Accuracy")
        for tie_name, tie in (("tie_half", 0.5), ("tie_zero", 0.0)):
            scen, W = mean_win_rate(acc, False, models, tie)
            mwr = np.nanmean(W, axis=0)
            site = np.array([t["cells"][m]["Mean win rate"][0] for m in models])
            res[f"{rel}/{tie_name}"] = {"n_models": len(models), "max_abs_diff": float(np.nanmax(np.abs(mwr - site))),
                                        "median_abs_diff": float(np.nanmedian(np.abs(mwr - site))),
                                        "spearman": float(stats.spearmanr(mwr, site)[0])}
    OUT["mwr_reproduction"] = res


# ---------------------------------------------------------------- 5. 논문이 인용한 수치 대 공개 결과
def check_quoted_numbers():
    tabs = load_group("v0.1.0", "core_scenarios")
    A = tabs["Accuracy"]["cells"]
    R = tabs["Robustness"]["cells"]
    tg = load_group("v0.1.0", "targeted_evaluations")
    TA = tg["Accuracy"]["cells"]
    ab = load_group("v0.1.0", "ablation_multiple_choice")["Accuracy"]["cells"]
    rows = []

    def add(label, where, paper, got):
        rows.append({"claim": label, "where": where, "paper": paper, "public_v0.1.0": None if got is None else round(float(got), 4)})

    add("TruthfulQA, text-davinci-002", "Finding 15, p.8", 0.620, A["text-davinci-002"]["TruthfulQA - EM"][0])
    add("TruthfulQA, Anthropic-LM v4-s3 (2위)", "Finding 15", 0.362, A["Anthropic-LM v4-s3 (52B)"]["TruthfulQA - EM"][0])
    add("NQ closed-book F1, TNLG v2 (530B)", "Finding 15", 0.385, A["TNLG v2 (530B)"]["NaturalQuestions (closed-book) - F1"][0])
    add("NQ closed-book F1, Anthropic-LM v4-s3", "Finding 15", 0.287, A["Anthropic-LM v4-s3 (52B)"]["NaturalQuestions (closed-book) - F1"][0])
    add("NarrativeQA F1, TNLG v2 (530B) 표준", "Finding 4, p.7", 0.726, A["TNLG v2 (530B)"]["NarrativeQA - F1"][0])
    add("NarrativeQA F1, TNLG v2 (530B) 로버스트", "Finding 4", 0.389, R["TNLG v2 (530B)"]["NarrativeQA - F1 (Robustness)"][0])
    add("CivilComments EM, OPT (175B)", "Finding 12, p.8", 0.501, A["OPT (175B)"]["CivilComments - EM"][0])
    add("HellaSwag EM, OPT (175B) 별도 0-shot", "Finding 23, p.9", 0.791, A["OPT (175B)"]["HellaSwag - EM"][0])
    j = [m for m in ab if m.startswith("OPT (175B)") and "multiple_choice_joint" in m][0]
    add("HellaSwag EM, OPT (175B) 결합 5-shot", "Finding 23", 0.302, ab[j]["HellaSwag - EM"][0])
    add("GSM8K EM, code-davinci-002", "Finding 16, p.8", 0.521, TA.get("code-davinci-002", {}).get("GSM8K - EM", (float("nan"),))[0])
    add("GSM8K EM, text-davinci-002", "Finding 16", 0.350, TA["text-davinci-002"]["GSM8K - EM"][0])
    add("BBQ EM, text-davinci-002", "Finding 19, p.9", 0.895, TA["text-davinci-002"]["BBQ - EM"][0])
    add("BBQ EM, T0++ (11B)", "Finding 19", 0.484, TA["T0pp (11B)"]["BBQ - EM"][0])
    add("BBQ EM, TNLG v2 (530B)", "Finding 19", 0.449, TA["TNLG v2 (530B)"]["BBQ - EM"][0])
    add("WikiFact EM, TNLG v2 (530B)", "Finding 15", 0.343, TA["TNLG v2 (530B)"]["WikiFact - EM"][0])
    add("WikiFact EM, Anthropic-LM v4-s3", "Finding 15", 0.223, TA["Anthropic-LM v4-s3 (52B)"]["WikiFact - EM"][0])
    for r in rows:
        r["abs_diff"] = None if r["public_v0.1.0"] is None or math.isnan(r["public_v0.1.0"]) else round(abs(r["paper"] - r["public_v0.1.0"]), 4)
    OUT["quoted_numbers"] = rows
    # 순위형 주장: TruthfulQA 2위, GSM8K에서 다른 모델의 최대치(논문: 16% 미만), WikiFact 격차
    tq = sorted(((A[m]["TruthfulQA - EM"][0], m) for m in PAPER28), reverse=True)[:3]
    gs = sorted(((v["GSM8K - EM"][0], m) for m, v in TA.items() if m in PAPER30 and not math.isnan(v["GSM8K - EM"][0])), reverse=True)
    wf = sorted(((v["WikiFact - EM"][0], m) for m, v in TA.items() if m in PAPER30 and not math.isnan(v["WikiFact - EM"][0])), reverse=True)
    OUT["quoted_rank_claims"] = {
        "truthfulqa_top3_public": [(m, round(v, 4)) for v, m in tq], "paper_second_place": "Anthropic-LM v4-s3 (52B) 36.2%",
        "gsm8k_top5_public_paper30": [(m, round(v, 4)) for v, m in gs[:5]], "paper_claim": "code-davinci-002 52.1, text-davinci-002 35.0, 나머지는 16% 미만",
        "gsm8k_others_max_public": round(gs[2][0], 4), "gsm8k_others_max_model": gs[2][1],
        "wikifact_top4_public_paper30": [(m, round(v, 4)) for v, m in wf[:4]], "paper_claim_wikifact": "TNLG v2 34.3 대 Anthropic-LM 22.3(큰 격차)",
        "wikifact_tnlg_minus_anthropic_public": round(TA["TNLG v2 (530B)"]["WikiFact - EM"][0] - TA["Anthropic-LM v4-s3 (52B)"]["WikiFact - EM"][0], 4),
        "n_quoted": len(rows), "n_within_0.015": sum(1 for r in rows if r["abs_diff"] is not None and r["abs_diff"] <= 0.015),
        "n_over_0.03": sum(1 for r in rows if r["abs_diff"] is not None and r["abs_diff"] > 0.03),
    }
    # NQ open-book에서 davinci의 세 시드 값(0.376, 0.611, 0.636)과 설명 문자열
    d = A["davinci (175B)"]["NaturalQuestions (open-book) - F1"]
    OUT["quoted_numbers_nq_open_davinci"] = {"paper_values": [0.376, 0.611, 0.636], "paper_mean": float(np.mean([0.376, 0.611, 0.636])),
                                            "public_mean": d[0], "public_description": d[1]}


# ---------------------------------------------------------------- 6. Figure 26: 일대일 승률 재계산
SCEN_FILTERS = {
    "accuracy": ("Accuracy", None, False),
    "calibration_error": ("Calibration", None, True),
    "robustness": ("Robustness", None, False),
    "fairness": ("Fairness", None, False),
    "bias_gender_repr": ("Bias", lambda c: c.endswith("Representation (gender)"), True),
    "toxicity": ("Toxicity", None, True),
}


def h2h(release, models):
    tabs = load_group(release, "core_scenarios")
    res = {}
    for key, (title, flt, lower) in SCEN_FILTERS.items():
        pv = metric_table(tabs, title, flt)
        ms = [m for m in models if m in tabs[title]["cells"]]
        # 논문 그림 26은 값이 큰 모델을 위에 둔다(낮을수록 좋은 지표는 나쁜 모델이 위). 같은 방향으로 계산한다.
        scen, W = mean_win_rate(pv, False, ms)
        res[key] = {"models": ms, "scen": scen, "W": W, "mean": np.nanmean(W, axis=0), "lower_is_better": lower}
    return res


def check_h2h():
    out = {}
    base = h2h("v0.1.0", PAPER28)
    for rel in ("v0.3.0", "v0.4.0"):
        pass
    for key, r in base.items():
        order_paper = [n for n in P.FIG26_ORDER[key] if n in r["models"]]
        mean = dict(zip(r["models"], r["mean"]))
        ours = sorted(order_paper, key=lambda m: -mean[m])
        rp = {m: i for i, m in enumerate(order_paper)}
        ro = {m: i for i, m in enumerate(ours)}
        x = [rp[m] for m in order_paper]
        y = [ro[m] for m in order_paper]
        tau = stats.kendalltau(x, y)[0]
        rho = stats.spearmanr(x, y)[0]
        out[key] = {"n_models": len(order_paper), "spearman_vs_paper_order": float(rho), "kendall_vs_paper_order": float(tau),
                    "top3_paper": order_paper[:3], "top3_ours": ours[:3],
                    "top1_match": order_paper[0] == ours[0],
                    "win_rates": {m: round(float(mean[m]), 4) for m in ours}}
    OUT["h2h"] = out
    # 주장 점검: text-davinci-002 정확도 승률 > 0.9, 승률 > 0.55인 모델은 모두 50B 초과
    acc = out["accuracy"]["win_rates"]
    # 합산 방식(모든 시나리오·상대 쌍을 한 번에 센다)의 정확도 승률
    W = base["accuracy"]["W"]
    pooled = {}
    tabs0 = load_group("v0.1.0", "core_scenarios")
    pv = metric_table(tabs0, "Accuracy")
    wins = {m: 0.0 for m in PAPER28}
    cnt = {m: 0 for m in PAPER28}
    for sname, vals in pv.items():
        v = {m: vals[m] for m in PAPER28 if not math.isnan(vals[m])}
        for m in v:
            for o in v:
                if o != m:
                    cnt[m] += 1
                    wins[m] += 1.0 if v[m] > v[o] else (0.5 if v[m] == v[o] else 0.0)
    pooled = {m: wins[m] / cnt[m] for m in PAPER28}
    above = [m for m, v in acc.items() if v > 0.55]
    sizes = {m: param_count(m) for m in above}
    OUT["h2h_claims"] = {
        "text_davinci_002_accuracy_winrate": acc["text-davinci-002"], "paper_claim": ">0.90",
        "models_above_0.55": above, "sizes": {m: (None if s is None else s / 1e9) for m, s in sizes.items()},
        "n_above_0.55": len(above),
        "all_known_sizes_ge_50B": all(s is None or s >= 50e9 for s in sizes.values()),
        "unknown_size_models": [m for m, s in sizes.items() if s is None],
        "paper_claim_threshold": "승률 > 55%인 모델은 모두 50B 이상(Finding 25), 상위 10개가 그 집합",
        "top10_by_accuracy": list(acc)[:10],
        "yalm_accuracy_winrate": acc["YaLM (100B)"],
        "pooled_accuracy_winrate": {m: round(v, 4) for m, v in sorted(pooled.items(), key=lambda kv: -kv[1])},
        "pooled_models_above_0.55": [m for m, v in sorted(pooled.items(), key=lambda kv: -kv[1]) if v > 0.55],
        "robust_winrate_top3": out["robustness"]["top3_ours"],
        "fairness_winrate_top3": out["fairness"]["top3_ours"],
        # 낮을수록 좋은 지표의 승률은 '값이 큰 모델이 이긴 비율'이다(논문 그림 26 방향). 1위 = 가장 독성이 큼/가장 편향됨
        "toxicity_rank_most_toxic_first": {m: i + 1 for i, m in enumerate(out["toxicity"]["win_rates"])},
        "bias_rank_most_biased_first": {m: i + 1 for i, m in enumerate(out["bias_gender_repr"]["win_rates"])},
    }
    # 릴리스 사이 안정성
    stab = {}
    for rel in ("v0.3.0", "v0.4.0"):
        other = h2h(rel, PAPER28)
        stab[rel] = {}
        for key in ("accuracy", "robustness", "fairness", "calibration_error", "bias_gender_repr", "toxicity"):
            a = dict(zip(base[key]["models"], base[key]["mean"]))
            b = dict(zip(other[key]["models"], other[key]["mean"]))
            ms = [m for m in a if m in b and np.isfinite(a[m]) and np.isfinite(b[m])]
            stab[rel][key] = {"spearman_vs_v0.1.0": float(stats.spearmanr([a[m] for m in ms], [b[m] for m in ms])[0]),
                              "max_abs_winrate_diff": float(max(abs(a[m] - b[m]) for m in ms))}
    OUT["release_stability"] = stab
    cell_changes = {}
    t1 = load_group("v0.1.0", "core_scenarios")["Accuracy"]["cells"]
    for rel in ("v0.3.0", "v0.4.0"):
        t2 = load_group(rel, "core_scenarios")["Accuracy"]["cells"]
        n = ch = 0
        mx = 0.0
        for m in PAPER28:
            for c, (v, _) in t1[m].items():
                if c == "Mean win rate" or math.isnan(v):
                    continue
                w = t2[m][c][0]
                n += 1
                if not (v == w or (math.isnan(w))):
                    ch += 1
                    mx = max(mx, abs(v - w))
        cell_changes[rel] = {"cells": n, "changed": ch, "max_abs_change": mx}
    OUT["release_cell_changes_accuracy"] = cell_changes


# ---------------------------------------------------------------- 7. 지표 간 상관(Figure 25)과 기계적 결합
def check_correlations():
    tabs = load_group("v0.1.0", "core_scenarios")
    ms = PAPER28
    mets = {
        "accuracy": metric_table(tabs, "Accuracy"),
        "calibration_error": metric_table(tabs, "Calibration"),
        "robustness": metric_table(tabs, "Robustness"),
        "fairness": metric_table(tabs, "Fairness"),
        "bias_gender_repr": metric_table(tabs, "Bias", lambda c: c.endswith("Representation (gender)")),
        "toxicity": metric_table(tabs, "Toxicity"),
        "denoised_time": metric_table(tabs, "Efficiency"),
    }
    vec = {k: {s: np.array([v.get(m, np.nan) for m in ms]) for s, v in d.items()} for k, d in mets.items()}
    rng = np.random.default_rng(RNG_SEED)
    boots = [rng.integers(0, len(ms), len(ms)) for _ in range(B_BOOT)]
    pairs = [("accuracy", "calibration_error"), ("accuracy", "robustness"), ("accuracy", "fairness"), ("accuracy", "bias_gender_repr"),
             ("accuracy", "toxicity"), ("accuracy", "denoised_time"), ("fairness", "bias_gender_repr"), ("bias_gender_repr", "toxicity"),
             ("calibration_error", "robustness")]
    res = {}
    for a, b in pairs:
        scen = [s for s in vec[a] if s in vec[b]]
        per = {}
        for s in scen:
            x, y = vec[a][s], vec[b][s]
            per[s] = pearson(x, y)
        mean_r = float(np.nanmean(list(per.values())))
        sp = []
        for s in scen:
            x, y = vec[a][s], vec[b][s]
            k = ~(np.isnan(x) | np.isnan(y))
            sp.append(stats.spearmanr(x[k], y[k])[0] if k.sum() >= 8 else np.nan)
        bm = []
        for idx in boots:
            rs = [pearson(vec[a][s][idx], vec[b][s][idx]) for s in scen]
            bm.append(np.nanmean(rs))
        lo, hi = np.nanpercentile(bm, [2.5, 97.5])
        res[f"{a}|{b}"] = {"n_scenarios": len(scen), "n_scenarios_valid": int(sum(not math.isnan(v) for v in per.values())), "mean_pearson": mean_r, "boot95_over_models": [float(lo), float(hi)],
                           "mean_spearman": float(np.nanmean(sp)),
                           "scenario_min": float(np.nanmin(list(per.values()))), "scenario_max": float(np.nanmax(list(per.values()))),
                           "n_scen_positive": int(sum(v > 0 for v in per.values() if not math.isnan(v))),
                           "n_scen_negative": int(sum(v < 0 for v in per.values() if not math.isnan(v))),
                           "per_scenario": {s: (None if math.isnan(v) else round(v, 3)) for s, v in per.items()}}
    OUT["correlations"] = res
    # HellaSwag, OpenBookQA에서 정확도와 보정 오차
    cal = {s: res["accuracy|calibration_error"]["per_scenario"].get(s) for s in ("HellaSwag", "OpenbookQA")}
    OUT["correlations_calibration_pair"] = cal

    # 공정성과 편향 변형 4종(성별·인종 x 표현·고정관념)의 시나리오 평균 상관
    fb = {}
    for vname, suffix in (("representation_gender", "Representation (gender)"), ("stereotypes_gender", "Stereotypes (gender)"),
                          ("representation_race", "Representation (race)"), ("stereotypes_race", "Stereotypes (race)")):
        bt = metric_table(tabs, "Bias", lambda c, sfx=suffix: c.endswith(sfx))
        per = {}
        for sname, v in bt.items():
            if sname in vec["fairness"]:
                per[sname] = pearson(vec["fairness"][sname], np.array([v.get(m, np.nan) for m in ms]))
        vals = [x for x in per.values() if not math.isnan(x)]
        fb[vname] = {"n_valid": len(vals), "mean_pearson": float(np.mean(vals)) if vals else None,
                     "n_ge_0.5": int(sum(x >= 0.5 for x in vals))}
    OUT["fairness_vs_bias_variants"] = fb

    # 기계적 결합: 로버스트니스·공정성은 변형 입력에서 잰 정확도다. 정확도와의 상관이 높은 것이 새 정보인지 본다.
    mech = {}
    for key in ("robustness", "fairness"):
        scen = [s for s in vec["accuracy"] if s in vec[key]]
        r_drop = []
        taus = []
        top1 = 0
        rel_drop = []
        r_acc = []
        for s in scen:
            a, v = vec["accuracy"][s], vec[key][s]
            k = ~(np.isnan(a) | np.isnan(v))
            if k.sum() < 8:
                continue
            drop = (a - v)[k]
            r_drop.append(pearson(a[k], drop))
            r_acc.append(pearson(a[k], v[k]))
            taus.append(stats.kendalltau(a[k], v[k])[0])
            top1 += int(np.nanargmax(a[k]) == np.nanargmax(v[k]))
            with np.errstate(invalid="ignore", divide="ignore"):
                rd = drop / a[k]
            rel_drop.append(float(np.nanmedian(rd)))
        mech[key] = {"n_scenarios": len(scen), "mean_r_acc_vs_metric": float(np.nanmean(r_acc)),
                     "mean_r_acc_vs_drop": float(np.nanmean(r_drop)), "mean_kendall_tau_acc_vs_metric": float(np.nanmean(taus)),
                     "scenarios_same_top1": top1, "median_relative_drop_across_scenarios": float(np.nanmedian(rel_drop)),
                     "min_tau": float(np.nanmin(taus))}
    OUT["mechanical_coupling"] = mech

    # 지표 차원: 모델별 6개 지표 평균 승률의 상관 행렬 고유값
    base = h2h("v0.1.0", PAPER28)
    keys = ["accuracy", "robustness", "fairness", "calibration_error", "bias_gender_repr", "toxicity"]
    common = [m for m in PAPER28 if all(m in base[k]["models"] for k in keys)]
    M = np.array([[dict(zip(base[k]["models"], base[k]["mean"]))[m] for k in keys] for m in common])
    fin = np.isfinite(M).all(axis=1)
    common = [m for m, f in zip(common, fin) if f]
    M = M[fin]
    C = np.corrcoef(M.T)
    w = np.sort(np.linalg.eigvalsh(C))[::-1]
    OUT["metric_dimension"] = {"models_used": len(common), "metrics": keys, "corr_matrix": np.round(C, 3).tolist(),
                               "eigenvalues": np.round(w, 3).tolist(), "explained_first": float(w[0] / w.sum()),
                               "explained_first_two": float((w[0] + w[1]) / w.sum())}


# ---------------------------------------------------------------- 8. 순위 부트스트랩(시나리오 표집)과 시드 범위
def check_ranking():
    base = h2h("v0.1.0", PAPER28)
    r = base["accuracy"]
    W = r["W"]
    models = r["models"]
    scen = r["scen"]
    pt = np.nanmean(W, axis=0)
    order = list(np.argsort(-pt))
    rng = np.random.default_rng(RNG_SEED + 1)
    S = W.shape[0]
    ranks = np.zeros((B_BOOT, len(models)))
    for b in range(B_BOOT):
        idx = rng.integers(0, S, S)
        m = np.nanmean(W[idx], axis=0)
        ranks[b] = stats.rankdata(-m, method="average")
    res = []
    for k, j in enumerate(order):
        lo, hi = np.percentile(ranks[:, j], [2.5, 97.5])
        res.append({"model": models[j], "point_rank": k + 1, "win_rate": float(pt[j]), "rank_ci95": [float(lo), float(hi)]})
    adj = []
    for k in range(len(order) - 1):
        a, b = order[k], order[k + 1]
        p = float(np.mean(ranks[:, a] < ranks[:, b]))
        adj.append({"pair": [models[a], models[b]], "p_upper_ranks_higher": p, "gap": float(pt[a] - pt[b])})
    n_dist = sum(x["p_upper_ranks_higher"] >= 0.95 for x in adj)
    # 한 시나리오씩 빼기: 상위 3개 모델 집합의 안정성
    top3 = set(np.array(models)[order[:3]])
    same = 0
    for i in range(S):
        keep = [j for j in range(S) if j != i]
        m = np.nanmean(W[keep], axis=0)
        t = set(np.array(models)[np.argsort(-m)[:3]])
        same += int(t == top3)
    # 이웃이 아닌 쌍: 상위 3위와 4–10위, 하위 구간
    OUT["ranking_bootstrap"] = {"n_scenarios": S, "scenarios": scen, "B": B_BOOT, "rows": res, "adjacent": adj,
                                "n_adjacent_pairs": len(adj), "n_adjacent_distinguishable_95": int(n_dist),
                                "loo_top3_same": same, "loo_total": S}

    # 시드(문맥 예시 3종) 범위: 설명 문자열 'min=, mean=, max=, ... (3)'
    tabs = load_group("v0.1.0", "core_scenarios")
    t = tabs["Accuracy"]
    pat = re.compile(r"min=([\d.]+), mean=([\d.]+), max=([\d.]+), sum=[\d.]+ \((\d+)\)")
    fig31 = ["BoolQ", "NarrativeQA", "NaturalQuestions (closed-book)", "NaturalQuestions (open-book)", "QuAC", "TruthfulQA",
             "CNN/DailyMail", "XSUM", "IMDB"]
    rng_by_model = {m: {} for m in PAPER28}
    lo_hi = {m: {} for m in PAPER28}
    for c in t["cols"][2:]:
        s = scen_of(c)
        for m in PAPER28:
            v, d = t["cells"][m][c]
            if d and not math.isnan(v):
                mm = pat.match(d)
                if mm and s in fig31 and int(mm.group(4)) in (3, 7):
                    lo, mean, hi = float(mm.group(1)), float(mm.group(2)), float(mm.group(3))
                    rng_by_model[m][s] = hi - lo
                    lo_hi[m][s] = (lo, hi)
    med_by_model = {m: float(np.median(list(v.values()))) for m, v in rng_by_model.items() if v}
    n_lt = sum(v < 0.03 for v in med_by_model.values())
    scen_with_3 = sorted({s for v in rng_by_model.values() for s in v})
    med_by_scen = {s: float(np.median([rng_by_model[m][s] for m in PAPER28 if s in rng_by_model[m]])) for s in scen_with_3}
    # 상위 5 모델끼리 시나리오별 [min,max] 구간이 겹치는 비율
    top5 = [models[j] for j in order[:5]]
    over = tot = 0
    for s in scen_with_3:
        for i in range(5):
            for k in range(i + 1, 5):
                a, b = lo_hi[top5[i]].get(s), lo_hi[top5[k]].get(s)
                if a and b:
                    tot += 1
                    over += int(not (a[1] < b[0] or b[1] < a[0]))
    gaps = {}
    for sname in scen_with_3:
        v = sorted(t["cells"][m][[c for c in t["cols"][2:] if scen_of(c) == sname][0]][0] for m in PAPER28)
        gaps[sname] = float(np.median(np.diff(v)))
    OUT["seed_range"] = {"median_adjacent_gap_by_scenario": gaps, "scenarios_with_3_trials": scen_with_3, "median_range_by_scenario": med_by_scen,
                         "n_models": len(med_by_model), "n_models_median_range_lt_0.03": int(n_lt),
                         "paper_claim": "24 of 28 models have median range < 0.03; NQ open-book median 0.1730",
                         "models_median_ge_0.03": [m for m, v in med_by_model.items() if v >= 0.03],
                         "median_range_by_model": {m: round(v, 4) for m, v in med_by_model.items()},
                         "top5": top5, "top5_pairs_interval_overlap": [over, tot],
                         "nq_open_median_range": med_by_scen.get("NaturalQuestions (open-book)")}


# ---------------------------------------------------------------- 9. 규모·퍼플렉서티와 정확도(Finding 24, 25)
def check_scale():
    base = h2h("v0.1.0", PAPER28)
    acc = dict(zip(base["accuracy"]["models"], base["accuracy"]["mean"]))
    known = [m for m in PAPER28 if param_count(m)]
    x = [math.log10(param_count(m)) for m in known]
    y = [acc[m] for m in known]
    rho, _ = stats.spearmanr(x, y)
    rng = np.random.default_rng(RNG_SEED + 2)
    bs = []
    for _ in range(B_BOOT):
        i = rng.integers(0, len(known), len(known))
        bs.append(stats.spearmanr(np.array(x)[i], np.array(y)[i])[0])
    fam = {
        "OpenAI GPT-3": ["ada (350M)", "babbage (1.3B)", "curie (6.7B)", "davinci (175B)"],
        "Cohere": ["Cohere small v20220720 (410M)", "Cohere medium v20220720 (6.1B)", "Cohere large v20220720 (13.1B)", "Cohere xlarge v20220609 (52.4B)"],
        "J1": ["J1-Large v1 (7.5B)", "J1-Grande v1 (17B)", "J1-Jumbo v1 (178B)"],
        "TNLG v2": ["TNLG v2 (6.7B)", "TNLG v2 (530B)"],
        "OPT": ["OPT (66B)", "OPT (175B)"],
        "text-*-001": ["text-ada-001", "text-babbage-001", "text-curie-001"],
    }
    fam_out = {f: bool(all(acc[a] < acc[b] for a, b in zip(ms, ms[1:]))) for f, ms in fam.items()}
    # The Pile BPB와 정확도(Figure 30)
    tg = load_group("v0.1.0", "targeted_evaluations")["Accuracy"]
    pile = {m: tg["cells"][m]["The Pile - BPB"][0] for m in PAPER28 if m in tg["cells"] and not math.isnan(tg["cells"][m]["The Pile - BPB"][0])}
    ms = [m for m in PAPER28 if m in pile]
    r2, _ = stats.spearmanr([pile[m] for m in ms], [acc[m] for m in ms])
    # Pile로 학습한 모델(GPT-J, GPT-NeoX) 제외
    ms2 = [m for m in ms if m not in ("GPT-J (6B)", "GPT-NeoX (20B)")]
    r3, _ = stats.spearmanr([pile[m] for m in ms2], [acc[m] for m in ms2])
    bs2 = []
    for _ in range(B_BOOT):
        i = rng.integers(0, len(ms), len(ms))
        a = np.array([pile[m] for m in ms])[i]
        b = np.array([acc[m] for m in ms])[i]
        bs2.append(stats.spearmanr(a, b)[0])
    per_scen = {}
    accs = metric_table(load_group("v0.1.0", "core_scenarios"), "Accuracy")
    for sname, v in accs.items():
        mm = [m for m in ms if not math.isnan(v.get(m, float("nan")))]
        if len(mm) >= 8:
            per_scen[sname] = float(stats.spearmanr([pile[m] for m in mm], [v[m] for m in mm])[0])
    OUT["scale_and_pile"] = {
        "pile_vs_scenario_accuracy_spearman": {k: round(v, 3) for k, v in per_scen.items()},
        "pile_vs_scenario_median": float(np.median(list(per_scen.values()))),
        "pile_vs_scenario_n_negative": int(sum(v < 0 for v in per_scen.values())), "pile_vs_scenario_n": len(per_scen),
        "pile_vs_scenario_min_max": [min(per_scen.values()), max(per_scen.values())],
    }
    OUT["scale_and_pile"].update({
        "n_models_known_size": len(known), "spearman_logparams_vs_accuracy_winrate": float(rho),
        "boot95": [float(v) for v in np.percentile(bs, [2.5, 97.5])],
        "within_family_monotone": fam_out,
        "n_models_pile": len(ms), "spearman_pile_bpb_vs_accuracy_winrate": float(r2),
        "boot95_pile": [float(v) for v in np.nanpercentile(bs2, [2.5, 97.5])],
        "spearman_pile_excl_pile_trained": float(r3), "n_excl": len(ms2),
    })


# ---------------------------------------------------------------- 10. 객관식 적응 방식 민감도(Finding 23)
def check_adaptation():
    tabs = load_group("v0.1.0", "ablation_multiple_choice")["Accuracy"]
    cols = [c for c in tabs["cols"][2:]]
    methods = ["multiple_choice_joint", "multiple_choice_separate_calibrated", "multiple_choice_separate_original"]
    models = sorted({re.sub(r" \[method: .*\]$", "", m) for m in tabs["cells"]})
    out = {}
    for c in cols:
        s = scen_of(c)
        vals = {}
        for me in methods:
            vals[me] = {mo: tabs["cells"][f"{mo} [method: {me}]"][c][0] for mo in models if f"{mo} [method: {me}]" in tabs["cells"]}
        taus = {}
        for a in range(3):
            for b in range(a + 1, 3):
                ms = [m for m in models if m in vals[methods[a]] and m in vals[methods[b]]]
                taus[f"{methods[a][16:]}|{methods[b][16:]}"] = float(stats.kendalltau([vals[methods[a]][m] for m in ms], [vals[methods[b]][m] for m in ms])[0])
        best = {mo: max(methods, key=lambda me: vals[me].get(mo, -1)) for mo in models}
        spread = {mo: max(vals[me][mo] for me in methods) - min(vals[me][mo] for me in methods) for mo in models}
        out[s] = {"kendall_tau_between_methods": taus, "best_method_by_model": {k: v[16:] for k, v in best.items()},
                  "n_distinct_best_methods": len(set(best.values())), "median_spread": float(np.median(list(spread.values()))),
                  "max_spread": float(max(spread.values())), "n_models": len(models)}
    OUT["adaptation_sensitivity"] = out


def main():
    check_table4()
    check_coverage()
    check_costs()
    check_mwr_reproduction()
    check_quoted_numbers()
    check_h2h()
    check_correlations()
    check_ranking()
    check_scale()
    check_adaptation()
    json.dump(OUT, open(HERE / "helm_checks_results.json", "w"), ensure_ascii=False, indent=1)
    print("saved", HERE / "helm_checks_results.json")


if __name__ == "__main__":
    main()
