"""DCLM (arXiv:2406.11794) 검증: 저자 공개 평가 JSON(exp_data)으로 표 재계산, 점수 정의, 잡음, 상관, 계산량.

입력: ../data/evals, ../data/models, ../data/eval_meta  (github.com/mlfoundations/dclm 의 exp_data, eval 폴더 복사본)
출력: results.json
모델 학습·추론은 하지 않는다. numpy/scipy만 쓰고 수 초에 끝난다.
"""
import csv
import glob
import json
import math
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
rng = np.random.default_rng(0)
OUT = {}


# ---------------------------------------------------------------- 입력
def load_meta(path):
    rows = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            rows[r["Eval Task"]] = dict(n=int(r["#datapoints"]), b=float(r["Random baseline"]), cat=r["Task Category"])
    return rows


META2 = load_meta(f"{DATA}/eval_meta/eval_meta_data.csv")
META1 = load_meta(f"{DATA}/eval_meta/eval_meta_data_v1.csv")
CORE22 = json.load(open(f"{DATA}/eval_meta/additional_aggregation.json"))["low_variance_datasets"]
assert len(CORE22) == 22 and len(META2) == 53

models = {}
for f in glob.glob(f"{DATA}/models/*.json"):
    d = json.load(open(f))
    models[d["uuid"]] = d

def num(x):
    return float(x) * 100 if isinstance(x, (int, float)) else float("nan")


runs = []
for f in sorted(glob.glob(f"{DATA}/evals/*.json")):
    d = json.load(open(f))
    m = models.get(d.get("model_uuid"))
    h = (m or {}).get("hyperparameters", {})
    icl = d["eval_metrics"]["icl"]
    runs.append(dict(
        file=os.path.basename(f), ds=(m or {}).get("dataset_name"), model=d.get("model"), params=h.get("params"),
        tokens=h.get("tokens"), lr=h.get("lr"), wd=h.get("wd"), seed=h.get("seed"), mult=h.get("chinchilla_multiplier"),
        c1=num(d.get("Core_v1")), c2=num(d.get("Core_v2")), e1=num(d.get("Extended_v1")), e2=num(d.get("Extended_v2")),
        mmlu=icl.get("mmlu_fewshot", float("nan")) * 100, icl=icl))
OUT["n_runs"] = len(runs)
OUT["n_runs_with_training_metadata"] = sum(r["params"] is not None for r in runs)


def centered(icl, meta, task):
    b = 0.01 * meta[task]["b"]
    return (icl[task] - b) / (1 - b)


def core_ext(icl, meta):
    c = {t: centered(icl, meta, t) for t in meta}
    return 100 * np.mean([c[t] for t in CORE22]), 100 * np.mean(list(c.values())), c


# ---------------------------------------------------------------- V1: Table 1 산술
cfg = {"400M-1x": (411616256, 1), "1B-1x": (1439795200, 1), "3B-1x": (None, 1), "7B-1x": (6889410560, 1), "7B-2x": (6889410560, 2)}
tab1 = {"400M-1x": (412e6, 8.2e9, 2.0e19, 26, 469e9), "1B-1x": (1.4e9, 28.8e9, 2.4e20, 240, 1.64e12),
        "3B-1x": (2.8e9, 55.9e9, 9.4e20, 740, 3.18e12), "7B-1x": (6.9e9, 138e9, 5.7e21, 3700, 7.85e12),
        "7B-2x": (6.9e9, 276e9, 1.1e22, 7300, 15.7e12)}
t1 = {}
for k, (N, D, F, H, P) in tab1.items():
    Nex = cfg[k][0]
    t1[k] = dict(tokens_over_20N=D / (20 * N * (2 if k == "7B-2x" else 1)), flops_6ND=6 * N * D, flops_table=F,
                 flops_ratio=6 * N * D / F, pool_over_tokens=P / D, flops_per_h100_hour=F / H,
                 exact_params_from_metadata=Nex)
OUT["V1_table1"] = t1
OUT["V1_compute_span"] = dict(flops_7B2x_over_400M1x=1.1e22 / 2.0e19, h100hours_7B2x_over_400M1x=7300 / 26,
                              paper_text="about 600x in compute")
# 총 H100 시간: 부록 R의 합
OUT["V1_appendixR"] = dict(sum_listed=1700 + 140000 + 4800 + 713216, stated_training=859000, stated_total=1.2e6)

# ---------------------------------------------------------------- V2: 점수 정의 재계산 (v1, v2)
err1, err2, errE1, errE2 = [], [], [], []
incomplete = []
for r in runs:
    if any(t not in r["icl"] for t in META2):
        incomplete.append((r["file"][:60], [t for t in META2 if t not in r["icl"]][:3]))
        continue
    c1, e1, _ = core_ext(r["icl"], META1)
    c2, e2, _ = core_ext(r["icl"], META2)
    err1.append(abs(c1 - r["c1"])); err2.append(abs(c2 - r["c2"]))
    errE1.append(abs(e1 - r["e1"])); errE2.append(abs(e2 - r["e2"]))
OUT["V2_recompute_centering"] = dict(
    n_checked=len(err1), n_incomplete=len(incomplete), incomplete_examples=incomplete[:6],
    max_abs_err_core_v1=max(err1), max_abs_err_core_v2=max(err2), max_abs_err_ext_v1=max(errE1), max_abs_err_ext_v2=max(errE2),
    n_core_tasks=len(CORE22), n_extended_tasks=len(META2),
    hellaswag_twice_in_core=[t for t in CORE22 if "hellaswag" in t])
diffs = {t: (META1[t]["b"], META2[t]["b"]) for t in META2 if META1[t]["b"] != META2[t]["b"]}
OUT["V2_baseline_changes"] = dict(changed_tasks=diffs, n_changed=len(diffs), changed_in_core=[t for t in diffs if t in CORE22])

# v1 -> v2 이동량과 순위 보존
c1s = np.array([r["c1"] for r in runs]); c2s = np.array([r["c2"] for r in runs])
shift = c1s - c2s
OUT["V2_v1_vs_v2"] = dict(shift_mean=float(shift.mean()), shift_min=float(shift.min()), shift_max=float(shift.max()),
                          spearman=float(stats.spearmanr(c1s, c2s)[0]), kendall=float(stats.kendalltau(c1s, c2s)[0]))
# 쌍별 뒤집힘: v1에서 차이가 d점 이상인 쌍이 v2에서 뒤집히는가
def flips(a, b, mind):
    n = len(a); tot = fl = 0
    for i in range(n):
        for j in range(i + 1, n):
            if abs(a[i] - a[j]) >= mind:
                tot += 1; fl += (a[i] - a[j]) * (b[i] - b[j]) < 0
    return tot, fl
OUT["V2_pair_flips_all_runs"] = {f">={d}": flips(c1s, c2s, d) for d in (0.0, 0.1, 0.3, 0.5)}
sel = [r for r in runs if r["params"] == 1439795200 and r["tokens"] == 28795904000 and r["lr"] == 0.003 and r["wd"] == 0.033]
OUT["V2_pair_flips_1B1x_default"] = dict(n=len(sel), **{f">={d}": flips([r["c1"] for r in sel], [r["c2"] for r in sel], d) for d in (0.0, 0.1, 0.3)})

# ---------------------------------------------------------------- V3: 논문 표 재현
def find(params=None, ds=None, lr=None, wd=None, tokens=None, model=None, prefix=False, mult=None):
    out = []
    for r in runs:
        if params is not None and r["params"] != params: continue
        if tokens is not None and r["tokens"] != tokens: continue
        if lr is not None and r["lr"] != lr: continue
        if wd is not None and r["wd"] != wd: continue
        if model is not None and r["model"] != model: continue
        if ds is not None:
            if prefix:
                if not (r["ds"] or "").startswith(ds): continue
            elif r["ds"] != ds: continue
        out.append(r)
    return out

P1, P7, P4 = 1439795200, 6889410560, 411616256
T1B, T7 = 28795904000, 137788211200


def match(rows, core, ext=None, mmlu=None, tol=0.051):
    for r in rows:
        ok = abs(r["c1"] - core) < tol
        if ext is not None: ok = ok and abs(r["e1"] - ext) < tol
        if mmlu is not None: ok = ok and abs(r["mmlu"] - mmlu) < tol
        if ok: return r
    return None

repro = []  # (표, 행, 논문값, 찾은 값)
def chk(table, row, rows, core, ext=None, mmlu=None):
    m = match(rows, core, ext, mmlu)
    repro.append(dict(table=table, row=row, paper=dict(core=core, ext=ext, mmlu=mmlu),
                      found=None if m is None else dict(core=round(m["c1"], 2), ext=round(m["e1"], 2), mmlu=round(m["mmlu"], 2), core_v2=round(m["c2"], 2), ds=m["ds"]),
                      candidates_core=[round(r["c1"], 2) for r in rows][:8]))

# Table 2 (7B-1x, lr 3e-4)
for ds, c, e, nm in [("c4_original", 34.2, 18.0, "C4"), ("dolma_v1_no_resample", 35.0, 18.4, "Dolma-V1"), ("rpj_original", 35.3, 18.2, "RedPajama"), ("rw_original", 36.9, 19.8, "RefinedWeb")]:
    chk("T2 (7B-1x)", nm, find(P7, ds, 0.0003, 0.33, T7), c, e)
# Table 3 (1B-1x)
for ds, c, e, nm in [("rw_v2_wo_dedup_resiliparse", 24.1, 13.4, "resiliparse"), ("rw_v2_wo_dedup_trafilatura", 24.5, 12.5, "trafilatura"), ("rw_v2_wo_dedup_open_lm_WET", 20.7, None, "WET")]:
    chk("T3 (1B-1x)", nm, find(P1, ds, None, None, T1B), c, e)
OUT["V3_table3_wet_extended"] = dict(paper=12.2, json_v1=[round(r["e1"], 2) for r in find(P1, "rw_v2_wo_dedup_open_lm_WET")], note="CORE 20.65는 일치, EXTENDED는 논문 12.2 대 JSON 10.87")
# Table 4 (1B-1x)
t4 = [("RefinedWeb reproduction", "rw_v2_w_substr_resiliparse", 27.5, 14.6), ("Top 20% by Pagerank", "rw_pagerank_bucket_0_of_5", 26.1, 12.9),
      ("SemDedup", "rw_v2_semdedup_0.75", 27.1, 13.8), ("BGE classifier", "RW_orig_bge-base_shareGPT_heuristic", 27.2, 14.0),
      ("AskLLM", "refinedweb_v2_keyfix_ask_llm_gpt4++_1024_th0_2_masked", 28.6, 14.3),
      ("Perplexity", "perplexity_f0.1_dfn_peS2o_rpjbooks_wikipedia_en_balanced_tokenized_v2_rw_v2_w_substr_cc_v3_f0.15", 29.0, 15.0),
      ("Top-k logits", "dfn_rw_v2_peS2o_rpjbooks_wikiped", 29.2, 14.7), ("fastText OH-2.5+ELI5", "rw_v2_cc_v3_f0.15_resiliparse_fasttext_openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train_0.1", 30.2, 15.4)]
for nm, ds, c, e in t4:
    rows = [r for r in find(P1, None, 0.003, 0.033, T1B) if (r["ds"] or "").startswith(ds)]
    chk("T4 (1B-1x)", nm, rows, c, e)
# Table 5/14 (7B-1x, lr 3e-4, wd .33)
t5 = [("OH-2.5+ELI5 10%", "rw_v2_cc_v3_f0.15_resiliparse_fasttext_openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train_0.1", 41.0, 29.2, 21.4),
      ("Wikipedia 10%", "rw_v2_cc_v3_f0.15_resiliparase_fasttext_wiki", 35.7, 27.0, 19.1),
      ("OpenWebText2 10%", "rw_v2_cc_v3_f0.15_resiliparase_fasttext_openwebtext2", 34.7, 25.0, 18.7),
      ("GPT-3 approx 10%", "rw_v2_cc_v3_f0.15_resiliparase_fasttext_gpt3_hq", 37.5, 24.4, 20.0),
      ("OH-2.5+ELI5 15%", "rw_v2_cc_v3_f0.15_resiliparase_fasttext_openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train_0.15", 39.8, 27.2, 21.5),
      ("OH-2.5+ELI5 20%", "rw_v2_cc_v3_f0.15_resiliparse_fasttext_openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train_0.2", 38.7, 24.2, 20.3),
      ("T14 unigram", "rw_v2_cc_v3_f0.15_resiliparase_fasttext_openhermes_reddit_eli5_vs_rw_v2_unigram_200k_train_0.1", 40.0, 28.3, 22.1)]
for nm, ds, c, mm, e in t5:
    rows = [r for r in find(P7, None, 0.0003, 0.33, T7) if (r["ds"] or "").startswith(ds)]
    chk("T5/T14 (7B-1x)", nm, rows, c, e, mm)
# Table 11 (LR/WD sweep, 7B-1x, fastText)
for lr, wd, c in [(0.001, 0.1, 44.1), (0.002, 0.05, 44.8), (0.003, 0.033, 44.7), (0.01, 0.01, 43.8)]:
    rows = [r for r in find(P7, None, lr, wd, T7) if (r["ds"] or "").startswith("rw_v2_cc_v3_f0.15_resiliparse_fasttext_openhermes_reddit_eli5")]
    chk("T11 (7B-1x LR/WD)", f"lr={lr} wd={wd}", rows, c)
# Table 12 (1B-1x HP)
t12 = {"0.1x LR": (0.0003, 0.33, (22.1, 23.0, 26.3)), "0.1x WD": (0.003, 0.0033, (21.8, 23.0, 28.3)), "default": (0.003, 0.033, (23.7, 25.7, 30.2)),
       "10x WD": (0.003, 0.33, (21.8, 22.5, 27.1)), "10x LR": (0.03, 0.0033, (22.7, 26.0, 29.0))}
for hp, (lr, wd, vals) in t12.items():
    for nm, ds, v in zip(("C4", "RedPajama", "DCLM-Baseline"), ("c4_original", "rpj_original", "rw_v2_cc_v3_f0.15_resiliparse_fasttext_openhermes_reddit_eli5"), vals):
        rows = [r for r in find(P1, None, lr, wd, T1B) if (r["ds"] or "").startswith(ds)]
        chk("T12 (1B-1x HP)", f"{hp} {nm}", rows, v)
# Table 13
for lr, wd, ds, nm, c, mm in [(0.0003, 0.33, "rw_v2_w_substr_cc_v3_f0.15_resiliparse_try3", "low LR, no fastText", 38.3, 25.4),
                              (0.0003, 0.33, "rw_v2_cc_v3_f0.15_resiliparse_fasttext_openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train_0.1", "low LR, fastText", 41.0, 29.2),
                              (0.001, 0.1, "rw_v2_w_substr_cc_v3_f0.15_resiliparse_shard0", "high LR, no fastText", 39.7, 25.5),
                              (0.001, 0.1, "rw_v2_cc_v3_f0.15_resiliparse_fasttext_openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train_0.1", "high LR, fastText", 44.1, 38.3)]:
    rows = [r for r in find(P7, None, lr, wd, T7) if (r["ds"] or "").startswith(ds)]
    chk("T13 (7B-1x LR x fastText)", nm, rows, c, None, mm)
OUT["V6_table13_interaction"] = dict(core_gain_low_lr=41.0 - 38.3, core_gain_high_lr=44.1 - 39.7, mmlu_gain_low_lr=29.2 - 25.4, mmlu_gain_high_lr=38.3 - 25.5,
                                     note="CORE 이득은 비슷(2.7 대 4.4), MMLU 이득은 3.8 대 12.8로 비가산")
# Table 15 PageRank
for q, v in zip(["all", "0", "1", "2", "3", "4"], [27.8, 26.1, 27.3, 26.6, 26.3, 27.1]):
    chk("T15 (pagerank 1B-1x)", f"quintile {q}", find(P1, f"rw_pagerank_bucket_{q}_of_5"), v)
# Table 8
t8 = [("Llama2", "Llama-2-7b", 49.2, 45.8, 34.1), ("DeepSeek", "deepseek", 50.7, 48.5, 35.3), ("Mistral-0.3", "Mistral-7B-v0.3", 57.0, 62.7, 45.1),
      ("Qwen2", "Qwen2-7B", 57.5, 71.9, 50.5), ("Llama3", "Meta-Llama-3-8B", 57.6, 66.2, 46.3), ("Gemma", "gemma-7b", 57.8, 64.3, 44.6),
      ("Phi-3", "Phi-3", 61.0, 69.9, 57.9), ("Falcon", "falcon-7b", 44.1, 27.4, 25.1), ("OLMo-1.7", "OLMo-1.7", 47.0, 54.0, 34.2),
      ("MAP-Neo", "neo_7b", 50.2, 57.1, 40.4)]
t8found = {}
for nm, key, c, mm, e in t8:
    rows = [r for r in runs if r["model"] and key in r["model"]]
    chk("T8 (7B 비교)", nm, rows, c, e, mm)
    m = match(rows, c, e, mm)
    t8found[nm] = m
# 우리가 학습한 4+1 행은 모델 이름이 open_lm_7b*
own8 = [("FineWeb-Edu 0.14T", 38.7, 26.3, 22.1), ("FineWeb-Edu 0.28T", 41.9, 37.3, 24.5), ("DCLM-Baseline 0.14T", 44.1, 38.3, 25.0),
        ("DCLM-Baseline 0.28T", 48.9, 50.8, 31.8), ("DCLM-Baseline+code+math 2.6T", 57.1, 63.7, 45.4)]
for nm, c, mm, e in own8:
    rows = [r for r in runs if r["model"] and r["model"].startswith("open_lm_7b")]
    chk("T8 (7B 비교)", nm, rows, c, e, mm)
    t8found[nm] = match(rows, c, e, mm)
OUT["V3_repro"] = repro
OUT["V3_repro_summary"] = dict(n_rows=len(repro), n_found=sum(x["found"] is not None for x in repro),
                               missing=[f"{x['table']} {x['row']}" for x in repro if x["found"] is None])

# Table 8 v1 -> v2
t8v = {}
for nm, m in t8found.items():
    if m: t8v[nm] = dict(core_v1=round(m["c1"], 2), core_v2=round(m["c2"], 2), shift=round(m["c1"] - m["c2"], 2))
OUT["V3_table8_v1_v2"] = t8v
names = list(t8v)
a = [t8v[n]["core_v1"] for n in names]; b = [t8v[n]["core_v2"] for n in names]
OUT["V3_table8_rank_corr"] = dict(spearman=float(stats.spearmanr(a, b)[0]), pair_flips_all=flips(a, b, 0.0))

# ---------------------------------------------------------------- V4: 문항 표본 오차
def se_core_ext(icl, meta):
    var = {}
    for t, m in meta.items():
        p = min(max(icl[t], 0.0), 1.0)
        b = 0.01 * m["b"]
        var[t] = p * (1 - p) / m["n"] / (1 - b) ** 2
    se_core = 100 * math.sqrt(sum(var[t] for t in CORE22)) / len(CORE22)
    se_ext = 100 * math.sqrt(sum(var.values())) / len(var)
    return se_core, se_ext

def run_by(ds_prefix, params, lr, wd, tokens):
    return [r for r in find(params, None, lr, wd, tokens) if (r["ds"] or "").startswith(ds_prefix)][0]

DCLMP = "rw_v2_cc_v3_f0.15_resiliparse_fasttext_openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train_0.1"
se_tab = {}
for nm, r in [("1B-1x C4", run_by("c4_original", P1, 0.003, 0.033, T1B)), ("1B-1x DCLM-Baseline", run_by(DCLMP, P1, 0.003, 0.033, T1B)),
              ("7B-1x C4", run_by("c4_original", P7, 0.0003, 0.33, T7)), ("7B-1x DCLM-Baseline", run_by(DCLMP, P7, 0.0003, 0.33, T7))]:
    sc, sx = se_core_ext(r["icl"], META1)
    p = r["mmlu"] / 100
    se_tab[nm] = dict(core=round(r["c1"], 2), se_core=round(sc, 3), ext=round(r["e1"], 2), se_ext=round(sx, 3),
                      mmlu=round(r["mmlu"], 2), se_mmlu=round(100 * math.sqrt(p * (1 - p) / 14042), 3))
OUT["V4_item_se"] = se_tab
# 부록 G.1의 문항 수(ARC-Challenge 1,172, CoQA 6,304)와 eval_meta_data.csv(2,376, 7,983)가 다르다
NP = {"arc_challenge": 1172, "coqa": 6304}
meta_p = {t: dict(v, n=NP.get(t, v["n"])) for t, v in META1.items()}
OUT["V4_item_se_paper_n"] = {nm: round(se_core_ext(r["icl"], meta_p)[0], 3) for nm, r in [("1B-1x DCLM-Baseline", run_by(DCLMP, P1, 0.003, 0.033, T1B)), ("7B-1x DCLM-Baseline", run_by(DCLMP, P7, 0.0003, 0.33, T7))]}
OUT["V4_n_mismatch"] = {t: dict(paper=NP[t], csv=META2[t]["n"]) for t in NP}
OUT["V4_boolq_majority_baseline"] = dict(csv_baseline=META2["boolq"]["b"], note="이진 과제인데 무작위(50)가 아니라 다수 클래스 62를 기준선으로 씀")
# CORE 22개 과제의 문항 수와 SE 기여
OUT["V4_core_task_n"] = {t: META2[t]["n"] for t in CORE22}
OUT["V4_core_small_tasks"] = {t: META2[t]["n"] for t in CORE22 if META2[t]["n"] <= 300}

# ---------------------------------------------------------------- V5: 반복 실행 분산
groups = {}
for r in runs:
    if r["ds"] and r["params"]:
        groups.setdefault((r["ds"], r["params"], r["tokens"], r["lr"], r["wd"]), []).append(r)
rep = []
for k, v in groups.items():
    if len(v) > 1:
        rep.append(dict(ds=k[0][:80], params=k[1], tokens=k[2], lr=k[3], wd=k[4], core_v1=[round(x["c1"], 2) for x in v],
                        seeds=[x["seed"] for x in v], models=[x["model"] for x in v], sd=float(np.std([x["c1"] for x in v], ddof=1)),
                        range=float(max(x["c1"] for x in v) - min(x["c1"] for x in v))))
OUT["V5_replicate_groups"] = rep
def pooled(sel):
    ss = df = 0
    for g in sel:
        x = np.array(g["core_v1"]); ss += ((x - x.mean()) ** 2).sum(); df += len(x) - 1
    sd = math.sqrt(ss / df) if df else float("nan")
    lo = sd * math.sqrt(df / stats.chi2.ppf(0.975, df)) if df else float("nan")
    hi = sd * math.sqrt(df / stats.chi2.ppf(0.025, df)) if df else float("nan")
    return dict(pooled_sd=sd, df=df, ci95=[lo, hi])
OUT["V5_pooled_sd_1B1x"] = pooled([g for g in rep if g["params"] == P1])
OUT["V5_pooled_sd_7B"] = pooled([g for g in rep if g["params"] == P7])
# 공칭 반복(이름은 다르지만 같은 의도): RefinedWeb 재현 1B-1x
nom = [r for r in runs if r["params"] == P1 and r["tokens"] == T1B and r["lr"] == 0.003 and r["wd"] == 0.033 and r["ds"] in ("rw_v2", "rw_pagerank_bucket_all_of_5", "rw_v2_w_substr_resiliparse")]
OUT["V5_nominal_replicates_refinedweb_repro"] = dict(runs=[(r["ds"], round(r["c1"], 2)) for r in nom], sd=float(np.std([r["c1"] for r in nom], ddof=1)), n=len(nom))

# ---------------------------------------------------------------- V6: Table 4 필터 비교 검정
sd1 = OUT["V5_pooled_sd_1B1x"]["pooled_sd"]
t4runs = {}
for nm, ds, c, e in t4:
    rows = [r for r in find(P1, None, 0.003, 0.033, T1B) if (r["ds"] or "").startswith(ds)]
    t4runs[nm] = match(rows, c, e)
ft = t4runs["fastText OH-2.5+ELI5"]
v6 = {}
for nm, r in t4runs.items():
    if nm == "fastText OH-2.5+ELI5" or r is None: continue
    d = ft["c1"] - r["c1"]
    z_run = d / (sd1 * math.sqrt(2))
    se_a = se_core_ext(ft["icl"], META1)[0]; se_b = se_core_ext(r["icl"], META1)[0]
    z_item = d / math.sqrt(se_a ** 2 + se_b ** 2)
    dt = np.array([centered(ft["icl"], META1, t) - centered(r["icl"], META1, t) for t in CORE22]) * 100
    boots = [dt[rng.integers(0, 22, 22)].mean() for _ in range(5000)]
    v6[nm] = dict(core=round(r["c1"], 2), diff=round(d, 2), z_if_sd0p3=round(d / (0.3 * math.sqrt(2)), 2), z_if_sd0p9=round(d / (0.9 * math.sqrt(2)), 2), z_item_se_only=round(z_item, 2), z_run_noise=round(z_run, 2),
                  p_run_noise=float(2 * (1 - stats.norm.cdf(abs(z_run)))),
                  task_boot_ci=[round(float(np.percentile(boots, 2.5)), 2), round(float(np.percentile(boots, 97.5)), 2)],
                  tasks_ft_ge=int((dt >= 0).sum()))
OUT["V6_table4_fasttext_vs_others"] = v6
# 다른 필터끼리: 순위가 있는 8개 값의 퍼짐 vs 잡음
vals = np.array([t4runs[n]["c1"] for n in t4runs if t4runs[n] is not None])
OUT["V6_table4_spread"] = dict(values=[round(float(x), 2) for x in vals], sd=float(vals.std(ddof=1)), noise_sd=sd1)
# fastText 6개 1B-1x 변형(이름이 같은 반복 + 가까운 변형): 평균
ftvar = [r["c1"] for r in runs if r["params"] == P1 and r["tokens"] == T1B and r["lr"] == 0.003 and r["wd"] == 0.033
         and (r["ds"] or "").startswith(("rw_v2_fasttext_openhermes", "rw_v2_cc_v3_f0.15_resiliparse_fasttext_openhermes", "rw_v2_fasttext_open_orca"))]
OUT["V6_fasttext_instruction_variants_1B1x"] = dict(n=len(ftvar), mean=float(np.mean(ftvar)), sd=float(np.std(ftvar, ddof=1)), min=min(ftvar), max=max(ftvar))
# Table 5: 7B-1x 양성 데이터 비교(단일 실행, 표본 오차만)
pos = {}
for nm, ds, c, mm, e in t5[:4]:
    rows = [r for r in find(P7, None, 0.0003, 0.33, T7) if (r["ds"] or "").startswith(ds)]
    m = match(rows, c, e, mm)
    pos[nm] = (m["c1"], se_core_ext(m["icl"], META1)[0])
base = pos["OH-2.5+ELI5 10%"]
OUT["V6_table5_7B_positive_source"] = {nm: dict(core=round(v[0], 2), se=round(v[1], 3), diff_to_ohe=round(base[0] - v[0], 2),
                                                z_item=round((base[0] - v[0]) / math.sqrt(base[1] ** 2 + v[1] ** 2), 1) if nm != "OH-2.5+ELI5 10%" else None)
                                       for nm, v in pos.items()}
# Table 14 EXTENDED 역전
OUT["V6_table14_bigram_unigram"] = dict(bigram=dict(core=41.0, ext=21.4, mmlu=29.2), unigram=dict(core=40.0, ext=22.1, mmlu=28.3),
                                        note="EXTENDED는 unigram이 +0.7 높음. 본문은 bigram이 낫다고 서술")

# ---------------------------------------------------------------- V7: 규모 간 순위 상관(그림 3)
def pick(ds, params, lr, wd, tokens, model_filter=None):
    rows = [r for r in find(params, None, lr, wd, tokens) if r["ds"] == ds]
    if model_filter: rows = [r for r in rows if model_filter(r)]
    return rows
dsnames = sorted({r["ds"] for r in runs if r["ds"] and r["params"] == P4})
tri = []
for ds in dsnames:
    a = pick(ds, P4, 0.003, 0.033, 8232325120)
    b = pick(ds, P1, 0.003, 0.033, T1B)
    c = pick(ds, P7, 0.0003, 0.33, T7) or pick(ds, P7, 0.002, 0.05, T7)
    if a and b and c:
        tri.append(dict(ds=ds[:70], s400=float(np.mean([x["c1"] for x in a])), s1b=float(np.mean([x["c1"] for x in b])), s7b=float(np.mean([x["c1"] for x in c])),
                        n400=len(a), n1b=len(b), n7b=len(c), lr7=c[0]["lr"]))
OUT["V7_datasets_with_three_scales"] = tri
def corr_block(x, y):
    x = np.array(x); y = np.array(y); n = len(x)
    r = stats.pearsonr(x, y)[0]; rho = stats.spearmanr(x, y)[0]; tau = stats.kendalltau(x, y)[0]
    boots = []
    for _ in range(4000):
        i = rng.integers(0, n, n)
        if len(set(y[i])) < 2 or len(set(x[i])) < 2: continue
        boots.append(stats.spearmanr(x[i], y[i])[0])
    z = np.arctanh(r); se = 1 / math.sqrt(n - 3) if n > 3 else float("nan")
    return dict(n=n, pearson=float(r), pearson_fisher_ci=[float(np.tanh(z - 1.96 * se)), float(np.tanh(z + 1.96 * se))] if n > 3 else None,
                spearman=float(rho), spearman_boot_ci=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))], kendall=float(tau))
x400 = [t["s400"] for t in tri]; x1b = [t["s1b"] for t in tri]; y7 = [t["s7b"] for t in tri]
OUT["V7_corr_400M_to_7B"] = corr_block(x400, y7)
OUT["V7_corr_1B_to_7B"] = corr_block(x1b, y7)
# 논문이 보고한 r에 대해 n=10일 때의 Fisher 구간
OUT["V7_paper_r_fisher_n10"] = {str(r): [float(np.tanh(np.arctanh(r) - 1.96 / math.sqrt(7))), float(np.tanh(np.arctanh(r) + 1.96 / math.sqrt(7)))] for r in (0.838, 0.956, 0.982)}
# 약한 기준선 4개(C4, Dolma, RPJ, RW)와 강한 변형을 나눠서
weak = [t for t in tri if t["ds"].split("_")[0] in ("c4", "dolma", "rpj", "rw") and "fasttext" not in t["ds"] and not t["ds"].startswith("rw_v2")]
strong = [t for t in tri if t not in weak]
OUT["V7_weak_baselines"] = [t["ds"] for t in weak]
OUT["V7_strong_variants"] = [t["ds"] for t in strong]
if len(strong) >= 4:
    OUT["V7_corr_1B_to_7B_strong_only"] = corr_block([t["s1b"] for t in strong], [t["s7b"] for t in strong])
    OUT["V7_corr_400M_to_7B_strong_only"] = corr_block([t["s400"] for t in strong], [t["s7b"] for t in strong])
    OUT["V7_strong_range"] = dict(s7b=[min(t["s7b"] for t in strong), max(t["s7b"] for t in strong)], s1b=[min(t["s1b"] for t in strong), max(t["s1b"] for t in strong)])
if len(weak) >= 3:
    OUT["V7_corr_1B_to_7B_weak_only"] = corr_block([t["s1b"] for t in weak], [t["s7b"] for t in weak])

# ---------------------------------------------------------------- V12: 전체 실험 DB(416행)로 규모 간 순위 상관 다시 보기
import pandas as pd, re
db = pd.read_csv(f"{DATA}/DCLM_model_database.csv")
def _hp(f, k):
    if not isinstance(f, str): return float("nan")
    m = re.search(k + r"=([0-9p.e-]+?)(?:-|\.json|_heavy)", f)
    return float(m.group(1).replace("p", ".")) if m else float("nan")
for k in ("lr", "wd", "seed"):
    db[k] = db["Model JSON"].map(lambda f, k=k: _hp(f, k))
def _cen_row(row):
    v = []
    for t in CORE22:
        x = row.get(t)
        if pd.isna(x): return float("nan")
        b = 0.01 * META1[t]["b"]; v.append((x - b) / (1 - b))
    return 100 * float(np.mean(v))
db["c1"] = db.apply(_cen_row, axis=1)
db["scale"] = np.where(db.params < 5e8, "400M", np.where(db.params < 3e9, "1B", "7B"))
OUT["V12_db_overview"] = dict(rows=len(db), by_scale=db["scale"].value_counts().to_dict(), core_recomputable=int(db.c1.notna().sum()),
                              n_datasets=int(db.Dataset.nunique()), has_3B_rows=bool(((db.params > 2e9) & (db.params < 5e9)).any()),
                              core_col_vs_recomputed_v1_mean_abs=float((db.loc[db.Core.notna() & db.c1.notna(), "c1"] - 100 * db.loc[db.Core.notna() & db.c1.notna(), "Core"]).abs().mean()))
_bad = db["Model JSON"].fillna("").str.contains("resum|continu|cooldown|soup|wiseft|geglu|mqa|rho1|depth-scale|rms_norm|variance|checkpoint-many|arcade|mamba|gemma", case=False) | db["model"].fillna("").str.contains("geglu|mamba|arcade", case=False)
OUT["V12_excluded_variant_rows"] = int(_bad.sum())
db_all = db
db = db[~_bad]
b4 = db[(db.scale == "400M") & (db.tokens == 8232325120) & db.c1.notna()]
b1 = db[(db.scale == "1B") & (db.tokens == 28795904000) & (db.lr == 0.003) & (db.wd == 0.033) & db.c1.notna()]
b7 = db[(db.scale == "7B") & (db.tokens == 137788211200) & (db.lr == 0.0003) & (db.wd == 0.33) & db.c1.notna()]
m4 = b4.groupby("Dataset").c1.mean(); m1 = b1.groupby("Dataset").c1.mean(); m7 = b7.groupby("Dataset").c1.mean()
common = sorted(set(m1.index) & set(m7.index))
OUT["V12_n_datasets_1B_and_7B"] = len(common)
x = [m1[k] for k in common]; y = [m7[k] for k in common]
OUT["V12_corr_1B_to_7B"] = corr_block(x, y)
c4_7 = sorted(set(m4.index) & set(m7.index))
OUT["V12_corr_400M_to_7B"] = corr_block([m4[k] for k in c4_7], [m7[k] for k in c4_7])
strong = [k for k in common if m7[k] >= 37]
weak = [k for k in common if m7[k] < 37]
OUT["V12_strong_n"] = len(strong); OUT["V12_weak_n"] = len(weak)
if len(strong) >= 4:
    OUT["V12_corr_1B_to_7B_strong"] = corr_block([m1[k] for k in strong], [m7[k] for k in strong])
    OUT["V12_strong_spread"] = dict(s7b=[float(min(m7[k] for k in strong)), float(max(m7[k] for k in strong))], s1b=[float(min(m1[k] for k in strong)), float(max(m1[k] for k in strong))])
if len(weak) >= 4:
    OUT["V12_corr_1B_to_7B_weak"] = corr_block([m1[k] for k in weak], [m7[k] for k in weak])
# 1B에서 상위 3개를 골랐을 때 7B 상위 3개와 겹치는 정도, 1B 최상위의 7B 순위
r1 = sorted(common, key=lambda k: -m1[k]); r7 = sorted(common, key=lambda k: -m7[k])
OUT["V12_topk"] = dict(top3_overlap=len(set(r1[:3]) & set(r7[:3])), best_at_1B=r1[0][:60], rank_of_best1B_at_7B=r7.index(r1[0]) + 1, best_at_7B=r7[0][:60], rank_of_best7B_at_1B=r1.index(r7[0]) + 1, n=len(common))
OUT["V12_pairs_1B"] = [(k[:50], round(float(m1[k]), 2), round(float(m7[k]), 2)) for k in common]
# 1B-1x 전체(250행)의 CORE 분포와 fastText 계열의 위치
OUT["V12_1B1x_all"] = dict(n=int(len(b1)), n_datasets=int(b1.Dataset.nunique()), core_max=float(b1.c1.max()), core_median=float(b1.c1.median()),
                           n_within_1pt_of_max=int((b1.c1 >= b1.c1.max() - 1.0).sum()), n_within_2pt_of_max=int((b1.c1 >= b1.c1.max() - 2.0).sum()))
# 같은 Dataset 이름·같은 HP인 1B-1x 묶음: 아키텍처·학습 변형이 섞여 있어 시드 반복이 아님
b1v = db_all[(db_all.scale == "1B") & (db_all.tokens == 28795904000) & (db_all.lr == 0.003) & (db_all.wd == 0.033) & db_all.c1.notna()]
grp = b1v.groupby("Dataset").c1.agg(["count", "std", "min", "max"])
big = grp[grp["count"] >= 5]
OUT["V12_same_name_groups_1B1x"] = {k[:70]: dict(n=int(r["count"]), sd=float(r["std"]), min=float(r["min"]), max=float(r["max"])) for k, r in big.iterrows()}
OUT["V12_note_replicates"] = "같은 Dataset 이름·같은 lr/wd 묶음의 파일명에 geglu, mqa, rho1, depth-scale-init, rms_norm 같은 변형 표지가 있어 순수 시드 반복이 아니다. 같은 체크포인트 재평가(점수가 완전히 같음)도 있다. 공개 DB에 CORE 22개가 모두 있는 시드 반복은 찾지 못했다."
ident = b1v.groupby(["Dataset"]).c1.apply(lambda s: s.duplicated().any())
OUT["V12_identical_value_reevals"] = [k[:50] for k, v in ident.items() if v]

# ---------------------------------------------------------------- V8: 사람 판단(부록 N)
n_doc = 499
def hanley_se(auc, npos, nneg):
    q1 = auc / (2 - auc); q2 = 2 * auc ** 2 / (1 + auc)
    return math.sqrt((auc * (1 - auc) + (npos - 1) * (q1 - auc ** 2) + (nneg - 1) * (q2 - auc ** 2)) / (npos * nneg))
OUT["V8_human_labels"] = dict(n_docs=n_doc, n_agreement=281, annotators=16, per_doc=3,
                              auc_se_if_half_pos={f"{a}": hanley_se(a, 250, 249) for a in (0.73, 0.82)},
                              agreement_subset_fraction=281 / 499)
# 필터 5개 점으로 R^2 < 0.3 이 말해 주는 것
n = 5
rc = None
for r_ in np.linspace(0.5, 0.999, 5000):
    t = r_ * math.sqrt((n - 2) / (1 - r_ ** 2))
    if 2 * (1 - stats.t.cdf(t, n - 2)) < 0.05: rc = float(r_); break
OUT["V8_n5_points"] = dict(min_abs_r_for_p05=rc, r_at_R2_0p3=math.sqrt(0.3), p_at_R2_0p3=float(2 * (1 - stats.t.cdf(math.sqrt(0.3) * math.sqrt(3 / 0.7), 3))))

# ---------------------------------------------------------------- V13: 필터 이득이 어느 과제에서 나오는가 (FineWeb-Edu 분석과 같은 질문)
def contrib(a, b):
    d = {t: 100 * (centered(a["icl"], META1, t) - centered(b["icl"], META1, t)) / len(CORE22) for t in CORE22}
    tot = sum(d.values())
    top = sorted(d.items(), key=lambda kv: -kv[1])
    return dict(total=tot, n_improved=sum(v > 0 for v in d.values()), n_worse=sum(v < 0 for v in d.values()),
                top5=[(k, round(v, 3)) for k, v in top[:5]], bottom3=[(k, round(v, 3)) for k, v in top[-3:]],
                share_top5=sum(v for _, v in top[:5]) / tot, share_mmlu_like_arc_obqa=sum(d[t] for t in ("arc_easy", "arc_challenge", "openbook_qa")) / tot,
                per_task={k: round(v, 3) for k, v in d.items()})
d1 = contrib(ft, t4runs["RefinedWeb reproduction"])
d7a = run_by(DCLMP, P7, 0.0003, 0.33, T7); d7b = run_by("rw_original", P7, 0.0003, 0.33, T7)
d7 = contrib(d7a, d7b)
OUT["V13_gain_by_task_1B1x_fasttext_vs_rwrepro"] = d1
OUT["V13_gain_by_task_7B1x_fasttext_vs_rw"] = d7
OUT["V13_boolq_7B1x"] = dict(rw_acc=d7b["icl"]["boolq"], dclm_acc=d7a["icl"]["boolq"], baseline=META1["boolq"]["b"], centered_gain_core_points=d7["per_task"]["boolq"], share_of_core_gain=d7["per_task"]["boolq"] / d7["total"],
                             centered_weight_per_acc_point=1 / (1 - 0.01 * META1["boolq"]["b"]) / len(CORE22))

# ---------------------------------------------------------------- V14: 공개된 사람 라벨(부록 N)
def _load_jsonl(path):
    return [json.loads(l) for l in open(path)]
maj = _load_jsonl(f"{DATA}/human/majority_data.jsonl"); agr = _load_jsonl(f"{DATA}/human/agreement_data.jsonl")
pm = float(np.mean([r["label"] for r in maj])); pa = float(np.mean([r["label"] for r in agr]))
chance = pm ** 2 + (1 - pm) ** 2
# 평균 일치율 71%(논문)와 다수결 라벨 비율로 어림한 우연 보정 일치(코헨 카파 근사)
OUT["V14_human_labels"] = dict(n_majority=len(maj), n_agreement=len(agr), pos_rate_majority=pm, pos_rate_agreement=pa,
                               agreement_fraction=len(agr) / len(maj), chance_agreement_from_majority_balance=chance,
                               kappa_approx=(0.71 - chance) / (1 - chance),
                               ci95_pos_rate_majority=[pm - 1.96 * math.sqrt(pm * (1 - pm) / len(maj)), pm + 1.96 * math.sqrt(pm * (1 - pm) / len(maj))],
                               text_len_chars_median=float(np.median([len(r["text"]) for r in maj])))

# ---------------------------------------------------------------- V15: 논문 PDF 벡터 그림에서 읽은 그림 3·그림 9 (extract_fig_points.py)
FP = json.load(open(os.path.join(HERE, "fig_points.json")))
by = {}
for p in FP["fig3"]:
    by.setdefault(p["scale"], []).append(p)
f3 = {}
for sc, pl in by.items():
    pl = sorted(pl, key=lambda p: p["y7b"])
    f3[sc] = dict(x=[p["x"] for p in pl], y=[p["y7b"] for p in pl], shape=[p["shape"] for p in pl])
OUT["V15_fig3_points"] = f3
ysame = all(f3[s_]["y"] == f3["1B-1x"]["y"] for s_ in f3)
OUT["V15_fig3_n_per_scale"] = {k: len(v["x"]) for k, v in f3.items()}
c3 = {}
for sc in ("400M-1x", "1B-1x", "3B-1x"):
    x, y = f3[sc]["x"], f3[sc]["y"]
    c3[sc] = corr_block(x, y)
    xs = x[4:]; ys = y[4:]   # y 정렬 뒤 앞 4개는 공개 기준 데이터(C4, Dolma, RPJ, RW), 뒤 6개는 변형
    xw = x[:4]; yw = y[:4]
    c3[sc + "_variants_only"] = corr_block(xs, ys)
    c3[sc + "_baselines_only"] = corr_block(xw, yw)
OUT["V15_fig3_corr"] = c3
OUT["V15_fig3_paper_r"] = {"400M-1x": 0.838, "1B-1x": 0.956, "3B-1x": 0.982}
# 점수 폭: 변형 6개의 7B 점수 폭 대 1B에서의 폭
OUT["V15_fig3_variant_spread"] = {sc: dict(x_range=[min(f3[sc]["x"][4:]), max(f3[sc]["x"][4:])], x_sd=float(np.std(f3[sc]["x"][4:], ddof=1))) for sc in f3}
OUT["V15_fig3_variant_7b"] = dict(range=[min(f3["1B-1x"]["y"][4:]), max(f3["1B-1x"]["y"][4:])], sd=float(np.std(f3["1B-1x"]["y"][4:], ddof=1)))
# 변형 6개 중 작은 규모 1위가 7B에서 몇 위인가
for sc in ("400M-1x", "1B-1x", "3B-1x"):
    xs = f3[sc]["x"][4:]; ys = f3[sc]["y"][4:]
    best = int(np.argmax(xs)); rk7 = sorted(range(len(ys)), key=lambda i: -ys[i]).index(best) + 1
    OUT.setdefault("V15_fig3_best_variant_rank_at_7B", {})[sc] = dict(rank=rk7, of=len(xs))

f9 = {}
for name, pan in FP["fig9"].items():
    pts = pan["points"]
    x = np.array([p["x"] for p in pts]); y = np.array([p["y"] for p in pts]); k = [p["kind"] for p in pts]
    r, pv = stats.pearsonr(x, y)
    rho, pr = stats.spearmanr(x, y)
    keep = np.array([kk != "AskLLM" for kk in k])
    r2, pv2 = stats.pearsonr(x[keep], y[keep])
    ft = np.array([kk == "FastText" for kk in k])
    r3, pv3 = stats.pearsonr(x[ft], y[ft])
    f9[name] = dict(n=len(pts), r=float(r), r2=float(r * r), p=float(pv), spearman=float(rho), p_spearman=float(pr),
                    r_without_askllm=float(r2), p_without_askllm=float(pv2), r_fasttext_only=float(r3), p_fasttext_only=float(pv3),
                    n_fasttext=int(ft.sum()), x_range_fasttext=[float(x[ft].min()), float(x[ft].max())], askllm=[float(x[~ft & np.array([kk == "AskLLM" for kk in k])][0]), float(y[np.array([kk == "AskLLM" for kk in k])][0])])
OUT["V15_fig9"] = f9
n_ = 16
OUT["V15_fig9_power"] = dict(n=n_, min_abs_r_for_p05=float(np.tanh(stats.t.ppf(0.975, n_ - 2) / math.sqrt(n_ - 2 + stats.t.ppf(0.975, n_ - 2) ** 2) * 1.0)) if False else float(stats.t.ppf(0.975, n_ - 2) / math.sqrt(n_ - 2 + stats.t.ppf(0.975, n_ - 2) ** 2)))

# ---------------------------------------------------------------- V9: 최종 모델 비교와 계산량
def f6(N, D): return 6 * N * D
dc = f6(6.889e9, 2.6e12)
OUT["V9_compute"] = dict(
    dclm_final_6ND=dc,
    llama3_8B_15T=dict(ratio=f6(8.03e9, 15e12) / dc, ratio_if_equal_N=15 / 2.6),
    mistral_note="학습 토큰 수 비공개(표 8의 ?)이므로 비교 불가",
    mapneo_4p5T=dict(saving_equal_N=1 - 2.6 / 4.5, saving_if_7p8B=1 - dc / f6(7.8e9, 4.5e12), saving_if_7B=1 - dc / f6(7e9, 4.5e12), paper_claim=0.40),
    llama2_2T_on_280B=dict(ratio=f6(6.74e9, 2e12) / f6(6.889e9, 0.276e12), paper_claim=7),
    tokens_per_param=2.6e12 / 6.889e9)
# 같은 7B-2x(0.28T) 하이퍼파라미터 비교: FineWeb-Edu vs DCLM
cmp2 = {}
for nm, ds in [("DCLM 7B-2x", "rw_v2_cc_v3_f0.15_resiliparse_fasttext_openhermes_reddit_eli5"), ("FineWeb-Edu 7B-2x", "fineweb_edu_sample_350BT")]:
    rows = [r for r in runs if r["params"] == P7 and r["tokens"] == 275576422400 and (r["ds"] or "").startswith(ds)]
    cmp2[nm] = [dict(core=round(r["c1"], 2), mmlu=round(r["mmlu"], 2), lr=r["lr"], wd=r["wd"], seed=r["seed"], model=r["model"]) for r in rows]
OUT["V9_7B2x_dclm_vs_fineweb_edu"] = cmp2
# 7B-1x(0.14T)에서 DCLM의 lr 민감도(표 11)
OUT["V9_final_model_stages"] = dict(soup_2p5T=dict(core=56.0, mmlu=63.9, ext=43.7), final_2p6T_8k=dict(core=57.1, mmlu=63.7, ext=45.4),
                                    cooldowns=[dict(tokens="200B", core=55.9, mmlu=62.7), dict(tokens="270B", core=55.9, mmlu=63.4)],
                                    note="초록의 MMLU 64%는 63.7(최종)·63.9(수프)의 반올림")

# ---------------------------------------------------------------- V10: 학습 데이터 정제 비율 등 산술
OUT["V10_pool_to_baseline"] = dict(pool_tokens=240e12, baseline_tokens=3.8e12, retained=3.8e12 / 240e12,
                                   after_fasttext_top10pct_implied_pre_filter=3.8e12 / 0.10)

json.dump(OUT, open(os.path.join(HERE, "results.json"), "w"), indent=1, ensure_ascii=False, default=lambda o: float(o) if hasattr(o, "__float__") else str(o))
print("done; keys:", len(OUT))
