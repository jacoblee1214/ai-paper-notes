"""잡음 추정량 점검: (1) OLMo 2 7B·13B 마지막 체크포인트로 표 4의 신호·잡음·SNR 재계산, 추세·이상치,
(2) 표 2(표본 표준편차의 신뢰성) 해석값과 재표집 비교, (3) 시드·데이터 순서 잡음과 단계 간 잡음의 상관(그림 7).
공개 점수(core.parquet, random_seeds.parquet)의 결정적 계산과 재표집만 쓴다."""
import json, sys, pathlib
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import *
from scipy.stats import chi2, norm

tab = json.load(open(ROOT / "analysis" / "paper_tables.json"))
rng = np.random.default_rng(7)
core = load_core(["intermediate", "external"])
EXT = load_core(["external"])

# 신호 모집단 = 공개 코드 snr/constants/signal.py (커밋 48fbb34)의 SNR_MODELS
POP = {
 "7B": ["meta-llama/Llama-3.2-3B", "allenai/OLMo-2-1124-7B", "allenai/OLMo-7B-0424-hf", "allenai/OLMo-7B-0724-hf", "allenai/OLMo-7B-hf", "Qwen/Qwen1.5-7B", "Qwen/Qwen2.5-1.5B", "HuggingFaceTB/SmolLM2-1.7B", "01-ai/Yi-1.5-6B", "01-ai/Yi-1.5-9B", "01-ai/Yi-6B", "01-ai/Yi-9B", "huggyllama/llama-30b"],
 "13B": ["allenai/OLMo-2-1124-13B", "Qwen/Qwen2-7B", "Qwen/Qwen2.5-3B", "01-ai/Yi-34B", "huggyllama/llama-30b", "huggyllama/llama-65b"],
}
TARGET_FLOPS = {"7B": 1.68e23, "13B": 3.9e23}
CODE_RANGE = {"7B": (9.88235294117647e22, 2.856e23), "13B": (2.2941176470588235e23, 6.63e23)}
NOISE_MODEL = {"7B": "peteish7", "13B": "peteish13-highlr"}
TASKMAP = {"HellaSwag": "hellaswag", "TriviaQA": "triviaqa", "Jeopardy": "jeopardy", "AutoBencher": "autobencher", "MMLU Pro": "mmlu_pro", "MMLU": "mmlu",
           "PIQA": "piqa", "WinoGrande": "winogrande", "CommonsenseQA": "csqa", "DROP": "drop", "ARC Challenge": "arc_challenge", "SocialIQA": "socialiqa",
           "MedMCQA": "medmcqa", "ARC Easy": "arc_easy", "SQuAD": "squad", "AGI Eval": "agi_eval", "BoolQ": "boolq", "OpenBookQA": "openbookqa",
           "GSM+": "gsm_plus", "GSM Symbolic P1": "gsm_symbolic_p1", "GSM8K": "gsm8k", "GSM Symbolic P2": "gsm_symbolic_p2", "GSM Symbolic": "gsm_symbolic_main",
           "Minerva MATH": "minerva", "Minerva MATH 500": "minerva_math_500", "HumanEval+": "codex_humanevalplus", "HumanEval": "codex_humaneval",
           "MBPP+": "mbppplus", "MBPP": "mbpp", "Knowledge Tasks": "multitask_knowledge", "All Tasks": "multitask_all", "Math Tasks": "multitask_math", "Code Tasks": "multitask_code"}
res = {"table4": {}, "noise_diag": {}}

def last_scores(model, task, n=30):
    g = core[(core.model == model) & (core.task == task)].sort_values("step")
    return g.primary_score.to_numpy()[-n:], g.step.to_numpy()[-n:]

rows = []
for size, col in (("7B", 1), ("13B", 2)):
    pop = EXT[EXT.model_path.isin(POP[size])]
    for name, task in TASKMAP.items():
        if name not in tab["table4_snr_signal_noise"]:
            continue
        p = pop[pop.task == task].drop_duplicates("model_path")
        x = p.primary_score.to_numpy()
        y, st = last_scores(NOISE_MODEL[size], task)
        if len(x) < 2 or len(y) < 5:
            continue
        sig = (x.max() - x.min()) / x.mean(); sig_std = x.std() / x.mean(); sig_std1 = x.std(ddof=1) / x.mean()
        n1 = y.std(ddof=1) / y.mean(); n0 = y.std() / y.mean()
        # 선형 추세 제거 후 잡음
        t = np.arange(len(y)); b = np.polyfit(t, y, 1); r = y - np.polyval(b, t)
        n_detr = r.std(ddof=2) / y.mean()
        z = (y - y.mean()) / y.std(ddof=1)
        ac = float(np.corrcoef(r[:-1], r[1:])[0, 1])
        ps, pn_sig, pn_noise = tab["table4_snr_signal_noise"][name][col]
        rows.append(dict(size=size, task=name, n_models=len(x), n_ckpt=len(y), paper_snr=ps, paper_signal=pn_sig, paper_noise=pn_noise,
                         my_signal=round(sig, 3), my_signal_relstd=round(sig_std, 3), my_signal_relstd_ddof1=round(sig_std1, 3), my_noise_ddof1=round(n1, 4), my_noise_ddof0=round(n0, 4),
                         my_snr=round(sig / n1, 2), my_snr_relstd=round(sig_std / n1, 2), noise_detrended=round(n_detr, 4),
                         trend_share_of_var=round(float(1 - r.var() / y.var()), 3), max_abs_z=round(float(np.abs(z).max()), 2), resid_lag1_ac=round(ac, 2)))
T = pd.DataFrame(rows)
T["signal_ok_dispersion"] = (abs(T.my_signal - T.paper_signal) <= 0.0015 + 0.005 * T.paper_signal)
T["signal_ok_relstd1"] = (abs(T.my_signal_relstd_ddof1 - T.paper_signal) <= 0.0015 + 0.005 * T.paper_signal)
T["signal_ok"] = T.signal_ok_relstd1
T["noise_ok"] = (abs(T.my_noise_ddof1 - T.paper_noise) <= 0.0006) | (abs(T.my_noise_ddof0 - T.paper_noise) <= 0.0006)
T.to_csv(ROOT / "analysis" / "table4_recompute.csv", index=False)
res["table4"] = dict(n_rows=int(len(T)), signal_match_dispersion=int(T.signal_ok_dispersion.sum()), signal_match_relstd_ddof1=int(T.signal_ok_relstd1.sum()), signal_match=int(T.signal_ok.sum()), noise_match=int(T.noise_ok.sum()),
                     median_trend_share=float(T.trend_share_of_var.median()), median_noise_ratio_detrended=float((T.noise_detrended / T.my_noise_ddof1).median()),
                     n_trend_over_half=int((T.trend_share_of_var > 0.5).sum()), n_max_z_over_3=int((T.max_abs_z > 3).sum()))
res["table4"]["by_size"] = {s: dict(n=int(len(g)), signal_match=int(g.signal_ok.sum()), noise_match=int(g.noise_ok.sum())) for s, g in T.groupby("size")}
res["table4"]["snr_without_outlier_7B_mmlu"] = None
res["table4"]["mismatch_rows"] = T[~(T.signal_ok & T.noise_ok)][["size", "task", "paper_signal", "my_signal", "paper_noise", "my_noise_ddof1", "n_models", "n_ckpt"]].to_dict("records")
res["table4"]["multitask_rows"] = T[T.task.isin(["Knowledge Tasks", "All Tasks", "Math Tasks", "Code Tasks"])].to_dict("records")

# 7B 이상치 검사: MMLU 7B 잡음이 13B·1.5B보다 4배 크다 -> 어느 체크포인트가 만드는가
for size in ("7B", "13B"):
    for task in ("mmlu", "multitask_knowledge", "multitask_all"):
        y, st = last_scores(NOISE_MODEL[size], task)
        z = (y - y.mean()) / y.std(ddof=1)
        i = int(np.abs(z).argmax())
        res["noise_diag"][f"{size}:{task}"] = dict(n=len(y), steps=[int(st[0]), int(st[-1])], rel_std=float(y.std(ddof=1) / y.mean()), worst_step=int(st[i]), worst_z=float(z[i]),
                                                   rel_std_without_worst=float(np.delete(y, i).std(ddof=1) / np.delete(y, i).mean()),
                                                   scores_tail=[round(float(v), 4) for v in y[-6:]])
y, st = last_scores("peteish7", "mmlu"); i = int(np.abs((y - y.mean()) / y.std(ddof=1)).argmax())
xm = EXT[EXT.model_path.isin(POP["7B"]) & (EXT.task == "mmlu")].drop_duplicates("model_path").primary_score.to_numpy()
sg = xm.std(ddof=1) / xm.mean()
res["table4"]["snr_without_outlier_7B_mmlu"] = dict(outlier_step=int(st[i]), snr_with=float(sg / (y.std(ddof=1) / y.mean())), snr_without=float(sg / (np.delete(y, i).std(ddof=1) / np.delete(y, i).mean())), paper_snr=3.39)
# 7B 체크포인트 921000의 결측 현황
g7 = core[(core.model == "peteish7") & (core.step == 921000)]
res["ckpt_921000_7B"] = dict(n_tasks_present=int(g7.task.nunique()), n_tasks_neighbors=int(core[(core.model == "peteish7") & (core.step == 920000)].task.nunique()),
                             missing_tasks_example=sorted(set(core[(core.model == "peteish7") & (core.step == 920000)].task) - set(g7.task))[:8])
res["series_7B"] = {}
for task in ("mmlu", "multitask_knowledge", "hellaswag"):
    g = core[(core.model == "peteish7") & (core.task == task)].sort_values("step")
    res["series_7B"][task] = dict(step=[int(x) for x in g.step], score=[float(x) for x in g.primary_score])
g = core[(core.model == "peteish7") & (core.step == 921000)]
# 모집단 FLOPs 창 점검
fl = EXT[EXT.model_path.isin(POP["7B"] + POP["13B"])].drop_duplicates("model_path").set_index("model_path").flops
flops_chk = {}
for size in ("7B", "13B"):
    tgt = TARGET_FLOPS[size]
    items = {m: (float(fl.get(m, np.nan))) for m in POP[size]}
    known = {m: v for m, v in items.items() if not np.isnan(v)}
    flops_chk[size] = dict(n_listed=len(POP[size]), n_with_flops=len(known),
                           code_window_ratio=[CODE_RANGE[size][0] / tgt, CODE_RANGE[size][1] / tgt],
                           n_within_10pct=int(sum(abs(v / tgt - 1) <= 0.10 for v in known.values())),
                           n_within_code_window=int(sum(CODE_RANGE[size][0] <= v <= CODE_RANGE[size][1] for v in known.values())),
                           ratios={m.split("/")[-1]: round(v / tgt, 2) for m, v in known.items()})
res["population_window"] = flops_chk

# ---- 표 2 해석값과 재표집 ----
def p_within(n, k):
    lo, hi = (1 - k) ** 2 * (n - 1), (1 + k) ** 2 * (n - 1)
    return float(chi2.cdf(hi, n - 1) - chi2.cdf(lo, n - 1))
res["table2"] = {"analytic_iid_normal": {f"k={k},n={n}": round(p_within(n, k), 3) for k in (0.2, 1.0) for n in (5, 10, 20)}}
res["table2"]["P_k1_by_n"] = {n: round(float(chi2.cdf(4 * (n - 1), n - 1)), 5) for n in range(2, 11)}
res["table2"]["min_n_k1_p95"] = int(next(n for n in range(2, 100) if chi2.cdf(4 * (n - 1), n - 1) > 0.95))
res["table2"]["min_n_k0.2_p95"] = int(next(n for n in range(2, 400) if p_within(n, 0.2) > 0.95))
paper_t2 = {}
# 논문 표 2 (OLMo 2 7B) 평균: 단일 과제 행 평균 (논문 부록 표 2)
t2_text = (ROOT / "paper" / "paper.txt").read_text().splitlines()
import re
start = next(i for i, l in enumerate(t2_text) if "# Ckpts in Noise (n)" in l)
vals = []
for l in t2_text[start + 1:start + 40]:
    m = re.match(r"^\s{10,}([A-Za-z][A-Za-z0-9 +\.\-]*?)\s{2,}((?:\d\.\d\d\s*){6})$", l)
    if m and m.group(1) not in ("All Tasks", "Code Tasks", "Knowledge Tasks", "Math Tasks", "OLMES Core 9", "OLMES Gen"):
        vals.append([float(x) for x in m.group(2).split()])
V = np.array(vals)
res["table2"]["paper_mean_over_single_tasks"] = dict(n_tasks=len(V), k02_n5=float(V[:, 0].mean()), k02_n10=float(V[:, 1].mean()), k02_n20=float(V[:, 2].mean()))
# 30개 실제 체크포인트(13B)에서 비복원 부분집합 -> 30개 표준편차 대비 (논문 방식) 과, 서로 독립인 정규 가정의 해석값 비교
def resample_p(y, n, k, B=2000):
    s_all = y.std(ddof=1); ok = 0
    for _ in range(B):
        s = rng.choice(y, n, replace=False).std(ddof=1)
        ok += abs(s - s_all) < k * s_all
    return ok / B
res["table2"]["resample_13B_30ckpt"] = {}
for task in ("hellaswag", "arc_easy", "mmlu", "piqa", "boolq"):
    y, _ = last_scores("peteish13-highlr", task)
    res["table2"]["resample_13B_30ckpt"][task] = {f"n={n}": round(resample_p(y, n, 0.2), 3) for n in (5, 10, 20)}
# 같은 방식으로 모집단 대비가 '30개 중 부분집합'이면 n=30에서 정의상 1.0 -> 부분집합 겹침(n/30)이 높을수록 일치가 부풀려진다
res["table2"]["analytic_k0.2_n30"] = round(p_within(30, 0.2), 3)

# ---- 시드·데이터 순서·단계 간 잡음 (그림 7) ----
s = pd.read_parquet(ROOT / "data" / "random_seeds.parquet")
OLMES = ["arc_challenge", "arc_easy", "boolq", "csqa", "hellaswag", "mmlu", "openbookqa", "piqa", "socialiqa", "winogrande"]
seed_runs = sorted(s[s.run_type == "seed"].run_name.unique())
data_runs = sorted(s[s.run_type == "data"].run_name.unique()) + ["OLMo2-2435-1B-5xC"]
rows = []
for t in OLMES:
    g = s[s.task_name == t]
    g = g[g.metric == ("acc_per_char" if (g.metric == "acc_per_char").any() else "acc")]
    def run_last(r, n=5):
        v = g[g.run_name == r].sort_values("step").value.to_numpy()[-n:]
        return v
    have = set(g.run_name.unique())
    sr = [r for r in seed_runs if r in have]; dr = [r for r in data_runs if r in have]
    seed_final = np.array([run_last(r).mean() for r in sr]); data_final = np.array([run_last(r).mean() for r in dr])
    allr = sr + [r for r in dr if r not in sr]
    step_sd = np.mean([run_last(r).std(ddof=1) for r in allr])
    mu = np.mean(np.concatenate([seed_final, data_final]))
    tv = []
    for r in allr:  # 전체 학습 곡선 총변동 (식 6)
        v = g[g.run_name == r].sort_values("step").value.to_numpy()
        tv.append(np.mean(np.abs(np.diff(v))) - (v[-1] - v[0]) / len(v))
    rows.append(dict(task=t, seed_noise=(seed_final.std(ddof=1) / mu) if len(sr) >= 8 else np.nan, data_noise=(data_final.std(ddof=1) / mu) if len(dr) >= 8 else np.nan,
                     step_noise=step_sd / mu, total_variation=np.mean(tv) / mu, n_seed=len(sr), n_data=len(dr), mean_score=mu))
Sd = pd.DataFrame(rows); Sd.to_csv(ROOT / "analysis" / "seed_noise_table.csv", index=False)
def cb(a, b, B=4000):
    out = []
    for _ in range(B):
        i = rng.integers(0, len(a), len(a))
        if np.std(a[i]) == 0 or np.std(b[i]) == 0: continue
        out.append(np.corrcoef(a[i], b[i])[0, 1])
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]
Ss = Sd.dropna(subset=["seed_noise"]); Sdd = Sd.dropna(subset=["data_noise"])
res["seeds"] = dict(n_tasks_seed=len(Ss), n_tasks_data=len(Sdd), n_tasks_tv=len(Sd), tasks_without_seed_runs=sorted(set(Sd.task) - set(Ss.task)),
    R_seed_vs_step=pearson(Ss.seed_noise, Ss.step_noise), R_data_vs_step=pearson(Sdd.data_noise, Sdd.step_noise), R_tv_vs_step=pearson(Sd.total_variation, Sd.step_noise),
    ci_seed=cb(Ss.seed_noise.to_numpy(), Ss.step_noise.to_numpy()), ci_data=cb(Sdd.data_noise.to_numpy(), Sdd.step_noise.to_numpy()), ci_tv=cb(Sd.total_variation.to_numpy(), Sd.step_noise.to_numpy()),
    ratio_seed_over_step_median=float((Ss.seed_noise / Ss.step_noise).median()), ratio_data_over_step_median=float((Sdd.data_noise / Sdd.step_noise).median()),
    paper_R=dict(seed=0.90, data=0.93, total_variation=0.97))
# 과제 평균 점수(규모)로 설명되는 부분을 제거한 부분상관 : 점수 평균(log)으로 각 잡음을 회귀한 잔차끼리의 상관
def resid(y, x):
    X = np.c_[np.ones_like(x), x]; b = np.linalg.lstsq(X, y, rcond=None)[0]; return y - X @ b
xs = np.log(Ss.mean_score.to_numpy()); xd = np.log(Sdd.mean_score.to_numpy())
res["seeds"]["partial_R_after_log_mean_score"] = dict(seed=pearson(resid(np.log(Ss.seed_noise), xs), resid(np.log(Ss.step_noise), xs)),
                                                      data=pearson(resid(np.log(Sdd.data_noise), xd), resid(np.log(Sdd.step_noise), xd)))
res["seeds"]["spearman"] = dict(seed=float(Ss.seed_noise.corr(Ss.step_noise, method="spearman")), data=float(Sdd.data_noise.corr(Sdd.step_noise, method="spearman")))
res["peak_rss_mb"] = peak_mb()
json.dump(res, open(ROOT / "analysis" / "noise_checks_results.json", "w"), ensure_ascii=False, indent=1, default=float)
print(json.dumps({k: res[k] for k in ("table4", "population_window", "table2", "seeds", "peak_rss_mb")}, ensure_ascii=False, indent=1, default=float)[:9000])
print(json.dumps(res["noise_diag"], ensure_ascii=False, indent=1))
