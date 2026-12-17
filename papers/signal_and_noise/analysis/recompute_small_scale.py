"""작은 규모(DataDecide 25개 코퍼스 x 8규모)에서 신호·잡음·SNR·결정 정확도를 core.parquet에서 다시 계산한다.
목표: 그림 2(R=0.791, R^2=0.626; 신호만 R=0.591; 잡음만 R=0.065), repo 빠른 시작 표, 표본 구조(과제 군집) 점검."""
import json, sys
import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import *

OLMES = ["arc_challenge", "arc_easy", "boolq", "csqa", "hellaswag", "mmlu", "openbookqa", "piqa", "socialiqa", "winogrande"]
SIZES = ["4M", "20M", "60M", "90M", "150M", "300M", "530M", "750M"]
dd = load_core(["datadecide"])
rng = np.random.default_rng(0)

rows = []
for t in OLMES:
    mixes1, B = dd_array(dd, t, "1B")
    tgt = B[:, -1]
    for s in SIZES:
        mixes, A = dd_array(dd, t, s)
        assert mixes == mixes1 and not np.isnan(A).any()
        sig, noi, snr = snr_paper(A[:, -1], A)
        sig0, noi0, snr0 = snr_paper(A[:, -1], A, ddof=0)
        qs, qn, qsnr = snr_repo_quick(A)
        sig_std = A[:, -1].std() / A[:, -1].mean()
        rows.append(dict(task=t, size=s, signal=sig, noise=noi, snr=snr, snr_ddof0=snr0, signal_relstd=sig_std, snr_relstd=sig_std / noi,
                         da=decision_acc(A[:, -1], tgt), quick_signal=qs, quick_noise=qn, quick_snr=qsnr))
import pandas as pd
R = pd.DataFrame(rows)

def corr_block(sub, label):
    out = {"label": label, "n": int(len(sub))}
    for k, f in [("signal", lambda d: d.signal), ("noise", lambda d: d.noise), ("snr", lambda d: d.snr),
                 ("signal_relstd", lambda d: d.signal_relstd), ("snr_relstd", lambda d: d.snr_relstd),
                 ("log_snr", lambda d: np.log(d.snr)), ("quick_snr", lambda d: d.quick_snr)]:
        r = pearson(f(sub), sub.da); out[k] = dict(R=r, R2=r * r)
    return out

fig2_sizes = ["60M", "90M", "150M", "300M", "530M", "750M"]
res = {"fig2_sizes": [corr_block(R[R["size"].isin(fig2_sizes)], "6규모(60M-750M) x 10과제"),
                      corr_block(R, "8규모(4M-750M) x 10과제"),
                      corr_block(R[R["size"].isin(["150M", "300M", "750M"])], "3규모(150M, 300M, 750M)")]}

# 과제 군집 부트스트랩: 10개 과제를 복원추출 (R은 과제 쪽 불확실성을 반영)
sub = R[R["size"].isin(fig2_sizes)]
tasks = sorted(sub.task.unique())
B = 2000
boots = {k: [] for k in ["signal", "noise", "snr"]}
for _ in range(B):
    pick = rng.choice(tasks, len(tasks), replace=True)
    d = __import__("pandas").concat([sub[sub.task == t] for t in pick])
    for k in boots:
        boots[k].append(pearson(d[k], d.da))
res["task_cluster_bootstrap_R"] = {k: dict(mean=float(np.mean(v)), lo=float(np.percentile(v, 2.5)), hi=float(np.percentile(v, 97.5))) for k, v in boots.items()}

# 규모 고정효과 제거: 규모 안(과제 사이) 상관, 과제 안(규모 사이) 상관, 규모·과제 둘 다 평균 제거
within_size = []
for s in fig2_sizes:
    d = sub[sub["size"] == s]
    within_size.append(dict(size=s, R_snr=pearson(d.snr, d.da), R_signal=pearson(d.signal, d.da), R_noise=pearson(d.noise, d.da)))
res["within_size"] = within_size
res["within_size_mean_R_snr"] = float(np.mean([w["R_snr"] for w in within_size]))
within_task = []
for t in tasks:
    d = sub[sub.task == t]
    within_task.append(dict(task=t, R_snr=pearson(d.snr, d.da), R_signal=pearson(d.signal, d.da)))
res["within_task"] = within_task
res["within_task_mean_R_snr"] = float(np.mean([w["R_snr"] for w in within_task]))
# 규모·과제 이중 평균 제거 후 상관
dd2 = sub.copy()
for k in ["snr", "signal", "noise", "da"]:
    dd2[k + "_dm"] = dd2[k] - dd2.groupby("task")[k].transform("mean") - dd2.groupby("size")[k].transform("mean") + dd2[k].mean()
res["two_way_demeaned_R"] = {k: pearson(dd2[k + "_dm"], dd2.da_dm) for k in ["snr", "signal", "noise"]}
# 규모만 평균 제거 (과제 사이 신호)
for k in ["snr", "signal", "noise", "da"]:
    dd2[k + "_sz"] = dd2[k] - dd2.groupby("size")[k].transform("mean")
res["size_demeaned_R"] = {k: pearson(dd2[k + "_sz"], dd2.da_sz) for k in ["snr", "signal", "noise"]}
# 순위 상관
from scipy.stats import spearmanr
res["spearman_pooled"] = {k: float(spearmanr(sub[k], sub.da)[0]) for k in ["snr", "signal", "noise"]}
# 가장 단순한 기준선: 규모 하나만으로 설명되는 정도 (결정 정확도 ~ 규모 평균)
sizes_idx = sub["size"].map({s: i for i, s in enumerate(fig2_sizes)})
res["R_size_index_vs_da"] = pearson(sizes_idx, sub.da)

# repo 빠른 시작 표 재현 (150M, 300M, 750M x 24과제)
README = {"arc_challenge": (83, 86, 76, 3.1, 3.5, 3.1), "arc_easy": (93, 95, 78, 3.4, 3.3, 3.4),
          "hellaswag": (74, 83, 82, 4.4, 4.6, 4.8), "mmlu": (89, 91, 81, 3.3, 3.3, 3.3),
          "piqa": (74, 71, 57, 4.0, 4.1, 4.5), "boolq": (48, 56, 70, 2.9, 3.2, 3.9),
          "winogrande": (50, 57, 62, 3.7, 3.4, 4.3), "csqa": (69, 79, 64, 4.0, 4.1, 4.3)}
rep = []
for t, v in README.items():
    for j, s in enumerate(["150M", "300M", "750M"]):
        r = R[(R.task == t) & (R["size"] == s)].iloc[0]
        rep.append(dict(task=t, size=s, readme_da=v[j], my_da=round(100 * r.da), readme_snr=v[3 + j], my_quick_snr=round(r.quick_snr, 1), my_paper_snr=round(r.snr, 1)))
res["readme_reproduction"] = rep
def readme_da_by_model_name(task, small_size):
    # snr/snr_simple.py compute_decision_accuracy 그대로: 모델 이름 순으로 정렬해 짝지음
    g = dd[(dd.task == task) & (dd["size"] == small_size)]
    g = g.loc[g.groupby("mix")["step"].idxmax()].sort_values("model")
    tg = dd[(dd.task == task) & (dd["size"] == "1B") & (dd.step == 69369)].sort_values("model")
    return decision_acc(g.primary_score.to_numpy(), tg.primary_score.to_numpy()), len(g), len(tg)
bug = []
for t, v in README.items():
    for j, sz in enumerate(["150M", "300M", "750M"]):
        d, n1, n2 = readme_da_by_model_name(t, sz)
        bug.append(dict(task=t, size=sz, readme_da=v[j], name_sorted_da=round(100 * d), mix_aligned_da=round(100 * R[(R.task == t) & (R["size"] == sz)].iloc[0].da), n_small=n1, n_target=n2))
res["readme_da_name_sort_reproduction"] = bug
res["readme_da_name_sort_exact"] = int(sum(b["readme_da"] == b["name_sorted_da"] for b in bug))
res["readme_da_aligned_exact"] = int(sum(b["readme_da"] == b["mix_aligned_da"] for b in bug))
res["readme_da_exact_match"] = int(sum(x["readme_da"] == x["my_da"] for x in rep)); res["readme_n"] = len(rep)
res["readme_snr_exact_match"] = int(sum(abs(x["readme_snr"] - x["my_quick_snr"]) < 0.051 for x in rep))
# 과제를 가로지른 빠른 시작 SNR의 범위 (과제 무관하게 좁은지)
q = R[R["size"].isin(["150M", "300M", "750M"])]
res["quick_snr_range"] = dict(min=float(q.quick_snr.min()), max=float(q.quick_snr.max()))
res["paper_snr_range_150_750"] = dict(min=float(q.snr.min()), max=float(q.snr.max()))
res["ddof0_vs_ddof1_ratio"] = float((R.snr_ddof0 / R.snr).mean())
# 그림 8 값 대조(300M): ARC-E 21.54 (0.123/0.006), MMLU 14.05 (0.054/0.004)
fig8 = {"arc_easy": (21.54, 0.123, 0.006), "mmlu": (14.05, 0.054, 0.004), "arc_challenge": (9.09, 0.129, 0.014),
        "hellaswag": (6.63, 0.037, 0.006), "boolq": (5.45, 0.143, 0.026), "csqa": (5.43, 0.056, 0.010),
        "openbookqa": (5.12, 0.086, 0.017), "socialiqa": (4.44, 0.026, 0.006), "piqa": (3.29, 0.013, 0.004), "winogrande": (2.32, 0.018, 0.008)}
f8 = []
for t, (snr, sg, nz) in fig8.items():
    r = R[(R.task == t) & (R["size"] == "300M")].iloc[0]
    f8.append(dict(task=t, paper=(snr, sg, nz), mine_dispersion=(round(r.snr, 2), round(r.signal, 3), round(r.noise, 3)),
                   mine_relstd=(round(r.snr_relstd, 2), round(r.signal_relstd, 3), round(r.noise, 3))))
res["fig8_signal_relstd_within_10pct"] = int(sum(abs(x["mine_relstd"][1] - x["paper"][1]) / x["paper"][1] <= 0.10 for x in f8))
res["fig8_signal_dispersion_within_10pct"] = int(sum(abs(x["mine_dispersion"][1] - x["paper"][1]) / x["paper"][1] <= 0.10 for x in f8))
res["fig8_noise_within_30pct"] = int(sum(abs(x["mine_relstd"][2] - x["paper"][2]) / x["paper"][2] <= 0.30 for x in f8))
res["fig8_300M"] = f8
R.to_csv(ROOT / "analysis" / "small_scale_table.csv", index=False)
res["peak_rss_mb"] = peak_mb()
json.dump(res, open(ROOT / "analysis" / "recompute_small_scale_results.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: res[k] for k in ["fig2_sizes", "task_cluster_bootstrap_R", "within_size_mean_R_snr", "within_task_mean_R_snr", "two_way_demeaned_R", "size_demeaned_R", "spearman_pooled", "R_size_index_vs_da", "readme_da_exact_match", "readme_snr_exact_match", "readme_n", "quick_snr_range", "paper_snr_range_150_750", "ddof0_vs_ddof1_ratio", "peak_rss_mb"]}, indent=1, ensure_ascii=False))
for x in f8: print(x)
for x in rep[:9]: print(x)
