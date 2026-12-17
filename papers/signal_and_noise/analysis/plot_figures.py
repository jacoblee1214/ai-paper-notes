"""분석 그림 5장 (직접 그림). 입력은 analysis/*.json, *.csv. 그림은 report/figures/own_*.png"""
import json, pathlib, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "report" / "figures"; OUT.mkdir(parents=True, exist_ok=True)
for name in ("Noto Sans CJK KR", "Apple SD Gothic Neo", "AppleGothic", "NanumGothic"):
    if any(name in f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name; break
plt.rcParams["axes.unicode_minus"] = False
BLUE, ORANGE, GRAY, RED = "#1f5fae", "#d9822b", "#7a7a7a", "#c0392b"
S = pd.read_csv(ROOT / "analysis" / "small_scale_table.csv")
sm = json.load(open(ROOT / "analysis" / "recompute_small_scale_results.json"))
iv = json.load(open(ROOT / "analysis" / "recompute_interventions_results.json"))
nz = json.load(open(ROOT / "analysis" / "noise_checks_results.json"))

# 1. SNR 대 결정 정확도 (그림 2 재계산) + 상관 구간
fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.1))
sizes = ["60M", "90M", "150M", "300M", "530M", "750M"]
cm = plt.get_cmap("viridis")
sub = S[S["size"].isin(sizes)]
for i, s in enumerate(sizes):
    d = sub[sub["size"] == s]; ax[0].scatter(d.snr_relstd, 100 * d.da, s=26, color=cm(i / 5), label=s)
ax[0].set_xscale("log"); ax[0].set_xlabel("SNR (상대 표준편차 / 체크포인트 잡음, 로그)"); ax[0].set_ylabel("결정 정확도 (%)"); ax[0].legend(fontsize=7, ncol=2, title="작은 모델 규모", title_fontsize=7)
r = sm["fig2_sizes"][0]
ax[0].set_title(f"그림 2 재계산: R(SNR)={r['snr_relstd']['R']:.2f}\n(논문 0.79), 10과제 x 6규모 = 60점", fontsize=9)
lab = ["신호만", "잡음만", "SNR"]; ci = sm["task_cluster_bootstrap_R"]
vals = [sm["fig2_sizes"][0]["signal"]["R"], sm["fig2_sizes"][0]["noise"]["R"], sm["fig2_sizes"][0]["snr"]["R"]]
for i, k in enumerate(["signal", "noise", "snr"]):
    ax[1].plot([ci[k]["lo"], ci[k]["hi"]], [i, i], color=BLUE, lw=3); ax[1].scatter(vals[i], i, color=BLUE, zorder=3)
for i, v in ((0, 0.591), (2, 0.791)):
    ax[1].scatter(v, i + 0.18, marker="x", color=RED, zorder=3, label="논문 그림 2 (잡음만 R=0.065, 부호 불명)" if i == 0 else None)
ax[1].axvline(0, color=GRAY, lw=0.8); ax[1].set_yticks(range(3)); ax[1].set_yticklabels(lab); ax[1].set_xlabel("피어슨 R (과제 단위 부트스트랩 95% 구간)")
ax[1].set_title("신호·잡음 각각은 구간이 0을 포함,\nSNR만 0.63-0.84", fontsize=9); ax[1].legend(fontsize=7, loc="lower left")
xs = ["풀링", "규모 안\n(과제 간)", "과제 안\n(규모 간)", "과제·규모\n평균 제거"]
ys = [sm["fig2_sizes"][0]["snr"]["R"], sm["within_size_mean_R_snr"], sm["within_task_mean_R_snr"], sm["two_way_demeaned_R"]["snr"]]
ax[2].bar(xs, ys, color=[BLUE, BLUE, ORANGE, GRAY]); ax[2].set_ylim(0, 1); ax[2].set_ylabel("R (SNR 대 결정 정확도)")
for i, v in enumerate(ys): ax[2].text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
ax[2].set_title("상관의 출처: 과제 수준 차이.\n두 효과를 빼면 0.14", fontsize=9); ax[2].tick_params(axis="x", labelsize=8)
fig.tight_layout(); fig.savefig(OUT / "own_snr_vs_da.png", dpi=150); plt.close(fig)

# 2. repo 빠른 시작 SNR 대 논문식 SNR
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.9))
q = S[S["size"].isin(["150M", "300M", "750M"])]
ax[0].scatter(q.quick_snr, 100 * q.da, color=ORANGE, s=22); ax[0].set_xlabel("repo 빠른 시작 SNR (잡음을 모든 모델에 걸쳐 한 줄로 계산)"); ax[0].set_ylabel("결정 정확도 (%)")
ax[0].set_title(f"빠른 시작 SNR: 범위 {sm['quick_snr_range']['min']:.1f}-{sm['quick_snr_range']['max']:.1f}, R={sm['fig2_sizes'][2]['quick_snr']['R']:.2f}", fontsize=9)
ax[1].scatter(q.snr_relstd, 100 * q.da, color=BLUE, s=22); ax[1].set_xscale("log"); ax[1].set_xlabel("논문식 SNR (모델별 잡음의 평균, 로그)"); ax[1].set_ylabel("결정 정확도 (%)")
ax[1].set_title(f"논문식 SNR: R={sm['fig2_sizes'][2]['snr_relstd']['R']:.2f}", fontsize=9)
fig.suptitle("같은 150M·300M·750M 30점: 계산법에 따라 SNR의 정보량이 사라진다", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "own_quickstart_snr.png", dpi=150); plt.close(fig)

# 3. 체크포인트 평균 효과 (과제별 차이와 구간)
rows = pd.DataFrame(iv["averaging"]["rows"]); rows = rows[~rows.task.str.contains("Avg")]
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
for a, key, title in zip(ax, ["BPB", "primary"], ["BPB 기준", "정확도 기준(primary)"]):
    d = rows[rows.metric == key].reset_index(drop=True)
    for i, r_ in d.iterrows():
        a.plot([r_.ci_lo, r_.ci_hi], [i, i], color=BLUE, lw=2, alpha=0.6); a.scatter(r_.delta_both_minus_final, i, color=BLUE, zorder=3, s=18)
        a.scatter(r_.paper_delta_both_minus_final, i + 0.22, marker="x", color=RED, s=18, zorder=3, label="논문 표 6 열 차이" if i == 0 else None)
    a.axvline(0, color=GRAY, lw=0.8); a.set_yticks(range(len(d))); a.set_yticklabels(d.task, fontsize=8); a.set_xlabel("평균 후 - 단일 체크포인트 기대값 (%p), 코퍼스 부트스트랩 95%"); a.set_title(title, fontsize=9)
    a.invert_yaxis()
ax[0].legend(fontsize=7, loc="lower right")
fig.suptitle("체크포인트 평균: 13개 과제 모두 구간이 0을 포함 (한 쌍의 뒤집힘 = 0.33%p)", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "own_ckpt_averaging.png", dpi=150); plt.close(fig)

# 4. MMLU 부분집합 선택 곡선
c = iv["subset"]["curves"]; k = np.array(c["k"])
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(k, c["snr_1B_paper_style"], color=BLUE); ax[0].axvline(16, color=GRAY, ls=":"); ax[0].set_xlabel("포함한 MMLU 하위과제 수 (SNR 순으로 추가)"); ax[0].set_ylabel("1B SNR")
ax[0].set_title("SNR 순 선택: 16개에서 18.6, 전체 15.1 (53개 하위과제)", fontsize=9)
ax[1].plot(k, 100 * np.array(c["da_paper_style"]), color=BLUE, label="논문식(1B 점수로 선택)")
ax[1].plot(k, 100 * np.array(c["da_150M_selected"]), color=ORANGE, label="150M 점수로 선택(누수 완화)")
m = 100 * np.array(c["da_random_mean"]); sd = 100 * np.array(c["da_random_sd"])
ax[1].plot(k, m, color=GRAY, label="무작위 순서 평균 (200회)"); ax[1].fill_between(k, m - sd, m + sd, color=GRAY, alpha=0.2)
ax[1].axvline(16, color=GRAY, ls=":"); ax[1].set_xlabel("포함한 하위과제 수"); ax[1].set_ylabel("결정 정확도 150M→1B (%)"); ax[1].legend(fontsize=7)
ax[1].set_title("top-16: 전체 대비 +1.7%p (구간 -5.6~+9.7), 무작위 16개보다는 높음", fontsize=9)
fig.tight_layout(); fig.savefig(OUT / "own_subset_selection.png", dpi=150); plt.close(fig)

# 5. 7B 체크포인트 921000 이상치
ser = nz["series_7B"]; fig, ax = plt.subplots(1, 2, figsize=(10.4, 3.8))
for a, t, ttl in zip(ax, ["mmlu", "multitask_knowledge"], ["OLMo 2 7B: MMLU", "OLMo 2 7B: 지식 과제 평균"]):
    st = np.array(ser[t]["step"]) / 1000; v = np.array(ser[t]["score"])
    a.plot(st, v, "o-", color=BLUE, ms=3); i = int(np.argmax(np.abs(v - np.median(v)))); a.scatter(st[i], v[i], color=RED, zorder=3)
    a.text(0.03, 0.9 if t == "mmlu" else 0.1, "붉은 점 = step 921000\n(이웃 체크포인트는 225개 과제, 이 체크포인트는 94개 과제만 기록)", transform=a.transAxes, fontsize=7, color=RED, va="top" if t == "mmlu" else "bottom")
    a.set_xlabel("학습 step (천)"); a.set_ylabel("점수"); a.set_title(ttl, fontsize=9)
fig.suptitle(f"표 4의 7B MMLU 잡음은 체크포인트 하나가 만든다: SNR {nz['table4']['snr_without_outlier_7B_mmlu']['snr_with']:.1f} → 제거 시 {nz['table4']['snr_without_outlier_7B_mmlu']['snr_without']:.1f}", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "own_outlier_7b.png", dpi=150); plt.close(fig)
print("ok")
