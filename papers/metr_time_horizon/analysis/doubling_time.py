"""배가 시간(doubling time)의 모델 선택·기간 민감도, 부트스트랩 구간, o3의 추세 이탈, 1개월 지평 도달일.

입력: refit(점추정, 같은 자료), ../.scratch/boot_main.npz (bootstrap_horizons.py B=10000)
SOTA(최고 기록 갱신) 모델 집합은 점추정으로 정하고 부트스트랩 동안 고정한다(METR 코드와 같음).
결과: doubling_results.json
"""
import json
import numpy as np
import pandas as pd
import th_core as T

df = T.load_runs()
df = df[df.alias != "human"]
arr = T.agent_arrays(df)
dates = T.load_release_dates()
agents = sorted(arr)
p50_pt, p80_pt = {}, {}
for k in agents:
    x, y, w = arr[k]
    if np.all(y == 0):
        continue
    _, _, p50_pt[k], p80_pt[k] = T.horizons(x, y, w)

z = np.load(T.ROOT / ".scratch" / "boot_main.npz")
bag = list(z["agents"])
P50, P80 = z["p50"].copy(), z["p80"].copy()
# METR 코드와 같이 p<1e-3분(0.06초)인 값은 무효 처리해 그 행에서 모델을 뺀다
P50[P50 < 1e-3] = np.nan
P80[P80 < 1e-3] = np.nan
invalid_gpt2 = float(np.isnan(P50[:, list(z['agents']).index('GPT-2')]).mean())
col = {k: i for i, k in enumerate(bag)}
T0 = pd.Timestamp("2019-01-01")
tdays = {k: float((dates[k] - T0).days) for k in agents}


def ols_slope_rows(P, names):
    """각 부트스트랩 행에서 NaN이 아닌 모델만으로 ln(p) ~ 날짜 OLS 기울기(일당 ln 증가)."""
    Y = np.log(P[:, [col[n] for n in names]])
    t = np.array([tdays[n] for n in names])[None, :].repeat(len(P), 0)
    m = ~np.isnan(Y)
    cnt = m.sum(1)
    tm = np.where(m, t, 0).sum(1) / np.maximum(cnt, 1)
    ym = np.where(m, Y, 0).sum(1) / np.maximum(cnt, 1)
    dt = np.where(m, t - tm[:, None], 0)
    dy = np.where(m, Y - ym[:, None], 0)
    sl = (dt * dy).sum(1) / np.maximum((dt * dt).sum(1), 1e-12)
    sl[cnt < 3] = np.nan
    return sl, tm, ym


def summarize(names, label, P=P50, ppt=p50_pt):
    dd = T.doubling_days([ppt[n] for n in names], [dates[n] for n in names])
    sl, _, _ = ols_slope_rows(P, names)
    d = np.log(2) / sl[sl > 0]
    lo, med, hi = np.percentile(d, [2.5, 50, 97.5])
    return dict(label=label, n_models=len(names), models=names, doubling_days=dd,
                boot_median=float(med), ci95=[float(lo), float(hi)],
                ci_halfwidth_pct=float((hi - lo) / 2 / med * 100), boot_n=int(len(d)))


out = {}
# 1) SOTA 집합 정의별
variants = {
    "A 논문 시점까지(2019~o3, 2025-04-16)": dict(after=None, before="2025-04-17"),
    "B 2019~2025-02-25(v1 시점)": dict(after=None, before="2025-02-25"),
    "C 전체(~2025-11, Codex-Max·Opus 4.5 포함)": dict(after=None, before="2030-01-01"),
    "D GPT-4 이후 2023-03-13~전체": dict(after="2023-03-13", before="2030-01-01"),
    "E 2024-01-01~전체": dict(after="2024-01-01", before="2030-01-01"),
    "F 2024-01-01~o3": dict(after="2024-01-01", before="2025-04-17"),
    "G 2025-01-01~전체": dict(after="2025-01-01", before="2030-01-01"),
}
out["sota_variants"] = []
sota = {}
for lab, kw in variants.items():
    names = T.sota_agents(p50_pt, dates, **kw)
    sota[lab] = names
    out["sota_variants"].append(summarize(names, lab))

# 2) SOTA 필터 없이 모든 모델(비교용; 최고 기록이 아닌 모델 포함)
allm = [k for k in p50_pt if k in dates]
out["all_models"] = summarize(allm, "모든 모델(필터 없음)")
base_names = sota["A 논문 시점까지(2019~o3, 2025-04-16)"]
# 3) 하나씩 빼기
loo = []
for k in base_names:
    nm = [n for n in base_names if n != k]
    loo.append(dict(drop=k, doubling_days=T.doubling_days([p50_pt[n] for n in nm], [dates[n] for n in nm])))
out["leave_one_out_A"] = loo
# 4) SWAA에만 의존하는 초기 모델 제거
early = {"GPT-2", "davinci-002 (GPT-3)", "gpt-3.5-turbo-instruct"}
out["A_without_pre_gpt4"] = summarize([n for n in base_names if n not in early], "A에서 GPT-2/GPT-3/GPT-3.5 제거")
# 5) 80% 지평
sota80 = T.sota_agents(p80_pt, dates, before="2025-04-17")
out["p80_A"] = summarize(sota80, "80% 지평, 논문 시점까지", P=P80, ppt=p80_pt)
# 6) o3 추세 이탈: o3를 뺀 A 집합으로 추세를 맞추고 o3 잔차(ln 단위)
others = [n for n in base_names if n != "o3"]
sl, tm, ym = ols_slope_rows(P50, others)
yo3 = np.log(P50[:, col["o3"]])
pred = ym + sl * (tdays["o3"] - tm)
res = yo3 - pred
ok = ~np.isnan(res)
# 점추정 잔차
tt = np.array([tdays[n] for n in others]); yy = np.log([p50_pt[n] for n in others])
s0, i0 = np.polyfit(tt, yy, 1)
res0 = np.log(p50_pt["o3"]) - (i0 + s0 * tdays["o3"])
out["o3_residual"] = dict(point_ln=float(res0), point_factor=float(np.exp(res0)),
                          boot_ci95_factor=[float(np.exp(np.percentile(res[ok], 2.5))), float(np.exp(np.percentile(res[ok], 97.5)))],
                          boot_p_below_trend=float((res[ok] <= 0).mean()), paper_p=0.006,
                          note="o3를 뺀 A 집합 추세 대비 o3 점추정 비율; 부트스트랩에서 추세 아래인 비율")
# 7) 외삽 검증: 논문 시점(o3까지) 추세로 이후 모델 예측
tt = np.array([tdays[n] for n in base_names]); yy = np.log([p50_pt[n] for n in base_names])
s1, i1 = np.polyfit(tt, yy, 1)
later = [n for n in sota["C 전체(~2025-11, Codex-Max·Opus 4.5 포함)"] if n not in base_names]
out["extrapolation_check"] = {n: dict(release=str(dates[n].date()), observed_min=p50_pt[n],
                                      predicted_min=float(np.exp(i1 + s1 * tdays[n])),
                                      ratio=float(p50_pt[n] / np.exp(i1 + s1 * tdays[n]))) for n in later}
# 후속 비-SOTA 모델도 표시
for n in ["GPT-5", "Claude Sonnet 4.5", "Claude 4.1 Opus", "Grok 4", "Kimi K2 Thinking"]:
    out["extrapolation_check"][n] = dict(release=str(dates[n].date()), observed_min=p50_pt[n],
                                         predicted_min=float(np.exp(i1 + s1 * tdays[n])),
                                         ratio=float(p50_pt[n] / np.exp(i1 + s1 * tdays[n])))
# 8) 1개월(167시간=10020분) 도달일: 변형별 점추정과 부트스트랩 구간
TARGET = 167 * 60.0
def crossing(names, P=P50, ppt=p50_pt):
    tt = np.array([tdays[n] for n in names]); yy = np.log([ppt[n] for n in names])
    s, i = np.polyfit(tt, yy, 1)
    pt = T0 + pd.Timedelta(days=float((np.log(TARGET) - i) / s))
    sl, tm, ym = ols_slope_rows(P, names)
    d = (np.log(TARGET) - ym) / sl + tm
    d = d[(sl > 0) & ~np.isnan(d)]
    q = [T0 + pd.Timedelta(days=float(v)) for v in np.percentile(d, [10, 50, 90])]
    return dict(point=str(pt.date()), boot_p10=str(q[0].date()), boot_p50=str(q[1].date()), boot_p90=str(q[2].date()))
out["one_month_crossing"] = {lab: crossing(names) for lab, names in sota.items()}
out["sota_sets"] = sota
out["gpt2_invalid_boot_frac"] = invalid_gpt2
out["point_p50_all"] = p50_pt
out["release_dates"] = {k: str(dates[k].date()) for k in p50_pt if k in dates}
# 9) 모델 간 부트스트랩 p50 상관(공유 과제 표본의 효과)
sel = [k for k in base_names if k not in ("GPT-2",)]
M = np.log(P50[:, [col[k] for k in sel]])
ok = ~np.isnan(M).any(1)
C = np.corrcoef(M[ok].T)
iu = np.triu_indices(len(sel), 1)
out["boot_corr_logp50"] = dict(mean=float(C[iu].mean()), min=float(C[iu].min()), n=int(ok.sum()))
# 10) 개별 모델 p50 95% 구간(곱 배수)
ind = {}
for k in sel + ["GPT-5", "Claude Opus 4.5", "GPT-5.1-Codex-Max"]:
    v = P50[:, col[k]]; v = v[~np.isnan(v)]
    lo, hi = np.percentile(v, [2.5, 97.5])
    ind[k] = dict(p50=p50_pt[k], lo=float(lo), hi=float(hi), lo_ratio=float(lo / p50_pt[k]), hi_ratio=float(hi / p50_pt[k]))
out["individual_ci"] = ind
(T.ROOT / "analysis" / "doubling_results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str))

print("SOTA 집합별 배가 시간(일): 점추정 / 부트스트랩 중앙 / 95% 구간 / 모델 수")
for v in out["sota_variants"]:
    print(f"  {v['label']:42s} {v['doubling_days']:7.1f} / {v['boot_median']:7.1f} / [{v['ci95'][0]:6.1f}, {v['ci95'][1]:6.1f}] n={v['n_models']}")
v = out["all_models"]; print(f"  {v['label']:42s} {v['doubling_days']:7.1f} / {v['boot_median']:7.1f} / [{v['ci95'][0]:6.1f}, {v['ci95'][1]:6.1f}] n={v['n_models']}")
v = out["A_without_pre_gpt4"]; print(f"  {v['label']:42s} {v['doubling_days']:7.1f} / {v['boot_median']:7.1f} / [{v['ci95'][0]:6.1f}, {v['ci95'][1]:6.1f}] n={v['n_models']}")
v = out["p80_A"]; print(f"  {v['label']:42s} {v['doubling_days']:7.1f} / {v['boot_median']:7.1f} / [{v['ci95'][0]:6.1f}, {v['ci95'][1]:6.1f}] n={v['n_models']}")
print("leave-one-out(A):", [(d['drop'], round(d['doubling_days'], 1)) for d in loo])
print("A set:", base_names)
print("o3 residual:", out["o3_residual"])
print("extrapolation:", json.dumps(out["extrapolation_check"], ensure_ascii=False, indent=0)[:1500])
print("1-month:", json.dumps(out["one_month_crossing"], ensure_ascii=False, indent=0))
print("corr:", out["boot_corr_logp50"])
for k, v in ind.items():
    print(f"  {k:26s} p50 {v['p50']:8.1f}  CI x[{v['lo_ratio']:.2f}, {v['hi_ratio']:.2f}]")
