"""SWAA(짧은 과제 66개) 포함 여부가 GPT-4 이후 모델의 지평과 배가 시간에 미치는 영향, 추세선 적합도(R^2).
결과: swaa_effect_results.json
"""
import json
import numpy as np
import th_core as T

dates = T.load_release_dates()
df = T.load_runs()
df = df[df.alias != "human"]
doc = json.load(open(T.ROOT / "analysis" / "doubling_results.json"))
A = doc["sota_sets"]["A 논문 시점까지(2019~o3, 2025-04-16)"]
post = [m for m in A if m not in ("GPT-2", "davinci-002 (GPT-3)", "gpt-3.5-turbo-instruct")]

rows = {}
for k in post:
    g = df[df.alias == k]
    x = np.log2(g.human_minutes.to_numpy()); y = g.score_binarized.to_numpy().astype(float)
    p_with = T.horizons(x, y, g.invsqrt_task_weight.to_numpy(), qs=(0.5,))[2]
    h = g[g.task_source != "SWAA"]
    w = h.invsqrt_task_weight.to_numpy(); w = w / w.sum()
    p_wo = T.horizons(np.log2(h.human_minutes.to_numpy()), h.score_binarized.to_numpy().astype(float), w, qs=(0.5,))[2]
    rows[k] = dict(release=str(dates[k].date()), p50_with_swaa=p_with, p50_without=p_wo, ratio=p_wo / p_with,
                   swaa_success=float(g[g.task_source == "SWAA"].score_binarized.mean()),
                   hcast_success=float(g[g.task_source == "HCAST"].score_binarized.mean()))
d_with = T.doubling_days([rows[k]["p50_with_swaa"] for k in post], [dates[k] for k in post])
d_wo = T.doubling_days([rows[k]["p50_without"] for k in post], [dates[k] for k in post])

# 추세선 적합도 R^2 (A 집합, 점추정)
p = doc["point_p50_all"]
t = np.array([(dates[k] - T.pd.Timestamp("2019-01-01")).days for k in A], float)
yv = np.log([p[k] for k in A])
s, i = np.polyfit(t, yv, 1)
r2 = 1 - ((yv - (i + s * t)) ** 2).sum() / ((yv - yv.mean()) ** 2).sum()
# 구간별 기울기: 2019~2022(GPT-2, GPT-3, GPT-3.5, 3 점)와 2023~
early = [k for k in A if dates[k] < T.pd.Timestamp("2023-03-01")]
late = [k for k in A if dates[k] >= T.pd.Timestamp("2023-03-01")]
out = dict(post_gpt4_models=rows, doubling_with_swaa=d_with, doubling_without_swaa=d_wo, r2_A=float(r2),
           doubling_pre2023=T.doubling_days([p[k] for k in early], [dates[k] for k in early]),
           models_pre2023=early, doubling_post2023=T.doubling_days([p[k] for k in late], [dates[k] for k in late]))
(T.ROOT / "analysis" / "swaa_effect_results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
for k, v in rows.items():
    print(f"{k:26s} with {v['p50_with_swaa']:7.1f}  without {v['p50_without']:7.1f}  x{v['ratio']:.2f}  succ SWAA {v['swaa_success']:.2f} HCAST {v['hcast_success']:.2f}")
print("doubling with/without SWAA:", d_with, d_wo, " R2:", r2, " pre2023:", out["doubling_pre2023"], " post:", out["doubling_post2023"])
