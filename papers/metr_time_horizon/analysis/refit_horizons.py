"""모델별 50%·80% 시간 지평을 공개 runs.jsonl(time-horizon-1-0)로 다시 적합한다.

- 식 (1): p = sigmoid((ln h - ln t) * beta), 즉 x=log2(분)에 대한 로지스틱 회귀, 가중치 invsqrt_task_weight.
- 자체 뉴턴 적합과 sklearn(C=1e5, METR 코드와 같은 설정)을 비교한다.
- 논문 표 9와 본문 수치(o1 39분, o3 약 110분)와 비교한다.
결과: refit_results.json
"""
import json
import numpy as np
from sklearn.linear_model import LogisticRegression

import th_core as T

df = T.load_runs()
arr = T.agent_arrays(df)
dates = T.load_release_dates()

res = {}
maxdiff = 0.0
for name, (x, y, w) in sorted(arr.items()):
    if np.all(y == 0):
        res[name] = dict(n_runs=len(y), p50=None, p80=None, note="모든 실행 실패")
        continue
    a, b, p50, p80 = T.horizons(x, y, w)
    m = LogisticRegression(C=T.C_REG)
    m.fit(x.reshape(-1, 1), y, sample_weight=w)
    sk50 = float(np.exp2(-m.intercept_[0] / m.coef_[0][0]))
    maxdiff = max(maxdiff, abs(np.log(p50 / sk50)))
    res[name] = dict(n_runs=int(len(y)), n_tasks=int(df[df.alias == name].task_id.nunique()),
                     mean_success=float(y.mean()), slope_log2=float(b), p50_min=p50, p80_min=p80,
                     p50_sklearn=sk50)

paper_t9 = {  # 논문 표 9 ("우리 과제" 열, 분)
    "Claude 3 Opus": 6.42, "GPT-4 1106": 8.56, "GPT-4o": 9.17,
    "Claude 3.5 Sonnet (Old)": 18.22, "Claude 3.5 Sonnet (New)": 28.98, "o1": 39.21,
}
cmp_ = {}
for k, v in paper_t9.items():
    cmp_[k] = dict(paper=v, ours=res[k]["p50_min"], ratio=res[k]["p50_min"] / v)
cmp_["o3 (본문 약 110분)"] = dict(paper=110.0, ours=res["o3"]["p50_min"], ratio=res["o3"]["p50_min"] / 110.0)

out = dict(
    source="METR/eval-analysis-public@52cb829 reports/time-horizon-1-0/data/raw/runs.jsonl",
    max_abs_log_diff_vs_sklearn=maxdiff,
    models=res,
    paper_comparison=cmp_,
    human_p50_min=res["human"]["p50_min"],
)
(T.ROOT / "analysis" / "refit_results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))

print("max |ln(ours/sklearn)| =", maxdiff)
print(f"{'model':32s} {'p50':>9s} {'p80':>9s} {'ratio80/50':>8s}")
for k, v in sorted(res.items(), key=lambda kv: (dates.get(kv[0], T.pd.Timestamp('2000-01-01')))):
    if v["p50"] is None if "p50" in v and v.get("p50", 1) is None else False:
        continue
    if "p50_min" in v:
        print(f"{k:32s} {v['p50_min']:9.2f} {v['p80_min']:9.2f} {v['p50_min']/v['p80_min']:8.1f}")
print("paper comparison:")
for k, v in cmp_.items():
    print(f"  {k:28s} paper {v['paper']:7.2f}  ours {v['ours']:8.2f}  ratio {v['ratio']:.2f}")
