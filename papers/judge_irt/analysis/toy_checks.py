"""고정 모수에서 03의 수치(정보 함수, 주변 신뢰도, 식별 능선, theta_range)를 계산해 toy_results.json에 저장한다. 적합 없음, 1초 안."""
import json
from pathlib import Path

import numpy as np

import minimal_impl as m

HERE = Path(__file__).resolve().parent
B5 = [-1.5, -0.5, 0.5, 1.5]
out = {}

# 1. 정보 함수: 닫힌 식과 수치 이계 미분
th = np.array([-1.0, 0.3, 1.2])
out["information"] = {
    f"alpha={a}": {"closed": m.information(th, a, B5).round(6).tolist(), "numeric": m.information_numeric(th, a, B5).round(6).tolist()}
    for a in (0.5, 1.0, 2.0, 3.0)
}

# 2. 주변 신뢰도: 변형 수, 범주 수, van Trees 상한
out["reliability_vs_variants"] = {
    f"P={p}": round(m.marginal_reliability([1.0] * p, [[-0.8, 0.8]] * p)[0], 4) for p in (1, 2, 3, 4)
}
out["reliability_vs_categories_alpha1.5"] = {
    f"K={K}": round(m.marginal_reliability([1.5], [np.linspace(-1.5, 1.5, K - 1)])[0], 4) for K in (2, 3, 5, 7, 11)
}
rho, ve, ev, pv = m.marginal_reliability([1.0], [B5])
bound, ibar = m.van_trees_bound([1.0], [B5])
out["total_variance_split_alpha1_K5"] = {"rho": rho, "var_E": ve, "E_var": ev, "prior_var": pv, "van_trees_E_var_lower_bound": bound, "mean_information": ibar}

# 3. 변형이 하나일 때의 식별 능선: 같은 Y 분포(자료 가능도), alpha만 다름
tgt = m.marginal_category_probs(1.0, [-1.0, 0.0, 1.0])
ridge = []
for a in (0.5, 1.0, 2.0, 4.0):
    b = m.match_betas(a, tgt)
    e = m.posterior_mean_by_rating(a, b)
    ridge.append({"alpha": a, "betas": b.round(4).tolist(), "P(Y=k)": m.marginal_category_probs(a, b).round(5).tolist(),
                  "rho": round(m.marginal_reliability([a], [b])[0], 4), "theta_hat_by_rating": e.round(4).tolist(),
                  "theta_range": round(float(e[-1] - e[0]), 4)})
out["single_variant_ridge"] = {"target_marginals": tgt.round(5).tolist(), "family": ridge}

# 4. theta_range는 도구(alpha, 임계값)의 성질이다: 같은 theta ~ N(0,1) 모집단
out["population_theta_range"] = {
    "alpha1.5_cuts(-1.5,-.5,.5,1.5)": round(m.population_theta_range(1.5, B5), 4),
    "alpha3.0_same_cuts": round(m.population_theta_range(3.0, B5), 4),
    "alpha1.5_cuts(-1,0,1,2)": round(m.population_theta_range(1.5, [-1.0, 0.0, 1.0, 2.0]), 4),
    "ratio_alpha3_over_alpha1.5": round(m.population_theta_range(3.0, B5) / m.population_theta_range(1.5, B5), 4),
    "ratio_of_posterior_mean_ranges_alpha3_over_1.5": round(float(np.ptp(m.posterior_mean_by_rating(3.0, B5)) / np.ptp(m.posterior_mean_by_rating(1.5, B5))), 4),
}

# 5. 표본 CV의 상한과 Chebyshev
out["cv_bounds"] = {"max_sample_cv_n4": m.max_sample_cv(4), "chebyshev_cv0.1_within20pct": m.chebyshev_within(0.1)}

(HERE / "toy_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=1))
