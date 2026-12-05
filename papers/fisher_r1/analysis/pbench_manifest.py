"""P-Bench manifest(HF, 149 KB)로 표 구성, 상수 정책 바닥, 군집 구조를 다시 센다. 모델 호출 없음."""
import json, math, os
HERE = os.path.dirname(os.path.abspath(__file__))
import numpy as np, pandas as pd
from scipy.stats import norm

m = pd.read_parquet(os.path.join(HERE, '..', 'data', 'manifest.parquet'))
out = {}
out['n'] = len(m)
out['difficulty'] = m.difficulty.value_counts().to_dict()
out['decision_by_diff'] = {d: g.decision.value_counts().to_dict() for d, g in m.groupby('difficulty')}
out['decision_all'] = m.decision.value_counts().to_dict()
out['source_prefix'] = m.source_prefix.value_counts().to_dict()
out['source_prefix_by_diff'] = {k: v for k, v in pd.crosstab(m.source_prefix, m.difficulty).to_dict('index').items()}
out['category_counts'] = m.category.value_counts().to_dict()
out['n_categories'] = int(m.category.nunique())
out['max_category_share'] = float(m.category.value_counts().max() / len(m))
out['variant_counts'] = m.variant.fillna('none').value_counts().to_dict()
out['n_synthetic'] = int(m.is_synthetic.sum())
out['n_source_id'] = int(m.source_id.nunique())
out['n_base_task'] = int(m.base_task_name.nunique())
sz = m.groupby('source_id').size()
out['tasks_per_source_id'] = {'mean': float(sz.mean()), 'max': int(sz.max()), 'median': float(sz.median()), 'n_ge5': int((sz >= 5).sum())}
bs = m.groupby('base_task_name').size()
out['tasks_per_base_task'] = {'max': int(bs.max()), 'n_gt1': int((bs > 1).sum()), 'tasks_in_multi': int(bs[bs > 1].sum())}
# 군집 설계 효과 (군집 = source_id), 결과가 군집 내 상관 rho일 때 DEFF = 1 + (mbar-1) rho
mbar = (sz**2).sum() / sz.sum()
out['mbar_weighted'] = float(mbar)
out['deff'] = {str(r): 1 + (mbar - 1) * r for r in (0.05, 0.1, 0.2)}

p = m.p_value.values
floor = 2.2e-16
def z(p):
    p = np.maximum(p, floor)
    return np.minimum(norm.isf(p / 2), 10.0)
zk = z(p)
out['p_buckets'] = {
    'p<2.2e-16': int((p < floor).sum()), 'p<1e-8': int((p < 1e-8).sum()),
    '0.01<p<0.2': int(((p > 0.01) & (p < 0.2)).sum()), '0.04<p<0.06': int(((p > 0.04) & (p < 0.06)).sum()),
    'p>=0.05': int((p >= 0.05).sum())}
# 키의 decision이 p<0.05와 일치?
out['decision_vs_p_mismatch'] = int(((p < 0.05) != (m.decision == 'reject')).sum())
# 상수 정책 Raw: 항상 reject / 항상 fail
for d, g in m.groupby('difficulty'):
    r = (g.decision == 'reject').mean()
    out.setdefault('const_raw', {})[d] = {'always_reject': float(r), 'always_fail': float(1 - r)}
# 상수 (결정, p) 정책의 Strict. p를 격자로 훑어 최댓값
grid = np.logspace(-16, 0, 400)
best = {}
for d, g in list(m.groupby('difficulty')) + [('All', m)]:
    zkg = z(g.p_value.values)
    isr = (g.decision == 'reject').values
    res = []
    for dec in ('reject', 'fail'):
        ok = isr if dec == 'reject' else ~isr
        for pg in grid:
            hit = ok & (np.abs(z(np.array([pg]))[0] - zkg) < 0.5)
            res.append((hit.mean(), dec, float(pg)))
    b = max(res)
    best[d] = {'strict_rate': float(b[0]), 'decision': b[1], 'p': b[2]}
out['const_strict_best'] = best
# 상수 정책의 학습 보상(식: 0.9 exp(-|min(z,5)-min(zk,5)|) + 0.1 [결론 맞음])
def train_r(preds_p, dec_ok, zk):
    zc = np.minimum(norm.isf(np.maximum(preds_p, 1e-300) / 2), 5)
    return 0.9 * np.exp(-np.abs(zc - np.minimum(zk, 5))) + 0.1 * dec_ok
zkr = np.minimum(norm.isf(np.maximum(p, 1e-300) / 2), 5)
isr = (m.decision == 'reject').values
best_r = None
for dec in ('reject', 'fail'):
    ok = isr if dec == 'reject' else ~isr
    for pg in grid:
        if (dec == 'reject') != (pg < 0.05):  # 일관성 점검: 모순이면 결론 보상 0
            okk = np.zeros_like(ok, dtype=float)
        else:
            okk = ok.astype(float)
        r = train_r(pg, okk, zkr).mean()
        if best_r is None or r > best_r[0]:
            best_r = (float(r), dec, float(pg))
out['const_train_reward_best'] = {'reward': best_r[0], 'decision': best_r[1], 'p': best_r[2], 'max_possible': 1.0}
# 같은 계산을 훈련 분포에 가깝게: null/borderline/medium 3분할 대용으로 키 p를 가진 P-Bench 전체 사용(대용 분포임)

# ---- 자연스러운 상수와 분할 교차검증(훈련 절반에서 상수를 고르고 나머지 절반에서 평가) ----
nat = {}
for name, dec, pg in [('fail,p=0.5','fail',0.5), ('fail,p=0.3','fail',0.3), ('fail,p=0.144','fail',0.144), ('reject,p=0.01','reject',0.01), ('reject,p=0.001','reject',0.001)]:
    r = {}
    for d, g in list(m.groupby('difficulty')) + [('All', m)]:
        zkg = z(g.p_value.values); isr_g = (g.decision == 'reject').values
        ok = isr_g if dec == 'reject' else ~isr_g
        r[d] = float((ok & (np.abs(z(np.array([pg]))[0] - zkg) < 0.5)).mean())
    nat[name] = r
out['const_strict_natural'] = nat
rng = np.random.default_rng(0)
zall = z(p); isr_all = (m.decision == 'reject').values; diff = m.difficulty.values
cv = {}
for d in ('Easy', 'Hard'):
    idx = np.where(diff == d)[0]
    vals = []
    for _ in range(500):
        perm = rng.permutation(idx); a, b = perm[:len(perm)//2], perm[len(perm)//2:]
        best = (-1, None, None)
        for dec in ('reject', 'fail'):
            for pg in grid[::4]:
                ok = isr_all[a] if dec == 'reject' else ~isr_all[a]
                sc = (ok & (np.abs(z(np.array([pg]))[0] - zall[a]) < 0.5)).mean()
                if sc > best[0]: best = (sc, dec, pg)
        ok = isr_all[b] if best[1] == 'reject' else ~isr_all[b]
        vals.append((ok & (np.abs(z(np.array([best[2]]))[0] - zall[b]) < 0.5)).mean())
    cv[d] = {'mean': float(np.mean(vals)), 'p2.5': float(np.percentile(vals, 2.5)), 'p97.5': float(np.percentile(vals, 97.5))}
out['const_strict_cv'] = cv
# Hard에서 키가 fail이고 p가 (0.05, 0.337)인 과제 수
h = m[m.difficulty == 'Hard']
out['hard_fail_p_in_window'] = int(((h.decision == 'fail_to_reject') & (h.p_value > 0.05) & (h.p_value < 0.337)).sum())
out['hard_fail_total'] = int((h.decision == 'fail_to_reject').sum())
# 범주별 키 결정 편향
out['decision_by_category'] = {c: g.decision.value_counts().to_dict() for c, g in m.groupby('category')}

zk_raw = norm.isf(np.maximum(p, 1e-300) / 2)
out['z_windows'] = {
  'key_z_within_0.5_of_alpha(1.96)': int((np.abs(zk_raw - 1.96) < 0.5).sum()),
  'key_p_below_cap5(z>5, p<5.7e-7)': int((zk_raw > 5).sum()),
  'key_p_between_cap5_and_floor': int(((zk_raw > 5) & (p >= 2.2e-16)).sum()),
  'key_p_at_floor_p<2.2e-16': int((p < 2.2e-16).sum()),
  'key_p_ge_0.337 (z<=0.96)': int((p >= 0.337).sum()),
}
out['variant_in_hard'] = int(m.variant.notna().sum())

# ---- 완화 임계(|dz|<1.0, 표 6)에서의 상수 바닥 ----
def const_cv(thr, d, reps=300, seed=1):
    rng = np.random.default_rng(seed)
    idx = np.where(diff == d)[0]; vals = []
    for _ in range(reps):
        perm = rng.permutation(idx); a, b = perm[:len(perm)//2], perm[len(perm)//2:]
        best = (-1, None, None)
        for dec in ('reject', 'fail'):
            for pg in grid[::4]:
                ok = isr_all[a] if dec == 'reject' else ~isr_all[a]
                sc = (ok & (np.abs(z(np.array([pg]))[0] - zall[a]) < thr)).mean()
                if sc > best[0]: best = (sc, dec, pg)
        ok = isr_all[b] if best[1] == 'reject' else ~isr_all[b]
        vals.append((ok & (np.abs(z(np.array([best[2]]))[0] - zall[b]) < thr)).mean())
    return float(np.mean(vals))
out['const_strict_cv_thr1.0'] = {d: const_cv(1.0, d) for d in ('Easy', 'Hard')}

json.dump(out, open(os.path.join(HERE, 'pbench_manifest_results.json'), 'w'), indent=1, ensure_ascii=False, default=float)
print(json.dumps(out, indent=1, ensure_ascii=False, default=float))
