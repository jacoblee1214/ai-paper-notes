"""GSM-Symbolic main 데이터(HF apple/GSM-Symbolic, 5000문항)에서 숫자 이동(large-number 교란)을 재검증.
모델 응답이 없어 정오 재적합은 불가. 문항 텍스트의 정수 분포만 본다. numpy/scipy만 사용.
실행: python3 -I analysis/dataset_audit.py [data/hf/main_test.jsonl]  -> analysis/dataset_audit_results.json
"""
import json, re, sys, math
import numpy as np
from scipy import stats

path = sys.argv[1] if len(sys.argv) > 1 else "data/hf/main_test.jsonl"
rows = [json.loads(l) for l in open(path)]
tpl = sorted({r["id"] for r in rows})
NUM = re.compile(r"\d+(?:\.\d+)?")       # 재평가 저장소의 KS용 패턴
NUMG = re.compile(r"\d*\.?\d+")           # γ용 패턴(저장소 extract_gamma)

def ints(text):
    v = [float(x) for x in NUM.findall(text)]
    return [x for x in v if x % 1 == 0]

def gamma(text):
    v = [float(x) for x in NUMG.findall(text)]
    v = [x for x in v if x % 1 == 0]
    return sum(math.log10(x) if x > 0 else 0 for x in v), len(v)

base_q = {}; var_q = {}
for r in rows:
    base_q[r["id"]] = r["original_question"]
    var_q.setdefault(r["id"], []).append(r["question"])
T = len(tpl); assert T == 100 and all(len(v) == 50 for v in var_q.values())

out = {"n_templates": T, "n_variants": sum(len(v) for v in var_q.values())}
# 1) 재평가의 KS 재현 (펼친 정수 출현)
b_all = np.concatenate([ints(base_q[t]) for t in tpl]); v_all = np.concatenate([ints(q) for t in tpl for q in var_q[t]])
ks = stats.ks_2samp(b_all, v_all)
out["ks_unrolled"] = dict(D=float(ks.statistic), p=float(ks.pvalue), n_base_numbers=len(b_all), n_variant_numbers=len(v_all),
                          paper_D=0.1201, paper_note="논문 D=0.1201, p<0.001 (노트북 p=1.28e-4)")
# 2) 군집 인식 검정: 템플릿 안에서 "기준" 라벨 교환(순열) — 51개 중 하나가 기준일 때의 D 분포
rng = np.random.default_rng(0)
tpl_ints = {t: [ints(base_q[t])] + [ints(q) for q in var_q[t]] for t in tpl}   # 0번이 원문항
def D_for(pick):
    b = np.concatenate([tpl_ints[t][pick[i]] for i, t in enumerate(tpl)])
    rest = np.concatenate([x for i, t in enumerate(tpl) for j, x in enumerate(tpl_ints[t]) if j != pick[i]])
    return stats.ks_2samp(b, rest).statistic
D_obs = D_for(np.zeros(T, int))
perm = np.array([D_for(rng.integers(0, 51, size=T)) for _ in range(1000)])
out["ks_template_permutation"] = dict(D_obs=float(D_obs), perm_mean=float(perm.mean()), perm_max=float(perm.max()),
    p_ge=float((1 + (perm >= D_obs).sum()) / 1001), n_perm=1000,
    note="템플릿마다 51개(원 1 + 변형 50) 중 무작위 1개를 기준으로 뽑았을 때의 D. 귀무 = 원문항이 템플릿의 교환 가능한 한 표본")
# 3) 템플릿 수준 γ 이동
g_base = np.array([gamma(base_q[t])[0] for t in tpl]); n_base = np.array([gamma(base_q[t])[1] for t in tpl])
g_var = np.array([[gamma(q)[0] for q in var_q[t]] for t in tpl]); n_var = np.array([[gamma(q)[1] for q in var_q[t]] for t in tpl])
gm = g_var.mean(1); nm = n_var.mean(1)
d_g = gm - g_base; d_n = nm - n_base
pct = np.array([(g_var[i] < g_base[i]).mean() + 0.5 * (g_var[i] == g_base[i]).mean() for i in range(T)])  # 기준 γ의 변형 내 백분위
def cb(x, B=4000):
    idx = rng.integers(0, T, size=(B, T)); m = x[idx].mean(1); return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]
out["gamma_shift"] = dict(
    mean_gamma_base=float(g_base.mean()), mean_gamma_variant=float(g_var.mean()), mean_shift=float(d_g.mean()), shift_ci95_cluster_boot=cb(d_g),
    sd_gamma_across_questions=float(np.concatenate([g_base, g_var.ravel()]).std()),
    frac_templates_variant_gt_base=float((d_g > 0).mean()), wilcoxon_p=float(stats.wilcoxon(d_g).pvalue), sign_test_p=float(stats.binomtest(int((d_g > 0).sum()), int((d_g != 0).sum())).pvalue),
    mean_base_percentile_in_variants=float(pct.mean()), se_expected_if_null=float(math.sqrt(1 / 12 / T)),
    mean_n_ints_base=float(n_base.mean()), mean_n_ints_variant=float(n_var.mean()), shift_n_ints=float(d_n.mean()), shift_n_ints_ci95=cb(d_n),
    mean_log_per_int_base=float((g_base / np.maximum(n_base, 1)).mean()), mean_log_per_int_variant=float((g_var / np.maximum(n_var, 1)).mean()))
# 4) 최종 정답 크기
def ans(a):
    m = re.findall(r"####\s*(-?[\d,\.]+)", a); return float(m[-1].replace(",", "")) if m else float("nan")
a_base = np.array([abs(ans([r for r in rows if r["id"] == t][0]["original_answer"])) for t in tpl])
a_var = np.array([[abs(ans(r["answer"])) for r in rows if r["id"] == t] for t in tpl])
la = lambda x: np.log10(np.maximum(x, 1))
dl = la(a_var).mean(1) - la(a_base)
out["answer_magnitude"] = dict(mean_log10_base=float(la(a_base).mean()), mean_log10_variant=float(la(a_var).mean()), shift=float(dl.mean()), shift_ci95_cluster_boot=cb(dl),
    frac_ge_1000_base=float((a_base >= 1000).mean()), frac_ge_1000_variant=float((a_var >= 1000).mean()),
    frac_le_99_base=float((a_base <= 99).mean()), frac_le_99_variant=float((a_var <= 99).mean()), wilcoxon_p=float(stats.wilcoxon(dl).pvalue))
# 5) 쉼표 숫자(1,000) 처리 문제: γ 추출이 '1,000'을 1과 000으로 쪼개는 빈도
com = lambda q: bool(re.search(r"\d,\d{3}", q))
out["comma_numbers"] = dict(base=int(sum(com(base_q[t]) for t in tpl)), variant=int(sum(com(q) for t in tpl for q in var_q[t])))
# 6) γ 이동이 모델 효과로 얼마나 번역되나: ln(OR_γ)*shift / ln(OR_variant)  (GSM 프롬프트, 재평가 Table 14 / Table 3)
OR = {"phi-2": (0.76, 0.23), "Phi-3.5-mini": (0.74, 0.33), "gemma-2b": (0.85, 0.42), "gemma-2-9b": (1.04, 0.43),
      "Mathstral-7B": (0.90, 0.47), "Meta-Llama-3-8B": (1.09, 0.49), "gemma-7b-it": (0.88, 0.50), "Mistral-7B-Inst-v0.1": (0.77, 0.50)}
sh = float(g_var.mean() - g_base.mean())
out["gamma_to_logodds"] = dict(shift_used=sh, per_model={k: dict(pred_logodds_from_gamma=float(math.log(a) * sh), observed_variant_logodds=float(math.log(b)),
    fraction=float(math.log(a) * sh / math.log(b))) for k, (a, b) in OR.items()})
fr = [v["fraction"] for v in out["gamma_to_logodds"]["per_model"].values()]
out["gamma_to_logodds"]["median_fraction"] = float(np.median(fr))
out["per_template"] = dict(delta_gamma=[round(float(x), 3) for x in d_g], base_percentile=[round(float(x), 3) for x in pct])
json.dump(out, open("analysis/dataset_audit_results.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
