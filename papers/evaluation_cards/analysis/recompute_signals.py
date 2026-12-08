"""Evaluation Cards 카메라레디 스냅샷(2026-10-26)에서 네 신호를 fact_results.parquet로 다시 계산한다.

입력: data/camera_ready/fact_results.parquet, headline.json (저자 공개 스냅샷, CC BY 4.0)
출력: analysis/recompute_signals_results.json
실행: python3 -I analysis/recompute_signals.py   (pandas, pyarrow, numpy 필요. 1 GB 미만)
"""
import json, pathlib
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
D = ROOT / "data" / "camera_ready"
OUT = ROOT / "analysis" / "recompute_signals_results.json"

cols = ["model_key", "benchmark_key", "benchmark_id", "metric_key", "evaluator_relationship", "source_type",
        "source_config", "org_id", "is_agentic", "has_temperature", "has_max_tokens", "has_eval_plan",
        "has_eval_limits", "has_reproducibility_gap", "is_multi_source", "first_party_only",
        "distinct_reporting_orgs", "completeness_score", "comparability_group_id",
        "benchmark_card_id", "model_aggregation_key", "has_cross_party_divergence", "cross_party_divergence_magnitude", "cross_party_org_count",
        "cross_party_threshold_basis", "has_variant_divergence", "n_samples", "score", "min_score", "max_score",
        "scores_by_organization", "org_display", "score_se", "score_sd", "score_ci_lower", "instance_file_path", "judge_condition", "sandbox"]
df = pd.read_parquet(D / "fact_results.parquet", columns=cols)
head = json.load(open(D / "headline.json"))
res = {"rows": int(len(df))}

# A. 재현성
gap = (~df.has_temperature) | (~df.has_max_tokens) | (df.is_agentic & ((~df.has_eval_plan) | (~df.has_eval_limits)))
res["A_repro"] = {
    "stored_flag_equals_recomputed": bool((gap == df.has_reproducibility_gap).all()),
    "row_gap_rate": float(gap.mean()),
    "row_missing_temperature": float((~df.has_temperature).mean()),
    "row_missing_max_tokens": float((~df.has_max_tokens).mean()),
    "agentic_rows": int(df.is_agentic.sum()),
    "agentic_missing_eval_plan": float((~df.has_eval_plan[df.is_agentic]).mean()),
    "agentic_missing_eval_limits": float((~df.has_eval_limits[df.is_agentic]).mean()),
}
for name, keys in {"model_bench_metric": ["model_key", "benchmark_key", "metric_key"],
                   "model_benchid_metric": ["model_key", "benchmark_id", "metric_key"]}.items():
    t = df.assign(gap=gap).groupby(keys, dropna=False).gap.max()
    res["A_repro"][f"triple_{name}"] = {"n": int(len(t)), "gap": int(t.sum()), "rate": float(t.mean())}
hr = head["reproducibility"]["overall"]
res["A_repro"]["headline_json"] = {"triples": hr["total_triples"], "gap": hr["triples_with_reproducibility_gap"],
                                    "rate": hr["reproducibility_gap_rate"]}
res["A_repro"]["paper_v2_text"] = {"triples": 50461, "gap": 48698, "rate": 48698 / 50461}

# B. 1자 대 3자 (같은 모델-벤치마크 쌍)
pair = df[df.evaluator_relationship.isin(["first_party", "third_party"])]
pair = pair.assign(base=(pair.has_temperature.astype(int) + pair.has_max_tokens.astype(int)) / 2)
agg = pair.groupby(["model_key", "benchmark_key", "evaluator_relationship"]).base.mean().unstack()
both = agg.dropna()
res["B_first_vs_third"] = {
    "paired_model_benchmark": int(len(both)),
    "first_party_mean_base_populated": float(both.first_party.mean()),
    "third_party_mean_base_populated": float(both.third_party.mean()),
    "paper_v2_text": {"pairs": 180, "first": 0.0, "third": 0.166},
}
pair2 = pair.groupby(["model_key", "benchmark_key", "evaluator_relationship", "source_type"]).base.mean().reset_index()
strat = {}
for st in ["documentation", "evaluation_run"]:
    a = pair2[pair2.source_type == st].pivot_table(index=["model_key", "benchmark_key"], columns="evaluator_relationship", values="base").dropna()
    strat[st] = {"pairs": int(len(a)), "first": float(a.first_party.mean()) if len(a) else None, "third": float(a.third_party.mean()) if len(a) else None}
res["B_first_vs_third"]["paired_same_source_type"] = strat
bysrc = df.groupby(["evaluator_relationship", "source_type"]).apply(
    lambda g: pd.Series({"rows": len(g), "temp_populated": g.has_temperature.mean(), "max_tokens_populated": g.has_max_tokens.mean()}),
    include_groups=False)
res["B_first_vs_third"]["by_relationship_and_source_type"] = {f"{a}|{b}": {k: float(v) for k, v in r.items()} for (a, b), r in bysrc.iterrows()}

# C. 출처 다중성
mb = df.groupby(["model_key", "benchmark_key"]).distinct_reporting_orgs.max()
res["C_provenance"] = {
    "model_benchmark_pairs": int(len(mb)),
    "single_org_share": float((mb == 1).mean()),
    "multi_org_share": float((mb > 1).mean()),
    "paper_v2_text_single_party_share": 0.982,
    "row_first_party_only_share": float(df.first_party_only.mean()),
    "row_multi_source_share": float(df.is_multi_source.mean()),
    "headline_json": head["provenance"]["overall"],
}
bt = head["provenance"]["by_tag"]
res["C_provenance"]["first_party_only_by_tag"] = {
    t: bt[t]["first_party_only_triples"] / bt[t]["total_triples"] for t in ("agentic", "general", "safety") if t in bt}

# D. 비교 가능성: 5% 문턱과 표집 오차
cp = df[df.cross_party_org_count.notna()].copy()
cp["has_cross_party_divergence"] = cp.has_cross_party_divergence.fillna(False).astype(bool)
grp = cp.groupby("comparability_group_id").agg(flag=("has_cross_party_divergence", "max"), basis=("cross_party_threshold_basis", "first"),
                                               mag=("cross_party_divergence_magnitude", "max"),
                                               n=("n_samples", "min"), p=("score", "mean"),
                                               lo=("min_score", "first"), hi=("max_score", "first"))
res["D_comparability"] = {
    "groups_checked": int(len(grp)), "groups_flagged": int(grp.flag.sum()), "flag_rate": float(grp.flag.mean()),
    "headline_json": {k: head["comparability"]["overall"][k] for k in ("groups_with_cross_party_check", "cross_party_divergent_count")},
    "paper_v2_text": {"groups": 181, "flagged": 94, "rate": 94 / 181},
}
prop = grp[(grp.basis == "proportion") & grp.n.notna() & (grp.p > 0) & (grp.p < 1) & (grp.mag.notna())].copy()
# 독립 두 표본 가정의 상한 오차: z = 차이 / sqrt(2 p(1-p)/n)  (같은 문항이면 더 작음)
prop["z"] = prop.mag / np.sqrt(2 * prop.p * (1 - prop.p) / prop.n)
fl = prop[prop.flag]
res["D_comparability"]["sampling_check_proportion_groups_with_n"] = {
    "groups_flagged_with_n": int(len(fl)),
    "flagged_within_1.96_se": int((fl.z < 1.96).sum()),
    "flagged_median_n": float(fl.n.median()) if len(fl) else None,
}
res["D_comparability"]["n_needed_for_5pp_at_p_0.5_independent"] = float(2 * 0.25 * (1.96 / 0.05) ** 2)

# 비교 묶음의 모델 단위: 한 묶음에 서로 다른 model_key가 섞이는가
gm = cp.groupby("comparability_group_id").agg(flag=("has_cross_party_divergence", "max"), n_model_keys=("model_key", "nunique"),
                                            n_agg_keys=("model_aggregation_key", "nunique"))
res["D_comparability"]["groups_with_multiple_model_keys"] = {
    "flagged": float((gm.n_model_keys[gm.flag] > 1).mean()), "unflagged": float((gm.n_model_keys[~gm.flag] > 1).mean()),
    "flagged_n_multi": int((gm.n_model_keys[gm.flag] > 1).sum()),
    "all_groups_single_aggregation_key": bool((gm.n_agg_keys == 1).all())}
ll = df[(df.benchmark_key.str.lower() == "mmlu-pro") & df.model_key.str.contains("Llama-3.2", na=False) & df.cross_party_org_count.notna()]
res["D_comparability"]["paper_example_llama32_mmlupro"] = [
    {"model_key": r.model_key, "org": r.org_display, "score": float(r.score), "scores_by_organization": [(a, float(b)) for a, b in r.scores_by_organization]}
    for r in ll.drop_duplicates(["model_key", "org_display"]).itertuples() if r.org_display in ("Arcadia Impact", "BenchPress")]

# E. 완결성: 벤치마크별 중앙값
cb = df.groupby("benchmark_key").completeness_score.first()
res["E_completeness"] = {
    "benchmarks": int(len(cb)), "median": float(cb.median()), "mean": float(cb.mean()),
    "row_mean": float(df.completeness_score.mean()),
    "share_benchmarks_below_0.2": float((cb < 0.2).mean()),
    "headline_json_avg": head["completeness"]["overall"]["completeness_avg"],
    "paper_v2_text_median": 0.107,
}
has_card = df.groupby("benchmark_key").benchmark_card_id.apply(lambda x: x.notna().any())
res["E_completeness"]["benchmarks_with_card"] = int(has_card.sum())
res["E_completeness"]["median_with_card"] = float(cb[has_card].median())
res["E_completeness"]["median_without_card"] = float(cb[~has_card].median())
res["E_completeness"]["value_counts_top"] = {str(round(k, 4)): int(v) for k, v in cb.round(4).value_counts().head(6).items()}
# 카드 필드 "Not specified"도 채워진 것으로 세는가
bm = pd.read_parquet(D / "benchmarks.parquet")
card = bm[bm.card_present == True]
ethics = ["privacy_and_anonymity", "consent_procedures", "compliance_with_regulations"]
ns = card[ethics].astype(str).apply(lambda c: c.str.contains("Not specified", case=False)).any(axis=1)
bid = bm.groupby("benchmark_id").card_present.max()
cs = df.groupby("benchmark_key").completeness_score.first()
card_keys = df.groupby("benchmark_key").benchmark_card_id.apply(lambda x: x.notna().any())
res["E_completeness"]["card_rows"] = int(len(card))
res["E_completeness"]["card_unique_benchmark_ids"] = int(card.benchmark_id.nunique())
res["E_completeness"]["card_rows_with_Not_specified_in_ethics_fields"] = float(ns.mean())
res["E_completeness"]["card_present_benchmarks_at_26_of_28"] = int((cs[card_keys].round(4) == 0.9286).sum())
res["E_completeness"]["card_present_benchmarks_total"] = int(card_keys.sum())
res["E_completeness"]["card_missing_count_when_Not_specified"] = float(card[ns].card_missing_count.fillna(0).max())
# F. 신호 네 개가 보지 않는 보고 항목의 채움 비율 (불확실성, 표본 수, 인스턴스 자료, 판정자, 샌드박스)
unc = df.score_se.notna() | df.score_sd.notna() | df.score_ci_lower.notna()
ag = df.is_agentic
res["F_unsignaled_items"] = {
    "uncertainty_any": float(unc.mean()), "uncertainty_any_agentic": float(unc[ag].mean()),
    "n_samples": float(df.n_samples.notna().mean()),
    "instance_level_file": float(df.instance_file_path.notna().mean()), "instance_level_file_agentic": float(df.instance_file_path[ag].notna().mean()),
    "judge_condition": float(df.judge_condition.notna().mean()), "sandbox_agentic": float(df.sandbox[ag].notna().mean()),
}
json.dump(res, open(OUT, "w"), indent=1, ensure_ascii=False)
print(json.dumps(res, indent=1, ensure_ascii=False))
