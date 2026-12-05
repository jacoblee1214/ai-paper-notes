"""공개 문항별 AppWorld 표(data/paper-repro/appworld-obs5/appworld_obs5_per_item.tsv)와 논문 그림 4·표 18을 대조하고
공개 추적 지표(pruning_trace_metrics.tsv)로 표 15·16을 다시 센다. 실행: python3 -I appworld_check.py (저장소 루트나 이 폴더에서)"""
import csv, json, math, os, statistics as st, sys
from collections import Counter, defaultdict
from scipy.stats import binom
HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "..", "data", "paper-repro")
sys.path.insert(0, HERE)
from table_data import T18, T15, T16_TRACES

def sign_p(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * binom.cdf(min(b, c), n, 0.5))

R = {}
rows = list(csv.DictReader(open(os.path.join(D, "appworld-obs5", "appworld_obs5_per_item.tsv")), delimiter="\t"))
sp = [r["spell_correct"] == "True" for r in rows]; cx = [r["codex_correct"] == "True" for r in rows]
b = sum(1 for s, c in zip(sp, cx) if s and not c); c_ = sum(1 for s, c in zip(sp, cx) if c and not s)
cs = [float(r["spell_cost_usd"]) for r in rows]; cc = [float(r["codex_cost_usd"]) for r in rows]
R["public_per_item_tsv"] = {"n": len(rows), "spell_resolved": sum(sp), "codex_resolved": sum(cx), "spell_only": b, "codex_only": c_,
    "both_pass": sum(1 for s, c in zip(sp, cx) if s and c), "both_fail": sum(1 for s, c in zip(sp, cx) if not s and not c),
    "exact_sign_p": round(sign_p(b, c_), 4), "spell_cost_sum": round(sum(cs), 2), "codex_cost_sum": round(sum(cc), 2),
    "spell_cost_max": round(max(cs), 2), "codex_cost_max": round(max(cc), 2),
    "spell_latency_median_s": round(st.median(float(r["spell_latency_s"]) for r in rows), 1),
    "codex_latency_median_s": round(st.median(float(r["codex_latency_s"]) for r in rows), 1),
    "error_types_nonempty": sum(1 for r in rows if r["spell_error_type"] or r["codex_error_type"])}
pap = T18["appworld"]
R["paper_fig4_table18"] = {"spell_resolved": pap["spell"][0], "codex_resolved": pap["codex"][0], "spell_cost": pap["spell"][2], "codex_cost": pap["codex"][2],
    "p_reported": pap["p"], "text_codex_only": 13, "spell_cost_max_text(C.6.2)": 2.40, "codex_cost_max_text": 0.55}
R["agreement"] = {"codex_resolved": R["public_per_item_tsv"]["codex_resolved"] == pap["codex"][0],
                  "codex_cost": abs(R["public_per_item_tsv"]["codex_cost_sum"] - pap["codex"][2]) < 0.006,
                  "spell_resolved": R["public_per_item_tsv"]["spell_resolved"] == pap["spell"][0],
                  "spell_cost": abs(R["public_per_item_tsv"]["spell_cost_sum"] - pap["spell"][2]) < 0.006,
                  "spell_cost_max": R["public_per_item_tsv"]["spell_cost_max"] == 2.40}
# 항목별 비용 비율, 지연
ratio = [x / y for x, y in zip(cs, cc)]
R["spell_over_codex_cost_ratio_per_item"] = {"median": round(st.median(ratio), 2), "min": round(min(ratio), 2), "max": round(max(ratio), 2)}
# 공개표 기준 가정: 논문의 24/57을 쓰면 짝 분할은 (1, 13)이고 p=0.0018, 공개표는 (2, 11)에서 p
R["sensitivity_p"] = {"paper_24_vs_36_(1,13)": round(sign_p(1, 13), 4), "public_27_vs_36_(2,11)": round(sign_p(2, 11), 4),
                      "holm_x4_public": round(min(1, 4 * sign_p(2, 11)), 3), "holm_x7_public": round(min(1, 7 * sign_p(2, 11)), 3)}

# 표 15, 16 대 공개 추적 지표
tr = list(csv.DictReader(open(os.path.join(D, "pruning-token-analysis", "pruning_trace_metrics.tsv")), delimiter="\t"))
cnt = Counter((r["benchmark"], r["effort"]) for r in tr)
byb = {"swe-lite": "swe", "terminal-bench": "tb"}; eff = {"low": "low", "med": "medium", "high": "high"}
t15 = {}
g = defaultdict(list)
for r in tr: g[(byb[r["benchmark"]], eff[r["effort"]])].append(r)
for k, rs in g.items():
    turns = sum(int(r["turns"]) for r in rs)
    t15[f"{k[0]}|{k[1]}"] = {"n_traces": len(rs), "turns": turns, "mean_turns_per_trace": round(turns / len(rs), 2),
        "mean_pruned_per_turn": round(sum(float(r["tokens_pruned_once"]) for r in rs) / turns, 0),
        "mean_completion_tokens_per_turn": round(sum(float(r["completion_tokens"]) for r in rs) / turns, 0),
        "paper_table15": T15[k], "pruned_over_completion_pct": round(100 * sum(float(r["tokens_pruned_once"]) for r in rs) / sum(float(r["completion_tokens"]) for r in rs), 1)}
R["table15_recount_from_public_tsv"] = t15
R["trace_counts"] = {"swe": sum(v for k, v in cnt.items() if k[0] == "swe-lite"), "tb": sum(v for k, v in cnt.items() if k[0] == "terminal-bench"),
                     "table16_swe": T16_TRACES["swe"], "table16_tb": T16_TRACES["tb"], "tb_missing_traces_of_240": 240 - sum(v for k, v in cnt.items() if k[0] == "terminal-bench")}
# 공개 TSV의 로컬 절대 경로 열 존재 여부(개인정보 점검, 값은 적지 않음)
R["tsv_has_local_absolute_path_columns"] = [h for h in tr[0].keys() if h in ("trace_dir", "jsonl_path")]
out = os.path.join(HERE, "appworld_check_results.json")
json.dump(R, open(out, "w"), indent=1, ensure_ascii=False)
print("wrote", out)
for k in ("public_per_item_tsv", "agreement", "sensitivity_p", "trace_counts"):
    print(k, json.dumps(R[k], ensure_ascii=False))
for k, v in t15.items(): print(k, v["n_traces"], v["mean_turns_per_trace"], v["mean_pruned_per_turn"], v["paper_table15"])
