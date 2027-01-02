"""R2: 저자 공개 outputs.zip(표 5의 Instruct·RL 문항별 출력)으로 문항별 짝 검정(McNemar 정확 검정)과 표 5 재계산.

입력: data/outputs.zip(gitignore, 게시하지 않음). zipfile로 predictions.json의 id, accuracy 필드만 읽는다(출력 텍스트는 쓰지 않음).
결과: r2_paired_outputs_results.json. 실행: python3 r2_paired_outputs.py (analysis/ 안에서, 같은 폴더 minimal_impl.py를 import)
"""
import json
import zipfile
from pathlib import Path

from minimal_impl import exact_binom_two_sided, paired_worst_case_p, two_prop_z_p

HERE = Path(__file__).parent
ZIP = HERE.parent / "data" / "outputs.zip"
DIRS = {"gsm8k": "gsm8k-test", "math": "math-test", "cmath": "cmath", "mgsm-zh": "mgsm-zh"}
PAPER_T5 = {("Instruct", "gsm8k", "cot"): 82.9, ("Instruct", "math", "cot"): 46.8, ("Instruct", "mgsm-zh", "cot"): 73.2, ("Instruct", "cmath", "cot"): 84.6,
            ("RL", "gsm8k", "cot"): 88.2, ("RL", "math", "cot"): 51.7, ("RL", "mgsm-zh", "cot"): 79.6, ("RL", "cmath", "cot"): 88.8,
            ("Instruct", "gsm8k", "tool"): 83.7, ("Instruct", "math", "tool"): 57.4, ("Instruct", "mgsm-zh", "tool"): 72.0, ("Instruct", "cmath", "tool"): 84.3,
            ("RL", "gsm8k", "tool"): 86.7, ("RL", "math", "tool"): 58.8, ("RL", "mgsm-zh", "tool"): 78.4, ("RL", "cmath", "tool"): 87.6}

z = zipfile.ZipFile(ZIP)


def load(model, bench, mode):
    d = json.loads(z.read(f"outputs/DeepSeekMath-{model}/{DIRS[bench]}/results/{mode}/predictions.json"))
    m = json.loads(z.read(f"outputs/DeepSeekMath-{model}/{DIRS[bench]}/results/{mode}/metrics.json"))
    return {e["id"]: float(e["accuracy"]) for e in d}, len(d), m["accuracy"]


rows, t5 = [], []
for mode in ("cot", "tool"):
    for bench in DIRS:
        a, na, ma = load("Instruct", bench, mode)
        b_, nb, mb = load("RL", bench, mode)
        assert set(a) == set(b_) and len(a) == na == nb, (bench, mode)
        vals = set(a.values()) | set(b_.values())
        ids = sorted(a)
        both = sum(1 for i in ids if a[i] == 1 and b_[i] == 1)
        only_i = sum(1 for i in ids if a[i] == 1 and b_[i] != 1)
        only_r = sum(1 for i in ids if a[i] != 1 and b_[i] == 1)
        neither = na - both - only_i - only_r
        ki, kr = both + only_i, both + only_r
        zz, pz = two_prop_z_p(ki, na, kr, na)
        pexact = exact_binom_two_sided(only_r, only_i)
        pw, wb, wc = paired_worst_case_p(ki, kr, na)
        rows.append({"bench": bench, "mode": mode, "n": na, "values_seen": sorted(vals), "instruct_k": ki, "rl_k": kr,
                     "both": both, "only_instruct": only_i, "only_rl": only_r, "neither": neither,
                     "diff_questions": kr - ki, "diff_pct_points": round((kr - ki) / na * 100, 2),
                     "mcnemar_exact_p": pexact, "unpaired_z": round(zz, 2), "unpaired_p": pz,
                     "worst_case_b_c": [wb, wc], "worst_case_p": pw,
                     "overlap_vs_worst_case_min": both - max(0, ki + kr - na),
                     "metrics_json_acc": {"Instruct": ma, "RL": mb}})
        for model, k, acc in (("Instruct", ki, ma), ("RL", kr, mb)):
            pct = round(k / na * 100, 1)
            t5.append({"model": model, "bench": bench, "mode": mode, "k": k, "n": na, "recomputed_pct": round(k / na * 100, 3), "metrics_json_pct": round(acc * 100, 3),
                       "paper_pct": PAPER_T5[(model, bench, mode)], "match_paper_1dec": abs(pct - PAPER_T5[(model, bench, mode)]) < 1e-9,
                       "match_metrics_json": abs(k / na - acc) < 1e-9})
out = {"paired": rows, "table5_recompute": t5,
       "table5_mismatch": [r for r in t5 if not r["match_paper_1dec"]],
       "metrics_json_mismatch": [r for r in t5 if not r["match_metrics_json"]]}
(HERE / "r2_paired_outputs_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
for r in rows:
    print(r["bench"], r["mode"], r["n"], r["instruct_k"], r["rl_k"], "b/c", r["only_rl"], r["only_instruct"], "mcnemar p=%.2e" % r["mcnemar_exact_p"], "worst p=%.2e" % r["worst_case_p"], r["worst_case_b_c"])
print("t5 mismatch", out["table5_mismatch"])
print("metrics mismatch", out["metrics_json_mismatch"])
