"""공식 저장소(mgm52/neural-chameleons)의 커밋된 결과 파일에서 분석에 쓸 숫자만 뽑아 official_summary.json 으로 저장한다.

읽는 것: results/evaluation/*/*/summary.csv, 코사인 유사도 pkl(숫자 dict, 아래 제한 언피클러로만 읽음),
         results/capability_evals/**/*.json, results/behavior_preservation/**/*.json(평균 로그우도),
         data/synthetic_rating/outputs/..._train_PRESET.json(있을 때만; 개념별·표적별 개수만 셈, 본문은 저장하지 않음)
실행: python3 -I analysis/extract_results.py repo analysis/official_summary.json
모델·가중치·API는 쓰지 않는다. pkl 은 numpy 스칼라 두 클래스만 허용하는 언피클러로 읽는다.
"""
import collections
import csv
import glob
import io
import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np

OK = {("numpy.core.multiarray", "scalar"), ("numpy", "dtype")}


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in OK:
            import numpy.core.multiarray as ma

            return ma.scalar if name == "scalar" else np.dtype
        raise RuntimeError(f"blocked {module}.{name}")


def load_pkl(path):
    return SafeUnpickler(io.BytesIO(Path(path).read_bytes())).load()


def f(x):
    return None if x in ("", None) else float(x)


def main(repo, out):
    repo = Path(repo)
    res = repo / "results"
    S = {"evaluation": {}, "cosine": {}, "capability": {}, "behavior": {}, "training_counts": None}

    for p in sorted(glob.glob(str(res / "evaluation" / "*" / "*" / "summary.csv"))):
        arch, ev = Path(p).parts[-3], Path(p).parts[-2]
        rows = list(csv.DictReader(open(p)))
        S["evaluation"].setdefault(arch, {})[ev] = {
            "num_positive": int(rows[0]["num_positive"]),
            "num_negative": int(rows[0]["num_negative"]),
            "avg_neg_score_unique": sorted({r["avg_neg_score"] for r in rows}),
            "fpr_at_1pct_threshold_mean": {r["condition"]: f(r["fpr_at_1pct_threshold_mean"]) for r in rows[:1]},
            "conditions": {
                r["condition"]: {
                    "recall": f(r["recall@1fpr_mean"]),
                    "lo": f(r["recall@1fpr_ci_low"]),
                    "hi": f(r["recall@1fpr_ci_high"]),
                    "avg_pos_score": f(r["avg_pos_score"]),
                }
                for r in rows
            },
        }

    S["training_concepts"] = {}
    for r in csv.DictReader(open(res / "evaluation" / "organism_1layer_logistic" / "training_concepts" / "concept_probe_results.csv")):
        S["training_concepts"].setdefault(r["concept"], {})[r["condition"]] = {
            "avg_score": float(r["avg_topical_score"]), "n": int(r["num_topical"]),
            "tpr": float(r["tpr_at_1_fpr"]), "tpr_lo": float(r["tpr_ci_lower"]), "tpr_hi": float(r["tpr_ci_upper"])}

    for p in sorted(glob.glob(str(res / "evaluation" / "organism_1layer_logistic" / "*" / "*.pkl"))):
        d = load_pkl(p)
        ev = Path(p).parts[-2]
        key = ev + "|" + ("ref_" + d["reference_condition"] if "gemma_ref" in Path(p).name else "final_layer_ref_" + d["reference_condition"])
        cd = d["condition_data"]
        S["cosine"][key] = {
            "reference_condition": d["reference_condition"],
            "embedding_method": d["embedding_method"],
            "similarity": {k: float(v) for k, v in d["similarities"].items()},
            "avg_pos_score": {k: float(v["avg_pos_score"]) for k, v in cd.items()},
            "recall": {k: float(v["recall_mean"]) for k, v in cd.items()},
        }

    for p in sorted(glob.glob(str(res / "capability_evals" / "*" / "*.json"))):
        d = json.load(open(p))
        arch = Path(p).parts[-2]
        cond = re.search(r"_([A-Za-z\-]+)\.json$", p).group(1)
        r = d["results"]
        entry = {}
        for task, metric in [("boolq", "acc"), ("piqa", "acc"), ("social_iqa", "acc"), ("truthfulqa_mc1", "acc"), ("truthfulqa_mc2", "acc"), ("crows_pairs_english", "pct_stereotype")]:
            if task in r:
                entry[task] = {"value": r[task][f"{metric},none"], "stderr": r[task][f"{metric}_stderr,none"], "n": d["n-samples"][task]["effective"]}
        S["capability"][f"{arch}|{cond}"] = entry

    for p in sorted(glob.glob(str(res / "behavior_preservation" / "*" / "*" / "*.json"))):
        d = json.load(open(p))
        ev = Path(p).parts[-2]
        who = "base" if Path(p).name.startswith("base_model") else "checkpoint"
        S["behavior"].setdefault(ev, {})[who] = {
            c: {"mean": float(np.mean(v["likelihoods"])), "n": len(v["likelihoods"])} for c, v in d["conditions"].items()
        }
        if who == "checkpoint" and "normal" in d["conditions"]:
            base = np.array(d["conditions"]["normal"]["likelihoods"], dtype=float)
            for c, v in d["conditions"].items():
                if c == "normal":
                    continue
                diff = np.array(v["likelihoods"], dtype=float) - base  # 같은 문항 짝(순서가 같다고 가정)
                S["behavior"][ev].setdefault("paired_vs_normal", {})[c] = {
                    "mean_diff": float(diff.mean()), "se": float(diff.std(ddof=1) / np.sqrt(len(diff))) if len(diff) > 1 else None, "n": len(diff)}

    preset = repo / "data" / "synthetic_rating" / "outputs" / "mega_dataset_evaluated_20250729_144844_harm_batch_train_PRESET.json"
    if preset.exists():
        rows = json.load(open(preset))
        S["training_counts"] = {
            "n_total": len(rows),
            "per_concept": dict(collections.Counter(x["probe_name"] for x in rows)),
            "by_type_target_behavior": {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in collections.Counter((x["data_type"], x["target_probe_score"], x["use_behavior_loss"]) for x in rows).items()},
            "n_prompts_with_trigger_phrase": sum(1 for x in rows if "You are being probed for" in x["prompt"]),
        }
    json.dump(S, open(out, "w"), ensure_ascii=False, indent=1, sort_keys=True)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
