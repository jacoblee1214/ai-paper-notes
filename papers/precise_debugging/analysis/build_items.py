"""PDB-Results의 문항별 점수 파일(eval_results/*_scores.json)을 문항 단위 표(items.parquet)로 줄입니다.

- 입력: data/results/<bench>/eval_results/*_scores.json, data/PDB-*/test.parquet
- 출력: data/items.parquet (모델 x 문항 한 행), analysis/build_items_summary.json
- 하는 일: 문항마다 단위 테스트 통과(unit), 정밀도, 재현율, 예측 편집 줄 수(n_pred), 신용(credit)을
  점수 파일의 블록 정보로 다시 세고, 저장된 정밀도와 같은지 검산합니다.
  또 tolerance(ε)를 0, 1, 2로 바꾼 정밀도를 평가 코드의 규칙(repo/src/evaluator.py 410-530행)대로 다시 계산합니다.
  (ε를 키우는 쪽은 단위 테스트 재실행이 필요해 못 합니다.)
실행: tools/memguard.sh 1024 python3 -I analysis/build_items.py   (저장소 루트에서)
"""
import json, glob, os, sys, re
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
D = os.path.join(ROOT, "data")

SETS = {  # 파일 태그 -> (집합 이름, 기본 ε)
    "pdb_single": ("single_full", 2),
    "pdb_single_hard": ("single_hard", 2),
    "pdb_multi": ("wild", 1),
}
NEW4 = {"claude-opus-4.7", "gemini-3.1-pro-preview", "kimi-k2.6", "qwen3.6-plus"}


def load_meta():
    out = {}
    for name, f in [("full", "PDB-Single-Full"), ("wild", "PDB-Wild")]:
        p = pd.read_parquet(os.path.join(D, f, "test.parquet"))
        out[name] = p
    return out


def eps_precision(sc, eps_new, default_eps):
    """한 문항의 정밀도를 tolerance=eps_new로 다시 계산. 반환 (credit, n_pred, precision)."""
    mb = sc["matched_blocks"]
    n_pred = 0
    matched_lines = 0
    tol_sum = 0
    for bid, m in mb.items():
        if "pred_block" in m:  # 2단계 매칭 블록
            n_pred += len(m["pred_block"]["diff"])
            if m.get("success") and m.get("gt_match_count", 0) > 0:
                gl = sum(len(g["diff"]) for g in m["gt_blocks"])
                matched_lines += gl
                extra = len(m["pred_block"]["diff"]) - gl
                n = m["gt_match_count"]
                t = m["tolerance"]
                found = "effective_starter" in m
                if eps_new == default_eps:
                    tp = t
                elif eps_new == 0:
                    tp = 0
                elif found and t + 1 <= eps_new:
                    tp = t
                else:
                    tp = max(min(eps_new * n, extra), 0)
                tol_sum += tp
        else:  # 정확 일치(EM) 블록
            n_pred += len(m["diff"])
            if m.get("success", True) and m.get("gt_match_count", 0) > 0:
                matched_lines += len(m["diff"]) or 1
    n_pred += len(sc["unmatched_pred"])
    credit = matched_lines + tol_sum
    prec = min(credit / n_pred, 1.0) if n_pred > 0 else 0.0
    return credit, n_pred, prec


def main():
    meta = load_meta()
    rows = []
    mism = {}
    for f in sorted(glob.glob(os.path.join(D, "results", "*", "eval_results", "*_scores.json"))):
        bench = f.split(os.sep)[-3]
        base = os.path.basename(f)
        m = re.match(r"(.+)_on_(.+?)_(pdb_single_hard|pdb_single|pdb_multi)_round_1_scores\.json", base)
        model, _, tag = m.groups()
        setname, eps0 = SETS[tag]
        if bench == "swesmith":
            setname = "wild_swe"
        d = json.load(open(f))
        unit, sym = d["Unit score"], d["Symbolic block scores"]
        n_bad = 0
        for tid, sc in sym.items():
            if "matched_blocks" not in sc:  # Kimi-K2.6 SWE-smith의 모델 출력 없음 34건(점수 0으로 처리됨)
                rows.append({"bench": bench, "model": model, "set": setname, "task_id": tid, "unit": unit.get(tid),
                             "prec": 0.0, "rec": 0.0, "n_pred": 0, "credit": 0, "no_output": True,
                             "prec_e0": 0.0, "prec_e1": 0.0, "prec_e2": 0.0})
                continue
            c2, n_pred, p2 = eps_precision(sc, eps0, eps0)
            if abs(p2 - sc["precision"]) > 1e-9:
                n_bad += 1
            r = {"bench": bench, "model": model, "set": setname, "task_id": tid,
                 "unit": unit.get(tid), "prec": sc["precision"], "rec": sc["recall"],
                 "n_pred": n_pred, "credit": c2,
                 "n_unmatched_pred": len(sc["unmatched_pred"]), "n_unmatched_gt": len(sc["unmatched_gt"]),
                 "n_em": sum(1 for k in sc["matched_blocks"] if "pred_block" not in sc["matched_blocks"][k]),
                 "n_p2": sum(1 for k in sc["matched_blocks"] if "pred_block" in sc["matched_blocks"][k]),
                 "n_p2_fail": sum(1 for k in sc["matched_blocks"].values() if "pred_block" in k and not k.get("success"))}
            for e in (0, 1, 2):
                r[f"prec_e{e}"] = eps_precision(sc, e, eps0)[2]
            rows.append(r)
        mism[f"{model}|{setname}|{bench}"] = [n_bad, len(sym)]
        del d
    df = pd.DataFrame(rows)
    # 메타 결합
    full = meta["full"].copy()
    full["key"] = full["source_dataset"] + "|" + full["task_id"]
    wild = meta["wild"].copy()
    df["srcds"] = df["bench"].map({"bigcodebench": "bigcodebench", "livecodebench": "livecodebench"})
    out = []
    # 단일줄 집합: 메타 결합
    s = df[df["set"].isin(["single_full", "single_hard"])].merge(
        full[["source_dataset", "task_id", "bug_count", "source_model", "bug_type", "gt_length"]],
        left_on=["bench", "task_id"], right_on=["source_dataset", "task_id"], how="left")
    w = df[df["set"].isin(["wild", "wild_swe"])].merge(
        wild[["source_dataset", "task_id", "bug_count", "source_model", "gt_length"]],
        on="task_id", how="left")
    df2 = pd.concat([s, w], ignore_index=True)
    # 군집(원문 과제) 키
    def cl(row):
        t = row["task_id"]
        return row["bench"] + "|" + t.rsplit("_", 1)[0]
    df2["cluster"] = df2.apply(cl, axis=1)
    df2.to_parquet(os.path.join(D, "items.parquet"))
    summ = {"rows": len(df2), "precision_recompute_mismatch": {k: v for k, v in mism.items() if v[0] > 0},
            "n_files": len(mism), "missing_bug_count": int(df2["bug_count"].isna().sum())}
    json.dump(summ, open(os.path.join(ROOT, "analysis", "build_items_summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
