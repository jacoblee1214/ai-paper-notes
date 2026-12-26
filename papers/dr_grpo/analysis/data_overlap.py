"""공식 저장소의 학습 질문 묶음과 평가 5종 사이의 문항 겹침(정규화한 문자열 완전 일치)과 크기를 센다. 모델 실행 없음.

필요: repo/ (git clone --depth 1 https://github.com/sail-sg/understand-r1-zero repo), pyarrow
실행: python3 -I data_overlap.py  -> overlap_results.json
"""
import json
import re
from pathlib import Path

import pyarrow as pa

HERE = Path(__file__).resolve().parent
DS = HERE.parent / "repo" / "datasets"
OUT = HERE / "overlap_results.json"


def load(path):
    t = pa.ipc.open_stream(pa.memory_map(str(path))).read_all()
    return t


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^0-9a-zA-Z]+", " ", s.lower())).strip()


def main():
    evals = {}
    sizes = {}
    for name in ("aime", "amc", "math", "minerva", "olympiad_bench"):
        t = load(DS / "evaluation_suite" / name / "data-00000-of-00001.arrow")
        evals[name] = {norm(x) for x in t.column("problem").to_pylist()}
        sizes["eval/" + name] = t.num_rows
    res = {"sizes": sizes, "overlap": {}}
    for name in ("asdiv_2k", "gsm_8k", "math_12k", "math_lvl3to5_8k", "orz_57k"):
        t = load(DS / "train" / name / "train" / "data-00000-of-00001.arrow")
        col = "problem"
        probs = t.column(col).to_pylist()
        sizes["train/" + name] = t.num_rows
        tr = [norm(x) for x in probs]
        res["overlap"][name] = {e: sum(1 for x in tr if x in evals[e]) for e in evals}
        res["overlap"][name]["n_train_unique_norm"] = len(set(tr))
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
