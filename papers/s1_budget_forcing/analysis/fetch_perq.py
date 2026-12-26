"""공개 결과 데이터셋(simplescaling/results)에서 Table 2 절제 실험의 MATH500·GPQA 문항별 정오를 뽑아 작은 JSON으로 저장한다.
파일 하나씩 받아(8-14 MB) 문항별 (doc_id, exact_match)만 남기고 원본은 지운다. 모델 추론이나 API 호출은 없다.
사용: python3 -I analysis/fetch_perq.py   (저장소의 논문 폴더에서)
"""
import json, os, subprocess, sys

BASE = "https://huggingface.co/datasets/simplescaling/results/resolve/main/"
FILES = {
    "1K-diverse": ["1kdiverse/samples_openai_math_diverse.jsonl", "1kdiverse/samples_gpqa_diamond_openai_diverse.jsonl"],
    "1K-longest": ["1klongest/samples_openai_math_longest.jsonl", "1klongest/samples_gpqa_diamond_openai_longest.jsonl"],
    "1K-random": ["1krandom/samples_openai_math_random.jsonl", "1krandom/samples_gpqa_diamond_openai_random.jsonl"],
    "59K-full": ["59k/samples_openai_math_full.jsonl", "59k/samples_gpqa_diamond_openai_full.jsonl"],
    "s1K(forcing32k)": [
        "forcing32k/qfq__1k_qr_bt_dm_po/samples_openai_math_2025-01-19T07-29-17.916622.jsonl",
        "forcing32k/qfq__1k_qr_bt_dm_po/samples_gpqa_diamond_openai_2025-01-19T07-29-17.916622.jsonl"],
    "s1K(nottc)": [
        "nottc/qfq__1k_qr_bt_dm_po/samples_openai_math_2025-01-20T18-02-29.481982.jsonl",
        "nottc/qfq__1k_qr_bt_dm_po/samples_gpqa_diamond_openai_2025-01-20T18-02-29.481982.jsonl"],
}
out_path = "analysis/ablation_perq.json"
out = json.load(open(out_path)) if os.path.exists(out_path) else {}
os.makedirs(".scratch/tmp", exist_ok=True)
for name, files in FILES.items():
    for rel in files:
        task = "math500" if "openai_math" in rel else "gpqa"
        if name in out and task in out[name]:
            continue
        tmp = ".scratch/tmp/one.jsonl"
        subprocess.run(["curl", "-sfL", "--retry", "3", "-o", tmp, BASE + rel], check=True)
        rows = {}
        with open(tmp) as f:
            for line in f:
                r = json.loads(line)
                rows[r["doc_id"]] = int(r["exact_match"])
        os.remove(tmp)
        out.setdefault(name, {})[task] = [rows[i] for i in sorted(rows)]
        json.dump(out, open(out_path, "w"))
        print(name, task, len(rows), sum(rows.values()), flush=True)
print("done")
