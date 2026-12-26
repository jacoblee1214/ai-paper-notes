"""공개 결과 데이터셋(simplescaling/results, Apache-2.0)에서 recompute.py 가 읽는 파일을 data/results/ 에 받는다.

- AIME24·AIME25 문항별 결과(`samples_aime2[45]_nofigures*.jsonl`)와 실행 설정·집계(`results_*.json`)만 받는다.
- 한 파일이 50 MB를 넘으면 받지 않는다(온도 1 다수결 64표본 파일 약 58 MB가 해당). 합계 약 120 MB.
- 모델 가중치와 학습 데이터는 받지 않는다. 표 2의 MATH500·GPQA 파일은 fetch_perq.py 가 하나씩 받아 요약만 남긴다.
사용: python3 -I analysis/fetch_results.py [--dry-run]   (논문 폴더에서)
"""
import json
import os
import subprocess
import sys
import urllib.request

API = "https://huggingface.co/api/datasets/simplescaling/results?blobs=true"
BASE = "https://huggingface.co/datasets/simplescaling/results/resolve/main/"
LIMIT = 50 * 1024 * 1024
PREFIXES = ("forcing", "1k", "59k", "prompt", "rejection", "nottc", "s1.1", "s1forcing")


def wanted(path, size):
    name = path.split("/")[-1]
    if "agg64" in name or "claude" in path or size > LIMIT:
        return False
    if name.startswith(("samples_aime24_nofigures", "samples_aime25_nofigures")):
        return True
    return name.startswith("results") and path.startswith(PREFIXES)


def main():
    dry = "--dry-run" in sys.argv
    info = json.load(urllib.request.urlopen(API))
    files = [(s["rfilename"], s.get("size") or 0) for s in info["siblings"] if wanted(s["rfilename"], s.get("size") or 0)]
    print(len(files), "files,", round(sum(s for _, s in files) / 1e6, 1), "MB")
    if dry:
        return
    for rel, _ in files:
        dst = os.path.join("data", "results", rel)
        if os.path.exists(dst) and os.path.getsize(dst) > 0:
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        subprocess.run(["curl", "-sfL", "--retry", "3", "-o", dst, BASE + rel], check=True)
    print("done")


if __name__ == "__main__":
    main()
