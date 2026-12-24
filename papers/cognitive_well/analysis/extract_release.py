"""저자 공개 결과(release_results/proofbench_momus_final_001_030)에서 문항별 점수, 토큰, 호출 수, 내부 채점 결과를 뽑아
analysis/release_run_extract.json 으로 저장한다. 문제 원문과 풀이 원문은 옮기지 않는다(점수와 개수만).
입력: repo/ (공식 저장소 얕은 clone, 커밋 83aab24). 로그 텍스트를 읽기만 하고 아무것도 실행하지 않는다.
실행: 논문 폴더에서  python3 -I analysis/extract_release.py
"""
import collections
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REL = ROOT / "repo" / "release_results" / "proofbench_momus_final_001_030"


def main():
    summ = json.loads((REL / "run_summary.json").read_text())
    rows = []
    for r in summ["results"]:
        pid = r["problem_id"]
        d = REL / "problems" / pid
        log = (d / f"{pid}.log").read_text(encoding="utf-8", errors="replace")
        meta = json.loads((d / "metadata.json").read_text())
        tok = collections.Counter()
        for m in re.finditer(r"Token Usage:\s*\n((?:\s+\w[\w ]*tokens:\s+\d+\s*\n)+)", log):
            for k, v in re.findall(r"(\w[\w ]*tokens):\s+(\d+)", m.group(1)):
                tok[k.strip()] += int(v)
        calls = collections.Counter()
        for line in (d / f"{pid}_api_log.jsonl").read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                calls[json.loads(line).get("role", "?")] += 1
            except Exception:
                pass
        perfect = "Solution is perfect (all grades 7/7)" in log
        comp = re.search(
            r"Original solution average: ([\d.]+)/7 \(grades: \[([^\]]*)\]\)\s*\n\s*Enhanced solution average: ([\d.]+)/7 \(grades: \[([^\]]*)\]\)",
            log)
        used = re.search(r"✓ Using (ORIGINAL|ENHANCED) solution", log)
        rows.append({
            "id": int(pid.split("-")[-1]),
            "points": r["points"],
            "internal_perfect_3of3": perfect,
            "post_enh_original": [int(x) for x in comp.group(2).split(",")] if comp else None,
            "post_enh_enhanced": [int(x) for x in comp.group(4).split(",")] if comp else None,
            "post_enh_used": used.group(1) if used else None,
            "duration_s": round(meta["duration_seconds"]),
            "api_calls": sum(calls.values()),
            "calls_by_role": dict(calls),
            "prompt_tokens": tok["Prompt tokens"],
            "output_tokens": tok["Output tokens"],
            "thinking_tokens": tok["Thinking tokens"],
            "cached_tokens": tok["Cached tokens"],
            "usage_blocks": log.count("Token Usage:"),
        })
    out = {
        "source": "princeton-pli/momus-imo-solver @ 83aab24, release_results/proofbench_momus_final_001_030",
        "config": "momus_exp_gemini3_flash_depth3_config.yaml (모든 역할 gemini-3-flash)",
        "autograder": "ProofAutoGrader, gemini-2.5-pro-native, temperature 0.1",
        "summary_in_repo": {"pass_ge6": summ["pass_count_ge_6"], "avg_points": summ["avg_points"]},
        "problems": rows,
    }
    (ROOT / "analysis" / "release_run_extract.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print("ok", len(rows), sum(r["points"] for r in rows))


if __name__ == "__main__":
    main()
