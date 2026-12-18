"""SWE-Bench+ 공개 자료(Zenodo)의 각 문항에 연결된 이슈의 생성 시각을 GitHub API로 모은다.
사용: python3 -I analysis/fetch_issue_dates.py <시작> <끝>   (문항 인덱스 구간, 결과는 data/issue_dates.json에 누적)
이슈 번호 하나당 `gh api repos/<repo>/issues/<n>` 한 번. 순차 실행, 이미 받은 번호는 건너뛴다.
"""
import json, subprocess, sys, os, time

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
src = json.load(open(os.path.join(DATA, "swe_bench_plus_data.json")))
out_path = os.path.join(DATA, "issue_dates.json")
out = json.load(open(out_path)) if os.path.exists(out_path) else {}
lo, hi = int(sys.argv[1]), int(sys.argv[2])
t0 = time.time()
for x in src[lo:hi]:
    for n in x["issue_numbers"]:
        key = f'{x["repo"]}#{n}'
        if key in out:
            continue
        r = subprocess.run(["gh", "api", f'repos/{x["repo"]}/issues/{n}',
                            "-q", "[.created_at, (.pull_request != null), .state]"],
                           capture_output=True, text=True)
        if r.returncode == 0:
            out[key] = json.loads(r.stdout)
        else:
            out[key] = ["ERR", r.stderr.strip()[:120]]
    if time.time() - t0 > 100:
        break
json.dump(out, open(out_path, "w"))
print(len(out), "keys,", round(time.time() - t0), "s")
