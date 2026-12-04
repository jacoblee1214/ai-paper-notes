"""BIG-bench 공개 점수 파일(BIG-G T=0, GPT, PaLM, Gopher)을 ../data/bigbench_scores/ 로 받는다(약 70 MB, 4,920개).

실행: python3 -I fetch_scores.py      (GitHub API로 파일 목록을 받고 raw.githubusercontent.com에서 하나씩 받는다. 수 분~수십 분)
이미 있는 파일은 건너뛴다. Wei의 목록은 별도: curl -L https://www.jasonwei.net/blog/emergence -o ../data/wei_137_blog.html
"""
import json
import os
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "data", "bigbench_scores")
API = "https://api.github.com/repos/google/BIG-bench/git/trees/main?recursive=1"
RAW = "https://raw.githubusercontent.com/google/BIG-bench/main/"


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "paper-notes"}), timeout=60) as r:
        return r.read()


def want(path):
    m = re.fullmatch(r"bigbench/benchmark_tasks/([^/]+)/results/(scores_[^/]+\\.json)", path)
    if not m:
        return None
    name = m.group(2)
    if name.startswith("scores_BIG-G_") and "T=0" not in name:
        return None
    if name.startswith("scores_BIG-G-sparse") or name.startswith("scores_T0"):
        return None
    return m.group(1), name


def fetch(item):
    path, (task, name) = item
    dst = os.path.join(OUT, task, name)
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    for _ in range(3):
        try:
            open(dst, "wb").write(get(RAW + path))
            return
        except Exception:
            pass
    print("실패", path)


tree = json.loads(get(API))["tree"]
items = [(t["path"], want(t["path"])) for t in tree if t["type"] == "blob"]
items = [i for i in items if i[1]]
print(len(items), "files")
with ThreadPoolExecutor(4) as ex:
    list(ex.map(fetch, items))
