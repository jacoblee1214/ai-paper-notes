"""논문 텍스트(pdftotext -layout)에서 표 H.1, C.1, D.1을 읽어 JSON으로 저장한다.

실행: python3 -I extract_tables.py ../paper/paper.txt ../data/tables.json
표 값은 논문의 숫자를 그대로 옮긴 것이라 data/(gitignore)에 둔다. 다시 만들려면 논문 PDF를 받아
pdftotext -layout paper.pdf paper.txt 를 먼저 실행한다.
"""
import json
import re
import sys

SIZES = ["Small", "Med", "Large", "XL", "2.7B", "6.7B", "13B", "175B"]
SETTINGS = ["zero", "one", "few"]
NUM = re.compile(r"^-?\d+(\.\d+)?$")


def parse_h1(lines):
    rows = []
    pat = re.compile(r"^\s*(.+?)\s+(acc|ppl|f1a|f1|em|BLEU-mb|BLEU-sb|average)\s+(dev|test|n/a)\s+(.*)$")
    start = next(i for i, l in enumerate(lines) if "Results on All Tasks for All Model Sizes" in l)
    end = next(i for i, l in enumerate(lines) if "Table H.1: Scores for every task" in l)
    for l in lines[start:end]:
        m = pat.match(l)
        if not m:
            continue
        name, metric, split, rest = m.groups()
        toks = rest.split()
        if not all(NUM.match(t) for t in toks):
            continue
        nums = [float(t) for t in toks]
        sota = K = test_server = None
        if name == "SuperGLUE":
            sota, vals, test_server = nums[0], nums[1:25], nums[25]
        elif len(nums) == 25:
            K, vals = int(nums[0]), nums[1:25]
        elif len(nums) == 26:
            sota, K, vals = nums[0], int(nums[1]), nums[2:26]
        elif len(nums) == 27:
            sota, K, vals, test_server = nums[0], int(nums[1]), nums[2:26], nums[26]
        else:
            raise ValueError(l)
        assert len(vals) == 24, l
        r = dict(name=name, metric=metric, split=split, sota=sota, K=K, test_server_175B=test_server)
        for i, s in enumerate(SETTINGS):
            r[s] = dict(zip(SIZES, vals[8 * i:8 * i + 8]))
        rows.append(r)
    return rows


def pct(t):
    return float(t.rstrip("%"))


def parse_c1(lines):
    rows = []
    start = next(i for i, l in enumerate(lines) if l.strip().startswith("Quac") and "dev" in l and "f1" in l)
    end = next(i for i, l in enumerate(lines) if "Table C.1: Overlap statistics" in l)
    for l in lines[start:end]:
        t = l.split()
        if len(t) < 12:
            continue
        try:
            rel, clean_pct = pct(t[-1]), pct(t[-2])
        except ValueError:
            continue
        clean_n, clean_acc, dirty_n = int(t[-3]), float(t[-4]), int(t[-5])
        dirty_acc = None if t[-6] == "-" else float(t[-6])
        total_n, total_acc, N = int(t[-7]), float(t[-8]), int(t[-9])
        metric, split = t[-10], t[-11]
        name = " ".join(t[:-11])
        rows.append(dict(name=name, split=split, metric=metric, N=N, total_acc=total_acc, total_n=total_n,
                         dirty_acc=dirty_acc, dirty_n=dirty_n, clean_acc=clean_acc, clean_n=clean_n,
                         clean_pct=clean_pct, rel_diff_pct=rel))
    return rows


def parse_d1(lines):
    rows = []
    start = next(i for i, l in enumerate(lines) if "Total train" in l)
    end = next(i for i, l in enumerate(lines) if "Table D.1: Starting from" in l)
    for l in lines[start:end]:
        t = l.split()
        k = next((i for i, x in enumerate(t) if re.match(r"^\d\.\d\dE\+\d\d$", x)), None)
        if k is None or len(t) - k != 8:
            continue
        v = [float(x.replace(",", "")) for x in t[k:]]
        rows.append(dict(model=" ".join(t[:k]), pf_days=v[0], flops=v[1], params_M=v[2], tokens_B=v[3],
                         flops_per_param_token=v[4], bwd_mult=v[5], fwd_per_active=v[6], frac_active=v[7]))
    return rows


if __name__ == "__main__":
    lines = open(sys.argv[1], encoding="utf-8").read().splitlines()
    out = dict(h1=parse_h1(lines), c1=parse_c1(lines), d1=parse_d1(lines))
    json.dump(out, open(sys.argv[2], "w"), ensure_ascii=False, indent=1)
    print({k: len(v) for k, v in out.items()})
