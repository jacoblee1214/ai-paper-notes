"""paper.txt(pdftotext -raw)의 표 27(훈련)·28(시험) 표본·정답·청크 통계를 JSON으로 전사한다.
사용: python3 -I parse_stats.py <raw.txt> <out.json>"""
import re, sys, json

raw = open(sys.argv[1], encoding="utf-8").read().split("\n")
LRM_KEYS = {"microsoft-Phi-4-mini-flash-reasoning": "Phi-4-mini-flash", "Qwen-Qwen3-8B": "Qwen3-8B",
            "Qwen-Qwen3-14B": "Qwen3-14B", "mistralai-Magistral-Small-2506": "Magistral-Small",
            "LGAI-EXAONE-EXAONE-Deep-32B": "EXAONE-Deep-32B", "Qwen-QwQ-32B": "QwQ-32B"}
n = r"([\d,]+)"
row = re.compile(r"^([A-Za-z0-9\-]+) %s %s \(\.(\d+)\) %s \(\.(\d+)\) ([\d.]+)±([\d.]+) %s %s \(\.(\d+)\) %s \(\.(\d+)\) %s \(\.(\d+)\)$"
                 % (n, n, n, n, n, n, n))
toi = lambda s: int(s.replace(",", ""))
out = {"train": {}, "test": {}}
cur_t, cur_l = None, None
for ln in raw:
    ln_s = ln.strip()
    m = re.search(r"Table (27|28): A breakdown", ln_s)
    if m:
        cur_t = "train" if m.group(1) == "27" else "test"
        cur_l = None
        continue
    if re.search(r"^B\.8 Example|^1701B\.8", ln_s):
        cur_t = None
    if cur_t is None:
        continue
    if ln_s in LRM_KEYS:
        cur_l = LRM_KEYS[ln_s]
        continue
    m = row.match(ln_s)
    if m and cur_l:
        g = m.groups()
        d = dict(S=toi(g[1]), correct=toi(g[2]), wrong=toi(g[4]), chunks_mean=float(g[6]), chunks_sd=float(g[7]),
                 chunks_total=toi(g[8]), chunk_correct=toi(g[9]), chunk_wrong=toi(g[11]), chunk_none=toi(g[13]))
        out[cur_t].setdefault(cur_l, {})[g[0]] = d
json.dump(out, open(sys.argv[2], "w"), indent=1)
for t in out:
    for l, ds in out[t].items():
        print(t, l, list(ds.keys()))
