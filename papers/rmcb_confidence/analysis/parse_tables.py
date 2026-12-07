"""paper.txt(pdftotext -raw) 의 표 32-37(LRM x 데이터셋 x 방법, 7지표)을 JSON으로 전사한다.
사용: python3 -I parse_tables.py <raw.txt> <out.json>"""
import re, sys, json

raw = open(sys.argv[1], encoding="utf-8").read().split("\n")
LRMS = {32: "Phi-4-mini-flash", 33: "Qwen3-8B", 34: "Qwen3-14B",
        35: "Magistral-Small", 36: "QwQ-32B", 37: "EXAONE-Deep-32B"}
DS = ["BBH", "FinQA", "LegalBench", "MATH", "MedMCQA", "MMLU-Pro"]
num = r"(\d\.\d{3})"
row = re.compile(r"^(?:(%s) )?([A-Za-z()\-0-9]+) %s$" % ("|".join(DS), " ".join([num] * 7)))
out, cur_t, cur_d = {}, None, None
for ln in raw:
    m = re.search(r"Table (\d+): Performance metrics for", ln)
    if m:
        t = int(m.group(1))
        cur_t = LRMS.get(t)
        cur_d = None
        continue
    if re.search(r"Table 38:", ln):
        cur_t = None
    if cur_t is None:
        continue
    m = row.match(ln.strip())
    if m:
        if m.group(1):
            cur_d = m.group(1)
        meth = m.group(2)
        v = [float(x) for x in m.groups()[2:]]
        out.setdefault(cur_t, {}).setdefault(cur_d, {})[meth] = dict(
            zip(["ECE", "Brier", "Acc", "F1", "Spec", "AUCPR", "AUROC"], v))
json.dump(out, open(sys.argv[2], "w"), indent=1)
for l, d in out.items():
    print(l, {k: len(v) for k, v in d.items()})
