"""paper/paper.txt의 부록 표(B.4 평가 표, C-F 하이퍼파라미터 표)에서 최종 C4 손실을 읽어 results/losses.json으로 저장."""
import re, json, sys, pathlib
root = pathlib.Path(__file__).resolve().parent.parent
txt = (root / "paper" / "paper.txt").read_text().splitlines()
num = r"-?\d+\.\d+"
# B.4: Evaluation Performance tables
evals = {}
i = 0
while i < len(txt):
    m = re.search(r"Table (\d+): Evaluation Performance for (.+?), Model Size = (\w+)", txt[i])
    if m:
        opt, size = m.group(2).strip(), m.group(3)
        data = loss = None
        for j in range(i + 1, i + 20):
            if re.search(r"DATA SIZE", txt[j]):
                data = re.findall(r"\d+B", txt[j])
            if "FINAL C4 LOSS" in txt[j]:
                loss = [float(x) for x in re.findall(num, txt[j])]
                break
        evals[f"{opt}|{size}"] = {"table": int(m.group(1)), "data": data, "loss": loss}
    i += 1
# C-F: first row of each sweep table (best config) + min over all rows
sweeps = {}
cur = None
for line in txt:
    m = re.search(r"Table (\d+): Hyperparameter ablation for (\S+) on (\S+) on (\d+)x Chinchilla", line)
    if m:
        cur = (m.group(2), m.group(3), int(m.group(4)))
        sweeps[cur] = {"table": int(m.group(1)), "rows": []}
        continue
    if cur:
        mm = re.search(rf"({num})\s+(\d+)\s*$", line)
        if mm and not line.strip().startswith("Table"):
            sweeps[cur]["rows"].append((float(mm.group(1)), int(mm.group(2))))
out_s = {}
for (o, s, r), v in sweeps.items():
    rows = v["rows"]
    first = next((l for l, k in rows if k == 0), None)
    ok = [l for l, k in rows if l < 5]  # 발산한 런(>5)은 제외
    out_s[f"{o}|{s}|{r}x"] = {"table": v["table"], "first_row": first, "min_ok": min(ok) if ok else None, "n_rows": len(rows)}
(root / "analysis").mkdir(exist_ok=True)
json.dump({"evals": evals, "sweeps": out_s}, open(root / "analysis" / "parsed_tables.json", "w"), indent=1)
print(len(evals), "eval tables;", len(out_s), "sweep tables")
for k, v in evals.items(): print(k, v["data"], v["loss"])
