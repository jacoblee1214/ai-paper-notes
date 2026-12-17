"""논문 부록 표 A13-A21(벤치마크별 리더보드)을 paper/paper.txt에서 읽어 hal_tables.json으로 저장한다.
표의 한 줄 = 척도 이름, 모델(출시월), 정확도 %, 비용 USD, Pareto 표시."""
import json, re, sys, pathlib
root = pathlib.Path(__file__).resolve().parent.parent
txt = (root / "paper" / "paper.txt").read_text().splitlines()
txt = [re.sub(r"\s{2,}", "  ", l.strip()) for l in txt]
tables = {"A13": "AssistantBench", "A14": "CORE-Bench Hard", "A15": "GAIA", "A16": "Online Mind2Web",
          "A17": "SciCode", "A18": "ScienceAgentBench", "A19": "SWE-bench Verified Mini",
          "A20": "TAU-bench Airline", "A21": "USACO"}
# 표 시작 줄: "Table A13: ... Leaderboard" (본문 첫 등장), 끝: 다음 "Figure A" 줄 또는 다음 표
starts = {}
for i, l in enumerate(txt):
    m = re.match(r"Table (A1[3-9]|A2[01]): .*Leaderboard", l)
    if m: starts[m.group(1)] = i
row = re.compile(r"^(?P<scaf>.+?)\s{2}(?P<model>.+?\([A-Z][a-z]+ 20\d\d\))\s{2}(?P<acc>[\d.]+)%\s{2}\$(?P<cost>[\d,.]+)(?:\s{2}(?P<par>Yes))?$")
out = {}
for key, name in tables.items():
    i = starts[key] + 1
    rows = []
    while i < len(txt) and not txt[i].startswith("Figure A"):
        l = txt[i]
        m = row.match(l)
        if m:
            rows.append(dict(scaffold=m["scaf"], model=m["model"], acc=float(m["acc"]),
                             cost=float(m["cost"].replace(",", "")), pareto_paper=bool(m["par"])))
        elif re.search(r"\d+\.\d+%", l) and "Leaderboard" not in l:
            print("UNPARSED", key, repr(l), file=sys.stderr)
        i += 1
    out[name] = rows
json.dump(out, open(root / "analysis" / "hal_tables.json", "w"), ensure_ascii=False, indent=1)
for n, r in out.items(): print(n, len(r))
