"""paper/paper.txt에서 부록 표 12-14(ODinW 35개 데이터셋 AP)와 표 18(GLIP-T 대비)을 읽어 odinw_tables.json으로 저장한다.

pdftotext -layout 결과를 정규식으로 읽는다. 값은 논문 그대로이고 손으로 옮기지 않는다.
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
TXT = (HERE.parent / "paper" / "paper.txt").read_text()
lines = TXT.splitlines()


def block(start_pat, n_expected=35):
    """start_pat 뒤에 나오는 'Dataset AP ...' 머리 줄 이후 n_expected개 행을 읽는다."""
    idx = [i for i, l in enumerate(lines) if re.search(start_pat, l)]
    return idx


def read_ap_table(caption_pat):
    cap = [i for i, l in enumerate(lines) if re.match(caption_pat, l.strip())][0]
    # 캡션 위쪽으로 올라가 'Dataset  AP AP50' 머리 줄을 찾는다
    h = max(i for i in range(cap) if re.match(r"\s*Dataset\s+AP\s+AP50", lines[i]))
    rows = {}
    for l in lines[h + 1:cap]:
        m = re.match(r"\s*([A-Za-z0-9_\-]+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)", l)
        if m:
            rows[m.group(1)] = float(m.group(2))
    return rows


t12 = read_ap_table(r"Table 12:")
t13 = read_ap_table(r"Table 13:")
t14 = read_ap_table(r"Table 14:")

# 표 18: 데이터셋 이름이 길어 따로 읽는다 (GLIP-T, Grounding DINO T)
cap = [i for i, l in enumerate(lines) if re.match(r"Table 18:", l.strip())][0]
h = max(i for i in range(cap) if re.match(r"\s*Metric\s+GLIP-T", lines[i]))
t18 = {}
for l in lines[h + 1:cap]:
    m = re.match(r"\s*(\S+)(?:\s+Score)?\s+\(↑\)\s+(-?[\d.]+)\s+(-?[\d.]+)", l)
    if m:
        t18[m.group(1)] = (float(m.group(2)), float(m.group(3)))
assert len(t12) == len(t13) == len(t14) == 35, (len(t12), len(t13), len(t14))
avg_row = t18.pop("Average"), t18.pop("Median")
assert len(t18) == 35, len(t18)
out = {
    "table12_T_O365_GoldG": t12,
    "table13_T_O365_GoldG_Cap4M": t13,
    "table14_L_O365_OI_GoldG_Cap4M_COCO_RefC": t14,
    "table18_GLIPT_vs_GDINOT": {k: {"glip_t": a, "gdino_t": b} for k, (a, b) in t18.items()},
    "table18_reported_avg_median": {"glip_t": [avg_row[0][0], avg_row[1][0]], "gdino_t": [avg_row[0][1], avg_row[1][1]]},
}
(HERE / "odinw_tables.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
print("ok", {k: len(v) for k, v in out.items() if isinstance(v, dict)})
