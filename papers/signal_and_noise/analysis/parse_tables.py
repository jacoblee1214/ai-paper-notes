"""paper.txt 에서 표 1, 4, 5, 6, 17(그림 6 표) 을 읽어 paper_tables.json 으로 저장한다 (결정적 파싱, 계산 없음)."""
import re, json, sys, pathlib
root = pathlib.Path(__file__).resolve().parent.parent
lines = (root / "paper" / "paper.txt").read_text().splitlines()

def find(s, start=0):
    for i in range(start, len(lines)):
        if s in lines[i]:
            return i
    raise ValueError(s)

row = re.compile(r"^\s*([A-Za-z][A-Za-z0-9 +\-\.\*/]*?)\s{2,}((?:-?\d+(?:\.\d+)?\s*)+)$")

def parse_rows(a, b, ncol, left_only=False):
    out = {}
    for ln in lines[a:b]:
        m = row.match(ln.rstrip())
        if not m:
            continue
        name = m.group(1).strip().rstrip("*")
        nums = [float(x) for x in m.group(2).split()]
        if len(nums) == ncol and name not in out:
            out[name] = nums
    return out

# 표 5: 예측 오차 (BPB abs, BPB rel, primary abs, primary rel) x (Final, Avg.Train)
a = find("Table 5: Scaling law fit error"); b = find("Table 6: Decision accuracy")
t5 = parse_rows(a, b, 8)
# 표 6: 결정 정확도 (BPB 4열, primary 4열)
a = b; b = find("Figure 17: Bits-per-byte vs. primary metric")
t6 = parse_rows(a, b, 8)
# 그림 6/17 표: SNR primary,BPB, rel err primary,BPB, DA primary,BPB
a = find("Experiment Setting →", find("Figure 17: Bits-per-byte vs. primary metric"))
b = find("All 30-Task Avg.", a) + 1
t17 = parse_rows(a, b, 6)
# 표 4: SNR (signal/noise) x 4 규모
a = find("Table 4: Signal-to-noise ratio"); b = find("Additional Results") if False else find("C    Additional Results")
pat = re.compile(r"(\d+\.\d{2})(\d\.\d{3})/(\d\.\d{3})")
t4 = {}
for ln in lines[a:b]:
    ms = pat.findall(ln)
    if len(ms) == 4:
        name = re.match(r"^\s*(.*?)\s{2,}\d", ln).group(1).strip()
        t4[name] = [[float(x) for x in m] for m in ms]
# 표 1 오른쪽(예측 오차, primary abs 오차 final/avg train), 왼쪽(결정 정확도 4열)
a = find("Table 1: Evaluating an intervention"); b = find("Figure 5: When stopping")
t1L, t1R = {}, {}
rl = re.compile(r"^\s{4,}([A-Za-z][A-Za-z0-9 \.\-\*]*?)\s{2,}(\d+\.\d)\s+(\d+\.\d)\s+(\d+\.\d)\s+(\d+\.\d)\s{2,}([A-Za-z][A-Za-z0-9 \.\-\*]*?)\s{2,}(\d+\.\d+)\s+(\d+\.\d+)\s*$")
rl0 = re.compile(r"^\s{4,}([A-Za-z][A-Za-z0-9 \.\-\*]*?)\s{2,}(\d+\.\d)\s+(\d+\.\d)\s+(\d+\.\d)\s+(\d+\.\d)\s*$")
for ln in lines[a:b]:
    m = rl.match(ln)
    if m:
        t1L[m.group(1).strip().rstrip("*")] = [float(m.group(i)) for i in (2, 3, 4, 5)]
        t1R[m.group(6).strip()] = [float(m.group(7)), float(m.group(8))]
        continue
    m = rl0.match(ln)
    if m:
        t1L[m.group(1).strip().rstrip("*")] = [float(m.group(i)) for i in (2, 3, 4, 5)]
json.dump({"table1_left_DA_bpb": t1L, "table1_right_abs_err_primary": t1R,
           "table4_snr_signal_noise": t4, "table5": t5, "table6": t6, "table17": t17},
          open(root / "analysis" / "paper_tables.json", "w"), ensure_ascii=False, indent=1)
print({k: len(v) for k, v in dict(t1L=t1L, t1R=t1R, t4=t4, t5=t5, t6=t6, t17=t17).items()})
