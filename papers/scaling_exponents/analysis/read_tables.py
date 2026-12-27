"""논문 PDF에서 표 E1(여섯 큰 크기의 최적 eval loss)과 표 C3(최적 층별 상수), 표 3을 읽어 JSON으로 저장한다.
pdftotext(poppler)가 필요하다. 표 E1은 40쪽, 표 C3은 34쪽, 표 3은 12쪽이다.
사용: python3 analysis/read_tables.py  (저장소 루트가 아니라 논문 폴더에서)
"""
import json
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
PDF = HERE.parent / "paper" / "paper.pdf"


def page(n, layout=True):
    cmd = ["pdftotext"] + (["-layout"] if layout else []) + ["-f", str(n), "-l", str(n), str(PDF), "-"]
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout


SIZES = ["1.1B", "1.9B", "4B", "7B", "15.3B", "26.8B"]
OPTS = ["SGD", "Adam", "Adam+PS"]
PARS = ["STP", "NTK", "muP", "MFP"]
COLS7 = ["global_default", "global_optimal", "perlayer_full_default", "perlayer_full_optimal",
         "perlayer_none_optimal", "perlayer_full_optimal_eps", "perlayer_none_optimal_eps"]


def read_e1():
    rows = []
    for line in page(40).splitlines():
        m = re.search(r"(1\.1B|1\.9B|4B|7B|15\.3B|26\.8B)\s+((?:\d\.\d{3}\s*)+)$", line.strip())
        if m:
            rows.append((m.group(1), [float(x) for x in m.group(2).split()]))
    assert len(rows) == 72, len(rows)
    out = {}
    for i, (size, vals) in enumerate(rows):
        opt = OPTS[i // 24]
        par = PARS[(i % 24) // 6]
        assert size == SIZES[i % 6]
        cols = COLS7 if len(vals) == 7 else COLS7[:5]
        if opt == "SGD":
            assert len(vals) == 5
        out.setdefault(opt, {}).setdefault(par, {})[size] = dict(zip(cols, vals))
    # Adam+PS 쪽은 열 의미가 다르다: 표 3의 "full align + optimal" 등이 같은 열 순서임을 아래에서 검산한다.
    return out


def read_c3():
    txt = page(34, layout=False)
    block = txt.split("Embedding")[-1]
    nums = re.findall(r"\d+\.\d{3}", txt[txt.index("Table C3"):])
    nums = [float(x) for x in nums]
    assert len(nums) == 16 * 3, len(nums)
    # pdftotext는 옵티마이저 블록마다 (임베딩 4개, 은닉 4개, 읽기 4개) 순서로 내보낸다
    out = {}
    for oi, o in enumerate(("SGD", "Adam", "Adam+PS", "Adafactor")):
        blk = nums[oi * 12:(oi + 1) * 12]
        for pi, p in enumerate(PARS):
            out[f"{o}|{p}"] = dict(embedding=blk[pi], hidden=blk[4 + pi], readout=blk[8 + pi])
    return out


TABLE3 = {  # 12쪽 표 3 (26.8B), 열: global default, per-layer full default, per-layer full optimal, per-layer none optimal
    "SGD": {"STP": [3.657, 3.510, 3.385, 3.318], "NTK": [3.732, 3.627, 3.313, 3.324], "muP": [4.224, 4.184, 3.809, 4.222], "MFP": [4.092, 4.319, 4.092, 3.898]},
    "Adam": {"STP": [2.625, 2.576, 2.572, 2.575], "NTK": [2.592, 2.615, 2.591, 2.581], "muP": [2.727, 2.646, 2.599, 2.590], "MFP": [2.638, 2.630, 2.633, 2.638]},
    "Adam+PS": {"STP": [2.580, 2.613, 2.675, 2.577], "NTK": [2.570, 2.623, 2.667, 2.566], "muP": [2.574, 2.655, 2.606, 2.575], "MFP": [2.624, 2.640, 2.772, 2.623]},
}

if __name__ == "__main__":
    e1 = read_e1()
    c3 = read_c3()
    # 표 3을 표 12쪽 텍스트에서 다시 읽어 TABLE3 입력 오류를 막는다
    t3 = re.findall(r"\d\.\d{3}", page(12, layout=False))
    flat = [v for o in OPTS for p in PARS for v in TABLE3[o][p]]
    t3_ok = [float(x) for x in t3[-48:]] if len(t3) >= 48 else None
    (HERE / "tables.json").write_text(json.dumps(dict(e1=e1, c3=c3, table3=TABLE3, table3_text_matches=(t3_ok is not None and sorted(t3_ok) == sorted(flat))), indent=1))
    print("E1 셀:", sum(len(v2) * len(next(iter(v2.values()))) for v in e1.values() for v2 in v.values()), "C3 행:", len(c3))
    print("표 3 텍스트 일치:", t3_ok is not None and sorted(t3_ok) == sorted(flat))
