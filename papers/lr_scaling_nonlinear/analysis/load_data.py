"""공개 LR-Transfer-Trajectory의 adamw_wsd 표를 (N, D, log2 eta) -> val_loss 배열로 읽는다.

CSV 머리글은 15칸이지만 데이터 행은 16칸이라 pandas가 첫 칸(step)을 색인으로 잡는다.
그래서 csv 모듈로 위치를 직접 읽는다. 0=step, 1=phase, 2=train_loss, 3=val_loss.
"""
import csv, os, sys
import numpy as np

csv.field_size_limit(sys.maxsize)
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "hf")
DIMS = [256, 512, 768, 1024, 1536, 2048]
PARAMS = {256: 22e6, 512: 64e6, 768: 124e6, 1024: 203e6, 1536: 417e6, 2048: 707e6}
TOK_PER_STEP_NOMINAL = 5e5  # 논문의 D 표기(5B-100B, 2.5B 간격)는 step x 0.5M과 맞는다


def load(opt="adamw_wsd"):
    """반환: {dim: {k: (steps, val)}}, k = -log2 eta"""
    out = {}
    d = os.path.join(DATA, opt)
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(".csv"):
            continue
        dim, k = fn[:-4].split("_")
        steps, vals = [], []
        with open(os.path.join(d, fn), newline="") as f:
            r = csv.reader(f)
            next(r)
            for row in r:
                if len(row) < 4:  # 512_7.csv 끝에 빈 줄이 하나 있다
                    continue
                steps.append(int(row[0])); vals.append(float(row[3]))
        out.setdefault(int(dim), {})[int(k)] = (np.array(steps), np.array(vals))
    return out


def grid(opt="adamw_wsd"):
    """L[dim] = (steps, ks, V) with V[i_step, i_k] (NaN = 결측)"""
    raw = load(opt)
    res = {}
    for dim, runs in raw.items():
        ks = sorted(runs)
        steps = np.array(sorted(set().union(*[set(runs[k][0].tolist()) for k in ks])))
        V = np.full((len(steps), len(ks)), np.nan)
        for j, k in enumerate(ks):
            s, v = runs[k]
            V[np.searchsorted(steps, s), j] = v
        res[dim] = (steps, np.array(ks), V)
    return res

if __name__ == "__main__":
    g = grid()
    for dim, (s, ks, V) in g.items():
        print(dim, PARAMS[dim], len(s), s[0], s[-1], ks.tolist(), np.isnan(V).sum())
