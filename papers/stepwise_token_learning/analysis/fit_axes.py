"""미리보기 10,000토큰(원본 100만 토큰의 부분 표본)을 직접 짠 적합기로 맞추고 캐시한다.
usage: python fit_axes.py <step_axis_1m|d_axis_1m|m_axis_1m|synthetic_mano_uniform_validation_10k> [epochs]"""
import sys, os, numpy as np, pandas as pd, torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from tokfit import fit_sigmoids
torch.set_num_threads(1)
name = sys.argv[1]; epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 8000
ax = pd.read_parquet(f"{ROOT}/data/previews/axes.parquet").set_index("asset")
x = np.array(ax.loc[name, "axis_values"], dtype=np.float64)
d = pd.read_parquet(f"{ROOT}/data/previews/{name}.parquet")
Y = np.stack(d["loss"].values).astype(np.float64)
f = fit_sigmoids(x, Y, epochs=epochs, lr=0.02, tau_lo=0.0, tau_hi=1.0)
os.makedirs(f"{ROOT}/.scratch", exist_ok=True)
np.savez(f"{ROOT}/.scratch/fit_{name}_{epochs}.npz", x=x, **f)
print(name, epochs, "median r2", np.median(f["r2"]))
