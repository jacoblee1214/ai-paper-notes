"""공용 로더와 지표. 모두 공개 데이터(data/core.parquet, data/random_seeds.parquet)에서 읽는다."""
import pathlib, resource
import numpy as np, pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
COLS = ["task", "model", "model_type", "primary_score", "logits_per_byte_corr", "num_instances",
        "model_path", "step", "mix", "size", "flops", "model_params", "model_tokens"]

def load_core(types=None):
    df = pd.read_parquet(ROOT / "data" / "core.parquet", columns=COLS)
    if types:
        df = df[df.model_type.isin(types)]
    return df

def dd_array(dd, task, size, metric="primary_score", last=5):
    """DataDecide 한 과제·규모의 점수 배열 [mix, 마지막 last개 체크포인트] (step 오름차순)."""
    g = dd[(dd.task == task) & (dd["size"] == size)].sort_values(["mix", "step"])
    mixes = sorted(g.mix.unique())
    out = np.full((len(mixes), last), np.nan)
    for i, m in enumerate(mixes):
        v = g.loc[g.mix == m, metric].to_numpy()[-last:]
        out[i, last - len(v):] = v
    return mixes, out

def decision_acc(small, target):
    """repo의 decision_acc_fast와 같은 정의: 모든 쌍에서 (a>b) 부호 일치 비율 (동률은 '>' 거짓으로 처리)."""
    s = np.asarray(small); t = np.asarray(target)
    sd = s[:, None] > s[None, :]; td = t[:, None] > t[None, :]
    iu = np.triu_indices(len(s), 1)
    return float((sd == td)[iu].mean())

def rel_dispersion(x):
    x = np.asarray(x); return (x.max() - x.min()) / x.mean()

def rel_std(x, ddof=1):
    x = np.asarray(x); return x.std(ddof=ddof) / x.mean()

def snr_paper(final_scores, ckpt_matrix, ddof=1):
    """논문 식 (2): 신호 = 마지막 체크포인트 점수들의 상대 분산도, 잡음 = 모델별 마지막 n개 체크포인트의 표준편차 평균 / 평균 점수."""
    sig = rel_dispersion(final_scores)
    noise = np.mean(ckpt_matrix.std(axis=1, ddof=ddof)) / ckpt_matrix.mean()
    return sig, noise, sig / noise

def snr_repo_quick(ckpt_matrix):
    """repo snr/snr_simple.py compute_snr_small_scale 와 같은 계산: 신호 = 모델별 마지막 5개 평균들의 분산도,
    잡음 = 모든 모델의 체크포인트 점수를 한 줄로 펼친 표준편차(ddof=0) / 평균 (모델 간 차이가 섞임)."""
    means = ckpt_matrix.mean(axis=1)
    disp = np.max(np.abs(means[:, None] - means[None, :]))
    sig = disp / means.mean()
    flat = ckpt_matrix.flatten()
    noise = flat.std() / flat.mean()
    return sig, noise, sig / noise

def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6  # macOS: bytes

def pearson(x, y):
    return float(np.corrcoef(x, y)[0, 1])
