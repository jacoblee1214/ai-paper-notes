"""Language models scale reliably with over-training (arXiv:2403.08540) 재계산용 라이브러리.
학습·추론·표본 추출 없음. 저자 저장소(github.com/mlfoundations/scaling, MIT)의 exp_data를 ../data/에 받아 쓴다.
식 (4): L(C,M) = E + (a M^eta + b M^-eta) C^-eta,  식 (5): Err(L) = eps - k exp(-gamma L).
저자 코드의 적합 절차(초기값 격자 + curve_fit)를 같은 구조로 다시 쓴다.
"""
import glob
import json
import os
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
warnings.filterwarnings("ignore")

SUBSET17 = ["bigbench_operators", "pubmed_qa_labeled", "hellaswag_zeroshot", "boolq", "arc_easy", "coqa",
            "bigbench_dyck_languages", "lambada_openai", "bigbench_novel_concepts", "winograd",
            "bigbench_cs_algorithms", "commonsense_qa", "bigbench_qa_wikidata", "hellaswag", "copa", "squad", "piqa"]
FIT_MODELS = ["d=96_l=8_h=4", "d=512_l=8_h=4", "d=576_l=24_h=8", "d=1024_l=24_h=8"]
NAME_N = {"d=96_l=8_h=4": 0.011, "d=512_l=8_h=4": 0.079, "d=576_l=24_h=8": 0.154, "d=1024_l=24_h=8": 0.411,
          "open_lm_1b": 1.4, "open_lm_7b": 6.9}


def load_meta():
    m = pd.read_csv(os.path.join(DATA, "eval_metadata.csv"))
    return m.set_index("Eval Task")


def load_all():
    """모델 104개: N, D, M, 손실(C4 eval 등), 과제별 오차. 행 하나가 모델 하나."""
    rows = []
    for fp in sorted(glob.glob(os.path.join(DATA, "models", "*.json"))):
        d = json.load(open(fp))
        h = d["hyperparameters"]
        r = {"name": d["name"], "dataset": d["dataset_name"], "model": h["model"].split("/")[-1].split(".")[0],
             "N": h["params"], "D": h["tokens"], "cc_mult": h["chinchilla_multiplier"], "seed": h.get("seed"),
             "bs": h["global_bs"], "lr": h["lr"], "warmup": h["warmup"]}
        r["M"] = r["D"] / r["N"]
        r["tok_mult"] = h["chinchilla_multiplier"] * 20
        r["C"] = 6 * r["N"] * r["D"]
        for res in d["results"]:
            suf = res["val_data"][0].split("/")[-2]
            if "de-en" in suf:
                suf = res["val_data"][0].split("/")[-1].split(".")[0]
            r["loss_" + suf] = res["loss"]
            r["lo_seq_" + suf] = res["loss_sequences_lower_95"]
            r["hi_seq_" + suf] = res["loss_sequences_upper_95"]
            r["lo_tok_" + suf] = res["loss_tokens_lower_95"]
            r["hi_tok_" + suf] = res["loss_tokens_upper_95"]
        ev = json.load(open(os.path.join(DATA, "evals", f"evaluation_{os.path.basename(fp)[:-5]}_heavy.json")))
        for k, v in ev["eval_metrics"]["icl"].items():
            r["acc_" + k] = v
        rows.append(r)
    df = pd.DataFrame(rows)
    return df


def tasks46(df):
    return [c[4:] for c in df.columns if c.startswith("acc_")]


def avg_err(df, tasks):
    return 1.0 - df[["acc_" + t for t in tasks]].mean(axis=1)


# ---------------------------------------------------------------- 식 (4), (5)
def powlaw_ours(x, alpha, beta, bb, E):
    """저자 powlaw_ours (laws.py). bb<0. 이 식은 N, M 로 쓴 식 (4)의 다른 매개변수화이다."""
    N, M = x
    return alpha * np.power(N, bb) + beta * np.power(6, bb / 2) * np.power(M * N, bb) + E


def eq4_CM(C, M, a, b, eta, E):
    """논문 식 (4): E + (a M^eta + b M^-eta) C^-eta."""
    return E + (a * M ** eta + b * M ** (-eta)) * C ** (-eta)


def fit_eq4_authors(N, M, y):
    """저자의 초기값 격자(4*4*2*4=128) + curve_fit, 잔차 RMS(자유도 n-2)가 가장 작은 해."""
    best, ret, allsol = np.inf, None, []
    for a0 in [1e2, 3e2, 1e3, 3e3]:
        for b0 in [1e2, 3e2, 1e3, 3e3]:
            for c0 in [-1e-1, -3e-1]:
                for e0 in [0.0, 1.0, 2.0, 10.0]:
                    try:
                        p, _ = curve_fit(powlaw_ours, np.array([N, M]), y, p0=[a0, b0, c0, e0], maxfev=10000)
                    except Exception:
                        continue
                    res = y - powlaw_ours(np.array([N, M]), *p)
                    s = (np.sum(res ** 2) / (res.size - 2)) ** 0.5
                    allsol.append((s, p))
                    if s < best:
                        best, ret = s, p
    return ret, allsol


def eq5(L, k, gamma, eps):
    return eps - k * np.exp(-gamma * L)


def fit_eq5(L, err):
    p, cov = curve_fit(lambda t, a, b, E: E - a * np.exp(-b * t), L, err, maxfev=10000)
    return p, cov  # (k, gamma, eps)


def to_paper_params(p):
    """저자식 (alpha, beta, bb, E) -> 논문 식 (4)의 (a, b, eta, E).
    저자식은 alpha N^bb + beta 6^(bb/2) (M N)^bb (bb = -2 eta). 식 (3)의 A, B로 풀면
    A = alpha, B = beta 6^(-eta), 그리고 a = A 6^eta, b = B 6^eta = beta."""
    alpha, beta, bb, E = p
    eta = -bb / 2
    return {"a": alpha * 6 ** eta, "b": beta, "eta": eta, "E": E}


def selected_points(df, ds, with_1b_for_err=False):
    """Table 1: 손실 적합 5점(0.011/0.079/0.154/0.411B의 M=20 + 0.011B M=320), 오차 적합 6점(+1.4B M=20)."""
    d = df[df.dataset == ds]
    m20 = d[(d.tok_mult == 20) & d.model.isin(FIT_MODELS)]
    m320 = d[(d.tok_mult == 320) & (d.model == "d=96_l=8_h=4")]
    loss_pts = pd.concat([m20, m320])
    b1 = d[(d.model == "open_lm_1b") & (d.tok_mult == 20)]
    err_pts = pd.concat([loss_pts, b1])
    return loss_pts.sort_values("C"), err_pts.sort_values("C")


def rel(pred, gt):
    return np.abs(pred - gt) / gt


def numjac(f, p):
    """중앙 차분 야코비안 (행: 관측, 열: 매개변수)."""
    p = np.asarray(p, float)
    cols = []
    for i in range(len(p)):
        h = max(abs(p[i]), 1e-8) * 1e-6
        e = np.zeros_like(p)
        e[i] = h
        cols.append((np.asarray(f(p + e)) - np.asarray(f(p - e))) / (2 * h))
    return np.array(cols).T
