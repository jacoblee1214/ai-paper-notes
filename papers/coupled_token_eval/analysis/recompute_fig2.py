"""논문 그림 2c(MMLU college computer science, 1B 대 3B)의 "40% 적은 표본" 절차를 다시 계산하고,
그 절차(`get_max_gain`)가 참 절감이 0일 때도 얼마를 내는지 영 가정 시뮬레이션으로 잰다.

절차는 저자 코드 repo/src/utils.py 의 error_vs_samples / get_max_gain 과 같다.
 - 풀 = 영역 내 문항 x 10시드 행의 점수차 d = R_1B - R_3B (결합 1,000행, 독립 1,000행)
 - n = 20, 40, ..., 980 에 대해 풀에서 비복원 추출한 n행의 평균과 풀 평균의 차이의 절댓값을 1,000번 재서 평균
 - 결합·독립 곡선에서 오차가 5% 이내로 같은 (n_c, n_i) 쌍 중 (n_i - n_c) / n_i 가 최대인 것이 "이득"
(pandas의 groupby.sample(random_state=i)는 같은 i에서 같은 순열의 앞 n개를 쓰므로, 순열 하나의 누적평균과 같다.)
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
K = 10
STEP = 20
REPS = 1000
rng = np.random.default_rng(7)


def curves(d_pool, reps=REPS, rng=rng):
    """d_pool: (N,) 풀. n=STEP..N-STEP 에서 평균 절대오차 곡선."""
    N = len(d_pool)
    mu = d_pool.mean()
    perm = np.argsort(rng.random((reps, N)), axis=1)
    cm = np.cumsum(d_pool[perm], axis=1) / np.arange(1, N + 1)
    ns = np.arange(STEP, N, STEP)
    err = np.abs(cm[:, ns - 1] - mu).mean(0)
    return ns, err


def max_gain(ns, err_c, err_i, threshold=0.05):
    best = (0.0, 0, 0, 100.0)
    for nc, ec in zip(ns, err_c):
        if nc == STEP:
            continue
        for ni, ei in zip(ns, err_i):
            if abs(ec - ei) / min(ec, ei) <= threshold:
                ratio = (ni - nc) / ni
                if best[0] < ratio:
                    best = (ratio, int(nc), int(ni), float((ec + ei) / 2))
    return best


def load_area(fam, subject, a, b):
    df = pd.read_csv(ROOT / "repo/outputs/mmlu" / fam / "results.csv")
    df = df[df["Subject"] == subject]
    out = {}
    for noise in ("Coupled", "Independent"):
        s = df[df["Noise"] == noise]
        A = s[a].astype(str).map({"True": 1, "False": 0}).to_numpy()
        B = s[b].astype(str).map({"True": 1, "False": 0}).to_numpy()
        out[noise] = (A, B)
    return out


if __name__ == "__main__":
    res = {}
    # 1) 그림 2c 재현: llama, college_computer_science, 3B 대 1B
    a, b = "Llama-3.2-3B-Instruct", "Llama-3.2-1B-Instruct"
    arms = load_area("llama", "college_computer_science", a, b)
    dc = (arms["Coupled"][0] - arms["Coupled"][1]).astype(float)
    di = (arms["Independent"][0] - arms["Independent"][1]).astype(float)
    ns, ec = curves(dc)
    _, ei = curves(di)
    g = max_gain(ns, ec, ei, 0.05)
    res["fig2c"] = dict(gain=g[0], n_c=g[1], n_i=g[2], err=g[3], pool=len(dc),
                        var_c=float(dc.var()), var_i=float(di.var()), r_row=float(1 - dc.var() / di.var()),
                        mean_c=float(dc.mean()), mean_i=float(di.mean()))
    print("fig2c", res["fig2c"])
    # 같은 데이터로 재추출 잡음: 풀을 고정하고 곡선만 5번 다시 뽑아 이득의 퍼짐을 본다
    gs = []
    for s in range(8):
        r2 = np.random.default_rng(100 + s)
        _, e1 = curves(dc, rng=r2)
        _, e2 = curves(di, rng=r2)
        gs.append(max_gain(ns, e1, e2, 0.05)[0])
    res["fig2c_resample_gain"] = gs
    print("resample gains", np.round(gs, 3))

    # 2) 영 가정: 두 팔 모두 독립 생성(참 절감 0). 문항별 확률은 독립 팔 관측 빈도(시드 10개)에서 추정
    pi_a = arms["Independent"][0].reshape(-1, K).mean(1)
    pi_b = arms["Independent"][1].reshape(-1, K).mean(1)
    gains = {0.05: [], 0.005: []}
    nrep = 60
    for t in range(nrep):
        r3 = np.random.default_rng(1000 + t)

        def draw():
            Ra = (r3.random((len(pi_a), K)) < pi_a[:, None]).astype(float).ravel()
            Rb = (r3.random((len(pi_b), K)) < pi_b[:, None]).astype(float).ravel()
            return Ra - Rb
        d1, d2 = draw(), draw()
        ns2, e1 = curves(d1, rng=r3)
        _, e2 = curves(d2, rng=r3)
        for th in gains:
            gains[th].append(max_gain(ns2, e1, e2, th)[0])
    # 3) 부록 G.2·F.2의 "쌍의 몇 %에서 10% 이상 절감" 서술: 풀 크기와 임곗값 0.01(노트북 기본값)에서 영 가정 이득의 분포
    def null_pool(nq, reps_, pa, pb, th=0.01, seed0=5000):
        out = []
        for t in range(reps_):
            r4 = np.random.default_rng(seed0 + t)
            def dr():
                Ra = (r4.random((nq, K)) < pa[:, None]).astype(float).ravel()
                Rb = (r4.random((nq, K)) < pb[:, None]).astype(float).ravel()
                return Ra - Rb
            d1, d2 = dr(), dr()
            n_, e1 = curves(d1, reps=REPS, rng=r4)
            _, e2 = curves(d2, reps=REPS, rng=r4)
            out.append(max_gain(n_, e1, e2, th)[0])
        return out
    # HumanEval 규모(164문항 x 10): 문항별 확률은 Qwen2.5-3B와 7B의 독립 팔 관측 빈도
    he = pd.read_csv(ROOT / "repo/outputs/human_eval/qwen/results.csv")
    hei = he[he["Noise"] == "Independent"]
    pa = hei["Qwen2.5-3B-Instruct"].astype(float).to_numpy().reshape(-1, K).mean(1)
    pb = hei["Qwen2.5-7B-Instruct"].astype(float).to_numpy().reshape(-1, K).mean(1)
    g_he = null_pool(len(pa), 40, pa, pb)
    gs = pd.read_csv(ROOT / "repo/outputs/gsm8k/qwen/results.csv")
    gsi = gs[gs["Noise"] == "Independent"]
    qa = gsi["Qwen2.5-3B-Instruct"].astype(float).to_numpy().reshape(-1, K).mean(1)
    qb = gsi["Qwen2.5-7B-Instruct"].astype(float).to_numpy().reshape(-1, K).mean(1)
    g_gs = null_pool(len(qa), 12, qa, qb)
    res["null_pool"] = {"human_eval_164x10": dict(n=len(g_he), mean=float(np.mean(g_he)), p50=float(np.median(g_he)), p95=float(np.percentile(g_he, 95)), frac_ge_0_10=float(np.mean(np.array(g_he) >= 0.10))),
                        "gsm8k_1319x10": dict(n=len(g_gs), mean=float(np.mean(g_gs)), p50=float(np.median(g_gs)), p95=float(np.percentile(g_gs, 95)), frac_ge_0_10=float(np.mean(np.array(g_gs) >= 0.10)))}
    print("null pool", res["null_pool"])
    res["null_gain"] = {str(th): dict(mean=float(np.mean(v)), p50=float(np.median(v)), p95=float(np.percentile(v, 95)),
                                       max=float(np.max(v)), n=len(v)) for th, v in gains.items()}
    print("null gain", res["null_gain"])
    (ROOT / "analysis" / "fig2_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
