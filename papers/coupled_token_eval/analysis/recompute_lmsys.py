"""논문 5.2절·그림 3·부록 F.3의 쌍대 비교(승률)를 공개 판정 파일로 다시 계산한다.

입력: repo/outputs/LMSYS/{llama,mistral,qwen}/{coupled,independent}_comparisons.csv (GPT-4o 판정, 저자 공개)
출력: lmsys_results.json
 - 평균 승률(논문 그림 3b)과 순위 재현
 - 점추정 오차: 논문 표기 +-0.002 대 질문 단위 군집 부트스트랩(질문 500개, 질문당 시드 10개가 묶임)
 - 결합 대 독립 승률 차이의 검정(질문 군집 부트스트랩), 쌍(15개) Holm 보정
 - 승률 = P(이김). 동점이 늘면 승률이 내려가므로, 이김-짐 순차이(net)와 동점률을 함께 낸다
 - 순위 뒤집힘이 표본 오차 안인가: 부트스트랩에서 순위 분포
"""
import json, itertools
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
rng = np.random.default_rng(11)
NB = 1000


def load(fam, kind):
    """저자 노트북(swap_order)처럼 모델 쌍의 A/B 순서를 한쪽으로 모은다(판정 위치 편향은 두 순서에 섞여 있음)."""
    df = pd.read_csv(ROOT / f"repo/outputs/LMSYS/{fam}/{kind}_comparisons.csv")
    swap = df["model_a"] > df["model_b"]
    a, b = df.loc[swap, "model_a"].copy(), df.loc[swap, "model_b"].copy()
    df.loc[swap, "model_a"], df.loc[swap, "model_b"] = b, a
    w = df.loc[swap, "winner"]
    df.loc[swap, "winner"] = w.map({"A": "B", "B": "A", "Tie": "Tie"})
    return df


def build(df, models, qids):
    """질문 x 모델쌍별 (이김a, 이김b, 동점, 비교수) 충분통계. 반환: dict[pair] -> (nq,4) 배열"""
    out = {}
    qidx = {q: i for i, q in enumerate(qids)}
    for (ma, mb), g in df.groupby(["model_a", "model_b"]):
        arr = np.zeros((len(qids), 4))
        qi = g["qid"].map(qidx).to_numpy()
        np.add.at(arr[:, 0], qi, (g["winner"] == "A").to_numpy())
        np.add.at(arr[:, 1], qi, (g["winner"] == "B").to_numpy())
        np.add.at(arr[:, 2], qi, (g["winner"] == "Tie").to_numpy())
        np.add.at(arr[:, 3], qi, 1)
        out[(ma, mb)] = arr
    return out


def model_scores(stats, models, idx):
    """질문 인덱스 idx(재추출 가능)로 모델별 승률, 패율, 동점률. 논문 그림 3b처럼 모델이 낀 모든 비교 행의 평균
    (행 평균: 이김 횟수 합 / 비교 횟수 합)이다."""
    win = {m: 0.0 for m in models}; loss = {m: 0.0 for m in models}; tie = {m: 0.0 for m in models}; cnt = {m: 0.0 for m in models}
    for (ma, mb), arr in stats.items():
        s = arr[idx].sum(0)
        win[ma] += s[0]; loss[ma] += s[1]; tie[ma] += s[2]; cnt[ma] += s[3]
        win[mb] += s[1]; loss[mb] += s[0]; tie[mb] += s[2]; cnt[mb] += s[3]
    return {m: (win[m] / cnt[m], loss[m] / cnt[m], tie[m] / cnt[m]) for m in models}


def ranks(vals):
    order = sorted(vals, key=lambda m: -vals[m])
    return {m: order.index(m) + 1 for m in vals}


def holm(ps):
    ps = np.asarray(ps)
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0
    for i, j in enumerate(order):
        run = max(run, (m - i) * ps[j])
        adj[j] = min(run, 1.0)
    return adj


def run(fam):
    dc, di = load(fam, "coupled"), load(fam, "independent")
    models = sorted(set(dc.model_a) | set(dc.model_b))
    qids = np.array(sorted(set(dc.qid) | set(di.qid)))
    sc, si = build(dc, models, qids), build(di, models, qids)
    nq = len(qids)
    full = np.arange(nq)
    pc, pi_ = model_scores(sc, models, full), model_scores(si, models, full)
    # 부트스트랩
    boots = {"c": [], "i": []}
    for _ in range(NB):
        idx = rng.integers(0, nq, nq)
        boots["c"].append(model_scores(sc, models, idx))
        boots["i"].append(model_scores(si, models, idx))
    def naive(df):
        """저자 노트북 sample_avg와 같은 식: Var = sum_(i가 낀 행)(w - a_i)^2 / n^2 (n = 전체 행 수), 대조로 / n_i^2"""
        out = {}
        n = len(df)
        for m in models:
            rows = df[(df.model_a == m) | (df.model_b == m)]
            w = np.where(rows.model_a == m, rows.winner == "A", rows.winner == "B").astype(float)
            a = w.mean()
            ss = ((w - a) ** 2).sum()
            out[m] = dict(n_i=int(len(rows)), a=float(a), half_paper=float(1.96 * np.sqrt(ss / n ** 2)), half_iid=float(1.96 * np.sqrt(ss / len(rows) ** 2)))
        return out
    res = dict(naive_c=naive(dc), naive_i=naive(di), family=fam, models=models, nq=nq, n_comparisons_c=int(len(dc)), n_comparisons_i=int(len(di)))
    rows = []
    for m in models:
        wc = np.array([b[m][0] for b in boots["c"]]); wi = np.array([b[m][0] for b in boots["i"]])
        nc = np.array([b[m][0] - b[m][1] for b in boots["c"]]); ni = np.array([b[m][0] - b[m][1] for b in boots["i"]])
        tc = np.array([b[m][2] for b in boots["c"]]); ti = np.array([b[m][2] for b in boots["i"]])
        diff = wc - wi
        p = 2 * min((diff <= 0).mean(), (diff >= 0).mean())
        rows.append(dict(model=m,
                         win_c=pc[m][0], win_i=pi_[m][0], se_c=float(wc.std(ddof=1)), se_i=float(wi.std(ddof=1)),
                         ci_c=[float(np.percentile(wc, 2.5)), float(np.percentile(wc, 97.5))],
                         ci_i=[float(np.percentile(wi, 2.5)), float(np.percentile(wi, 97.5))],
                         net_c=pc[m][0] - pc[m][1], net_i=pi_[m][0] - pi_[m][1],
                         net_c_ci=[float(np.percentile(nc, 2.5)), float(np.percentile(nc, 97.5))],
                         net_i_ci=[float(np.percentile(ni, 2.5)), float(np.percentile(ni, 97.5))],
                         tie_c=pc[m][2], tie_i=pi_[m][2],
                         diff=float(pc[m][0] - pi_[m][0]), diff_ci=[float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))], p_boot=float(max(p, 1 / NB))))
    res["models_table"] = rows
    # 순위
    for key, f in (("win", lambda t: t[0]), ("net", lambda t: t[0] - t[1])):
        for tag, base, bs in (("c", pc, boots["c"]), ("i", pi_, boots["i"])):
            r0 = ranks({m: f(base[m]) for m in models})
            rb = np.array([[ranks({m: f(b[m]) for m in models})[mm] for mm in models] for b in bs])
            res[f"rank_{key}_{tag}"] = {m: dict(rank=r0[m], p_top=float((rb[:, j] == 1).mean()), rank_p5=float(np.percentile(rb[:, j], 5)), rank_p95=float(np.percentile(rb[:, j], 95))) for j, m in enumerate(models)}
    # 상위 두 모델의 승률 차이(독립: 통계적으로 구별되지 않는가)
    def top2(tag):
        order = sorted(models, key=lambda m: -(pc[m][0] if tag == "c" else pi_[m][0]))
        a, b = order[0], order[1]
        bs = boots[tag]
        d = np.array([x[a][0] - x[b][0] for x in bs])
        base = pc if tag == "c" else pi_
        return dict(a=a, b=b, diff=float(base[a][0] - base[b][0]), ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], p=float(max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1 / NB)))
    res["top2_c"], res["top2_i"] = top2("c"), top2("i")
    # 모델 쌍의 승률 격차가 설계에 따라 달라지는가 (순위가 뒤집히는 쌍과 그 격차 차이의 검정)
    gap_rows = []
    for m1, m2 in itertools.combinations(models, 2):
        gc0 = pc[m1][0] - pc[m2][0]
        gi0 = pi_[m1][0] - pi_[m2][0]
        dd = np.array([(bc[m1][0] - bc[m2][0]) - (bi[m1][0] - bi[m2][0]) for bc, bi in zip(boots["c"], boots["i"])])
        p = float(max(2 * min((dd <= 0).mean(), (dd >= 0).mean()), 1 / NB))
        gap_rows.append(dict(m1=m1, m2=m2, gap_c=float(gc0), gap_i=float(gi0), diff=float(gc0 - gi0),
                             diff_ci=[float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))], p=p, sign_flip=bool(gc0 * gi0 < 0)))
    adj2 = holm([r["p"] for r in gap_rows])
    for r, a_ in zip(gap_rows, adj2):
        r["p_holm"] = float(a_)
    res["gap_diff"] = gap_rows
    # 쌍별 승률: 결합 대 독립 (그림 3a, 부록 F.3)
    pair_rows = []
    for (ma, mb), arr_c in sc.items():
        arr_i = si[(ma, mb)]
        def wr(arr, idx):
            s = arr[idx].sum(0)
            return s[0] / s[3], s[1] / s[3], s[2] / s[3]
        c0, i0 = wr(arr_c, full), wr(arr_i, full)
        d_win, d_tie = [], []
        for _ in range(NB):
            idx = rng.integers(0, nq, nq)
            cw, ct = wr(arr_c, idx), wr(arr_i, idx)
            d_win.append(cw[0] - ct[0]); d_tie.append(cw[2] - ct[2])
        d_win, d_tie = np.array(d_win), np.array(d_tie)
        p = float(max(2 * min((d_win <= 0).mean(), (d_win >= 0).mean()), 1 / NB))
        pair_rows.append(dict(a=ma, b=mb, win_a_c=c0[0], win_a_i=i0[0], win_b_c=c0[1], win_b_i=i0[1], tie_c=c0[2], tie_i=i0[2],
                              d_win_a=c0[0] - i0[0], d_win_a_ci=[float(np.percentile(d_win, 2.5)), float(np.percentile(d_win, 97.5))], p=p,
                              d_tie=c0[2] - i0[2], d_tie_ci=[float(np.percentile(d_tie, 2.5)), float(np.percentile(d_tie, 97.5))],
                              net_a_c=c0[0] - c0[1], net_a_i=i0[0] - i0[1]))
    adj = holm([r["p"] for r in pair_rows])
    for r, a_ in zip(pair_rows, adj):
        r["p_holm"] = float(a_)
    res["pairs"] = pair_rows
    return res


if __name__ == "__main__":
    out = {}
    for fam in ("llama", "mistral", "qwen"):
        out[fam] = run(fam)
        print(fam, "done", flush=True)
    (ROOT / "analysis" / "lmsys_results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
