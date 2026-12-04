"""논문 부록 A·B의 적합을 저자 공개 손실 표(datablations 저장소 utils/parametric_fit.ipynb)로 다시 한다.

입력(gitignore된 data/): parametric_fit.ipynb, chinchilla_{1e19,1e20,6e20,1e21}_c4.csv
 - 182개 실행의 (파라미터 수, 총 토큰, 고유 토큰, 최종 C4 검증 손실)은 노트북의 "outliers removed" 셀에 있다.
 - 노트북은 신뢰할 수 없는 입력이므로 실행하지 않고, 손실 딕셔너리 줄만 정규식으로 읽는다.
출력: analysis/runs_182.csv, analysis/refit_dc_results.json
실행(저장소 루트): OMP_NUM_THREADS=1 tools/memguard.sh 1024 .venv/bin/python -I data_constrained/analysis/refit_dc.py
"""
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))   # python -I는 스크립트 폴더를 경로에 넣지 않는다
import dc_law as dc  # noqa: E402
RNG = np.random.default_rng(0)

PARAMS_MAP = {"7m": 7.098752e6, "14m": 1.41e7, "20m": 19.703712e6, "25m": 35.5e6, "44m": 4.4e7, "83m": 8.27e7,
              "146m": 1.465e8, "196m": 201.236224e6, "220m": 2.205e8, "221m": 2.205e8, "280m": 2.81e8,
              "421m": 4.212e8, "574m": 573.7e6, "619m": 6.187e8, "1b1": 1.0963e9, "1b5": 1.5173e9,
              "2b2": 2.160013824e9, "2b8": 2.81e9, "3b8": 3.581186048e9, "3b9": 3.89971072e9,
              "4b2": 4.2465e9, "8b7": 8.67e9}
TOKENS_MAP = {"100m": 0.1, "200m": 0.2, "400m": 0.4, "800m": 0.8, "1b25": 1.25, "1b5": 1.5, "1b9": 1.9,
              "2b7": 2.7, "2b8": 2.8, "3b9": 3.9, "5b9": 5.9, "7b5": 7.5, "13b": 13, "14b": 14, "20b": 20,
              "174b": 174, "178b": 178}


def _tok(s):
    return (TOKENS_MAP[s] if s in TOKENS_MAP else float(s.replace("b", ".").strip("."))) * 1e9


def parse_name(name):
    """노트북과 같은 규칙: <파라미터><총토큰><고유토큰>. 예 '8b7178b25b' = 8.67B, 178B, 25B."""
    i = 2
    while name[:i] not in PARAMS_MAP:
        i += 1
    p = PARAMS_MAP[name[:i]]
    j = -4 if (name[-1] in "bm") or (name[-2] not in "bm") else -3
    ut = name[j:]
    while ut.count("b") > 1 or ut.count("m") > 1:
        j += 1
        ut = name[j:]
    return p, _tok(name[i:j]), _tok(ut)


def load_runs(nb_path):
    nb = json.loads(Path(nb_path).read_text())
    cell = next(''.join(c["source"]) for c in nb["cells"]
                if c["cell_type"] == "code" and "NAMES_TO_VAL_LOSSES" in ''.join(c["source"])
                and "ADDED LATERON" in ''.join(c["source"]) and "#\"2b84b4b\"" in ''.join(c["source"]))
    cell = cell.split("TOKENS_MAP")[0]        # 손실 딕셔너리까지만
    rows = []
    for line in cell.split("\n"):
        m = re.match(r'\s*"([0-9a-z]+)":\s*([0-9.]+E[+-][0-9]+|0)\s*,', line)   # 주석 처리된 줄은 건너뜀
        if not m:
            continue
        name, v = m.group(1), float(m.group(2))
        if v == 0 or name.endswith("dedup"):
            continue
        try:
            p, t, u = parse_name(name)
        except Exception:
            raise SystemExit("이름 해석 실패: " + name)
        rows.append((name, p, t, u, v))
    return rows


def load_chinchilla(data_dir):
    pts = []
    for c in ("1e19", "1e20", "6e20", "1e21"):
        with open(Path(data_dir) / f"chinchilla_{c}_c4.csv") as f:
            for r in csv.DictReader(f):
                n = float(r["x"]) * 1e9
                pts.append((n, float(c) / 6 / n, float(r[" y"])))
    return np.array(pts)


def huber(r, delta=1e-3):
    a = np.abs(r)
    return np.where(a <= delta, 0.5 * r * r, delta * (a - 0.5 * delta))


def fit_chinchilla(pts, starts=None):
    """부록 B 식 19: 로그 공간 Huber(delta=1e-3), alpha=beta 묶음. 파라미터 (a, b, e, alpha)."""
    N, D, L = pts[:, 0], pts[:, 1], pts[:, 2]

    def f(q):
        a, b, e, al = q
        lse = np.logaddexp(np.logaddexp(a - al * np.log(N), b - al * np.log(D)), e)
        return huber(lse - np.log(L)).sum()

    best = (np.inf, None)
    grid = starts if starts is not None else [(a, b, e, al) for a in np.linspace(0, 25, 5) for b in np.linspace(0, 25, 5)
                                              for e in np.linspace(-1, 1, 4) for al in np.linspace(0.1, 2, 4)]
    for s in grid:
        r = minimize(f, s, method="L-BFGS-B")
        if r.fun < best[0]:
            best = (r.fun, r.x)
    return best


def r2(y, p):
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def make_inputs(rows, c):
    p = np.array([r[1] for r in rows]); t = np.array([r[2] for r in rows]); u = np.array([r[3] for r in rows])
    y = np.array([r[4] for r in rows])
    return p, t, u, y


def pred_fn(c):
    A, B, E, al, be, G = dc.chinchilla_consts(c)

    def f(p, t, u, rd, rn, mode="full"):
        return dc.loss(p, t, u, c, rd_star=rd, rn_star=rn)
    return f


def fit_rstar(p, t, u, y, c, mode="full", starts=None):
    """고정된 (a,b,e,alpha,beta)에서 R*_D, R*_N을 적합(식 16, 부록 A). mode: full | only_D | only_N."""
    logy = np.log(y)
    A, B, E, al, be, G = dc.chinchilla_consts(c)
    UN = np.minimum(p, dc.n_opt_from_d(u, c)); RN = np.maximum(p / UN - 1, 0); RD = np.maximum(t / u - 1, 0)

    def pred(rd, rn):
        Ne = dc.effective(UN, RN, rn) if mode != "only_D" else p
        De = dc.effective(u, RD, rd) if mode != "only_N" else t
        return E + A / Ne ** al + B / De ** be

    def f(q):
        rd, rn = np.exp(q[0]), np.exp(q[1])        # 양수 제약
        lse = np.log(pred(rd, rn))
        return huber(lse - logy).sum()

    best = (np.inf, None)
    grid = starts if starts is not None else [(np.log(rd), np.log(rn)) for rd in (1, 4, 8, 12, 16, 20) for rn in (1, 4, 8, 12, 16, 20)]
    for s in grid:
        r = minimize(f, s, method="L-BFGS-B", bounds=[(-5, 9), (-5, 9)])
        if r.fun < best[0]:
            best = (r.fun, np.exp(r.x))
    rd, rn = best[1]
    return best[0], rd, rn, pred(rd, rn)


def fit_delta(p, t, u, y, c):
    """식 10(등비급수)을 D와 N 양쪽에 직접 적합. delta_D, delta_N 두 개."""
    A, B, E, al, be, G = dc.chinchilla_consts(c)
    UN = np.minimum(p, dc.n_opt_from_d(u, c)); RN = np.maximum(p / UN - 1, 0); RD = np.maximum(t / u - 1, 0)
    logy = np.log(y)

    def pred(dd, dn):
        return E + A / dc.geometric_exact(UN, RN, dn) ** al + B / dc.geometric_exact(u, RD, dd) ** be

    def f(q):
        return huber(np.log(pred(*np.clip(q, 1e-4, 0.999))) - logy).sum()

    best = (np.inf, None)
    for s in [(0.01, 0.3), (0.05, 0.1), (0.1, 0.5), (0.3, 0.3)]:
        r = minimize(f, s, method="L-BFGS-B", bounds=[(1e-4, 0.999)] * 2)
        if r.fun < best[0]:
            best = (r.fun, r.x)
    return best[0], best[1], pred(*best[1])


def main():
    rows = load_runs(ROOT / "data" / "parametric_fit.ipynb")
    p, t, u, y = make_inputs(rows, dc.COEF)
    with open(ROOT / "analysis" / "runs_182.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["name", "params", "total_tokens", "unique_tokens", "val_loss"])
        for r in rows:
            w.writerow(r)
    out = {"n_runs": len(rows)}
    assert all(u <= t + 1)

    # 1) 부록 B 재적합 (54점)
    pts = load_chinchilla(ROOT / "data")
    out["chinchilla_points"] = len(pts)
    fl, q = fit_chinchilla(pts)
    out["chinchilla_refit"] = dict(loss=float(fl), a=q[0], b=q[1], e=q[2], alpha=q[3])
    out["chinchilla_paper"] = {k: dc.COEF[k] for k in ("a", "b", "e", "alpha")}
    c = dict(dc.COEF)

    # 2) 표 1: 논문 계수 고정, R* 적합과 R^2
    c = dict(dc.COEF)
    fl_full, rd, rn, pr = fit_rstar(p, t, u, y, c)
    out["table1"] = {"eq14": dict(RD=rd, RN=rn, fit_loss=fl_full, R2=r2(y, pr), paper=dict(RD=15.3878, RN=5.3097, loss=0.0158, R2=0.7722))}
    A, B, E, al, be, G = dc.chinchilla_consts(c)
    nodecay = E + A / p ** al + B / t ** be
    out["table1"]["no_decay"] = dict(R2=r2(y, nodecay), paper_R2=0.4452)
    fl_d, rd_d, _, pr_d = fit_rstar(p, t, u, y, c, "only_D")
    out["table1"]["only_D"] = dict(RD=rd_d, fit_loss=fl_d, R2=r2(y, pr_d), paper=dict(RD=2.9157, loss=0.0169, R2=0.7354))
    fl_n, _, rn_n, pr_n = fit_rstar(p, t, u, y, c, "only_N")
    out["table1"]["only_N"] = dict(RN=rn_n, fit_loss=fl_n, R2=r2(y, pr_n), paper=dict(RN=713.0, loss=0.0241, R2=0.4488))
    fl_g, dl, pr_g = fit_delta(p, t, u, y, c)
    out["table1"]["eq10"] = dict(delta_D=dl[0], delta_N=dl[1], fit_loss=fl_g, R2=r2(y, pr_g),
                                 paper=dict(delta_D=0.0104, delta_N=0.3676, loss=0.0155, R2=0.7988))
    # 논문 계수로 직접 평가(노트북 R^2 0.7722 대조)
    pr_paper = dc.loss(p, t, u, c)
    out["table1"]["eq14_paper_params_R2"] = r2(y, pr_paper)

    # 3) 잔차: 오차 크기와 구간별 편향
    res = pr - y
    RD = np.maximum(t / u - 1, 0)
    out["residual"] = dict(rmse=float(np.sqrt((res ** 2).mean())), mae=float(np.abs(res).mean()),
                           mean_bias=float(res.mean()), rel_mae_pct=float(100 * np.mean(np.abs(res) / y)))
    bins = [(0, 0.5), (0.5, 3.5), (3.5, 9), (9, 30), (30, 100), (100, 2000)]
    out["residual_by_epochs"] = [dict(epochs_lo=lo + 1, epochs_hi=hi + 1, n=int(((RD >= lo) & (RD < hi)).sum()),
                                      bias=float(res[(RD >= lo) & (RD < hi)].mean()) if ((RD >= lo) & (RD < hi)).any() else None,
                                      mae=float(np.abs(res[(RD >= lo) & (RD < hi)]).mean()) if ((RD >= lo) & (RD < hi)).any() else None)
                                 for lo, hi in bins]
    big = p > 2e9
    out["residual_big_models_gt2b"] = dict(n=int(big.sum()), mae=float(np.abs(res[big]).mean()), bias=float(res[big].mean()))

    # 4) 부트스트랩: (a) 실행 단위 (b) (모델 크기, 고유 토큰) 묶음 단위 (c) 부록 B 54점도 같이 재표본
    B_ = 300
    def boot(kind):
        out_rd, out_rn = [], []
        cfg = {}
        for i, r in enumerate(rows):
            cfg.setdefault((r[1], r[3]), []).append(i)
        keys = list(cfg)
        for _ in range(B_):
            if kind == "cluster":
                ks = RNG.integers(0, len(keys), len(keys))
                idx = np.concatenate([cfg[keys[k]] for k in ks])
            else:
                idx = RNG.integers(0, len(rows), len(rows))
            cc = dict(c)
            if kind == "full":
                pi = RNG.integers(0, len(pts), len(pts))
                _, qq = fit_chinchilla(pts[pi], starts=[(c["a"], c["b"], c["e"], c["alpha"]), (6, 7, 0.5, 0.3)])
                cc.update(a=qq[0], b=qq[1], e=qq[2], alpha=qq[3], beta=qq[3])
            _, rd_, rn_, _ = fit_rstar(p[idx], t[idx], u[idx], y[idx], cc, starts=[(np.log(15), np.log(5)), (np.log(5), np.log(2)), (np.log(30), np.log(10))])
            out_rd.append(rd_); out_rn.append(rn_)
        f = lambda a: dict(p2_5=float(np.percentile(a, 2.5)), p50=float(np.percentile(a, 50)), p97_5=float(np.percentile(a, 97.5)))
        return dict(RD=f(out_rd), RN=f(out_rn), frac_RD_gt_100=float(np.mean(np.array(out_rd) > 100)),
                    samples_RD=[round(float(v), 3) for v in out_rd], samples_RN=[round(float(v), 3) for v in out_rn])
    out["bootstrap"] = {"B": B_, "run": boot("run"), "cluster_by_N_U": boot("cluster"), "run_plus_chinchilla_points": boot("full")}

    # 5) 프로파일: R*_D 고정 후 R*_N만 다시 맞춘 손실
    prof = []
    for rd_fix in (2, 4, 6, 8, 10, 12, 15.39, 20, 30, 50, 100, 300):
        best = np.inf
        for rn0 in (1, 5, 15):
            r = minimize(lambda q: huber(np.log(dc.loss(p, t, u, c, rd_star=rd_fix, rn_star=np.exp(q[0]))) - np.log(y)).sum(),
                         [np.log(rn0)], method="L-BFGS-B", bounds=[(-5, 9)])
            best = min(best, r.fun)
        prof.append(dict(RD=rd_fix, fit_loss=float(best)))
    out["profile_RD"] = prof

    # 6) 홀드아웃: 데이터 예산별 / 모델 크기별로 빼고 다시 적합해 빠진 쪽을 예측
    groups = {
        "U<=0.4B (작은 고유 데이터)": u <= 0.41e9,
        "U=1.5B": np.isclose(u, 1.5e9),
        "U>=4B (대규모 IsoFLOP 계열)": u >= 3.9e9,
        "params>2B": p > 2e9,
    }
    ho = {}
    for k, m in groups.items():
        tr = ~m
        _, rd_, rn_, _ = fit_rstar(p[tr], t[tr], u[tr], y[tr], c)
        prh = dc.loss(p[m], t[m], u[m], c, rd_star=rd_, rn_star=rn_)
        pri = dc.loss(p[m], t[m], u[m], c, rd_star=rd, rn_star=rn)
        ho[k] = dict(n_test=int(m.sum()), RD_fit=float(rd_), RN_fit=float(rn_),
                     mae_holdout=float(np.abs(prh - y[m]).mean()), mae_in_sample=float(np.abs(pri - y[m]).mean()),
                     bias_holdout=float((prh - y[m]).mean()))
    out["holdout"] = ho

    # 7) 대규모 IsoFLOP 계열만으로 적합했을 때 R*_D
    m = u >= 3.9e9
    _, rd_l, rn_l, pr_l = fit_rstar(p[m], t[m], u[m], y[m], c)
    out["fit_large_series_only"] = dict(n=int(m.sum()), RD=float(rd_l), RN=float(rn_l), mae=float(np.abs(pr_l - y[m]).mean()))
    m2 = u <= 1.6e9
    _, rd_s, rn_s, pr_s = fit_rstar(p[m2], t[m2], u[m2], y[m2], c)
    out["fit_small_budgets_only"] = dict(n=int(m2.sum()), RD=float(rd_s), RN=float(rn_s), mae=float(np.abs(pr_s - y[m2]).mean()))

    Path(ROOT / "analysis" / "refit_dc_results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
    print(json.dumps(out, indent=1, ensure_ascii=False, default=float)[:6000])


if __name__ == "__main__":
    main()
