"""공개 결과 파일(문항 x 10시드 정오 표)로 논문 5.1절·부록 F의 표본 절감을 다시 계산한다.

입력: repo/outputs/{mmlu,gsm8k,human_eval}/{llama,mistral,qwen}/results.csv (저자 공개, 모델 호출 없음)
출력: benchmarks_results.json

핵심 양:
  V_row  = 행(문항 x 시드) 단위 점수차 d = R_a - R_b 의 분산 (논문의 행 부표본 절차가 재는 것)
  W      = 문항 안(시드 간) 분산의 문항 평균 (같은 문항 집합을 고정했을 때 처치가 줄이는 몫)
  B      = 문항 간 분산 E[d|q]의 분산 (결합이 줄이지 못하는 몫)
  절감 r = 1 - Var_coupled / Var_independent   (같은 오차에 필요한 표본의 감소 비율)
신뢰구간은 문항 단위 군집 부트스트랩(결합·독립 같은 문항을 함께 재추출).
"""
import json, sys, itertools, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "repo" / "outputs"
K = 10
NBOOT = 400
rng = np.random.default_rng(20261207)


def load(ds, fam, sub=""):
    df = pd.read_csv(OUT / ds / fam / sub / "results.csv")
    subj = df["Subject"].to_numpy() if "Subject" in df.columns else None
    models = [c for c in df.columns if c not in ("Noise", "Subject")]
    res = {}
    for noise in ("Coupled", "Independent"):
        sub = df[df["Noise"] == noise]
        X = sub[models].astype(str).apply(lambda c: c.map({"True": 1, "False": 0})).to_numpy(dtype=np.int8)
        assert X.shape[0] % K == 0
        res[noise] = X.reshape(-1, K, len(models))  # (문항, 시드, 모델)
        if subj is not None:
            s = sub["Subject"].to_numpy().reshape(-1, K)
            assert (s == s[:, :1]).all()
            res["subj"] = s[:, 0]
    return models, res


def pair_stats(X, a, b):
    """문항별 충분통계 (s1=sum d, s2=sum d^2, ca=sum Ra, cb=sum Rb, cab=sum Ra*Rb)"""
    A = X[:, :, a].astype(np.float64)
    Bm = X[:, :, b].astype(np.float64)
    d = A - Bm
    return np.stack([d.sum(1), (d ** 2).sum(1), A.sum(1), Bm.sum(1), (A * Bm).sum(1)], axis=1)  # (nq,5)


def summarize(S):
    """S: (nq,5) 합계로부터 평균차, V_row, W, B, 시드 간 상관 rho_w."""
    nq = S.shape[0]
    N = nq * K
    s1, s2 = S[:, 0], S[:, 1]
    mean = s1.sum() / N
    v_row = s2.sum() / N - mean ** 2
    w_q = (s2 - s1 ** 2 / K) / (K - 1)
    W = w_q.mean()
    m_q = s1 / K
    B = max(m_q.var(ddof=1) - W / K, 0.0)
    # 문항 안 상관: 문항별 cov(Ra,Rb) 평균 / sqrt(평균 var)
    ca, cb, cab = S[:, 2], S[:, 3], S[:, 4]
    cov_q = (cab - ca * cb / K) / (K - 1)
    # var(Ra|q), var(Rb|q): 이항 0/1 이므로 sum R = sum R^2
    va_q = (ca - ca ** 2 / K) / (K - 1)
    vb_q = (cb - cb ** 2 / K) / (K - 1)
    rho_w = cov_q.mean() / np.sqrt(va_q.mean() * vb_q.mean()) if va_q.mean() * vb_q.mean() > 0 else np.nan
    cov_u = cab.sum() / N - (ca.sum() / N) * (cb.sum() / N)  # 문항을 가로질러 센 무조건 공분산(명제 1 우변의 Cov)
    return dict(mean=mean, v_row=v_row, W=W, B=B, rho_w=rho_w, cov_w=cov_q.mean(), cov_u=cov_u)


def reductions(sc, si):
    out = {}
    out["r_row"] = 1 - sc["v_row"] / si["v_row"] if si["v_row"] > 0 else np.nan
    # 명제 1을 문항 무작위 설정 그대로 읽은 절감: 2 Cov_무조건 / Var_독립
    out["r_prop1_literal"] = 2 * sc["cov_u"] / si["v_row"] if si["v_row"] > 0 else np.nan
    out["r_within"] = 1 - sc["W"] / si["W"] if si["W"] > 0 else np.nan
    Bc = 0.5 * (sc["B"] + si["B"])  # 두 설계에서 E[d|q]는 같으므로 합쳐 추정
    for k in (1, 10):
        vc, vi = Bc + sc["W"] / k, Bc + si["W"] / k
        out[f"r_k{k}"] = 1 - vc / vi if vi > 0 else np.nan
    return out


def boot_cis(Sc, Si, nboot=NBOOT):
    """문항 군집 부트스트랩으로 r_row, r_within, r_k10, 평균차(결합-독립)의 95% 구간."""
    nq = Sc.shape[0]
    vals = {k: [] for k in ("r_row", "r_within", "r_k10", "dmean", "rho_w")}
    for _ in range(nboot):
        idx = rng.integers(0, nq, nq)
        a, b = summarize(Sc[idx]), summarize(Si[idx])
        r = reductions(a, b)
        for k in ("r_row", "r_within", "r_k10"):
            vals[k].append(r[k])
        vals["dmean"].append(a["mean"] - b["mean"])
        vals["rho_w"].append(a["rho_w"])
    ci = {}
    for k, v in vals.items():
        v = np.array(v, dtype=float)
        ci[k] = [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
    ci["dmean_se"] = float(np.nanstd(vals["dmean"], ddof=1))
    return ci


def run_dataset(ds, fam, subject=None, nboot=NBOOT, sub=""):
    models, res = load(ds, fam, sub)
    Xc, Xi = res["Coupled"], res["Independent"]
    if subject is not None:
        mask = res["subj"] == subject
        Xc, Xi = Xc[mask], Xi[mask]
    rows = []
    for a, b in itertools.combinations(range(len(models)), 2):
        Sc, Si = pair_stats(Xc, a, b), pair_stats(Xi, a, b)
        sc, si = summarize(Sc), summarize(Si)
        r = reductions(sc, si)
        row = dict(dataset=ds, family=fam, setting=sub or "T0.7", subject=subject or "all", a=models[a], b=models[b], nq=int(Xc.shape[0]),
                   acc_a_c=float(Xc[:, :, a].mean()), acc_b_c=float(Xc[:, :, b].mean()),
                   mean_c=sc["mean"], mean_i=si["mean"], vrow_c=sc["v_row"], vrow_i=si["v_row"],
                   W_c=sc["W"], W_i=si["W"], B_c=sc["B"], B_i=si["B"], rho_w_c=sc["rho_w"], rho_w_i=si["rho_w"], **r)
        if nboot:
            ci = boot_cis(Sc, Si, nboot)
            row["ci"] = ci
            row["z_mean"] = (sc["mean"] - si["mean"]) / ci["dmean_se"] if ci["dmean_se"] > 0 else None
        rows.append(row)
    return rows


def marginals(ds, fam, nboot=300):
    """모델별 정확도: 결합 팔 대 독립 팔(같은 문항, 군집 부트스트랩). 결합은 주변 분포를 바꾸지 않아야 한다."""
    models, res = load(ds, fam)
    Xc, Xi = res["Coupled"].astype(float), res["Independent"].astype(float)
    nq = Xc.shape[0]
    mc, mi = Xc.mean(1), Xi.mean(1)  # (nq, 모델)
    rows = []
    boots = np.empty((nboot, len(models)))
    for t in range(nboot):
        idx = rng.integers(0, nq, nq)
        boots[t] = mc[idx].mean(0) - mi[idx].mean(0)
    se = boots.std(0, ddof=1)
    for j, m in enumerate(models):
        d = mc[:, j].mean() - mi[:, j].mean()
        rows.append(dict(dataset=ds, family=fam, model=m, acc_c=float(mc[:, j].mean()), acc_i=float(mi[:, j].mean()), diff=float(d), z=float(d / se[j])))
    return rows


if __name__ == "__main__":
    t0 = time.time()
    results = []
    for ds in ("mmlu", "gsm8k", "human_eval"):
        for fam in ("llama", "mistral", "qwen"):
            results += run_dataset(ds, fam)
            print(ds, fam, f"{time.time()-t0:.0f}s", flush=True)
    # 논문 그림 2·부록 F.1의 5개 영역(llama)
    areas = ["college_computer_science", "college_chemistry", "professional_law", "professional_accounting", "professional_medicine"]
    area_rows = []
    for ar in areas:
        area_rows += run_dataset("mmlu", "llama", subject=ar, nboot=200)
        print(ar, f"{time.time()-t0:.0f}s", flush=True)
    # 57개 영역 전부에서 절감의 분포(구간 없음): 최대값은 선택 효과를 포함하므로 "최대 75%" 해석에 쓴다
    subj_rows = []
    _, resl = load("mmlu", "llama")
    for sj in sorted(set(resl["subj"])):
        for r in run_dataset("mmlu", "llama", subject=sj, nboot=0):
            subj_rows.append(dict(subject=sj, a=r["a"], b=r["b"], nq=r["nq"], r_row=r["r_row"], r_within=r["r_within"], rho_w=r["rho_w_c"]))
    # 부록 F.1의 다른 샘플링 설정(온도 0.5, 0.9, 온도 0.7 + top-p 0.9), llama MMLU 전체
    temp_rows = []
    for sub in ("temperature_top_p/temperature_0.5", "temperature_top_p/temperature_0.9", "temperature_top_p/temperature_0.7_p_0.9"):
        temp_rows += run_dataset("mmlu", "llama", nboot=200, sub=sub)
        print(sub, f"{time.time()-t0:.0f}s", flush=True)
    marg = []
    for ds in ("mmlu", "gsm8k", "human_eval"):
        for fam in ("llama", "mistral", "qwen"):
            marg += marginals(ds, fam)
    (ROOT / "analysis" / "benchmarks_results.json").write_text(
        json.dumps(dict(full=results, areas=area_rows, subjects=subj_rows, temperature=temp_rows, marginals=marg), ensure_ascii=False, indent=1, default=float))
    print("done", f"{time.time()-t0:.0f}s")
