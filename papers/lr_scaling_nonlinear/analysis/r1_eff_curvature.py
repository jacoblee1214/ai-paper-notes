"""R1 (2/2): 실측 η_eff로 η_eff* 곡률 a_eff를 다시 맞추고 식 14와 대조한다(64M, 은닉 512).

입력: `r1_eta_eff.py`가 만든 `data/derived_eta_eff.json`(adamw_ws 열 개 파일의 η_eff 시계열)과 공개 `adamw_wsd` 손실 표(`load_data.py`).
방법
  1. 각 (η, 총 스텝 T)의 WSD 실행은 WS 실행을 T − 5000 스텝까지 따라간 뒤 5000스텝 선형 감쇠한다(`decay.sh`). 평균 η̄_eff(η, T)는
     WS 로그(100스텝마다)의 η_eff를 T − 5000까지 합하고, 감쇠 구간은 "마지막 값 × 학습률 비율(평균 0.5)"로 근사해 더한다.
     감쇠 구간의 η_eff는 데이터에 없어 이 근사가 들어간다(가정). 감쇠 구간이 총 스텝에서 차지하는 몫은 T = 10,000에서 50 %, 200,000에서 2.5 %다.
  2. 각 T에서 x = log2 η̄_eff에 대한 검증 손실을 3차 적합해 최소점 b_eff(T) = log2 η_eff*(T)를 얻고(`lrfit.cubic_min`),
     log2 D의 이차 계수 a_eff(`quad_coef`)를 구한다. 같은 방식으로 원시 η에 대한 a_raw도 다시 구한다.
  3. 식 14(AdamW 평형 이동)로 같은 평균을 예측해 대조한다. U는 각 실행의 실측 U/√numel(직접 측정이 있으면 직접, 없으면 갱신 노름/η)의 t ≥ 1000 중앙값,
     초기 노름 W0는 0.02·√numel(잔차 투영은 0.02/√24), λ = 0.1, β1 = 0.95. 행렬 종류 여섯 개를 개수로 가중 평균(어텐션 4종 48개, MLP 2종 24개).
표본 추출 없음, 몇 초. 실행: OMP_NUM_THREADS=1 python3 r1_eff_curvature.py   (analysis/ 폴더에서)
"""
import json
import math
from pathlib import Path

import numpy as np

from load_data import grid
from lrfit import cubic_min, quad_coef

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
LAM, B1 = 0.1, 0.95
STEP_TOK = 5e5
TYPES = [(512 * 512, 0.02, 4 * 12), (512 * 512, 0.02 / math.sqrt(24), 0), (512 * 2048, 0.02, 2 * 12)]  # (numel, init std, 개수)


def eq14_eff(eta, t, U, W0):
    w_inf2 = U ** 2 * eta * (1 + B1) / (2 * LAM * (1 - B1))
    return np.sqrt(2 * eta * LAM * (1 - B1) / (1 + B1) / (1 + (W0 ** 2 / w_inf2 - 1) * np.exp(-2 * eta * LAM * t)))


def mean_eff(steps, eff, T, decay=5000, dfac=0.5):
    """WS 로그로 만든 평균: T-5000까지의 구간 합 + 감쇠 구간 근사."""
    end = T - decay
    m = steps < end
    s = steps[m]
    e = eff[m]
    # 각 샘플은 다음 샘플 직전까지(100스텝)를 대표. 0-100 구간은 첫 샘플로 채운다.
    total = e.sum() * 100 + e[0] * 100
    last = e[-3:].mean()
    total += decay * dfac * last
    return total / T


def main():
    ser = {int(k): v for k, v in json.loads((DATA / "derived_eta_eff.json").read_text()).items()}
    steps_g, ks, V = grid()[512]
    D = steps_g * STEP_TOK
    summ = json.loads((HERE / "r1_eta_eff_results.json").read_text())["runs"]
    out = {"setup": "64M(은닉 512), 학습률 격자 k = 7..16, WSD 총 스텝 T = 10,000..200,000(D = 5B..100B)"}
    # 평균 η_eff 행렬
    emp = np.zeros((len(steps_g), len(ks)))
    pred = np.zeros_like(emp)
    c_used = {}
    for j, k in enumerate(ks):
        s = np.array(ser[int(k)]["steps"])
        e = np.array(ser[int(k)]["eta_approx"])
        c_run = summ[str(int(k))]["U_over_sqrtnumel_median_t>=1000"]
        c_used[int(k)] = c_run
        eta = 2.0 ** -int(k)
        # 식 14 예측(행렬 종류 가중 평균)
        pe = np.zeros_like(e, dtype=float)
        wsum = 0
        for numel, std, cnt in TYPES:
            if cnt == 0:
                continue
            U = c_run * math.sqrt(numel)
            W0 = std * math.sqrt(numel)
            pe += cnt * eq14_eff(eta, s.astype(float), U, W0)
            wsum += cnt
        pe /= wsum
        for i, T in enumerate(steps_g):
            emp[i, j] = mean_eff(s, e, int(T))
            pred[i, j] = mean_eff(s, pe, int(T))
    res = {}
    for name, M in (("measured", emp), ("eq14_predicted", pred)):
        b_eff, ok = [], []
        for i in range(len(steps_g)):
            x = np.log2(M[i])
            b, se, st = cubic_min(x, V[i])
            b_eff.append(b)
        b_eff = np.array(b_eff)
        m = np.isfinite(b_eff)
        a, ase, _ = quad_coef(np.log2(D[m]), b_eff[m])
        lin = np.polyfit(np.log2(D[m]), b_eff[m], 1)[0]
        res[name] = {"a_eff": a, "se_ols": ase, "n": int(m.sum()), "slope_lin": float(lin),
                     "b_eff_at": {str(int(steps_g[i] * STEP_TOK / 1e9)) + "B": float(b_eff[i]) for i in (0, 4, 9, 19, 38) if np.isfinite(b_eff[i])}}
    # 원시 η의 a_raw (같은 코드)
    b_raw = np.array([cubic_min(-ks.astype(float), V[i])[0] for i in range(len(steps_g))])
    m = np.isfinite(b_raw)
    a_raw, ase_raw, _ = quad_coef(np.log2(D[m]), b_raw[m])
    res["raw"] = {"a_raw": a_raw, "se_ols": ase_raw, "n": int(m.sum()), "b_raw_at": {str(int(steps_g[i] * STEP_TOK / 1e9)) + "B": float(b_raw[i]) for i in (0, 4, 9, 19, 38) if np.isfinite(b_raw[i])}}
    res["paper_64M"] = {"a_raw": 0.0619, "a_eff": 0.0057}
    # 최적점에서의 log-log 기울기 d log η̄_eff / d log η (측정, 식 14), T별
    def local_slope(M, i):
        kk = int(np.argmin(np.abs(-ks.astype(float) - b_raw[i]))) if np.isfinite(b_raw[i]) else 0
        j0, j1 = max(kk - 1, 0), min(kk + 1, len(ks) - 1)
        return float((np.log2(M[i, j1]) - np.log2(M[i, j0])) / (-ks[j1] + ks[j0]))
    res["local_slope_dlogeff_dlogeta_at_eta_star"] = {name: {str(int(steps_g[i] * STEP_TOK / 1e9)) + "B": local_slope(M, i) for i in (0, 4, 9, 19, 38)}
                                                       for name, M in (("measured", emp), ("eq14", pred))}
    # 평균 η_eff 측정 대 식 14: 샘플 시점별 비
    cmp_rows = {}
    for j, k in enumerate(ks):
        cmp_rows[int(k)] = {"T=20000": [float(emp[1, j]), float(pred[1, j])], "T=100000": [float(emp[18, j]), float(pred[18, j])], "T=200000": [float(emp[38, j]), float(pred[38, j])],
                            "c_used": c_used[int(k)]}
    res["mean_eff_measured_vs_eq14"] = cmp_rows
    ratios = emp / pred
    res["ratio_measured_over_eq14"] = {"min": float(ratios.min()), "max": float(ratios.max()), "median": float(np.median(ratios))}
    # 감쇠 구간 근사 민감도: 감쇠 구간의 평균 η_eff를 마지막 값의 0, 0.5(기본), 1.0배로 놓았을 때 a_eff
    sens = {}
    for dfac in (0.0, 0.25, 0.5, 0.75, 1.0):
        M = np.zeros_like(emp)
        for j, k in enumerate(ks):
            s_ = np.array(ser[int(k)]["steps"]); e_ = np.array(ser[int(k)]["eta_approx"])
            for i, T in enumerate(steps_g):
                M[i, j] = mean_eff(s_, e_, int(T), dfac=dfac)
        b = np.array([cubic_min(np.log2(M[i]), V[i])[0] for i in range(len(steps_g))])
        m = np.isfinite(b)
        sens[str(dfac)] = {"a_eff": quad_coef(np.log2(D[m]), b[m])[0], "n": int(m.sum())}
    res["sensitivity_decay_factor"] = sens
    out["results"] = res
    (HERE / "r1_eff_curvature_results.json").write_text(json.dumps(out, indent=1, default=float))
    print("a_raw %.4f (se %.4f)  a_eff(실측) %.4f (se %.4f)  a_eff(식14, 실측 c) %.4f   논문 a_raw 0.0619, a_eff 0.0057" % (
        a_raw, ase_raw, res["measured"]["a_eff"], res["measured"]["se_ols"], res["eq14_predicted"]["a_eff"]))
    print("감쇠 구간 근사 민감도:", {k: round(v["a_eff"], 4) for k, v in sens.items()})
    print("기울기 d log η_eff / d log η 최적점:", res["local_slope_dlogeff_dlogeta_at_eta_star"])
    print("실측/식14 비:", res["ratio_measured_over_eq14"])
    print("b_eff:", res["measured"]["b_eff_at"], "b_raw:", res["raw"]["b_raw_at"])


if __name__ == "__main__":
    main()
