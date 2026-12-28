"""R1-R3(2026-12-28) 결정적 계산. 절단 정규 모멘트의 닫힌 식, 에르미트 구적, 격자 위 밀도 전파만 쓴다(몬테카를로 없음).
표기는 collapse_checks.py와 같다: 오차 e = (추정값 - 참값)/sigma, 필터 구간 [delta - w, delta + w](y 공간), w = (r + sigma_c)/sigma.
  r1  합격률을 포함한 총 생성 수 대 목표 MSE에서 최적 검증기 반폭 w (한 단계 정확 구적, 반복 고원 닫힌 식)
  r2  공유 오차 검증기(검증기 중심 = (1-lam) theta* + lam theta_hat_k)의 고정점과 고원: 닫힌 식(선형화)과 격자 전파(비선형)
  r3  장기 개선 임계 편향 delta*(n0, n, w)의 표와 그림 3a의 sigma_c 식별(그림 3a·3c에서 읽은 값을 같이 맞추는 (sigma_c, n1 규약, 편향 분포) 탐색)
실행: python3 analysis/collapse_r_checks.py r1 | r2 <n> | r3a | r3b <retained|generated>   결과: analysis/collapse_r_results.json
"""
import json, os, sys, time
import numpy as np
from scipy.stats import norm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tn import moments, gh

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "collapse_r_results.json")
XQ, WQ = gh(120)


def save(key, obj):
    cur = json.load(open(RES)) if os.path.exists(RES) else {}
    cur[key] = obj
    json.dump(cur, open(RES, "w"), indent=1, ensure_ascii=False)


def rho_of(w):
    return float(moments(-w, w)[1])


def one_step_parts(delta, w, n0):
    """한 단계: e1 ~ N(0, 1/n0)에 대해 (합성 분산 항 E m2, 편향·실데이터 항 E (m1 + e)^2, 합격률 E P(accept))."""
    e = XQ / np.sqrt(n0)
    m1, m2, _ = moments(delta - w - e, delta + w - e)
    acc = norm.cdf(delta + w - e) - norm.cdf(delta - w - e)
    return float(np.sum(WQ * m2)), float(np.sum(WQ * (m1 + e) ** 2)), float(np.sum(WQ * acc))


# ------------------------------------------------------------------ r1
def part_r1():
    n0 = 100
    ws = np.round(np.arange(0.05, 3.0001, 0.05), 3)
    out = {"setup": "방향 하나, sigma = 1, n0 = 100. 목표 MSE = c / n0(c < 1이면 실데이터보다 낮춤). 총 생성 수 G = (남길 표본 n) / (합격률). 합격률은 한 단계 정확 구적(e1 평균)으로, 반복은 중심값 P(|Z| < w)로 계산"}
    # (a) 한 단계: MSE1 = syn / n1 + ver 이므로 n1 = syn / (T - ver)
    one = {}
    for delta in (0.0, 0.03, 0.05):
        parts = {float(w): one_step_parts(delta, float(w), n0) for w in ws}
        for c in (0.5, 0.2, 0.1, 0.05):
            T = c / n0
            rows = []
            for w in ws:
                syn, ver, acc = parts[float(w)]
                if T - ver <= 0:
                    rows.append(None); continue
                n1 = syn / (T - ver)
                rows.append(dict(w=float(w), n1=n1, accept=acc, G=n1 / acc))
            feas = [r for r in rows if r is not None]
            if not feas:
                one[f"delta={delta}|c={c}"] = dict(feasible=False)
                continue
            best = min(feas, key=lambda r: r["G"])
            wmax = max(r["w"] for r in feas)
            # 남길 표본 수 하한 n_min이 있을 때(정규 근사 n_min >= 10 등)의 최적
            fl = {}
            for nmin in (10, 30, 100):
                cand = [dict(w=r["w"], n1=max(r["n1"], nmin), G=max(r["n1"], nmin) / r["accept"]) for r in feas]
                b = min(cand, key=lambda r: r["G"])
                fl[str(nmin)] = dict(w=b["w"], n1=round(b["n1"], 1), G=round(b["G"], 1))
            one[f"delta={delta}|c={c}"] = dict(feasible=True, w_max_feasible=wmax,
                                             unconstrained=dict(w=best["w"], n1=round(best["n1"], 3), G=round(best["G"], 3), accept=round(best["accept"], 3)),
                                             with_n_min=fl,
                                             G_at_w={str(x): round(r["G"], 1) for r in feas for x in [r["w"]] if x in (0.1, 0.25, 0.5, 1.0, 1.5)})
    out["one_step"] = one
    # (b) 반복(라운드마다 n개를 남김): 고원 delta^2 + rho / (n (1 - rho^2)) <= T에서 n(w); 총 생성 = K(w) * n / 합격률.
    #     K: 식 7의 상계(거의 등식, 03 §3)로 고원의 5% 안에 들어가는 라운드 수
    it = {}
    for delta in (0.0, 0.05):
        for c in (0.5, 0.2):
            T = c / n0
            if T <= delta ** 2:
                it[f"delta={delta}|c={c}"] = dict(feasible=False, note="T <= delta^2: 고원이 목표 밑으로 내려갈 수 없음")
                continue
            rows = []
            for w in ws:
                rho = rho_of(float(w)); acc = float(norm.cdf(w) - norm.cdf(-w))
                n = rho / ((1 - rho ** 2) * (T - delta ** 2))
                # 상계 재귀: V_k = rho^2 V_{k-1} + rho / n  (고정 n, V_0 = 1/n0 -> 고원 rho/(n (1 - rho^2)))
                V = 1.0 / n0; plat = rho / (n * (1 - rho ** 2)); K = 0
                while abs(V - plat) > 0.05 * plat and K < 200:
                    V = rho ** 2 * V + rho / n; K += 1
                K = max(K, 1)
                rows.append(dict(w=float(w), rho=rho, accept=acc, n_per_round=n, K=K, G_total=K * n / acc))
            best = min(rows, key=lambda r: r["G_total"])
            fl = {}
            for nmin in (10, 30, 100):
                cand = [dict(w=r["w"], G=r["K"] * max(r["n_per_round"], nmin) / r["accept"], K=r["K"], n=max(r["n_per_round"], nmin)) for r in rows]
                b = min(cand, key=lambda r: r["G"])
                fl[str(nmin)] = dict(w=b["w"], n=round(b["n"], 1), K=b["K"], G=round(b["G"], 1))
            it[f"delta={delta}|c={c}"] = dict(feasible=True, unconstrained=dict(w=best["w"], n=round(best["n_per_round"], 3), K=best["K"], G=round(best["G_total"], 3)),
                                            with_n_min=fl,
                                            by_w={str(r["w"]): dict(n=round(r["n_per_round"], 2), K=r["K"], G=round(r["G_total"], 1)) for r in rows if r["w"] in (0.25, 0.5, 1.0, 1.5, 2.0, 3.0)})
    out["iterative_plateau"] = it
    # (c) 편향이 크면(delta > 1/sqrt(n0)) 개선 불가: 한 단계 최소 MSE(n1 -> inf)가 1/n0 이상인 w 범위
    out["bias_floor"] = {str(d): {str(w): round(one_step_parts(d, w, n0)[1] * n0, 3) for w in (0.25, 0.5, 1.0, 1.5)} for d in (0.05, 0.1, 0.15)}
    save("r1", out)
    return out


# ------------------------------------------------------------------ r2
G = np.linspace(-4, 4, 1601)
dG = G[1] - G[0]


def kernel_shared(lam, w, n):
    """검증기 중심 c = lam * e(참값 0 기준). 표본 x ~ N(e, 1)을 |x - c| < w로 거른다 -> 구간(y 공간) [-w - u, w - u], u = (1 - lam) e."""
    u = (1 - lam) * G
    m1, m2, _ = moments(-w - u, w - u)
    T = G + m1
    sd = np.sqrt(m2 / n)
    K = norm.pdf((G[None, :] - T[:, None]) / sd[:, None]) / sd[:, None]
    K *= dG
    K /= K.sum(axis=1, keepdims=True)
    return K, T, m2


def part_r2(n):
    n0 = 100
    out = {"setup": "방향 하나, 참값 0, e_{k+1} = e_k + m1(-w-u, w-u) + N(0, m2/n), u = (1 - lam) e_k. 선형화: 기울기 a = lam + (1 - lam) rho, 고원 분산 rho / (n (1 - a^2)). 격자 전파 1601점, 시작 e ~ N(0, 1/n0), n_k = n 고정, 400라운드", "n": n, "n0": n0}
    rows = []
    t0 = time.time()
    for w in (0.5, 1.0, 1.5):
        rho = rho_of(w)
        for lam in (0.0, 0.25, 0.5, 0.75, 0.9, 0.95):
            a = lam + (1 - lam) * rho
            plat_lin = rho / (n * (1 - a ** 2))
            K, T, m2 = kernel_shared(lam, w, n)
            p = norm.pdf(G * np.sqrt(n0)) * np.sqrt(n0); p /= p.sum()
            mse = [float(np.sum(p * G ** 2))]
            for k in range(400):
                p = p @ K; p /= p.sum()
                mse.append(float(np.sum(p * G ** 2)))
            mse = np.array(mse)
            # 고정점: 결정적 사상 F(e) = e + m1의 불동점(e = 0 외에 있는가)
            Fm = T - G
            sign_changes = int(np.sum(np.diff(np.sign(Fm[np.abs(G) > 1e-9])) != 0))
            rows.append(dict(w=w, lam=lam, rho=rho, a_linear=a, plateau_linear=plat_lin, plateau_grid_k400=float(mse[-1]),
                             plateau_grid_over_linear=float(mse[-1] / plat_lin), over_real_data_mse=float(mse[-1] * n0),
                             mse_k1=float(mse[1]), mse_k5=float(mse[5]), mse_k50=float(mse[50]), mse_k100=float(mse[100]),
                             relaxation_rounds_linear=1.0 / (1 - a ** 2), fixed_point_sign_changes_excluding_0=sign_changes,
                             var_grid_over_edge=float(p[0] + p[-1])))
    out["rows"] = rows
    # 개선 임계 lam*: 고원 < 1/n0 <=> rho n0 / n < 1 - a^2 -> a < sqrt(1 - rho n0 / n)  -> lam < (sqrt(1 - rho n0/n) - rho) / (1 - rho)
    lam_star = {}
    for w in (0.5, 1.0, 1.5):
        rho = rho_of(w)
        v = 1 - rho * n0 / n
        lam_star[str(w)] = None if v <= 0 else float((np.sqrt(v) - rho) / (1 - rho))
    out["lambda_star_closed_form"] = lam_star
    out["seconds"] = round(time.time() - t0, 1)
    save(f"r2_n{n}", out)
    return out


# ------------------------------------------------------------------ r3
def delta_star_table():
    """장기 개선 임계 편향 delta*: delta^2 + rho / (n (1 - rho^2)) = 1 / n0 (03 §3, 단일 방향). 정확 고원은 n = 100, 800에서 격자로 확인."""
    tab = {}
    for n0 in (50, 100, 400):
        for n in (100, 800, 10 ** 4, None):
            for w in (0.25, 0.5, 1.0, 1.5, 2.0):
                rho = rho_of(w)
                plat = 0.0 if n is None else rho / (n * (1 - rho ** 2))
                v = 1 / n0 - plat
                tab[f"n0={n0}|n={'inf' if n is None else n}|w={w}"] = None if v <= 0 else float(np.sqrt(v))
    return tab


def exact_plateau_delta_star(n0, n, w):
    """격자 전파로 정확한 고원(정상분포) MSE를 구하고 MSE_plateau = 1/n0가 되는 편향 delta를 이분법으로 찾는다(방향 하나)."""
    def plateau(delta):
        m1, m2, _ = moments(delta - w - G, delta + w - G)
        T = G + m1; sd = np.sqrt(m2 / n)
        K = norm.pdf((G[None, :] - T[:, None]) / sd[:, None]) / sd[:, None]; K *= dG; K /= K.sum(axis=1, keepdims=True)
        p = norm.pdf(G * np.sqrt(n0)) * np.sqrt(n0); p /= p.sum()
        for _ in range(250):
            p = p @ K; p /= p.sum()
        return float(np.sum(p * G ** 2))
    lo, hi = 0.0, 1.0 / np.sqrt(n0)
    if plateau(0.0) >= 1 / n0:
        return None
    for _ in range(18):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if plateau(mid) < 1 / n0 else (lo, mid)
    return float(lo)


def part_r3a():
    out = {"closed_form_delta_star": delta_star_table(), "closed_form_formula": "delta* = sqrt(1/n0 - rho(w) / (n (1 - rho(w)^2))), n = inf이면 1/sqrt(n0). p차원이면 Delta* = sqrt(p) delta*"}
    ex = {}
    t0 = time.time()
    for (n0, n, w) in ((100, 100, 1.0), (100, 800, 1.0), (100, 100, 0.5), (100, 100, 1.5)):
        d = exact_plateau_delta_star(n0, n, w)
        rho = rho_of(w); v = 1 / n0 - rho / (n * (1 - rho ** 2))
        ex[f"n0={n0}|n={n}|w={w}"] = dict(exact_grid=d, closed_form=float(np.sqrt(v)))
    out["exact_vs_closed_form"] = ex
    out["seconds"] = round(time.time() - t0, 1)
    save("r3a", out)
    return out


# 그림 3a(r = 0.1-0.5, Delta 0-0.7)에서 읽은 값(03 §4): 영 등고선 Delta ~ 0.32(r = 0.1-0.5), log 비(Delta = 0, r = 0.2) ~ 0.5, (Delta = 0, r = 0.5) ~ 0.225(0.2-0.25)
FIG3A = dict(zero_contour={0.1: 0.32, 0.2: 0.32, 0.3: 0.32, 0.4: 0.32, 0.5: 0.32}, lr_D0={0.2: 0.5, 0.5: 0.225})
# 그림 3c에서 역산한 반폭(03 §4): r = 1.5에서 w ~ 2.5, r = 0.1에서 w ~ 1.6 (거칠다)
FIG3C_W = {1.5: 2.5, 0.1: 1.6}
P_DIM, N0 = 8, 100


def total_mse(Dvec, w, n_syn, mode):
    """p축 총 MSE의 한 단계 값. Dvec: 축별 편향 성분. mode: retained(n1 = n_syn) 또는 generated(n1 = n_syn x 합격률)."""
    tot = 0.0
    for d in Dvec:
        syn, ver, acc = one_step_parts(float(d), w, N0)
        n1 = n_syn if mode == "retained" else max(n_syn * acc, 1e-9)
        tot += syn / n1 + ver
    return tot


def logratio3a(D, r, sc, n_syn, mode, kaxes):
    Dvec = [D / np.sqrt(kaxes)] * kaxes + [0.0] * (P_DIM - kaxes)
    return 0.5 * np.log((P_DIM / N0) / total_mse(Dvec, r + sc, n_syn, mode))


def breakeven3a(r, sc, n_syn, mode, kaxes):
    lo, hi = 0.0, 1.2
    if logratio3a(0.0, r, sc, n_syn, mode, kaxes) <= 0:
        return 0.0
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if logratio3a(mid, r, sc, n_syn, mode, kaxes) > 0 else (lo, mid)
    return lo


def part_r3b(modes):
    t0 = time.time()
    rows = []
    for mode in modes:
        for kaxes in (1, 2, 4, 8):
            for n_syn in (50, 100, 150, 200, 300, 400, 800, 1600):
                for sc in np.round(np.arange(0.0, 2.51, 0.1), 2):
                    be = {r: breakeven3a(r, float(sc), n_syn, mode, kaxes) for r in (0.1, 0.3, 0.5)}
                    lr = {r: logratio3a(0.0, r, float(sc), n_syn, mode, kaxes) for r in (0.2, 0.5)}
                    # 편차(읽은 값 대비): 영 등고선은 허용 0.03, log 비는 허용 0.08, 그림 3c 반폭은 0.3
                    z_zero = [(be[r] - 0.32) / 0.03 for r in (0.1, 0.3, 0.5)]
                    z_lr = [(lr[0.2] - 0.5) / 0.08, (lr[0.5] - 0.225) / 0.08]
                    z_3c = [((1.5 + sc) - 2.5) / 0.3, ((0.1 + sc) - 1.6) / 0.3]
                    rows.append(dict(mode=mode, kaxes=kaxes, n_syn=n_syn, sigma_c=float(sc), breakeven=be, lr_D0=lr,
                                     chi2_3a=float(sum(z ** 2 for z in z_zero + z_lr)), chi2_3c=float(sum(z ** 2 for z in z_3c)),
                                     chi2_all=float(sum(z ** 2 for z in z_zero + z_lr + z_3c))))
    rows.sort(key=lambda r: r["chi2_all"])
    out = {"setup": "p = 8, n0 = 100. 읽은 값: 영 등고선 Delta ~ 0.32(r = 0.1, 0.3, 0.5), log 비 0.5(Delta = 0, r = 0.2)와 0.225(r = 0.5), 그림 3c 역산 반폭 2.5(r = 1.5), 1.6(r = 0.1). 허용 0.03, 0.08, 0.3. 자유도: sigma_c, n1 규약(retained, generated), 합성 개수 n_syn, 편향이 놓인 축 수 kaxes",
           "n_combos": len(rows), "best10": rows[:10]}
    # 각 (mode, kaxes, n_syn)에서 최적 sigma_c와 chi2
    byc = {}
    for r in rows:
        k = f"{r['mode']}|axes={r['kaxes']}|n_syn={r['n_syn']}"
        if k not in byc or r["chi2_all"] < byc[k]["chi2_all"]:
            byc[k] = dict(sigma_c=r["sigma_c"], chi2_all=r["chi2_all"], chi2_3a=r["chi2_3a"], chi2_3c=r["chi2_3c"], breakeven=r["breakeven"], lr_D0=r["lr_D0"])
    out["best_sigma_c_by_setting"] = byc
    # 3a만 / 3c만 맞추는 sigma_c 범위(chi2 <= 4)
    ok3a = sorted({r["sigma_c"] for r in rows if r["chi2_3a"] <= 5 * 4})
    out["note"] = "chi2_3a(5개 읽은 값)가 20 이하인 조합 수: %d / %d" % (sum(1 for r in rows if r["chi2_3a"] <= 20), len(rows))
    out["n_combos_chi2_3a_le_20"] = sum(1 for r in rows if r["chi2_3a"] <= 20)
    out["n_combos_chi2_all_le_30"] = sum(1 for r in rows if r["chi2_all"] <= 30)
    out["seconds"] = round(time.time() - t0, 1)
    save("r3b_" + "_".join(modes), out)
    return out


if __name__ == "__main__":
    w = sys.argv[1]
    if w == "r1":
        part_r1()
    elif w == "r2":
        part_r2(int(sys.argv[2]))
    elif w == "r3a":
        part_r3a()
    elif w == "r3b":
        part_r3b(sys.argv[2:] or ["retained", "generated"])
    print(w, "done")
