"""R1-R4 계산(2026-12-28). numpy, scipy, pandas만 쓰고 표본 추출은 없다. 학습과 추론은 없다.
사용: python3 analysis/mm_r_checks.py r1 | r2 <변형> | r3 <delta 번호 0-4> <시작 구간 0-1> | r3sum | r3s | r4 <대상 t|v|a> [delta]
결과: analysis/mm_r_results.json (부분마다 키를 더한다)

r1  CPT 텍스트 토큰 규약(h와 D_text에 앞선 100B 텍스트를 넣는가)을 h·D 정의 조합 7가지로 바꿔 남겨 둔 3런 예측 오차 변화폭 정리
r2  식 10 변형(방향 용량, 공유 R*, 크기별 R*) 적합: AIC·BIC, M1-3과 M1-5에서 M6로의 외삽, 남겨 둔 3런
r3  Huber delta 5개 x 시작점 100개로 표 4 계수 재현 시도(구간을 나눠 실행), 표 4 계수에서의 정류성 점검
r4  검증 집합 6개(lm_loss 6열)와 토큰별 손실 열로 대상 모달리티별 적합: 전이 계수 v_{k->m}가 손실 정의에 따라 얼마나 변하는가
모달리티별 항(E, A, B, alpha, beta, v_{k->m}, R*, c)은 대상 모달리티마다 따로라서 식 10의 합동 적합은 대상별 적합 세 개로 나뉜다(r4와 r3에서 이용)
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
import mm_law as L

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "mm_r_results.json")
MAIN = json.load(open(os.path.join(HERE, "mm_fit_main_results.json")))


def save(key, obj):
    cur = json.load(open(RES)) if os.path.exists(RES) else {}
    cur[key] = obj
    json.dump(cur, open(RES, "w"), indent=1, ensure_ascii=False)


def theta_of(d):
    return np.array([d[k] for k in L.NAMES])


# ------------------------------------------------------------------ r1
def points_conv(hdf, h_extra, d_extra, hbasis="tokens"):
    """남겨 둔 런의 점. CPT 런의 텍스트에 앞선 텍스트(100B)를 h에 h_extra, 텍스트 D에 d_extra만큼 넣는다.
    hbasis='unique'이면 h를 고유 토큰 수로 정의(반복된 비전·오디오 토큰을 한 번만 셈)."""
    rows = []
    for _, r in hdf.iterrows():
        tok = np.array([r.text_tokens_B, r.vision_tokens_B, r.audio_tokens_B], float)
        uniq = np.array([r.text_tokens_B, r.vision_unique_tokens_B, r.audio_unique_tokens_B], float)
        he = np.array([h_extra, 0, 0]) if r.family == "heldout_cpt" else np.zeros(3)
        de = np.array([d_extra, 0, 0]) if r.family == "heldout_cpt" else np.zeros(3)
        base = uniq if hbasis == "unique" else tok
        h = (base + he) / (base + he).sum()
        loss = [r.loss_text, r.loss_vision, r.loss_audio]
        for m in range(3):
            if tok[m] > 0:
                rows.append(dict(run=r.name, model=r.model, family=r.family, N=r.N, m=m, h=h[m], hv=h.copy(),
                                 Dunq=(uniq[m] + de[m]) * 1e9, rr=tok[m] / uniq[m], loss=loss[m], exp=r.experiment))
    return rows


def part_r1():
    df = L.load()
    hdf = df[df.split == "heldout"]
    convs = {"C1 phase only (h, D)": (0, 0, "tokens"), "C2 paper total (h, D)": (100, 100, "tokens"),
             "C3 h total, D phase": (100, 0, "tokens"), "C4 h phase, D total": (0, 100, "tokens"),
             "C5 half (50B) in h and D": (50, 50, "tokens"),
             "C6 unique-token h, total": (100, 100, "unique"), "C7 unique-token h, phase only": (0, 0, "unique")}
    names = {"full": ("", MAIN["full"]["theta"]), "no_transfer": (("transfer",), MAIN["ablations"]["no_transfer"]["theta"]),
             "no_capacity": (("capacity",), MAIN["ablations"]["no_capacity"]["theta"]),
             "no_repetition": (("repetition",), MAIN["ablations"]["no_repetition"]["theta"]),
             "chinchilla_only": (("transfer", "capacity", "repetition"), MAIN["ablations"]["no_transfer_no_capacity_no_rep"]["theta"]),
             "paper_coeff_A_B_from_unimodal": ((), MAIN["paper_coeffs_start"]["theta"]),
             "E_fixed_paper_refit": ((), MAIN["E_fixed_paper"]["theta"])}
    for i, o in enumerate(MAIN["near_optima"]):
        names[f"near_optimum_{i+1}"] = ((), o["theta"])
    out = {"conventions": list(convs), "note": "관측 대비 상대 오차(%). 점 9개: 런 3 x 모달리티 3. 스크래치 런(200Bmix)은 규약의 영향이 없다"}
    table = {}
    for vn, (drop, th) in names.items():
        th = theta_of(th)
        drop = tuple(drop) if drop else ()
        table[vn] = {}
        for cn, (he, de, hb) in convs.items():
            rows = points_conv(hdf, he, de, hb)
            P = L.pack(rows)
            e = 100 * (np.exp(L.predict_log(th, P, drop)) - np.exp(P["y"])) / np.exp(P["y"])
            tags = [f"{x['exp'][:12]}|{L.MODS[x['m']][0]}" for x in rows]
            table[vn][cn] = dict(rel_err_pct=[round(float(v), 2) for v in e], max_abs=round(float(np.abs(e).max()), 2),
                                 mean_abs=round(float(np.abs(e).mean()), 2), n_within_1p1=int((np.abs(e) <= 1.1).sum()),
                                 n_within_2p6=int((np.abs(e) <= 2.6).sum()))
    out["by_variant"] = table
    out["point_order"] = [f"{x['exp'][:20]}|{L.MODS[x['m']]}" for x in points_conv(hdf, 0, 0)]
    # 규약 간 변화폭: 변형마다 (최대-최소) of max_abs, 그리고 텍스트 CPT 두 점의 오차 범위
    spread = {}
    for vn, t in table.items():
        mx = [v["max_abs"] for v in t.values()]
        txt = [t[c]["rel_err_pct"][0] for c in t] + [t[c]["rel_err_pct"][3] for c in t]
        spread[vn] = dict(max_abs_range=[min(mx), max(mx)], width=round(max(mx) - min(mx), 2),
                          cpt_text10B_range=[min(t[c]["rel_err_pct"][0] for c in t), max(t[c]["rel_err_pct"][0] for c in t)],
                          cpt_text40B_range=[min(t[c]["rel_err_pct"][3] for c in t), max(t[c]["rel_err_pct"][3] for c in t)])
    out["spread_over_conventions"] = spread
    # 앞선 텍스트를 e B만큼 h와 D에 같이 넣을 때(e = 0 ... 150) 두 CPT 런의 텍스트 점 오차: 부호가 바뀌는 e
    scan = {}
    for vn in ("full", "no_transfer", "chinchilla_only"):
        drop, thd = names[vn]
        th = theta_of(thd); drop = tuple(drop) if drop else ()
        rowsE = {}
        for e_ in range(0, 151, 10):
            P = L.pack(points_conv(hdf, e_, e_, "tokens"))
            err = 100 * (np.exp(L.predict_log(th, P, drop)) - np.exp(P["y"])) / np.exp(P["y"])
            rowsE[e_] = dict(text10B=round(float(err[0]), 2), text40B=round(float(err[3]), 2), max_abs=round(float(np.abs(err).max()), 2))
        xs = np.array(list(rowsE)); y10 = np.array([v["text10B"] for v in rowsE.values()]); y40 = np.array([v["text40B"] for v in rowsE.values()])
        def zero(y):
            for i in range(len(y) - 1):
                if y[i] * y[i + 1] < 0:
                    return float(xs[i] + (xs[i + 1] - xs[i]) * y[i] / (y[i] - y[i + 1]))
            return None
        scan[vn] = dict(by_extra_B=rowsE, zero_crossing_text10B=zero(y10), zero_crossing_text40B=zero(y40))
    out["extra_text_scan_h_and_D"] = scan
    save("r1", out)
    return out


# ------------------------------------------------------------------ r2: 식 10 변형
EXTRA = ["cd_V->T", "cd_A->T", "cd_T->V", "cd_A->V", "cd_T->A", "cd_V->A", "rho_V", "rho_A"]
NAMES_X = L.NAMES + EXTRA
IDX_X = {n: i for i, n in enumerate(NAMES_X)}
CD = {0: [(1, "cd_V->T"), (2, "cd_A->T")], 1: [(0, "cd_T->V"), (2, "cd_A->V")], 2: [(0, "cd_T->A"), (1, "cd_V->A")]}
SPECS = {"base": dict(capdir=False, R="sep"), "capdir": dict(capdir=True, R="sep"), "R_shared": dict(capdir=False, R="shared"),
         "R_size": dict(capdir=False, R="size"), "capdir_R_size": dict(capdir=True, R="size")}


def predict_x(th, P, spec):
    m = P["m"]
    E = th[0:3][m]; A = np.exp(th[3:6])[m]; B = np.exp(th[6:9])[m]
    al = th[9:12][m]; be = th[12:15][m]
    v = th[15:21]; c = th[23:26][m]
    hv = P["hv"]; hm = hv[np.arange(len(m)), m]
    g = np.zeros(len(m))
    for t, srcs in L.VSRC.items():
        sel = m == t
        for s, nm in srcs:
            g[sel] += th[L.IDX[nm]] * hv[sel, s]
    if spec["capdir"]:
        cap = np.zeros(len(m))
        for t, srcs in CD.items():
            sel = m == t
            for s, nm in srcs:
                cap[sel] += th[IDX_X[nm]] * hv[sel, s]
    else:
        cap = c * (1 - hm)
    Rv = np.array([1.0, th[21], th[22]])
    if spec["R"] == "shared":
        Rv = np.array([1.0, th[21], th[21]])
    R = Rv[m]
    if spec["R"] == "size":
        rho = np.array([0.0, th[IDX_X["rho_V"]], th[IDX_X["rho_A"]]])[m]
        R = R * (P["N"] / 1e9) ** rho
    Rs = np.where(m == 0, 1.0, R)
    phi = np.where(m == 0, 1.0, 1 + Rs * (1 - np.exp(-(P["rr"] - 1) / Rs)))
    Neff = P["N"] * np.exp(cap)
    Deff = P["Dunq"] * phi * np.exp(g)
    return E + A / Neff ** al + B / Deff ** be


def pred_log_x(th, P, spec):
    return np.log(np.maximum(predict_x(th, P, spec), 1e-9))


def free_x(spec):
    f = np.ones(len(NAMES_X), bool)
    f[len(L.NAMES):] = False
    if spec["capdir"]:
        f[23:26] = False
        for nm in EXTRA[:6]:
            f[IDX_X[nm]] = True
    if spec["R"] == "shared":
        f[22] = False
    if spec["R"] == "size":
        f[IDX_X["rho_V"]] = f[IDX_X["rho_A"]] = True
    return f


def bounds_x():
    lo, hi = L.bounds()
    return np.r_[lo, [-8] * 6, [-2, -2]], np.r_[hi, [8] * 6, [2, 2]]


def extend(th, spec):
    x = np.r_[th, np.zeros(len(EXTRA))]
    if spec["capdir"]:
        for t, srcs in CD.items():
            for s, nm in srcs:
                x[IDX_X[nm]] = th[23 + t]
    return x


def fit_x(P, spec, th0, n_start=8, seed=0, delta=1e-3, jitter=0.15):
    lo, hi = bounds_x(); free = free_x(spec)
    rng = np.random.default_rng(seed)
    starts = [extend(th0, spec)]
    for _ in range(n_start):
        s = extend(th0, spec)
        s = s + jitter * rng.normal(size=len(s)) * np.maximum(np.abs(s), 0.3)
        starts.append(s)
    best = None
    for s in starts:
        s = np.clip(s, lo + 1e-6, hi - 1e-6)
        if spec["R"] == "shared":
            s[22] = s[21]
        base = s.copy()
        def f(x):
            t = base.copy(); t[free] = x
            if spec["R"] == "shared":
                t[22] = t[21]
            return pred_log_x(t, P, spec) - P["y"]
        try:
            r = least_squares(f, base[free], bounds=(lo[free], hi[free]), loss="huber", f_scale=delta, method="trf", x_scale="jac", max_nfev=300)
        except Exception:
            continue
        t = base.copy(); t[free] = r.x
        if spec["R"] == "shared":
            t[22] = t[21]
        if best is None or r.cost < best[0]:
            best = (r.cost, t)
    return best[1], best[0]


def metrics_x(th, P, spec):
    e = pred_log_x(th, P, spec) - P["y"]
    rel = np.exp(e) - 1
    return dict(rmse_log=float(np.sqrt(np.mean(e ** 2))), max_rel=float(np.max(np.abs(rel))), n=int(len(e)))


def part_r2(variant):
    spec = SPECS[variant]
    df = L.load(); fitdf = df[df.split == "fit"]; hdf = df[df.split == "heldout"]
    allrows = L.points(fitdf)
    scale_of = {m: i for i, m in enumerate(L.SCALE_ORDER)}
    sub = lambda f: [x for x in allrows if f(scale_of[x["model"]])]
    k = int(free_x(spec).sum())
    out = {"variant": variant, "spec": spec, "k_params": k}
    t0 = time.time()
    P = L.pack(allrows); u = L.uni_init(allrows)
    th0 = np.array([MAIN["full"]["theta"][n] for n in L.NAMES])
    th, cost = fit_x(P, spec, th0, n_start=8, seed=3)
    m = metrics_x(th, P, spec); n = m["n"]; rss = m["rmse_log"] ** 2 * n
    out["in_sample"] = dict(**m, huber_cost=cost, AIC=n * np.log(rss / n) + 2 * k, BIC=n * np.log(rss / n) + k * np.log(n))
    out["theta"] = {nm: float(th[i]) for i, nm in enumerate(NAMES_X) if free_x(spec)[i] or i < 26}
    # 남겨 둔 3런(논문 규약: CPT 텍스트는 100B 합산)
    rowsH = L.points(hdf, extra_text=100.0); PH = L.pack(rowsH)
    e = 100 * (np.exp(pred_log_x(th, PH, spec) - PH["y"]) - 1)
    out["heldout_rel_err_pct"] = [round(float(v), 2) for v in e]
    out["heldout_max_abs"] = round(float(np.abs(e).max()), 2)
    out["heldout_n_within_1p1"] = int((np.abs(e) <= 1.1).sum())
    # M6 외삽(학습 M1-3, M1-5). 시작점은 학습 부분으로 만든 단일 모달리티 해
    out["extrap_M6"] = {}
    for tag, last in (("M1-3", 2), ("M1-5", 4)):
        tr = sub(lambda s: s <= last); te = sub(lambda s: s == 5)
        Ptr, Pte = L.pack(tr), L.pack(te)
        u_ = L.uni_init(tr, n_grid=15)
        t_, c_ = fit_x(Ptr, spec, u_, n_start=8, seed=21)
        mt, me = metrics_x(t_, Ptr, spec), metrics_x(t_, Pte, spec)
        out["extrap_M6"][tag] = dict(train_rmse=mt["rmse_log"], test_rmse=me["rmse_log"], test_max_rel_pct=100 * me["max_rel"], n_train=mt["n"])
    out["seconds"] = round(time.time() - t0, 1)
    save(f"r2_{variant}", out)
    return out


# ------------------------------------------------------------------ r3, r4 공통: 대상 모달리티별 적합
def target_idx(m):
    """대상 m의 모수 위치(E, lnA, lnB, alpha, beta, v 둘, R, c)."""
    idx = [m, 3 + m, 6 + m, 9 + m, 12 + m] + [L.IDX[nm] for _, nm in L.VSRC[m]] + ([21 + m - 1] if m > 0 else []) + [23 + m]
    return idx


def fit_target(Pm, m, th_base, delta=1e-3, starts=None, max_nfev=400):
    lo, hi = L.bounds()
    idx = target_idx(m)
    best = None
    for s in starts:
        s = np.clip(s, lo + 1e-6, hi - 1e-6)
        base = s.copy()
        def f(x):
            t = base.copy(); t[idx] = x
            return L.predict_log(t, Pm) - Pm["y"]
        try:
            r = least_squares(f, base[idx], bounds=(lo[idx], hi[idx]), loss="huber", f_scale=delta, method="trf", x_scale="jac", max_nfev=max_nfev)
        except Exception:
            continue
        t = base.copy(); t[idx] = r.x
        if best is None or r.cost < best[0]:
            best = (r.cost, t, r)
    return best


def sub_pack(rows, m):
    rr = [x for x in rows if x["m"] == m]
    return L.pack(rr), rr


def random_starts(rng, n, ymin, u):
    s = [u.copy()]
    for _ in range(n):
        t = L.init(rng, ymin)
        t[21:23] = np.clip(t[21:23], 0.2, 3)
        s.append(t)
    return s


def gn_se(Pm, m, th, delta):
    idx = target_idx(m)
    def res(x):
        t = th.copy(); t[idx] = x
        return L.predict_log(t, Pm) - Pm["y"]
    x0 = th[idx]; n = len(Pm["y"])
    J = np.zeros((n, len(x0)))
    for j in range(len(x0)):
        h = 1e-6 * max(1.0, abs(x0[j]))
        xp = x0.copy(); xp[j] += h; xm = x0.copy(); xm[j] -= h
        J[:, j] = (res(xp) - res(xm)) / (2 * h)
    r0 = res(x0)
    s2 = float(r0 @ r0) / max(n - len(x0), 1)
    cov = s2 * np.linalg.pinv(J.T @ J, rcond=1e-12)
    return {L.NAMES[i]: float(np.sqrt(cov[k, k])) for k, i in enumerate(idx)}


def part_r4(target, delta=1e-3):
    mt = {"t": 0, "v": 1, "a": 2}[target]
    df = L.load(); fit = df[df.split == "fit"].copy()
    defs = {}
    if mt == 0:
        defs["T0 text_only lm_loss (paper)"] = fit["text_only__lm_loss"]
        for s in ["text_to_vision", "vision_to_text", "audio_only", "audio_text_interleaved", "text_audio_interleaved"]:
            defs[f"T text tokens in {s}"] = fit[f"{s}__text_token_loss"]
    elif mt == 1:
        defs["V0 composite (paper) = mean(t2v, v2t lm)"] = fit["loss_vision"]
        defs["V1 text_to_vision lm_loss"] = fit["text_to_vision__lm_loss"]
        defs["V2 vision_to_text lm_loss"] = fit["vision_to_text__lm_loss"]
        defs["V3 text_to_vision vision-token loss"] = fit["text_to_vision__vision_token_loss"]
        defs["V4 vision_to_text vision-token loss"] = fit["vision_to_text__vision_token_loss"]
        defs["V5 mean of V3, V4 (token-only)"] = (fit["text_to_vision__vision_token_loss"] + fit["vision_to_text__vision_token_loss"]) / 2
    else:
        defs["A0 composite (paper) = .5 ao + .25 ati + .25 tai lm"] = fit["loss_audio"]
        defs["A1 audio_only lm_loss"] = fit["audio_only__lm_loss"]
        defs["A2 audio_text_interleaved lm_loss"] = fit["audio_text_interleaved__lm_loss"]
        defs["A3 text_audio_interleaved lm_loss"] = fit["text_audio_interleaved__lm_loss"]
        defs["A4 audio_only audio-token loss"] = fit["audio_only__audio_token_loss"]
        defs["A5 audio_text_interleaved audio-token loss"] = fit["audio_text_interleaved__audio_token_loss"]
        defs["A6 text_audio_interleaved audio-token loss"] = fit["text_audio_interleaved__audio_token_loss"]
        defs["A7 weighted audio-token loss (.5/.25/.25)"] = (0.5 * fit["audio_only__audio_token_loss"] + 0.25 * fit["audio_text_interleaved__audio_token_loss"]
                                                           + 0.25 * fit["text_audio_interleaved__audio_token_loss"])
    out = {"target": L.MODS[mt]}
    colname = ["loss_text", "loss_vision", "loss_audio"][mt]
    for dn, series in defs.items():
        d2 = fit.copy(); d2[colname] = series
        rows = L.points(d2); Pm, rr = sub_pack(rows, mt)
        u = L.uni_init(rows)
        ymin = float(np.min(Pm["y"])); rng = np.random.default_rng(10 + mt)
        th_full = np.array([MAIN["full"]["theta"][k] for k in L.NAMES])
        starts = random_starts(rng, 14, ymin, u) + [th_full]
        cost, th, _ = fit_target(Pm, mt, th_full, delta=delta, starts=starts)
        e = L.predict_log(th, Pm) - Pm["y"]
        se = gn_se(Pm, mt, th, delta)
        names_t = [L.NAMES[i] for i in target_idx(mt)]
        out[dn] = dict(n=int(len(e)), rmse_log=float(np.sqrt(np.mean(e ** 2))), max_rel_pct=float(100 * np.max(np.abs(np.exp(e) - 1))),
                       huber_cost=cost, mean_loss=float(np.mean(np.exp(Pm["y"]))),
                       theta={k: round(float(th[L.IDX[k]]), 4) for k in names_t}, se={k: round(v, 4) for k, v in se.items()})
        print(target, dn, round(out[dn]["rmse_log"], 5), {k: out[dn]["theta"][k] for k in names_t if k.startswith("v_")}, flush=True)
    save(f"r4_{target}" + ("" if delta == 1e-3 else f"_d{delta:g}"), out)
    return out


# ------------------------------------------------------------------ r3
PAPER = {"E_text": 1.910, "E_vision": 5.670, "E_audio": 4.365, "alpha_text": 0.337, "alpha_vision": 0.568, "alpha_audio": 0.324,
         "beta_text": 0.337, "beta_vision": 0.508, "beta_audio": 0.519, "v_V->T": -0.558, "v_T->V": -0.583, "v_A->T": 0.146,
         "v_T->A": -0.102, "v_A->V": 0.130, "v_V->A": -0.795, "R_V": 0.998, "R_A": 1.758, "c_text": -0.457, "c_vision": -0.846, "c_audio": -1.873}
DELTAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]


def huber_obj(res, delta):
    a = np.abs(res)
    return float(np.sum(np.where(a <= delta, 0.5 * res ** 2, delta * (a - 0.5 * delta))))


def part_r3(di, half):
    """한 delta에서 무작위 시작점 50개 + 2개(단일 모달리티 해, §2의 전체 적합 해)(half 0 또는 1). 대상별 적합(식 10은 대상별로 분리됨). 표 4 계수까지의 거리와 비용."""
    delta = DELTAS[di]
    df = L.load(); fit = df[df.split == "fit"]
    rows = L.points(fit)
    out = {"delta": delta, "half": half, "targets": {}}
    th_paper0 = L.uni_init(rows)
    for k, v in PAPER.items():
        th_paper0[L.IDX[k]] = v
    t0 = time.time()
    for mt in (0, 1, 2):
        Pm, rr = sub_pack(rows, mt)
        idx = target_idx(mt); names_t = [L.NAMES[i] for i in idx]
        ymin = float(np.min(Pm["y"])); rng = np.random.default_rng(1000 * di + 10 * half + mt)
        u = L.uni_init(rows)
        sols = []
        th_full = np.array([MAIN["full"]["theta"][k] for k in L.NAMES])
        # 무작위 시작점 50개에 단일 모달리티 시작점(u)과 §2의 전체 적합 해(th_full)를 더한다(구간마다)
        for s in random_starts(rng, 50, ymin, u) + [th_full]:
            cost, th, r = fit_target(Pm, mt, None, delta=delta, starts=[s], max_nfev=250)
            sols.append((cost, th))
        paper_names = [k for k in PAPER if k in names_t]
        # 표 4와의 거리(표 4에 있는 계수들의 최대 절대 차이)
        rec = []
        for cost, th in sols:
            d = max(abs(th[L.IDX[k]] - PAPER[k]) for k in paper_names)
            rec.append(dict(cost=cost, dist=float(d), theta={k: round(float(th[L.IDX[k]]), 4) for k in names_t}))
        rec.sort(key=lambda z: z["cost"])
        out["targets"][L.MODS[mt]] = dict(
            best_cost=rec[0]["cost"], best_theta=rec[0]["theta"], n_starts=len(rec),
            n_within_1p01_of_best=sum(1 for z in rec if z["cost"] <= 1.01 * rec[0]["cost"]),
            n_within_1p5_of_best=sum(1 for z in rec if z["cost"] <= 1.5 * rec[0]["cost"]),
            closest_to_paper=min(rec, key=lambda z: z["dist"]),
            cost_ratio_of_closest=min(rec, key=lambda z: z["dist"])["cost"] / rec[0]["cost"],
            dist_of_best=rec[0]["dist"],
            spread_among_near_optima={k: [round(min(z["theta"][k] for z in rec if z["cost"] <= 1.5 * rec[0]["cost"]), 3),
                                          round(max(z["theta"][k] for z in rec if z["cost"] <= 1.5 * rec[0]["cost"]), 3)] for k in names_t},
            costs_first_10=[round(z["cost"], 6) for z in rec[:10]])
    out["seconds"] = round(time.time() - t0, 1)
    save(f"r3_d{di}_h{half}", out)
    return out


def part_r3_stationarity():
    """표 4 계수(A, B만 단일 모달리티 점에서 닫힌 식으로 정함)에서 delta별 가우스-뉴턴 한 걸음. 계수가 얼마나 움직이는가."""
    df = L.load(); fit = df[df.split == "fit"]
    rows = L.points(fit)
    th = np.array([MAIN["paper_coeffs_start"]["theta"][k] for k in L.NAMES])
    out = {}
    for di, delta in enumerate(DELTAS):
        out[str(delta)] = {}
        for mt in (0, 1, 2):
            Pm, rr = sub_pack(rows, mt)
            idx = target_idx(mt)
            # A, B(lnA, lnB)는 이 delta에서 다시 맞춘 뒤(나머지는 표 4 값) 걸음을 잰다
            AB = [3 + mt, 6 + mt]
            def f2(x):
                t = th.copy(); t[AB] = x
                return L.predict_log(t, Pm) - Pm["y"]
            lo, hi = L.bounds()
            r = least_squares(f2, th[AB], bounds=(lo[AB], hi[AB]), loss="huber", f_scale=delta, x_scale="jac", max_nfev=200)
            t = th.copy(); t[AB] = r.x
            def res(x):
                tt = t.copy(); tt[idx] = x
                return L.predict_log(tt, Pm) - Pm["y"]
            x0 = t[idx]; n = len(Pm["y"])
            J = np.zeros((n, len(x0)))
            for j in range(len(x0)):
                h = 1e-6 * max(1.0, abs(x0[j]))
                xp = x0.copy(); xp[j] += h; xm = x0.copy(); xm[j] -= h
                J[:, j] = (res(xp) - res(xm)) / (2 * h)
            r0 = res(x0)
            a = np.abs(r0); w = np.where(a <= delta, 1.0, delta / np.maximum(a, 1e-12))
            Jw = J * w[:, None]
            step = -np.linalg.pinv(J.T @ Jw, rcond=1e-10) @ (Jw.T @ r0)
            names_t = [L.NAMES[i] for i in idx]
            out[str(delta)][L.MODS[mt]] = dict(
                rmse_log=float(np.sqrt(np.mean(r0 ** 2))), huber=huber_obj(r0, delta),
                gn_step={k: round(float(s), 3) for k, s in zip(names_t, step) if not k.startswith(("lnA", "lnB"))},
                max_abs_step_over_table4=float(max(abs(s) for k, s in zip(names_t, step) if k in PAPER)))
    save("r3_stationarity", out)
    return out


def part_r3_summary():
    """r3의 두 구간(시작점 50개씩, 합 100개)을 합쳐 delta마다 대상별 최저 비용 해와 표 4에 가장 가까운 해를 합동 지표로 평가."""
    R = json.load(open(RES))
    df = L.load(); fit = df[df.split == "fit"]
    rows = L.points(fit); P = L.pack(rows)
    base = np.array([MAIN["full"]["theta"][k] for k in L.NAMES])
    out = {}
    for di, delta in enumerate(DELTAS):
        halves = [R[f"r3_d{di}_h{h}"] for h in (0, 1)]
        best = base.copy(); close = base.copy()
        rec = {"delta": delta}
        for t in L.MODS:
            tb = min((h["targets"][t] for h in halves), key=lambda z: z["best_cost"])
            tc = min((h["targets"][t]["closest_to_paper"] for h in halves), key=lambda z: z["dist"])
            for k, v in tb["best_theta"].items():
                best[L.IDX[k]] = v
            for k, v in tc["theta"].items():
                close[L.IDX[k]] = v
            rec[t] = dict(best_cost=tb["best_cost"], n_within_1p01_total=sum(h["targets"][t]["n_within_1p01_of_best"] for h in halves),
                          n_within_1p5_total=sum(h["targets"][t]["n_within_1p5_of_best"] for h in halves),
                          best_theta=tb["best_theta"], closest_dist=tc["dist"], closest_cost_ratio=min(h["targets"][t]["cost_ratio_of_closest"] for h in halves))
        # lnA, lnB는 r3 결과에 포함(theta에 lnA_.., lnB_..). 합동 지표
        rec["joint_best"] = L.metrics(best, P); rec["joint_closest_to_paper"] = L.metrics(close, P)
        rec["table4_max_abs_diff_of_best"] = {k: round(abs(best[L.IDX[k]] - v), 3) for k, v in PAPER.items()}
        rec["table4_max_abs_diff_of_closest"] = {k: round(abs(close[L.IDX[k]] - v), 3) for k, v in PAPER.items()}
        out[str(delta)] = rec
    save("r3_summary", out)
    return out


if __name__ == "__main__":
    w = sys.argv[1]
    if w == "r1":
        part_r1()
    elif w == "r2":
        part_r2(sys.argv[2])
    elif w == "r3":
        part_r3(int(sys.argv[2]), int(sys.argv[3]))
    elif w == "r3sum":
        part_r3_summary()
    elif w == "r3s":
        part_r3_stationarity()
    elif w == "r4":
        part_r4(sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 1e-3)
    print(w, "done")
