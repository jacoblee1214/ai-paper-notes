"""결합 생성(Gumbel-max 공유 난수)의 성질을 작은 numpy 몬테카를로로 확인하는 토이. CPU, 1분 안팎.

T1 주변 분포 보존, 일치 확률의 닫힌 식, Harris(FKG) 부등식, 어휘가 다를 때(토큰 문자열 키 대 인덱스 키)
T2 정확도 차이 추정량의 분산: 독립 대 결합, 명제 1의 우변이 맞는 조건(문항 고정 대 문항 무작위)
T3 승률 순위: 논문 예시 재현, 임의 프로필에서 뒤집힘 빈도, 순차이(이김-짐) 순위의 불변성
T4 다단계 생성(에이전트 토이): 궤적이 갈라지면 결합 이득이 줄어드는 정도, 환경 난수 공유의 효과
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
rng = np.random.default_rng(20261207)
res = {}


# ---------------------------------------------------------------- 공통
def gumbel(shape, rng=rng):
    return -np.log(-np.log(rng.random(shape) + 1e-300) + 1e-300)


def agree_closed(p, q):
    """Gumbel-max 결합에서 두 분포가 같은 토큰을 뽑을 확률 = sum_i 1 / sum_k max(p_k/p_i, q_k/q_i)."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    out = 0.0
    for i in range(len(p)):
        if p[i] > 0 and q[i] > 0:
            out += 1.0 / np.sum(np.maximum(p / p[i], q / q[i]))
    return out


def joint_i(p, q, i):
    p, q = np.asarray(p, float), np.asarray(q, float)
    return 1.0 / np.sum(np.maximum(p / p[i], q / q[i]))


# ---------------------------------------------------------------- T1
def t1():
    out = {}
    N = 400_000
    V = 6
    dists = {"p": np.array([.35, .25, .2, .1, .07, .03]),
             "q": np.array([.30, .30, .15, .12, .08, .05]),
             "r": np.array([.05, .05, .1, .2, .25, .35])}
    G = gumbel((N, V))  # 세 모델이 같은 G를 공유
    marg = {}
    for k, d in dists.items():
        tok = np.argmax(np.log(d) + G, axis=1)
        freq = np.bincount(tok, minlength=V) / N
        marg[k] = dict(freq=freq.round(4).tolist(), target=d.tolist(),
                       max_abs_dev=float(np.abs(freq - d).max()), max_z=float((np.abs(freq - d) / np.sqrt(d * (1 - d) / N)).max()))
    out["marginals"] = marg
    toks = {k: np.argmax(np.log(d) + G, axis=1) for k, d in dists.items()}
    agree = {}
    for a, b in (("p", "q"), ("p", "r"), ("q", "r")):
        emp = float((toks[a] == toks[b]).mean())
        agree[f"{a}{b}"] = dict(empirical=emp, closed=agree_closed(dists[a], dists[b]),
                                maximal_coupling=float(np.minimum(dists[a], dists[b]).sum()),
                                independent=float((dists[a] * dists[b]).sum()))
    out["agreement"] = agree

    # Harris(FKG): 어느 두 분포에서도 P(둘 다 i) >= p_i q_i ?  닫힌 식으로 전수 점검
    viol = 0
    worst = 1e9
    cnt = 0
    for _ in range(20000):
        Vn = int(rng.integers(2, 9))
        p = rng.dirichlet(np.ones(Vn) * rng.choice([0.2, 1.0, 5.0]))
        q = rng.dirichlet(np.ones(Vn) * rng.choice([0.2, 1.0, 5.0]))
        for i in range(Vn):
            if p[i] < 1e-9 or q[i] < 1e-9:
                continue
            gap = joint_i(p, q, i) - p[i] * q[i]
            worst = min(worst, gap)
            viol += gap < -1e-12
            cnt += 1
    out["harris"] = dict(checked=cnt, violations=int(viol), min_gap=float(worst))

    # 이진(두 토큰)에서 P(둘 다 1) = min(p, q)  (명제 2의 증명 식 10)
    errs = []
    for _ in range(2000):
        a, b = rng.random(2) * 0.98 + 0.01
        errs.append(abs(joint_i([a, 1 - a], [b, 1 - b], 0) - min(a, b)))
    out["binary_min_identity_maxerr"] = float(max(errs))

    # 어휘가 다를 때: 모델 B는 토큰 0..3만 지원(4,5는 확률 0). 노이즈는 "토큰 문자열" 키로 공유
    pA = dists["p"]
    pB = np.array([.4, .3, .2, .1, 0, 0])
    tokB = np.argmax(np.log(pB + 1e-300) + G, axis=1)  # 지원 밖은 로그확률 -inf 로 사실상 제외
    freqB = np.bincount(tokB, minlength=V) / N
    # 인덱스 키 오류: B의 어휘 순서가 A와 다른데(예: 토크나이저 id 순서가 다름) 인덱스로 노이즈를 붙이면?
    perm = np.array([3, 1, 0, 2, 5, 4])  # B의 id i 는 문자열 perm[i]
    pB_ids = pB[perm]  # id 순서로 본 B의 분포
    tokB_idx = np.argmax(np.log(pB_ids + 1e-300) + G, axis=1)  # 잘못: id를 노이즈 인덱스로 사용
    tokB_idx_str = perm[tokB_idx]  # 문자열로 되돌려 비교
    tokB_str = np.argmax(np.log(pB_ids + 1e-300) + G[:, perm], axis=1)  # 맞음: 문자열 perm[i]의 노이즈를 id i에 붙임
    tokB_str_s = perm[tokB_str]
    tokA = toks["p"]
    out["vocab_mismatch"] = dict(
        marginal_B_with_shared_G=freqB.round(4).tolist(), target_B=pB.tolist(),
        agree_string_keyed=float((tokA == tokB_str_s).mean()), agree_index_keyed=float((tokA == tokB_idx_str).mean()),
        agree_closed=agree_closed(pA, pB), independent_baseline=float((pA * pB).sum()),
        marginal_B_index_keyed=(np.bincount(tokB_idx_str, minlength=V) / N).round(4).tolist())
    return out


# ---------------------------------------------------------------- T2
def t2():
    out = {}
    V = 4  # 토큰 0이 정답
    Q = 400

    def make_profiles(eps, Q=Q, rng=rng):
        base = rng.normal(0, 1.2, (Q, V))
        base[:, 0] += rng.normal(0.5, 1.0, Q)  # 문항 난이도 이질성
        dev = rng.normal(0, 1, (Q, V)) * eps
        sm = lambda z: np.exp(z - z.max(1, keepdims=True)) / np.exp(z - z.max(1, keepdims=True)).sum(1, keepdims=True)
        return sm(base), sm(base + dev)

    rows = []
    for eps in (0.0, 0.1, 0.3, 1.0, 3.0):
        P, Qm = make_profiles(eps)
        pc = P[:, 0]; qc = Qm[:, 0]
        joint = np.array([joint_i(P[i], Qm[i], 0) for i in range(Q)])
        cov_w = joint - pc * qc                       # 문항별 결합 하 공분산 (정확)
        var_a, var_b = pc * (1 - pc), qc * (1 - qc)
        # 문항 고정 시 한 번의 (문항, 시드) 추첨으로 본 점수차 분산
        W_i = (var_a + var_b)                          # 독립: 문항 안 공분산 0
        W_c = (var_a + var_b - 2 * cov_w)
        Bv = np.var(pc - qc)                           # 문항 간 분산 E[d|q]의 분산(두 설계 같음)
        r_row = 1 - (Bv + W_c.mean()) / (Bv + W_i.mean())
        r_within = 1 - W_c.mean() / W_i.mean()
        # 명제 1의 우변: Var_c + 2 Cov(R_m, R_m') (문항 무작위, 문항을 가로질러 센 무조건 공분산)
        Var_c = Bv + W_c.mean()
        cov_uncond = (joint.mean() - pc.mean() * qc.mean())
        prop1_rhs = Var_c + 2 * cov_uncond
        Var_i_true = Bv + W_i.mean()
        # 몬테카를로로 두 설계의 분산 확인 (n 문항 x 1시드로 Δ 추정, 반복)
        n, reps = 200, 3000
        idx = rng.integers(0, Q, (reps, n))
        u = rng.random((reps, n))
        # 독립: 서로 다른 난수. 결합: Gumbel-max 공유
        Gc = gumbel((reps, n, V)); Gi = gumbel((reps, n, V))
        lp, lq = np.log(P[idx]), np.log(Qm[idx])
        ra_c = (np.argmax(lp + Gc, -1) == 0).astype(float); rb_c = (np.argmax(lq + Gc, -1) == 0).astype(float)
        ra_i = (np.argmax(lp + Gc, -1) == 0).astype(float); rb_i = (np.argmax(lq + Gi, -1) == 0).astype(float)
        est_c = (ra_c - rb_c).mean(1); est_i = (ra_i - rb_i).mean(1)
        rows.append(dict(eps=eps, mean_diff=float((pc - qc).mean()),
                         corr_within_c=float(cov_w.mean() / np.sqrt(var_a.mean() * var_b.mean())),
                         r_row_theory=float(r_row), r_within_theory=float(r_within),
                         var_i_theory=float(Var_i_true / n), var_c_theory=float(Var_c / n),
                         var_i_mc=float(est_i.var(ddof=1)), var_c_mc=float(est_c.var(ddof=1)),
                         r_row_mc=float(1 - est_c.var(ddof=1) / est_i.var(ddof=1)),
                         prop1_rhs_total_over_n=float(prop1_rhs / n), cov_uncond=float(cov_uncond), cov_within_mean=float(cov_w.mean()),
                         cov_between_prompts=float(cov_uncond - cov_w.mean())))
    out["rows"] = rows
    return out


# ---------------------------------------------------------------- T3
def winrates(pmat):
    """pmat: (M, Q) 각 모델의 문항별 정답 확률(이진 점수, 정답 토큰 선호). 독립·결합 평균 승률, 순차이."""
    M, Qn = pmat.shape
    WI = np.zeros(M); WC = np.zeros(M)
    for k in range(M):
        for j in range(M):
            if j == k:
                continue
            WI[k] += (pmat[k] * (1 - pmat[j])).mean()
            WC[k] += np.maximum(pmat[k] - pmat[j], 0).mean()
    return WI / 2, WC / 2  # 논문 식 23·25: 1/2 * 평균 (논문은 j에 대해 합한 뒤 1/2, 여기서도 동일)


def t3():
    out = {}
    p = np.array([[0.4, 1.0], [0.48, 0.9], [0.5, 0.89]])  # (모델, 문항 q, q')
    WI, WC = winrates(p)
    out["paper_example"] = dict(accuracy=p.mean(1).tolist(), win_indep=WI.round(5).tolist(), win_coupled=WC.round(5).tolist(),
                                paper_indep=[0.1545, 0.15675, 0.16225], paper_coupled=[0.0525, 0.0225, 0.03])
    # 수식 (23),(25): 1/2 sum_j [...]/2 로 나눠야 논문 값. 위 winrates는 (1/Q) sum 후 /2 이므로 같은 값인지 확인
    # 임의 프로필: 모델 3개, 문항 Q개
    trials = 20000
    flips_top = flips_full = net_flips = 0
    dom_cases = dom_flips = 0
    acc_agree_I = acc_agree_C = 0
    for _ in range(trials):
        Qn = int(rng.integers(2, 12))
        pm = rng.beta(rng.choice([0.5, 1, 3]), rng.choice([0.5, 1, 3]), (3, Qn))
        WI, WC = winrates(pm)
        acc = pm.mean(1)
        rI, rC, rA = np.argsort(-WI), np.argsort(-WC), np.argsort(-acc)
        flips_top += rI[0] != rC[0]
        flips_full += not np.array_equal(rI, rC)
        acc_agree_I += np.array_equal(rI, rA)
        acc_agree_C += np.array_equal(rC, rA)
        # 순차이 = 이김 - 짐 (독립: sum_j (pk-pj); 결합: sum_j (pk-pj)): 정확히 같음
        netI = np.array([sum((pm[k] * (1 - pm[j]) - pm[j] * (1 - pm[k])).mean() for j in range(3) if j != k) for k in range(3)])
        netC = np.array([sum((np.maximum(pm[k] - pm[j], 0) - np.maximum(pm[j] - pm[k], 0)).mean() for j in range(3) if j != k) for k in range(3)])
        net_flips += not np.allclose(netI, netC)
    out["random_profiles"] = dict(trials=trials, rank_flip_top=flips_top / trials, rank_flip_full=flips_full / trials,
                                  net_difference_cases=net_flips, indep_ranking_equals_accuracy=acc_agree_I / trials,
                                  coupled_ranking_equals_accuracy=acc_agree_C / trials)
    # 지배 관계(모든 문항에서 p_k >= p_l)일 때 두 설계의 순서가 같은가
    dom = dom_flips = 0
    for _ in range(20000):
        Qn = int(rng.integers(2, 10))
        base = rng.beta(1, 1, (1, Qn))
        pm = np.vstack([base, np.clip(base + rng.random((1, Qn)) * 0.3, 0, 1), rng.beta(1, 1, (1, Qn))])
        # 모델 1이 모델 0을 모든 문항에서 지배
        WI, WC = winrates(pm)
        dom += 1
        dom_flips += (WI[1] < WI[0]) or (WC[1] < WC[0])
    out["dominance"] = dict(cases=dom, violations=int(dom_flips))
    # 순위 뒤집힘이 필요한 구조: 어떤 문항에서 서로 엇갈려야 함 — 위 예시처럼 q에서는 m1이 최하, q'에서는 최상
    return out


# ---------------------------------------------------------------- T4
def chain(eps, T, S_goal=3, Aact=3, nprompt=24, reps=3000, design="I", env_p=0.8, seed=0):
    """상태 0..S_goal-1. 행동 3개: 0=전진(성공 확률 env_p), 1=제자리, 2=후퇴. 정책 = softmax(logit[m,q,s,:]).
    S_goal 도달(성공)이 보상 1, T단계 안에 못 하면 0.
    design: I 완전 독립 / E 환경 난수만 공유 / C LLM 난수만 결합 / CE 둘 다 공유. 모델 m' = 모델 m + eps*잡음(행동 로짓).
    반환: 문항 안 상관, 두 모델의 성공률, 정확도 차 분산 감소(독립 대비).
    """
    r = np.random.default_rng(seed)
    base = r.normal(0, 0.7, (nprompt, S_goal, Aact)); base[:, :, 0] += r.normal(0.8, 0.8, (nprompt, 1))
    dev = r.normal(0, 1, (nprompt, S_goal, Aact)) * eps
    th = [base, base + dev]
    covs, va, vb, ma, mb = [], [], [], [], []
    for q in range(nprompt):
        rr = np.random.default_rng(1000 * seed + q)
        Gm = [gumbel((reps, T, Aact), rr), None]
        Gm[1] = Gm[0] if design in ("C", "CE") else gumbel((reps, T, Aact), rr)
        Um = [rr.random((reps, T)), None]
        Um[1] = Um[0] if design in ("E", "CE") else rr.random((reps, T))
        R = []
        for m in (0, 1):
            s = np.zeros(reps, int); done = np.zeros(reps, bool)
            for t in range(T):
                act = np.argmax(th[m][q][np.minimum(s, S_goal - 1)] + Gm[m][:, t, :], axis=1)  # logits 에 Gumbel 더해 argmax (softmax 표집과 동일 분포)
                adv = (act == 0) & (Um[m][:, t] < env_p)
                s = np.where(~done, np.where(adv, s + 1, np.where(act == 2, np.maximum(s - 1, 0), s)), s)
                done |= s >= S_goal
            R.append(done.astype(float))
        a, b = R
        covs.append(np.cov(a, b)[0, 1]); va.append(a.var(ddof=1)); vb.append(b.var(ddof=1)); ma.append(a.mean()); mb.append(b.mean())
    rho_w = float(np.mean(covs) / np.sqrt(np.mean(va) * np.mean(vb)))
    return dict(rho_within=rho_w, acc_a=float(np.mean(ma)), acc_b=float(np.mean(mb)),
                W=float(np.mean(va) + np.mean(vb) - 2 * np.mean(covs)), W_indep=float(np.mean(va) + np.mean(vb)))


def t4():
    out = {"rows": []}
    for eps in (0.1, 0.5, 1.5):
        for T in (3, 4, 6, 12, 24):
            base = None
            row = dict(eps=eps, T=T)
            for design in ("I", "E", "C", "CE"):
                r = chain(eps, T, design=design, seed=3)
                row[design] = dict(rho=round(r["rho_within"], 3), acc_a=round(r["acc_a"], 3), acc_b=round(r["acc_b"], 3), var_reduction=round(1 - r["W"] / r["W_indep"], 3) if r["W_indep"] > 0 else None)
            out["rows"].append(row)
            print(f"  T4 eps={eps} T={T}", {d: row[d]["var_reduction"] for d in ("I", "E", "C", "CE")}, flush=True)
    return out


# ---------------------------------------------------------------- T5
def t5():
    """같은 그룹 안 두 팔의 성공률 차 δ를 짝지은 설계로 검출하는 데 필요한 그룹 수(80% 검정력, 양측 5%, z 근사).
    n = (z_a + z_b)^2 (d - δ^2) / δ^2,  d = P(두 팔 결과가 다름) = p1 + p2 - 2 P(둘 다 성공),
    P(둘 다) = p1 p2 + ρ sqrt(p1 q1 p2 q2)  (ρ = 같은 그룹 안 두 팔 결과의 상관: 난수 공유로 높일 수 있는 몫).
    """
    from math import sqrt
    za, zb = 1.959964, 0.841621
    out = []
    for p1 in (0.3, 0.5):
        for delta in (0.10, 0.20):
            p2 = p1 + delta
            for rho in (0.0, 0.1, 0.3, 0.5, 0.8):
                both = p1 * p2 + rho * sqrt(p1 * (1 - p1) * p2 * (1 - p2))
                d = p1 + p2 - 2 * both
                n = (za + zb) ** 2 * (d - delta ** 2) / delta ** 2
                feasible = d >= delta - 1e-9  # 두 이진 변수의 불일치율은 |p1-p2| 이상이어야 한다(상관 상한)
                out.append(dict(p1=p1, delta=delta, rho=rho, d=round(d, 4), feasible=bool(feasible), n_groups=float(np.ceil(n)) if feasible else None))
            # 이진 단일 토큰 최대 결합(P(둘 다) = min(p1,p2) = p1): 명제 4 설정의 상한
            d = p2 - p1
            out.append(dict(p1=p1, delta=delta, rho="min-coupling", d=round(d, 4), n_groups=float(np.ceil((za + zb) ** 2 * (d - delta ** 2) / delta ** 2))))
    return dict(rows=out)


if __name__ == "__main__":
    res["T5"] = t5(); print("T5 done", flush=True)
    res["T1"] = t1(); print("T1 done", flush=True)
    res["T2"] = t2(); print("T2 done", flush=True)
    res["T3"] = t3(); print("T3 done", flush=True)
    res["T4"] = t4(); print("T4 done", flush=True)
    (ROOT / "analysis" / "toy_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({k: res[k] for k in ("T1",)}, ensure_ascii=False)[:2500])
