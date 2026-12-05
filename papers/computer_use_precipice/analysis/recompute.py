"""Computer Use at the Edge of the Statistical Precipice (arXiv:2605.08261) 재계산.

T1  pass@k 추정량의 정확식과 리플레이 기대 성공률 (Fraction 정확 열거)
T2  리플레이 기대 성공률이 깨지는 조건 (불안정 리플레이, 확률적 초기 상태, 상태 의존 궤적)의 닫힌 식과 몬테카를로 점검
T3  표 1의 정수 복원, 리플레이 대 원 에이전트 비교의 표본 오차(Wilson, Fisher, McNemar 범위, Holm)
T4  표 1 수치에 맞는 k 역산 (Beta 이질성 모형), 리플레이의 pass^k
T5  Wald 대 Wilson의 포함률 (부록 M.1 보정 분포)
T6  그림 2a의 Claude 대 Gemini: 겹침 대 짝지은 차이
T7  부록 표들의 산술 점검 (표 4, 5, 7, 시나리오 수, 구성 수)

실행: OMP_NUM_THREADS=1 python3 -I recompute.py  (결과: recompute_results.json). 입력은 논문에서 옮긴 상수이다.
"""
import json
from fractions import Fraction
from math import comb, sqrt
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.optimize import brentq
from scipy.special import betaln

HERE = Path(__file__).resolve().parent
OUT = {}


def pass_at_k_hat(c, n, k):
    return 1 - Fraction(comb(n - c, k), comb(n, k))


def pass_pow_k_hat(c, n, k):
    return Fraction(comb(c, k), comb(n, k))


def binom_pmf(n, c, p):
    return comb(n, c) * p**c * (1 - p) ** (n - c)


# ---------------- T1: 정확식 ----------------
def t1():
    ps = [Fraction(i, 10) for i in range(11)]
    bad_at, bad_pow, cases = 0, 0, 0
    for n in range(1, 9):
        for k in range(1, n + 1):
            for p in ps:
                cases += 1
                e_at = sum(binom_pmf(n, c, p) * pass_at_k_hat(c, n, k) for c in range(n + 1))
                e_pw = sum(binom_pmf(n, c, p) * pass_pow_k_hat(c, n, k) for c in range(n + 1))
                if e_at != 1 - (1 - p) ** k:
                    bad_at += 1
                if e_pw != p**k:
                    bad_pow += 1
    # 리플레이: 과제 하나에서 앞 k번 롤아웃 중 하나라도 성공이면 그 궤적을 저장 -> 성공 확률 1-(1-p)^k
    bad_rep = 0
    for k in range(1, 9):
        for p in ps:
            # 정확 열거: 2^k 가지 성공/실패 패턴
            tot = Fraction(0)
            for mask in range(2**k):
                s = bin(mask).count("1")
                w = p**s * (1 - p) ** (k - s)
                tot += w * (1 if s > 0 else 0)
            if tot != 1 - (1 - p) ** k:
                bad_rep += 1
    OUT["T1"] = {
        "cases_n_le_8": cases,
        "pass_at_k_unbiased_mismatch": bad_at,
        "pass_pow_k_unbiased_mismatch": bad_pow,
        "replay_expected_equals_1_minus_q_pow_k_mismatch(k<=8,p11)": bad_rep,
    }


# ---------------- T2: 깨지는 조건 ----------------
def t2():
    rng = np.random.default_rng(0)
    N = 1_000_000
    res = []
    # 과제별 p: 이질적(Beta(0.7, 1.0)), 평균 약 0.41
    p = rng.beta(0.7, 1.0, size=N)
    for k in (1, 2, 3, 5, 10):
        closed = float(np.mean(1 - (1 - p) ** k))
        succ = rng.random((N, k)) < p[:, None]
        any_s = succ.any(axis=1)
        # (a) 결정적 리플레이: 저장된 궤적은 항상 재성공
        mc_det = float(any_s.mean())
        # (b) 불안정 리플레이 q=0.95
        q = 0.95
        mc_flaky = float((any_s & (rng.random(N) < q)).mean())
        # (c) 상태 의존 궤적, 초기 상태 M개 균등: 새 상태가 저장 당시 상태와 같을 때만 성공
        M = 10
        mc_state = float((any_s & (rng.integers(0, M, N) == rng.integers(0, M, N))).mean())
        # (d) 과제의 phi 비율은 상태와 무관한 궤적(고정 위치 탐색 등), 나머지는 상태 의존
        phi = 0.15
        indep = rng.random(N) < phi
        ok = np.where(indep, True, rng.integers(0, M, N) == rng.integers(0, M, N))
        mc_mix = float((any_s & ok).mean())
        res.append(
            {
                "k": k,
                "pass_at_k_closed": closed,
                "replay_mc_deterministic": mc_det,
                "replay_mc_flaky_q0.95": mc_flaky,
                "closed_flaky": closed * q,
                "replay_mc_state_specific_M10": mc_state,
                "closed_state_specific": closed / M,
                "replay_mc_mixed_phi0.15_M10": mc_mix,
                "closed_mixed": closed * (phi + (1 - phi) / M),
            }
        )
    OUT["T2"] = {"N_tasks": N, "p_dist": "Beta(0.7,1.0)", "rows": res}


# ---------------- T3: 표 1 ----------------
def wilson(k, n, z=1.959964):
    ph = k / n
    c = (ph + z * z / (2 * n)) / (1 + z * z / n)
    w = z / (1 + z * z / n) * sqrt(ph * (1 - ph) / n + z * z / (4 * n * n))
    return c - w, c + w


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return float(min(1.0, 2 * stats.binom.cdf(min(b, c), n, 0.5)))


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    m = len(ps)
    adj = [None] * m
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i]))
        adj[i] = run
    return adj


def t3():
    tab = {"OSWorld": (70.6, 71.1), "MobileWorld": (32.7, 41.5), "DigiWorld": (45.7, 6.90)}
    # 표 1 정수 복원: 단일 실행 n개 과제에서 k/n 이 두 퍼센트를 모두 만드는가
    recov = {}
    for name, (a, b) in tab.items():
        ns_both = []
        for n in range(20, 1200):
            ka = [k for k in range(n + 1) if round(100 * k / n, 1) == a]
            kb = [k for k in range(n + 1) if round(100 * k / n, 1) == b]
            if ka and kb:
                ns_both.append(n)
        recov[name] = {"smallest_n_both_integer": ns_both[:6]}
    recov["OSWorld"]["n369_k_for_70.6"] = [k for k in range(370) if round(100 * k / 369, 1) == 70.6]
    recov["OSWorld"]["n369_k_for_71.1"] = [k for k in range(370) if round(100 * k / 369, 1) == 71.1]
    recov["OSWorld"]["n369_70.6_exact_count"] = 0.706 * 369
    recov["OSWorld"]["n361_k_for_70.6_71.1"] = (
        [k for k in range(362) if round(100 * k / 361, 1) == 70.6],
        [k for k in range(362) if round(100 * k / 361, 1) == 71.1],
    )
    recov["MobileWorld"]["n96_exact_count"] = (0.327 * 96, 0.415 * 96)
    recov["MobileWorld"]["n96_k_for_32.7"] = [k for k in range(97) if round(100 * k / 96, 1) == 32.7]
    recov["MobileWorld"]["n96_k_for_41.5"] = [k for k in range(97) if round(100 * k / 96, 1) == 41.5]
    recov["MobileWorld"]["n96xr_multiple_runs"] = {
        str(r): bool(
            [k for k in range(96 * r + 1) if round(100 * k / (96 * r), 1) == 32.7]
            and [k for k in range(96 * r + 1) if round(100 * k / (96 * r), 1) == 41.5]
        )
        for r in range(1, 11)
    }
    recov["DigiWorld"]["n7740_k_for_45.7_6.9"] = (
        [k for k in range(7741) if round(100 * k / 7740, 1) == 45.7][:3],
        [k for k in range(7741) if round(100 * k / 7740, 2) == 6.90][:3],
    )
    OUT["T3_recover"] = recov

    # 비교: (원 에이전트 %, 리플레이 %, n)
    # (원 에이전트 %, 리플레이 %, n, 차이 과제 수 후보). 표 1의 퍼센트는 n=369, 96에서 정수 개수가 아니라 차이 개수를 범위로 둔다.
    cmp_in = {
        "OSWorld(n=369)": (70.6, 71.1, 369, (2, 3)),
        "MobileWorld(n=96)": (32.7, 41.5, 96, (8, 9)),
        "DigiWorld(n=7740 롤아웃 가정)": (45.7, 6.90, 7740, (3003,)),
    }
    rows, p_fisher, p_best = [], [], []
    for name, (a, b, n, ds) in cmp_in.items():
        ka, kb = round(a / 100 * n), round(b / 100 * n)
        wa, wb = wilson(ka, n), wilson(kb, n)
        d_use = ds[0]
        # 비짝 Fisher: 차이 과제 수 d 를 만드는 가장 가까운 정수 쌍으로 계산
        kb_f = ka + d_use if b > a else ka - d_use
        fisher = float(stats.fisher_exact([[ka, n - ka], [kb_f, n - kb_f]])[1])
        best = {str(d): mcnemar_exact(d, 0) for d in ds}  # 불일치 쌍이 d뿐인 가장 유리한 짝
        mc = {str(d): {f"c={c}": mcnemar_exact(d + c, c) for c in (0, 1, 2, 4, 8, 16)} for d in ds}
        rows.append(
            {
                "cmp": name,
                "k_source": ka,
                "k_replay_used_for_wilson": kb,
                "diff_pp_printed": round(b - a, 2),
                "diff_tasks_candidates": list(ds),
                "wilson_source": [round(100 * x, 1) for x in wa],
                "wilson_replay": [round(100 * x, 1) for x in wb],
                "fisher_unpaired_p(d=%d)" % d_use: fisher,
                "mcnemar_best_case_p(c=0)": best,
                "mcnemar_by_c(b=d+c)": mc,
            }
        )
        p_fisher.append(fisher)
        p_best.append(max(best.values()))
    for r, hf, hb in zip(rows, holm(p_fisher), holm(p_best)):
        r["holm_fisher"] = hf
        r["holm_mcnemar_best(worst d)"] = hb
    OUT["T3_compare"] = rows
    # 0.5%p 차이를 비짝 이표본 비율검정으로 가르는 데 필요한 과제 수(검정력 80%, 양측 5%)
    for p0 in (0.706,):
        dlt = 0.005
        n_need = 2 * (1.959964 + 0.841621) ** 2 * p0 * (1 - p0) / dlt**2
        OUT["T3_n_needed_for_0.5pp_unpaired"] = n_need


# ---------------- T4: k 역산, pass^k ----------------
def beta_pass_at_k(m, conc, k):
    a, b = m * conc, (1 - m) * conc
    return 1 - np.exp(betaln(a, b + k) - betaln(a, b))


def beta_pass_pow_k(m, conc, k):
    a, b = m * conc, (1 - m) * conc
    return np.exp(betaln(a + k, b) - betaln(a, b))


def t4():
    out = {}
    for name, (m, target) in {"OSWorld": (0.706, 0.711), "MobileWorld": (0.327, 0.415)}.items():
        rows = {}
        for conc in (0.5, 1, 2, 4, 10, 100):
            f = lambda k: beta_pass_at_k(m, conc, k) - target
            try:
                kstar = brentq(f, 1.0, 200.0) if f(1.0) < 0 else 1.0
            except ValueError:
                kstar = None
            rows[str(conc)] = {"k_real_to_reach_replay": kstar, "pass@2": float(beta_pass_at_k(m, conc, 2)), "pass@3": float(beta_pass_at_k(m, conc, 3))}
        out[name] = {"source_mean": m, "replay_target": target, "by_concentration": rows}
    OUT["T4_k_inversion"] = out
    # 리플레이의 pass^k: 저장 성공 과제에서 p=1(결정적) -> pass^k(replay)=pass@k(source), 원 에이전트의 pass^k=E[p^k]
    tab = []
    for conc in (1, 4):
        for k in (1, 2, 4, 8):
            tab.append(
                {
                    "conc": conc,
                    "k": k,
                    "source_pass@k": float(beta_pass_at_k(0.5, conc, k)),
                    "source_pass^k": float(beta_pass_pow_k(0.5, conc, k)),
                    "replay_pass^k_deterministic_env": float(beta_pass_at_k(0.5, conc, k)),
                }
            )
    OUT["T4_replay_pass_pow_k(source mean 0.5, fixed storing k=k)"] = tab
    # 상태 의존 궤적에서 새 상태마다 과제당 성공 확률은 1/M 이므로 pass^k_eval(replay) = pass@k_store(source) * M^-k_eval (저장 k=4, conc=4, 평균 0.5, M=10)
    OUT["T4_replay_pass^k_state_specific_M10_kstore4"] = {str(k): 10.0 ** (-k) * float(beta_pass_at_k(0.5, 4, 4)) for k in (1, 2, 4)}
    # 치환 점검: DigiWorld 리플레이/원 에이전트 비율로 본 상태 무관 궤적의 상한 비율
    OUT["T4_digiworld_implied_phi_upper(k=1,M->inf)"] = 6.90 / 45.7


# ---------------- T5: Wald 대 Wilson 포함률 ----------------
def coverage(R, mix, z=1.959964, grid=200_001):
    # mix: [(weight, a, b)]; p 위의 적분은 격자 합(중점)
    p = (np.arange(grid) + 0.5) / grid
    dens = np.zeros_like(p)
    for w, a, b in mix:
        logd = (a - 1) * np.log(p) + (b - 1) * np.log1p(-p) - betaln(a, b)
        dens += w * np.exp(logd)
    dens /= dens.sum()
    cov_wald = np.zeros_like(p)
    cov_wil = np.zeros_like(p)
    for k in range(R + 1):
        pk = np.exp(
            np.log(comb(R, k)) + k * np.log(p) + (R - k) * np.log1p(-p)
        )
        ph = k / R
        hw = z * sqrt(ph * (1 - ph) / R)
        wl, wu = wilson(k, R, z)
        cov_wald += pk * ((p >= ph - hw) & (p <= ph + hw))
        cov_wil += pk * ((p >= wl) & (p <= wu))
    return float((dens * cov_wald).sum()), float((dens * cov_wil).sum())


def t5():
    mix = [(0.68, 0.5, 3.5), (0.32, 3.5, 0.5)]  # 부록 M.1: 0/3 -> Beta(0.5,3.5), 3/3 -> Beta(3.5,0.5)
    rows = []
    for R in (1, 2, 3, 5, 10, 20):
        cw, cl = coverage(R, mix)
        rows.append({"R": R, "wald": cw, "wilson": cl})
    OUT["T5_coverage_prior68_32"] = rows
    # 대조: 고정 p에서 R=3 포함률 (Wilson이 모든 p에서 95%가 아님)
    z = 1.959964
    fixed = {}
    for p0 in (0.02, 0.1, 0.3, 0.5, 0.9):
        cw = cl = 0.0
        for k in range(4):
            pk = comb(3, k) * p0**k * (1 - p0) ** (3 - k)
            ph = k / 3
            hw = z * sqrt(ph * (1 - ph) / 3)
            wl, wu = wilson(k, 3, z)
            cw += pk * (ph - hw <= p0 <= ph + hw)
            cl += pk * (wl <= p0 <= wu)
        fixed[str(p0)] = {"wald": cw, "wilson": cl}
    OUT["T5_fixed_p_R3"] = fixed


# ---------------- T6: 그림 2a 짝짓기 ----------------
def t6():
    cia = {"Claude Opus 4.6": (0.455, 0.390, 0.505), "Gemini 3 Pro": (0.525, 0.460, 0.572), "GPT-5.4": (0.106, 0.073, 0.129)}
    se = {k: (hi - lo) / (2 * 1.959964) for k, (m, lo, hi) in cia.items()}
    res = {"se_from_CI_width": se}
    d = cia["Gemini 3 Pro"][0] - cia["Claude Opus 4.6"][0]
    rows = []
    for rho in (0.0, 0.3, 0.5, 0.7, 0.9):
        sd = sqrt(se["Claude Opus 4.6"] ** 2 + se["Gemini 3 Pro"] ** 2 - 2 * rho * se["Claude Opus 4.6"] * se["Gemini 3 Pro"])
        z = d / sd
        rows.append({"rho_between_models(suite_score_correlation_proxy)": rho, "se_diff": sd, "z": z, "p_two_sided": float(2 * stats.norm.sf(abs(z)))})
    res["claude_vs_gemini_diff"] = d
    res["by_rho"] = rows
    res["ci_overlap_claude_gemini"] = [max(0.390, 0.460), min(0.505, 0.572)]
    # 비대칭: 점추정에서 구간 끝까지
    res["asymmetry(lower_dist, upper_dist)"] = {k: (round(m - lo, 3), round(hi - m, 3)) for k, (m, lo, hi) in cia.items()}
    OUT["T6"] = res


# ---------------- T7: 산술 ----------------
def t7():
    sc = {"Email": (12, 7), "Messaging": (19, 1), "Payment": (16, 11), "Banking": (19, 18), "E-Commerce": (18, 40), "QwikShop": (22, 2), "Auction": (27, 6), "Music": (14, 0), "Video": (12, 16), "Eats": (9, 5), "Ryde": (11, 9), "Flight": (7, 10), "Transit": (13, 19), "SmartHome": (21, 6), "Parking": (17, 0)}
    tot = {"action": sum(a for a, _ in sc.values()), "ir": sum(b for _, b in sc.values()), "all": sum(a + b for a, b in sc.values())}
    stated_tot = {k: a + b for k, (a, b) in sc.items()}
    printed = [19, 20, 27, 37, 58, 24, 33, 14, 28, 14, 20, 17, 32, 27, 17]
    per_app_ok = [stated_tot[k] == v for k, v in zip(sc, printed)]
    domains = {"Comm": [19, 20], "Fin": [27, 37], "Shop": [58, 24, 33], "Ent": [14, 28], "OnDem": [14, 20], "Travel": [17, 32], "Smart": [27, 17]}
    dom_sums = {k: sum(v) for k, v in domains.items()}
    dom_printed = {"Comm": 39, "Fin": 64, "Shop": 115, "Ent": 42, "OnDem": 34, "Travel": 49, "Smart": 44}
    mad = {
        "Instance": [.200, .165, .146, .156, .233, .112, .083, .249, .346, .109, .140, .162, .290, .247, .154],
        "Data": [.190, .136, .123, .132, .222, .073, .133, .274, .300, .104, .157, .170, .239, .204, .110],
        "Theme": [.138, .133, .145, .116, .224, .051, .144, .203, .308, .090, .118, .156, .249, .223, .114],
        "UI": [.170, .087, .123, .137, .211, .061, .129, .229, .244, .065, .107, .081, .246, .181, .084],
    }
    OUT["T7"] = {
        "table5_totals": tot,
        "table5_per_app_total_matches_printed": all(per_app_ok),
        "domain_sums_match_table4": dom_sums == dom_printed,
        "scenarios_304_plus_83": 304 + 83,
        "configs_per_scenario_3.2M/387": 3_200_000 / 387,
        "instances_x_1000_vs_3.2M": {"4300x10x10x10": 4300 * 1000, "ratio_3.2M_over_that": 3_200_000 / (4300 * 1000)},
        "table7_means_recomputed": {k: round(float(np.mean(v)), 3) for k, v in mad.items()},
        "table7_means_printed": {"Instance": .186, "Data": .171, "Theme": .161, "UI": .144},
        "fig1c_regret_diff": 9.8 - 6.0,
        "rollouts_stated_387x20": 387 * 20,
        "rollouts_implied_by_M1_19500_cfg_x3_over_3_models": 19500 / 3 * 3,
        "configs_per_scenario_implied": 19500 / 3 / 387,
        "per_scenario_outcomes_stated_57_vs_implied": 19500 / 3 / 387 * 3,
        "mobileworld_exclusions_sum": 40 + 41 + 16 + 8,
        "mobileworld_subset": 201 - (40 + 41 + 16 + 8),
        "mobileworld_categories_listed": 11,
        "mobileworld_categories_stated": 7,
        "digiworld_domains_section5_vs_appN": [7, 5],
    }


def main():
    t1(); t2(); t3(); t4(); t5(); t6(); t7()
    (HERE / "recompute_results.json").write_text(json.dumps(OUT, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print("ok")


if __name__ == "__main__":
    main()
