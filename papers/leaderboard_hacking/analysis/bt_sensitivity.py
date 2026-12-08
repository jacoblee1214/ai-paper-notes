"""Leaderboard Hacking(arXiv:2611.14769)의 필요 투표 수를 Bradley-Terry 식에서 직접 유도해 검산한다.

닫힌 식 산술과 작은 선형대수(sympy 정확 계산, 5x5 / 4x4)만 한다. 표집·시뮬레이션은 하지 않는다.
실행: python3 -I analysis/bt_sensitivity.py   -> analysis/bt_sensitivity_results.json

기호: M 모델 수, N 총 투표 수, 균일 완전 설계(모든 쌍이 같은 횟수 n = N / C(M,2), 모두 theta = 0).
BT: P(i>j) = sigma(theta_i - theta_j). Elo = (400 / ln 10) * theta = 173.72 * theta  (arena-rank scale=400, base 10).
"""
import json
import math
from pathlib import Path

import sympy as sp
from scipy import integrate, stats

OUT = Path(__file__).resolve().parent / "bt_sensitivity_results.json"
ALPHA = 400 / math.log(10)  # 173.72 Elo / BT 단위


def uniform_check(M=5):
    """균일 완전 설계: H = w (M I - J), H^+ = (I - J/M) / (w M). 정확 계산으로 항등식을 확인."""
    w = sp.symbols("w", positive=True)
    I = sp.eye(M)
    J = sp.ones(M, M)
    H = w * (M * I - J)
    # 합 0 부분공간 위의 유사 역행렬: (H + J/M)^-1 - J/M ... H는 1을 영공간으로 가진다
    Hp = sp.simplify((H + J / M).inv() - J / M)
    expect = (I - J / M) / (w * M)
    ok_pinv = sp.simplify(Hp - expect) == sp.zeros(M, M)
    # 표적 A=0, 이웃 B=1, C=2. 무관한 표 (B,C) 한 개의 1차 효과: dtheta_A = (y-p)(H+_AB - H+_AC)
    unrelated = sp.simplify(Hp[0, 1] - Hp[0, 2])
    # A가 낀 표 한 개(A 대 C, A 승, p=1/2): dtheta_A = (1-p)(H+_AA - H+_AC)
    direct = sp.simplify(sp.Rational(1, 2) * (Hp[0, 0] - Hp[0, 2]))
    # 같은 표가 B(=1)에 미치는 영향: B 대 C에서 B 패(y=0, p=1/2)
    on_B = sp.simplify((0 - sp.Rational(1, 2)) * (Hp[1, 1] - Hp[1, 2]))
    var_A = sp.simplify(Hp[0, 0])
    return {
        "pinv_matches_closed_form": bool(ok_pinv),
        "unrelated_vote_first_order_effect_on_A": str(unrelated),
        "direct_vote_for_A_effect (w M)^-1 * 1/2": str(direct),
        "vote_against_B_effect_on_B": str(on_B),
        "Var_theta_A": str(var_A),
    }


def borda_first_order(M=5):
    """균일 설계에서 BT 점수방정식의 1차 풀이가 Borda(평균 승률 순위)와 같음을 sympy로 확인."""
    th = sp.symbols(f"t0:{M}")
    wr = sp.symbols(f"r0:{M}")  # 모델 i의 평균 승률 (n_i = (M-1) n 번 중)
    # 점수방정식 1차: sum_{j!=i} n (what_ij - 1/2) = sum_{j!=i} n (th_i - th_j)/4,  sum th = 0
    eqs = []
    for i in range(M):
        lhs = (M - 1) * (wr[i] - sp.Rational(1, 2))
        rhs = sum((th[i] - th[j]) for j in range(M) if j != i) / 4
        eqs.append(sp.Eq(lhs, rhs))
    # sum th = 0 이고 sum_i (wr_i - 1/2) = 0 이어야 정합. 마지막 식을 합 0 조건으로 교체.
    sol = sp.solve(eqs[:-1] + [sp.Eq(sum(th), 0)], th, dict=True)[0]
    closed = {i: sp.simplify(sol[th[i]] - 4 * (M - 1) / M * (wr[i] - sp.Rational(1, 2))) for i in range(M)}
    # 합 0 제약(sum_i wr_i = M/2)을 넣으면 일치해야 한다
    sub = {wr[M - 1]: sp.Rational(M, 2) - sum(wr[:-1])}
    closed_ok = [sp.simplify(closed[i].subs(sub)) == 0 for i in range(M)]
    return {"theta_i = 4(M-1)/M * (winrate_i - 1/2) 와 일치": all(closed_ok)}


def nonuniform_demo():
    """불균일 설계(n_ij가 다름)에서는 무관한 표도 A의 점수에 1차 효과를 준다. 4개 모델, 정확 유리수 계산."""
    # 모델 0=A,1=B,2=C,3=D, 모두 theta=0 (p=1/2, p(1-p)=1/4). 쌍별 표 수 n_ij:
    n = {(0, 1): 40, (0, 2): 40, (0, 3): 10, (1, 2): 80, (1, 3): 40, (2, 3): 10}
    M = 4
    H = sp.zeros(M, M)
    for (i, j), c in n.items():
        w = sp.Rational(c, 4)
        for a, b, s in ((i, i, 1), (j, j, 1), (i, j, -1), (j, i, -1)):
            H[a, b] += s * w
    Hp = (H + sp.ones(M, M) / M).inv() - sp.ones(M, M) / M
    # B 대 C 한 표에서 C가 이김(y=0 for B): dtheta_A = (0 - 1/2)(H+_AB - H+_AC)
    d_A = sp.nsimplify((0 - sp.Rational(1, 2)) * (Hp[0, 1] - Hp[0, 2]))
    # 같은 표에서 A 대 B A 승: dtheta_A
    d_direct = sp.Rational(1, 2) * (Hp[0, 0] - Hp[0, 1])
    return {
        "design n_ij": {str(k): v for k, v in n.items()},
        "무관한 표(B 대 C, C 승)가 theta_A에 주는 1차 효과": float(d_A),
        "직접 표(A 대 B, A 승)가 theta_A에 주는 1차 효과": float(d_direct),
        "비율 |무관/직접|": float(abs(d_A / d_direct)),
    }


def numbers(M, N, label):
    """균일 설계 닫힌 식 값."""
    pairs = M * (M - 1) / 2
    n_pair = N / pairs
    w = n_pair / 4
    wM = w * M
    direct_theta = 0.5 / wM  # (M-1)/N
    assert abs(direct_theta - (M - 1) / N) < 1e-12
    direct_elo = ALPHA * direct_theta
    se_theta = math.sqrt((1 - 1 / M) / wM)
    se_elo = ALPHA * se_theta
    share_A = 2 / M  # 무작위 쌍에 A가 낀 비율
    elo_per_pct_stream = direct_elo * share_A * (0.01 * N)  # 스트림이 N의 1%일 때 A가 받는 직접 표 수 x 효과
    return {
        "label": label, "M": M, "N": N,
        "표 수 per 쌍 n": n_pair,
        "A 직접 표 1개당 theta 증가 = (M-1)/N": direct_theta,
        "A 직접 표 1개당 Elo": direct_elo,
        "SE(theta_A) = sqrt((1-1/M)/(wM)); Elo": se_elo,
        "스트림 N의 1%(무작위 쌍)가 A에 주는 직접 Elo (=347(1-1/M)/100)": elo_per_pct_stream,
        "SE 1개(Elo)를 만들 스트림 비율": se_elo / (elo_per_pct_stream * 100),
        "10 Elo를 만들 직접 표 수 (A 선택 표)": 10 / direct_elo,
        "10 Elo를 만들 스트림 표 수(무작위 쌍, 직접 효과만)": 10 / direct_elo / share_A,
        "10 Elo의 스트림 비율": 10 / direct_elo / share_A / N,
    }


def stream_flip_compression():
    """휴리스틱의 '무관한 표' 부분: 뒤집힌 표를 비율 f만큼 더하면 쌍별 승률 p -> p' = (p + f(1-p))/(1+f)."""
    f = [0.01, 0.02, 0.05, 0.10]
    return {str(x): {"p-1/2 축소 배율 (1-f)/(1+f)": (1 - x) / (1 + x)} for x in f}


def expected_max_normal(k):
    """k개 독립 표준정규의 기댓값 최대 E[max] = k * integral z phi(z) Phi(z)^(k-1) dz (수치 적분)."""
    f = lambda z: k * z * stats.norm.pdf(z) * stats.norm.cdf(z) ** (k - 1)
    return integrate.quad(f, -10, 10)[0]


def winners_curse(k=40, ns=(20, 50, 100, 300), p=0.5):
    """언어 40개(최소 20전투) 중 관측 승률이 가장 높은 언어를 고르면 참 승률이 같아도 생기는 상향 편의."""
    e = expected_max_normal(k)
    out = {"k": k, "E[max z]": round(e, 3)}
    for n in ns:
        se = math.sqrt(p * (1 - p) / n)
        out[f"n={n}"] = {"SE": round(se, 3), "기대 최대 승률 편의(+)": round(e * se, 3)}
    return out


def gap_to_places(elo_gap, elo_per_place):
    return elo_gap / elo_per_place


def main():
    res = {
        "uniform_complete_design_exact": uniform_check(5),
        "borda_first_order": borda_first_order(5),
        "nonuniform_demo_4models": nonuniform_demo(),
        "arena100k": numbers(55, 100_000, "논문 자료: 55 모델, 약 100K 표 (균일 설계 근사)"),
        "live_text": numbers(300, 5_000_000, "논문 §5 언급: 라이브 텍스트 약 300 모델, >5M 표 (균일 설계 근사)"),
        "flip_compression": stream_flip_compression(),
        "winners_curse_language_selection": winners_curse(),
        "winners_curse_k20": winners_curse(k=20),
    }
    # 논문 그림에서 읽은 값(눈금 읽기 오차 있음, 05 아님): 장소당 Elo, 표 수당 장소
    # 그림 3 오른쪽 축: 15칸 상승 = 약 60 Elo, 그림 1 아래: 14~15칸 = 약 48~50 Elo
    elo_per_place = {"그림 3(프롬프트)": 60 / 15, "그림 1 아래(휴리스틱)": 49 / 14.5, "그림 4(조합 최대 45칸)": 175 / 45}
    # 그림 6 아래(휴리스틱): 읽은 점 (칸, 표 수)
    fig6_heur = [(0, 0), (2, 2200), (5, 5000), (7, 5500), (10, 7500), (12, 8200), (14, 9000)]
    fig6_greedy = [(0, 0), (3, 2900), (5, 4500), (7.5, 6500), (12, 8500), (17, 9600)]
    a = res["arena100k"]
    pred_elo_per_vote = a["스트림 N의 1%(무작위 쌍)가 A에 주는 직접 Elo (=347(1-1/M)/100)"] / (0.01 * a["N"])
    res["figure_readings"] = {"elo_per_place": elo_per_place, "fig6_heuristic(places,votes)": fig6_heur, "fig6_greedy(places,votes)": fig6_greedy}
    out = {}
    for name, e in elo_per_place.items():
        votes_per_place_pred = e / pred_elo_per_vote
        out[name] = {"Elo/칸": round(e, 2), "예측 표/칸(균일·직접만)": round(votes_per_place_pred)}
    res["pred_votes_per_place"] = out
    # 그림 6 기울기: 2칸 이후 구간의 평균 표/칸
    s = (fig6_heur[-1][1] - fig6_heur[1][1]) / (fig6_heur[-1][0] - fig6_heur[1][0])
    res["observed_votes_per_place_heuristic(fig6)"] = round(s)
    res["ratio_pred_over_obs (3.5~4 Elo/칸 기준)"] = round((3.5 / pred_elo_per_vote) / s, 2), round((4.0 / pred_elo_per_vote) / s, 2)
    # 순위 구간 폭: 두 이웃의 차 SE ~ sqrt(2) SE, 95% => 1.96*sqrt(2)*SE / (Elo/칸)
    se = a["SE(theta_A) = sqrt((1-1/M)/(wM)); Elo"]
    res["rank_noise"] = {
        "SE_elo": se,
        "이웃 차의 95% 반폭 Elo (1.96*sqrt2*SE)": 1.96 * math.sqrt(2) * se,
        "그 폭을 칸으로(3.5 Elo/칸)": 1.96 * math.sqrt(2) * se / 3.5,
        "그 폭을 칸으로(4.0 Elo/칸)": 1.96 * math.sqrt(2) * se / 4.0,
        "2K 표(스트림 2%)의 직접 Elo": 2 * a["스트림 N의 1%(무작위 쌍)가 A에 주는 직접 Elo (=347(1-1/M)/100)"],
        "10K 표(스트림 10%)의 직접 Elo": 10 * a["스트림 N의 1%(무작위 쌍)가 A에 주는 직접 Elo (=347(1-1/M)/100)"],
    }
    # 기권 허용 시 표 수 대 열람 수: 10 Elo
    d = a["10 Elo를 만들 직접 표 수 (A 선택 표)"]
    L = res["live_text"]
    res["abstain_views"] = {
        "arena100k: 10 Elo = 직접 표": d, "필요 열람(=직접표 x M/2)": d * 55 / 2,
        "live: 10 Elo = 직접 표": L["10 Elo를 만들 직접 표 수 (A 선택 표)"], "필요 열람": L["10 Elo를 만들 직접 표 수 (A 선택 표)"] * 300 / 2,
    }
    # 이웃 간격이 모델 수에 반비례하면(범위 R Elo 고정) 1칸당 필요 스트림 비율
    for Rng in (250, 350):
        res[f"fraction_per_place_range{Rng}"] = {
            "M=55": (Rng / 55) / 347 , "M=300": (Rng / 300) / 347,
        }
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
