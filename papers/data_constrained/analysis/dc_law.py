"""데이터 제약 스케일링 법칙(논문 3절, 식 5, 6, 14, 15, 17, 부록 A)의 최소 구현. numpy만 쓴다.

- effective(U, R, Rstar): 식 13, 반복 R번의 유효량 U + U R* (1 - exp(-R/R*)).
- loss(N, D, U, p): 식 14와 15. N=파라미터 수, D=처리한 총 토큰, U=고유 토큰.
- COEF: 부록 B와 식 17의 값(C4에서 적합). 저자 공개 README의 소수점 아래 자릿수까지 쓴다.
"""
import numpy as np

COEF = dict(a=6.255414, b=7.3049974, e=0.6254804, alpha=0.3526596, beta=0.3526596,
            rd_star=15.387756, rn_star=5.309743)


def effective(U, R, Rstar):
    """식 13. Rstar가 inf이면 U(1+R)로 줄어든다(감쇠 없음)."""
    U = np.asarray(U, dtype=float)
    R = np.asarray(R, dtype=float)
    if np.isinf(Rstar):
        return U * (1.0 + R)
    return U + U * Rstar * (1.0 - np.exp(-R / Rstar))


def geometric_exact(U, R, delta):
    """식 10. 반복마다 가치가 (1-delta)배로 줄어드는 등비급수의 합(R은 정수가 아니어도 됨)."""
    return U + (1 - delta) * U * (1 - (1 - delta) ** R) / delta


def chinchilla_consts(c=COEF):
    A, B, E = np.exp(c["a"]), np.exp(c["b"]), np.exp(c["e"])
    al, be = c["alpha"], c["beta"]
    G = (al * A / (be * B)) ** (1.0 / (al + be))
    return A, B, E, al, be, G


def n_opt_from_d(D, c=COEF):
    """식 15의 UN 상한: Dopt=D가 되는 계산량에서의 Nopt = (D G)^(beta/alpha) G."""
    A, B, E, al, be, G = chinchilla_consts(c)
    return (np.asarray(D, dtype=float) * G) ** (be / al) * G


def loss(N, D, U, c=COEF, rd_star=None, rn_star=None):
    """식 14. rd_star, rn_star를 주면 그 값을 쓰고 inf를 주면 감쇠 없음."""
    A, B, E, al, be, G = chinchilla_consts(c)
    rd_star = c["rd_star"] if rd_star is None else rd_star
    rn_star = c["rn_star"] if rn_star is None else rn_star
    N, D, U = (np.asarray(x, dtype=float) for x in (N, D, U))
    RD = np.maximum(D / U - 1.0, 0.0)
    UN = np.minimum(N, n_opt_from_d(U, c))
    RN = np.maximum(N / UN - 1.0, 0.0)
    Neff = effective(UN, RN, rn_star)
    Deff = effective(U, RD, rd_star)
    return E + A / Neff ** al + B / Deff ** be


def chinchilla_opt(C, c=COEF):
    """식 3과 21. 계산량 C(FLOPs)에서 Chinchilla 최적 N, D."""
    A, B, E, al, be, G = chinchilla_consts(c)
    return G * (C / 6) ** (be / (al + be)), (1 / G) * (C / 6) ** (al / (al + be))


def constrained_opt(C, U, c=COEF, n_grid=4000):
    """고유 토큰 U 제약 아래 계산량 C에서 식 14를 최소화하는 (N, D). N 격자 탐색, D = C/(6N)."""
    Ns = np.geomspace(1e6, 1e12, n_grid)
    Ds = C / (6 * Ns)
    ok = Ds >= U            # 한 에폭보다 적게 보는 것은 제외
    Ls = np.where(ok, loss(Ns, np.maximum(Ds, U), U, c), np.inf)
    i = int(np.argmin(Ls))
    return float(Ns[i]), float(Ds[i]), float(Ls[i])
