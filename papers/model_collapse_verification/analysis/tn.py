"""절단 정규분포 모멘트 m1, m2, m3 (논문 식 9-12의 표준화 형태)와 구적."""
import numpy as np
from scipy.stats import norm
from numpy.polynomial.hermite_e import hermegauss


def moments(alpha, beta):
    """N(0,1)을 [alpha, beta]로 절단한 분포의 평균 m1, 분산 m2, 3차 중심적률 m3 (닫힌 식)."""
    alpha = np.asarray(alpha, float)
    beta = np.asarray(beta, float)
    Z = norm.cdf(beta) - norm.cdf(alpha)
    pa, pb = norm.pdf(alpha), norm.pdf(beta)
    m1 = (pa - pb) / Z
    raw2 = 1 + (alpha * pa - beta * pb) / Z
    raw3 = (pa * (alpha**2 + 2) - pb * (beta**2 + 2)) / Z
    m2 = raw2 - m1**2
    m3 = raw3 - 3 * m1 * raw2 + 2 * m1**3
    return m1, m2, m3


def m3_paper(alpha, beta):
    """논문 식 12를 인쇄된 그대로 옮긴 식."""
    Z = norm.cdf(beta) - norm.cdf(alpha)
    pa, pb = norm.pdf(alpha), norm.pdf(beta)
    return (-((beta**2 - 1) * pb - (alpha**2 - 1) * pa) / Z
            - 3 * (pb - pa) * (beta * pb - alpha * pa) / Z**2
            - 2 * (pb - pa) ** 3 / Z**3)


def gh(n=80):
    """E[f(Z)] = sum w f(x) (확률 가중 에르미트 구적)."""
    x, w = hermegauss(n)
    return x, w / w.sum()
