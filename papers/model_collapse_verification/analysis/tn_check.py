"""절단 정규 모멘트(식 9-12)와 증명이 쓰는 항등식을 수치로 확인한다.

1) m1, m2, m3 닫힌 식 대 직접 적분(scipy.integrate.quad), 논문 식 12를 인쇄된 그대로 옮긴 m3_paper 대 직접 적분.
2) T'(x) = v(x): T(x) = x + m1(a-x, b-x), v(x) = m2(a-x, b-x)를 중심 차분으로 확인(정리 A.2 증명).
3) 식 17의 테일러 계수: d m1(a-x,b-x)/dx = m2 - 1, d m2(a-x,b-x)/dx = m3 (중심 차분).
"""
import json
import os
import sys

import numpy as np
from scipy.integrate import quad
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tn import m3_paper, moments

HERE = os.path.dirname(os.path.abspath(__file__))
intervals = [(-1, 1), (-0.5, 1.5), (-2, 0.3), (0.2, 3), (-0.1, 0.1), (-3, 3)]
rows, err_closed, err_paper = [], 0.0, 0.0
for a, b in intervals:
    m1, m2, m3 = moments(a, b)
    Z = norm.cdf(b) - norm.cdf(a)
    f = lambda k: quad(lambda x: (x - m1) ** k * norm.pdf(x), a, b, epsabs=1e-14, epsrel=1e-14)[0] / Z
    e = max(abs(m1 - quad(lambda x: x * norm.pdf(x), a, b)[0] / Z), abs(m2 - f(2)), abs(m3 - f(3)))
    ep = abs(float(m3_paper(a, b)) - f(3))
    err_closed, err_paper = max(err_closed, e), max(err_paper, ep)
    rows.append(dict(a=a, b=b, m1=float(m1), m2=float(m2), m3=float(m3), err_closed=float(e), err_eq12_printed=float(ep)))

h = 1e-5
fd = []
for a, b in intervals:
    for x in (-0.3, 0.0, 0.4):
        T = lambda t: t + moments(a - t, b - t)[0]
        v = lambda t: moments(a - t, b - t)[1]
        dT = (T(x + h) - T(x - h)) / (2 * h)
        g = lambda t: moments(a - t, b - t)[0]
        dm1 = (g(x + h) - g(x - h)) / (2 * h)
        dv = (v(x + h) - v(x - h)) / (2 * h)
        m1, m2, m3 = moments(a - x, b - x)
        fd.append(dict(a=a, b=b, x=x, Tprime_minus_v=float(dT - v(x)), dm1dx_minus_m2m1=float(dm1 - (m2 - 1)), dvdx_minus_m3=float(dv - m3)))
res = dict(intervals=rows, max_err_closed_form=float(err_closed), max_err_eq12_printed=float(err_paper),
           max_abs_Tprime_minus_v=float(max(abs(r["Tprime_minus_v"]) for r in fd)),
           max_abs_dm1=float(max(abs(r["dm1dx_minus_m2m1"]) for r in fd)), max_abs_dv=float(max(abs(r["dvdx_minus_m3"]) for r in fd)))
json.dump(res, open(os.path.join(HERE, "tn_check_results.json"), "w"), indent=1)
print({k: v for k, v in res.items() if k != "intervals"})
