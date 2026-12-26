"""Large Language Monkeys (arXiv:2407.21787 v3) 표 재계산과 식 검산.

문항별 결과 파일(300 MB~1.3 GB)은 받지 않았으므로, 논문에 인쇄된 수치와 닫힌 식만 쓴다.
난수·표집·시뮬레이션은 쓰지 않는다(이항 합과 감마 함수의 정확 계산).
실행: OMP_NUM_THREADS=1 python3 -I analysis/recompute.py   -> analysis/recompute_results.json
"""
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.special import betaln, gammaln
from scipy.stats import binom

OUT = Path(__file__).resolve().parent / "recompute_results.json"
R = {}


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 2), round(100 * (c + h), 2)]


# ---------------------------------------------------------------- 1. 인쇄 수치의 정수 복원
def nearest_frac(pct, n):
    k = round(pct / 100 * n)
    return k, round(100 * k / n, 2)


ints = {}
for name, pct, n in [
    ("MATH 8B-Instruct coverage@10k 98.44", 98.44, 128),
    ("MATH 8B-Instruct 최선 선택 41.41", 41.41, 128),
    ("MATH 8B-Instruct 최선 선택 시작 40.50", 40.50, 128),
    ("MATH 8B-Instruct coverage@100 82.9", 82.9, 128),
    ("CodeContests Gemma-2B pass@10k 7.1", 7.1, 140),
    ("SWE-Lite 56.00 (전체 300)", 56.00, 300),
    ("SWE-Lite 43.00 (SOTA 단일, 300)", 43.00, 300),
    ("SWE-Lite 26.67 (300)", 26.67, 300),
    ("SWE-Lite 24.67 (300)", 24.67, 300),
    ("SWE-Lite 54.14 (flaky 제외 266)", 54.14, 266),
    ("SWE-Lite 41.35 (266)", 41.35, 266),
    ("SWE-Lite 24.81 (266)", 24.81, 266),
    ("SWE-Lite 23.31 (266)", 23.31, 266),
    ("Table1 GPT-4o 24.00 (300)", 24.00, 300),
    ("Table1 Claude 26.70 (300)", 26.70, 300),
    ("Table1 DeepSeek pass@5 29.62 (300)", 29.62, 300),
    ("SWE-Lite DeepSeek pass@1 15.9 (300)", 15.9, 300),
]:
    k, back = nearest_frac(pct, n)
    ints[name] = {"k": k, "n": n, "k/n %": back, "인쇄 %": pct, "일치": abs(back - pct) < 0.006 + (0.05 if pct in (15.9, 82.9, 7.1, 40.50) else 0)}
R["정수 복원"] = ints
R["정수 복원 해설"] = (
    "41.41 = 53/128, 98.44 = 126/128 은 정수 문항 수와 맞는다. 40.50 과 82.9 는 128의 배수가 아니다"
    "(평균 pass@k 추정값이라 분수). 15.9 와 29.62 도 300의 배수가 아니고 기대 pass@k 다."
    "GPT-4o 24.00(=72/300)은 그림 2·9의 24.67(=74/300)과 2문항 차이로 다르다."
)

# ---------------------------------------------------------------- 2. 표 1 비용 산술
t1 = {}
for name, per, n_att, solved, total in [
    ("DeepSeek-Coder-V2-Instruct", 0.0072, 5, 29.62, 10.8),
    ("GPT-4o", 0.13, 1, 24.00, 39),
    ("Claude 3.5 Sonnet", 0.17, 1, 26.70, 51),
]:
    issues = 300
    t1[name] = {
        "시도당 x 시도 수 x 300": round(per * n_att * issues, 2),
        "인쇄 총비용": total,
        "해결 문항(300 x %)": round(solved / 100 * issues, 1),
        "해결 1건당 달러": round(total / (solved / 100 * issues), 3),
        "상대 총비용(인쇄 기준 10.8)": round(total / 10.8, 2),
    }
t1["v1 표 1"] = {"DeepSeek-V2-Coder-Instruct 0.008x5x300": 12.0, "GPT-4o 39/12": round(39 / 12, 2), "v1 상대": 3.25, "v3 상대": 3.6}
R["표1 비용"] = t1

# ---------------------------------------------------------------- 3. 표 2 (CoT 사람 채점) 합계
rows = [(5, 15, 11, 1, 3), (10, 30, 27, 3, 0), (29, 30, 28, 2, 0), (84, 30, 30, 0, 0)]
tot = [sum(r[i] for r in rows) for i in range(5)]
R["표2 합계"] = {
    "문항 합": tot[0],
    "채점 CoT": tot[1],
    "올바른 CoT": tot[2],
    "틀린 CoT": tot[3],
    "정답 라벨 오류 CoT": tot[4],
    "올바른/채점": [tot[2], tot[1], round(100 * tot[2] / tot[1], 2), wilson(tot[2], tot[1])],
    "행 합 검산(올+틀+라벨오류=채점)": [r[2] + r[3] + r[4] == r[1] for r in rows],
    "pass@1 0-10% 행: 라벨 오류 제외 올바른/나머지": [11, 12, round(100 * 11 / 12, 1), wilson(11, 12)],
    "pass@1 평균의 구간 하·상한(구간 하한·상한 대입)": [
        round(100 * (5 * 0 + 10 * .10 + 29 * .25 + 84 * .75) / 128, 1),
        round(100 * (5 * .10 + 10 * .25 + 29 * .75 + 84 * 1.0) / 128, 1),
    ],
    "해설": "3개 CoT를 문항별로 묶어 채점했으므로 CoT는 독립이 아니다. 문항 수준(0-10% 행 5문항)의 구간은 넓다.",
}

# ---------------------------------------------------------------- 4. Wilson 구간: 128문항, 140문항, 300문항
R["Wilson 95%"] = {
    "MATH coverage@10k 126/128": wilson(126, 128),
    "MATH 최선 선택 53/128": wilson(53, 128),
    "GSM8K 70B coverage 127/128 (라벨 오류 1문항)": wilson(127, 128),
    "CodeContests Gemma-2B pass@10k 10/140": wilson(10, 140),
    "CodeContests 정답 해가 테스트 실패 35/122": wilson(35, 122),
    "SWE-Lite flaky 34/300": wilson(34, 300),
    "SWE-Lite pass@250 168/300": wilson(168, 300),
    "SWE-Lite 단일 SOTA 129/300": wilson(129, 300),
    "SWE-Lite Claude 단일 80/300": wilson(80, 300),
    "SWE-Lite GPT-4o 단일 74/300": wilson(74, 300),
}
R["Wilson 해설"] = (
    "SWE-Lite 56%(168/300)와 단일 SOTA 43%(129/300)는 같은 300문항이지만 다른 시스템·다른 방식이라 짝지은 검정을 할 수 없다. "
    "13%p 차이의 독립 근사 z 는 아래."
)
p1, p2, n = 168 / 300, 129 / 300, 300
se = math.sqrt(p1 * (1 - p1) / n + p2 * (1 - p2) / n)
R["SWE-Lite 56 대 43 독립 근사"] = {"차이 %p": round(100 * (p1 - p2), 2), "SE %p(독립 가정, 짝지으면 더 작거나 같음 불명)": round(100 * se, 2), "z": round((p1 - p2) / se, 2)}

# ---------------------------------------------------------------- 5. pass@k 추정량(식 1): 정확한 기대값
def pass_at_k_unbiased(n_, c, k):
    if n_ - c < k:
        return 1.0
    # 안정형: 1 - prod_{i=n-c+1}^{n} (1 - k/i)
    return 1.0 - float(np.prod(1.0 - k / np.arange(n_ - c + 1, n_ + 1)))


def pass_at_k_comb(n_, c, k):
    return 1.0 - math.comb(n_ - c, k) / math.comb(n_, k)


chk = {}
maxdiff = 0.0
for n_ in (20, 100):
    for c in range(0, n_ + 1, 3):
        for k in (1, 2, 5, 10, 20):
            if k <= n_:
                maxdiff = max(maxdiff, abs(pass_at_k_unbiased(n_, c, k) - pass_at_k_comb(n_, c, k)))
chk["안정형 대 조합형 최대 차이"] = maxdiff

bias_rows = []
for n_, p, k in [(100, 0.02, 10), (100, 0.02, 50), (100, 0.05, 20), (100, 0.01, 100), (1000, 0.002, 100)]:
    cs = np.arange(0, n_ + 1)
    pm = binom.pmf(cs, n_, p)
    true = 1 - (1 - p) ** k
    e_unb = float(sum(pm[c] * pass_at_k_unbiased(n_, int(c), k) for c in cs))
    e_naive = float(sum(pm[c] * (1 - (1 - c / n_) ** k) for c in cs))
    bias_rows.append({"n": n_, "p": p, "k": k, "참값 1-(1-p)^k": round(true, 6), "식 1 기대값": round(e_unb, 6), "plug-in 기대값": round(e_naive, 6), "plug-in 편향": round(e_naive - true, 6)})
chk["이항 정확 합(문항 하나의 성공률 p, n회 표집)"] = bias_rows
chk["k=n 일 때"] = "식 1 은 'C>0 이면 1, 아니면 0' 이 된다(pass@10000 의 n=10000 점은 분산 감소가 없다)."
R["pass@k 추정량"] = chk

# ---------------------------------------------------------------- 6. 인쇄된 거듭제곱 적합 대 인쇄된 점
def cov(a, b, k):
    return math.exp(a * k ** b)


fit_rows = []
for name, a, b, pts in [
    ("Gemma-2B CodeContests (그림 10)", -8.54, -0.14, [(1, 0.0002), (10000, 0.071)]),
    ("Pythia-160M MATH (그림 10)", -6.43, -0.27, [(1, 0.0027), (10000, 0.57)]),
    ("Llama-3-8B-Instruct MATH (그림 5)", -1.33, -0.43, [(100, 0.829), (10000, 0.9844)]),
    ("DeepSeek-Coder-V2 SWE-Lite (그림 10)", -1.74, -0.21, [(1, 0.159), (250, 0.56)]),
]:
    for k, obs in pts:
        pred = cov(a, b, k)
        # 인쇄 a, b 의 반올림(±0.005) 민감도
        lo = min(cov(a + da, b + db, k) for da in (-0.005, 0.005) for db in (-0.005, 0.005))
        hi = max(cov(a + da, b + db, k) for da in (-0.005, 0.005) for db in (-0.005, 0.005))
        fit_rows.append({"설정": name, "k": k, "인쇄된 coverage": obs, "식 3 예측": round(pred, 4), "차이 %p": round(100 * (pred - obs), 2), "a,b 반올림 범위": [round(lo, 4), round(hi, 4)]})
R["식 3 대 인쇄 점"] = fit_rows
R["식 3 해설"] = (
    "k=1 에서 식 3 은 exp(a) 로 고정돼 pass@1 을 거의 못 맞춘다(Pythia 0.16% 대 0.27%, DeepSeek 17.5% 대 15.9%). "
    "k=10^4 에서 Gemma-2B CodeContests 는 9.5% 대 7.1% 로 2.4%p 높다. 40개 로그 간격 점의 평균 오차(그림 5: 0.002-0.03)는 이런 끝점 오차를 평균 낸 값이다."
)

# ---------------------------------------------------------------- 7. 지수 b 의 의미: 미해결 비율의 감소 속도
b_rows = []
for name, b in [("MATH Llama-3-8B-Inst", -0.43), ("MATH Llama-3-70B-Inst", -0.46), ("CodeContests Llama-3-8B-Inst", -0.11), ("CodeContests Llama-3-70B-Inst", -0.11), ("MiniF2F Llama-3-8B-Inst", -0.08), ("Pythia-70M MATH", -0.18), ("Pythia-12B MATH", -0.35), ("GSM8K Llama-3-8B-Inst", -0.87)]:
    alpha = -b
    b_rows.append({"설정": name, "b": b, "미해결 비율을 절반으로 줄이는 표본 배수 2^(1/|b|)": round(2 ** (1 / alpha), 1), "10배 줄이는 배수 10^(1/|b|)": float(f"{10 ** (1 / alpha):.3g}")})
R["b와 표본 배수"] = b_rows
R["b와 표본 배수 해설"] = "-log c 가 k^b 로 줄면 coverage 가 1 에 가까운 구간에서 미해결 비율 1-c 도 거의 k^b 로 준다. |b|=0.11 이면 절반 줄이기에 약 500배의 표본이 든다."

# ---------------------------------------------------------------- 8. 이질성에서 거듭제곱이 나오는 이유(베타 분포의 정확 계산)
def beta_cov(alpha, beta, k):
    # E[(1-p)^k] with p ~ Beta(alpha, beta) = B(alpha, beta+k)/B(alpha, beta)
    return 1.0 - math.exp(betaln(alpha, beta + k) - betaln(alpha, beta))


beta_rows = []
for alpha, beta_ in [(0.43, 1.0), (0.43, 3.0), (0.11, 1.0), (0.11, 3.0)]:
    C = math.exp(gammaln(alpha + beta_) - gammaln(beta_))  # 1-c ~ C k^-alpha
    for k in (10, 100, 1000, 10000):
        exact = 1 - beta_cov(alpha, beta_, k)
        asym = C * k ** (-alpha)
        beta_rows.append({"Beta(α,β)": [alpha, beta_], "k": k, "정확 1-coverage": round(exact, 6), "점근 C k^-α": round(asym, 6), "상대 오차 %": round(100 * (asym - exact) / exact, 2), "pass@1=α/(α+β)": round(alpha / (alpha + beta_), 4)})
R["베타 이질성"] = beta_rows
R["베타 해설"] = (
    "문항별 성공률 p 의 분포가 p→0 에서 p^(α-1) 꼴이면 1-coverage(k) = B(α,β+k)/B(α,β) ~ [Γ(α+β)/Γ(β)] k^-α. "
    "따라서 거듭제곱 지수는 가장 어려운 문항들의 성공률 질량이 0 근처에 얼마나 쌓였는지(α)이고 모델 크기 자체가 아니다. "
    "k=1 근처에서는 이 점근식이 맞지 않는다(pass@1=α/(α+β) 와 exp(-C) 가 다름)."
)

# ---------------------------------------------------------------- 9. FLOPs 식(§2.3)와 같은 FLOPs 에서의 8B 대 70B(인쇄 적합 사용)
def flops_per_token(n_params, layers, dim, ctx):
    return 2 * (n_params + 2 * layers * dim * ctx)


def total_flops(n_params, layers, dim, prompt, decode):
    f = sum(flops_per_token(n_params, layers, dim, t) for t in range(1, prompt + 1))
    f += sum(flops_per_token(n_params, layers, dim, t + prompt) for t in range(1, decode + 1))
    return f


m8 = (8.03e9, 32, 4096)
m70 = (70.6e9, 80, 8192)
fl = {}
for prompt, decode in [(800, 300), (1500, 512)]:
    f8, f70 = total_flops(*m8, prompt, decode), total_flops(*m70, prompt, decode)
    fl[f"prompt {prompt}, decode {decode}"] = {"8B 1샘플 FLOPs": f"{f8:.3e}", "70B 1샘플 FLOPs": f"{f70:.3e}", "70B/8B": round(f70 / f8, 2)}
    ratio = f70 / f8
    rows2 = []
    for k8 in (1, 10, 100, 1000, 10000):
        k70 = k8 / ratio
        if k70 < 1:
            rows2.append({"8B k": k8, "70B k(같은 FLOPs)": round(k70, 3), "비고": "70B 는 1샘플도 못 함"})
            continue
        rows2.append({"8B k": k8, "70B k": round(k70, 2), "8B coverage(식3, MATH)": round(cov(-1.33, -0.43, k8), 4), "70B coverage(식3, MATH)": round(cov(-0.75, -0.46, k70), 4),
                      "8B coverage(식3, CodeContests)": round(cov(-3.88, -0.11, k8), 4), "70B coverage(식3, CodeContests)": round(cov(-2.52, -0.11, k70), 4)})
    fl[f"prompt {prompt}, decode {decode}"]["같은 FLOPs 비교"] = rows2
R["FLOPs"] = fl
R["FLOPs 해설"] = (
    "식 3 에 인쇄된 (a,b)를 넣으면 MATH 에서 같은 FLOPs 에 8B 가 70B 보다 높고 CodeContests 에서 70B 가 높다는 그림 4 서술과 방향이 같다. "
    "모델 구조값(8B: 32층, 4096; 70B: 80층, 8192)과 프롬프트·디코딩 길이는 우리 가정이다(논문 값 아님)."
)

# ---------------------------------------------------------------- 10. 검증기 오탐의 증폭: 1-(1-f)^k
amp = []
for f in (0.0005, 0.001, 0.005, 0.01, 0.05):
    amp.append({"틀린 표본이 통과할 확률 f": f, **{f"k={k}": round(1 - (1 - f) ** k, 4) for k in (1, 5, 50, 250)}})
R["오탐 증폭"] = amp
R["오탐 증폭 해설"] = (
    "문항에 정답 표본이 하나도 없어도 틀린 표본이 검증을 통과할 확률이 f 이면 k개 중 하나라도 통과할 확률은 1-(1-f)^k. "
    "표본마다 독립이라는 가정이고 약한 테스트는 같은 문항의 틀린 패치끼리 상관이 클 수 있어 실제는 다르다. 논문은 SWE-bench Lite 의 오탐률을 재지 않았다."
)
# flaky 다수결(11회) 가 오탐을 얼마나 줄이는가
fl_rows = []
for q in (0.1, 0.3, 0.5):
    maj = float(binom.sf(5, 11, q))  # 11회 중 6회 이상 통과
    fl_rows.append({"한 번 실행의 통과 확률 q": q, "11회 다수결 통과 확률": round(maj, 4), "표본 250개 중 하나라도(독립 가정)": round(1 - (1 - maj) ** 250, 4)})
R["flaky 다수결"] = fl_rows

# ---------------------------------------------------------------- 11. 같은 호출 수 재시도 통제 팔의 기대 이득(닫힌 식)
ctrl = []
for name, ps in [
    ("모든 시나리오 p=0.9", [0.9] * 4),
    ("p 가 (0.1,0.5,0.9,0.99) 로 갈림", [0.1, 0.5, 0.9, 0.99]),
    ("p 가 (0,0,0.5,1.0): 두 시나리오는 아예 못 풂", [0, 0, 0.5, 1.0]),
    ("모두 p=1(천장)", [1.0] * 4),
    ("모두 p=0.05", [0.05] * 4),
]:
    ps = np.array(ps)
    row = {"설정": name, "pass@1": round(float(ps.mean()), 4)}
    for k in (2, 3, 5):
        row[f"pass@{k}"] = round(float((1 - (1 - ps) ** k).mean()), 4)
        row[f"재시도 이득 pass@{k}-pass@1"] = round(row[f"pass@{k}"] - row["pass@1"], 4)
    ctrl.append(row)
R["재시도 통제 팔 닫힌 식"] = ctrl
R["재시도 통제 팔 해설"] = "다시 뽑아서 생기는 이득 = E[1-(1-p)^k] - E[p]. 천장(p=1)에서도, 전부 못 푸는(p=0) 문항에서도 0이고 중간 p 에서 크다. 이 값이 정보 팔의 효과가 넘어야 할 기준선이다."

OUT.write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT)
