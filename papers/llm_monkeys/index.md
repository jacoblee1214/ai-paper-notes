---
title: "Large Language Monkeys를 다시 검증했습니다: coverage 곡선은 인쇄 수치와 맞지만, SWE-bench Lite 56%는 오라클 선택기의 상한입니다"
date: 2026-12-26
venue: "학회 표기 없음 (arXiv)"
venue_note: "ICLR·ICML·NeurIPS 2025–2026 공식 목록 JSON에서 제목으로 검색해 이 논문이 없음을 확인했습니다(2026-12-26; ICML 2025 구두에 제목이 비슷한 후속 논문 'How Do Large Language Monkeys Get Their Power (Laws)?'가 있으나 다른 논문). TMLR는 웹 검색 한 번으로 기록을 찾지 못했습니다. 분석은 arXiv v3(2024-12-30) 기준입니다."
tags: [테스트 시 계산, 반복 표집, pass@k, 검증기, SWE-bench, 검증 모드]
paper: "Large Language Monkeys: Scaling Inference Compute with Repeated Sampling (arXiv:2407.21787)"
code: "https://github.com/ScalingIntelligence/large_language_monkeys"
summary: "모델을 문제마다 여러 번 독립으로 뽑으면 하나라도 맞는 문항의 비율(coverage)이 표본 수와 함께 오른다는 논문을 인쇄된 수치와 닫힌 식으로 다시 계산했습니다. 인쇄 수치는 문항 수 분모의 정수로 복원되고, 식 3의 끝점은 0.3-2.4%p 어긋나며 지수 b는 문항별 성공 확률의 이질성으로 설명됩니다. SWE-bench Lite의 56%는 정답 테스트를 보는 선택기의 상한이고 단일 시도 43%와 선택 권한이 다르며, 검증기의 거짓 양성은 재지 않았고 하나라도 통과 구조가 그것을 키웁니다. 공식 코드는 생성과 판정만 담고 MATH 생성은 limit을 무시합니다."
---

# Large Language Monkeys를 다시 검증했습니다

*Large Language Monkeys: Scaling Inference Compute with Repeated Sampling*(Brown, Juravsky, Ehrlich, Clark, Le, Ré, Mirhoseini; Stanford·Oxford·Google DeepMind)는 문제마다 같은 모델에서 독립 표본을 최대 10,000개 뽑아, **하나라도 맞는 문항의 비율(coverage)**이 표본 수와 함께 오르는지 잽니다. 정답을 가려내는 **precision**은 별개 문제라고 나누고, 자동 검증기가 없으면 다수결·보상 모델이 coverage를 따라가지 못한다고 보고합니다. 이 글은 논문에 인쇄된 수치와 닫힌 식으로 다시 계산한 기록입니다. 저자의 표본 파일(22개, 333 MB–1.27 GB)은 크기 때문에 받지 않았고, **모델 추론, 학습, API 호출, 코드 실행, 가중치 다운로드는 하지 않았습니다.** 논문 그림은 arXiv CC BY 4.0이라 차트 세 장을 출처와 함께 넣었습니다.

## 인쇄된 수치는 문항 수 분모의 정수로 복원됩니다

![논문 그림 2 (Brown 외, CC BY 4.0)](images/paper_fig2.png)

*논문 그림 2(CC BY 4.0). 다섯 과제의 coverage.*

98.44% = 126/128, 선택 방법의 최고 41.41% = 53/128, SWE-bench Lite 56.00% = 168/300, flaky 34문항을 뺀 54.14% = 144/266으로 인쇄 값이 모두 정수 문항 수로 복원됩니다. 표 1의 비용도 0.0072×5×300 = 10.8달러 등으로 맞습니다(v1은 0.008, 12달러였고 v2에서 고쳐졌습니다). 맞지 않는 곳은 표 1의 GPT-4o 24.00%(72/300)와 그림 2·9의 24.67%(74/300)입니다. pass@k 추정량(식 1)은 정확한 이항 합으로 불편임을 확인했고, k = N인 끝점에서는 "한 번이라도"의 지시함수가 되어 분산 감소가 없습니다.

## 식 3은 곡선 적합이고, 지수 b는 이질성입니다

![식 3 끝점 검산](images/own_fit_points.png)

인쇄된 (a, b)로 `exp(a·k^b)`를 계산하면 Gemma-2B CodeContests는 k = 10,000에서 7.1% 대신 9.5%이고 다른 세 설정은 0.3–1.9%p 어긋납니다. 전체 곡선에 맞춘 적합이라 작은 k로 큰 k를 예측하는 시험은 없습니다. 문항별 성공 확률 p가 Beta(α, β)를 따르면 `1 − coverage(k) = B(α, β+k)/B(α, β) ≈ [Γ(α+β)/Γ(β)]·k^(−α)`가 되어 b = −α가 정확히 나오고(k = 100에서 상대 오차 0.3%), 문항 하나에서는 실패율이 지수로 줄어도 0 근처에 쌓인 어려운 문항들이 집계를 거듭제곱으로 만듭니다. 이후 문헌(arXiv:2502.17578)도 같은 설명을 합니다.

![지수 b와 표본 배수](images/own_b_cost.png)

미해결 비율을 절반으로 줄이는 표본 배수 2^(1/|b|)는 MATH(b = −0.43)에서 5배, CodeContests(−0.11)에서 545배, MiniF2F(−0.08)에서 5,800배입니다. 같은 "거듭제곱 법칙"이어도 외삽의 쓸모는 b에 따라 크게 다릅니다.

## 선택 방법의 정체는 크기가 커서 성립합니다

![논문 그림 7 (CC BY 4.0)](images/paper_fig7.png)

*논문 그림 7(CC BY 4.0). 다수결·보상 모델 선택과 coverage.*

MATH 8B-Instruct에서 coverage 98.4%, 다수결·보상 모델 선택 41.4%입니다. 다만 곡선 끝의 "40.50% → 41.41%"는 128문항 중 약 1.2문항이고, 그림의 표준편차는 문항 수의 불확실성이 아니라 표본 부분집합 100개의 변동입니다. 보상 모델은 하나(ArmoRM)만 시험했습니다.

## SWE-bench Lite의 56%는 오라클 선택기의 상한입니다

15.9%(k = 1)에서 56%(k = 250)로 오르는 SWE-bench Lite 결과(168/300, Wilson 95% 50.3–61.5)는 표본 중 하나라도 평가 테스트를 통과하는 문항의 비율입니다. 평가 테스트는 에이전트에게 주어지는 것이 아니므로 이것은 정답 테스트를 보는 선택기의 해결률이고, 하나를 골라 제출하는 단일 시도 SOTA 43%와는 선택 권한이 다릅니다. 저자는 flaky 테스트(34/300 = 11.3%)와 거짓 음성(CodeContests에서 정답 해가 실패하는 문항 35/122)을 재었지만 **거짓 양성(틀린 패치가 통과)은 SWE-bench Lite에서 재지 않았습니다.** "하나라도 통과" 구조는 작은 거짓 양성률을 키웁니다.

![오탐의 증폭](images/own_fp_amplify.png)

정답 표본이 없는 문항에서 틀린 표본 하나가 통과할 확률이 0.5%이면 표본이 독립일 때 250개 중 하나라도 통과할 확률은 71%입니다(산술 예시이고 데이터가 아닙니다). 표 1의 "DeepSeek 5표본이 더 싸다"도 오라클 pass@5 대 단일 시도의 비교이고 선택 비용이 들어 있지 않습니다.

## 다시 뽑아서 생기는 이득

![재시도 이득](images/own_retry_gain.png)

같은 호출 수만큼 다시 뽑아서 생기는 이득은 E[1−(1−p)^k] − E[p]이고, 천장(p = 1)과 불가능(p = 0)에서는 0, 중간 p에서 큽니다. 어떤 개입의 효과를 같은 호출 수의 반복 시도와 비교하려면 이 값이 기준선이 됩니다.

## 공식 코드는 생성과 판정만 담습니다

코드(Apache-2.0, 커밋 `ed2bdb0`)에는 pass@k 추정, 적합, 다수결, 보상 모델, SWE-bench Lite가 없습니다. MATH 생성 스크립트는 `limit`으로 자른 목록을 만들고 쓰지 않아 전체 5,000문항을 돌고, 프롬프트 예시는 4개(논문 5), GSM8K few-shot 기본값은 2(논문 5), `top_p` 기본값은 0.95(논문은 nucleus 미사용)입니다. 논문 설정과 코드 기본값이 다르므로 명령 기록이 없으면 설정을 확정할 수 없습니다.

## 인용할 때

- "coverage가 표본 수와 함께 오른다"는 인용할 수 있지만 식 3의 외삽은 예측 시험이 없습니다.
- SWE-bench Lite 56%는 "오라클 선택의 coverage"로 인용하고 단일 시도 43%와 같은 값으로 비교하지 않습니다.
- 선택 방법의 정체는 128문항, 보상 모델 하나의 결과입니다.

자세한 표 재계산, 코드 대조 D1–D11, 주장 검증 C1–C12는 `analysis/`의 문서에 있습니다.

## 자료

- [통합 리포트(HTML)](report/report_public.html)
- [01. 논문 분석: Large Language Monkeys (arXiv:2407.21787)](analysis/01_paper_analysis.md)
- [02. 선행 연구와 관계: Large Language Monkeys (arXiv:2407.21787)](analysis/02_prior_work.md)
- [03. 재계산과 검정: Large Language Monkeys (arXiv:2407.21787 v3)](analysis/03_analysis.md)
- [04. 논문 대 공식 코드, 주장 검증: Large Language Monkeys (arXiv:2407.21787 v3)](analysis/04_code_verification.md)
