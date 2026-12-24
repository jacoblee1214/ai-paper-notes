---
title: "말로 낸 확신은 어디서 보정되었나: Lin 외 2022의 표를 다시 계산했습니다"
date: 2026-12-24
venue: "TMLR 2022"
venue_note: "OpenReview TMLR 항목(openreview.net/forum?id=8s8K2UZGTZ, Accepted by TMLR, 승인 2022-10-17)에서 제목·저자 확인(2026-12-24). 분석은 arXiv v2(2022-06-13) 기준이고 v1과 본문 텍스트가 같습니다. TMLR 카메라레디 PDF는 접근 차단으로 받지 못했습니다."
tags: [말한 확신, 보정, CalibratedMath, GPT-3, 평가 통계, 검증 모드]
paper: "Teaching Models to Express Their Uncertainty in Words (arXiv:2205.14334)"
code: "https://github.com/sylinrl/CalibratedMath"
summary: "GPT-3를 미세조정해 자기 답의 확신을 숫자·단어로 말하게 하고 분포 이동 아래의 보정을 잰 Lin, Hilton, Evans(TMLR 2022)의 표 1·2·4·5를 공식 생성기 코드와 함께 다시 계산했습니다. 상수 기준선의 항등식으로 풀 정확도를 역산하면 표들이 정합합니다. 그러나 말한 숫자의 우위는 Multi-answer 한 칸에서만 크고(평가 기본률 상수 대비 +9.9%), Multiply-divide에서는 로짓이 앞서며 말한 숫자는 기본률 상수보다 나쁩니다. Multi-answer는 하위 과제 16개이고, 공식 저장소는 시드 없는 생성기뿐입니다."
---

# 말로 낸 확신은 어디서 보정되었나

*Teaching Models to Express Their Uncertainty in Words*(Lin, Hilton, Evans, TMLR 2022)는 GPT-3(175B)를 미세조정해 "Confidence: 61%"처럼 자기 답의 정답 확률을 말하게 한 첫 보고로 자주 인용됩니다. 훈련은 정답이 하나인 덧셈·뺄셈(Add-subtract)이고, 평가는 정답이 여럿인 Multi-answer와 더 어려운 Multiply-divide입니다. 지표는 MSE(브라이어 점수)와 MAD(구간별 |정확도 − 확신|의 평균)입니다. 이 글은 논문의 인쇄 표와 공식 과제 생성기(`configs.py`)에서 다시 계산한 결과입니다. 모델 호출, 학습, 설치는 하지 않았습니다.

## 표들은 서로 맞습니다

상수 예측 c의 MSE는 E[(c−y)²] = a(1−a) + (c−a)²(a는 평가 정확도)이고 구간이 하나라 MAD = |a−c|입니다(sympy로 확인). 표 1의 상수 기준선 두 칸에서 풀 정확도를 거꾸로 풀면 Add-subtract 26.5%, Multiply-divide 17.7%, Multi-answer 57.6%이고, 표 5의 상수 행에서 따로 풀어도 0.2~0.5%p 안에서 같습니다. 표 1의 숫자 판 행은 표 4와, 표 2의 "말한 확률" 행은 표 4의 단어 판 행과 같습니다(표 2는 숫자 판이 아니라 단어 판). 전사 오류의 징후는 없습니다.

## 우위는 한 칸에서만 큽니다

![MSE 대 평가 기본률](images/own_mse_vs_base.png)

점선은 평가 정확도를 아는 상수의 MSE, a(1−a)입니다. Multi-answer(점선 24.4)에서 말한 숫자는 22.0으로 두 로짓(37.4, 33.7)과 훈련 상수(34.1)를 크게 이깁니다. 그러나 점선 대비 기술 점수 1 − MSE/a(1−a)는 +9.9%입니다. Multiply-divide(점선 14.6)에서는 말한 숫자 15.5가 점선 위이고(−6.3%) 훈련 상수 15.3과 구분되지 않으며, 두 로짓(10.4, 11.7)이 MSE로 3.8~5.1%p, MAD로 9.6~11.9%p 앞섭니다. 논문은 이 칸을 "상수와 같다"고 쓰고 로짓의 우위를 문장으로는 말하지 않습니다.

![기술 점수](images/own_skill_vs_base.png)

훈련과 평가를 뒤집은 표 5에서는 Multi-answer의 다섯 설정이 모두 기본률 상수보다 25~80% 나쁩니다.

## 표본 오차 안인가

공식 `main()`은 하위 과제마다 100문항을 뽑습니다. 논문에 평가 문항 수가 없어 이를 가정하면 Multi-answer 1,600, Multiply-divide 7,100입니다. 문항별 제곱 오차가 [0,1]에 있다는 것만 쓰는 최악의 95% 한계는 짝 차이에서 Multi-answer ±4.4%p, Multiply-divide ±1.6%p입니다.

![짝 차이와 한계](images/own_pair_gaps.png)

Multi-answer의 11.7~15.4%p 격차와 Multiply-divide에서 로짓이 앞서는 3.8~5.1%p는 문항 표본 오차로 설명되지 않습니다. 반면 표 2의 "말한 확률 대 로지스틱 회귀"는 Multi-answer MSE에서 0.7%p 차이로 구분되지 않고, 표 5의 Multi-answer 1.1%p 차이도 안입니다. 이 한계는 하한입니다. 평가 하위 과제가 고정된 설계라 Multi-answer는 하위 과제 16개(그중 6개가 "배수")이고, 미세조정은 한 번이라 학습 실행 간 분산이 없습니다. 표 2의 "말한 확률" 행은 숫자 판(22.0)보다 약한 단어 판(29.0)입니다.

## MAD에는 잡음 바닥이 있습니다

![MAD와 잡음 바닥](images/own_mad_floor.png)

논문에는 구간 수 K가 없고 공식 코드는 20(분위수)입니다. 완전 보정이어도 n=1,600에서 약 3.6~4.5%p의 MAD가 나옵니다(정규 근사). 상수 기준선은 구간이 하나라 이 바닥이 거의 없습니다. 단어 판은 출력값이 다섯 개뿐이라 유효 구간이 최대 다섯 개라서 숫자 판과 같은 K로 계산한 MAD가 아닙니다(코드를 읽은 추정, 실행하지 않음).

## 라벨과 재현성

- 훈련 라벨은 개별 문항의 정오가 아니라 **하위 과제 100문항의 평균 정확도**(표준오차 최대 ±5%p)입니다. 모델이 맞히는 것은 과제 유형별 난이도로 환원될 수 있어, 같은 과제 안의 문항 변별을 배웠다는 증거는 로지스틱 회귀·선형 프로브 비교(표 2)뿐입니다.
- 공식 저장소는 과제 생성기와 채점 함수뿐이고 **난수 시드가 없습니다.** 고정된 문항 파일이 없어 표 1의 문항 집합을 재현할 수 없습니다.
- 채점은 합 과제에서 "0과 76"처럼 부호·정수 제한 없이 합만 확인합니다. 논문이 이를 정답으로 셌는지는 적혀 있지 않습니다.
- 단어 판과 숫자 판은 "비슷하다"고 적혔지만 Multi-answer MSE가 29.0 대 22.0입니다.

## 인용할 때

- 인용해도 되는 것: 산술에서 자기 답의 확신을 말하게 하는 미세조정이 Multi-answer에서 로짓보다 낮은 MSE를 보였다(미세조정 1회).
- 붙일 단서: 평가 기본률 상수 대비 +9.9%, Multiply-divide에서는 로짓이 앞섬, 하위 과제 16개, 시드 없는 생성기.
- 인용하지 않을 것: 말한 확신이 일반적으로 보정된다는 결론, 보정이 정직성을 보장한다는 해석.

원문은 [arXiv:2205.14334](https://arxiv.org/abs/2205.14334)이고 코드는 [CalibratedMath](https://github.com/sylinrl/CalibratedMath)입니다.

## 자료

- [통합 리포트(HTML)](report/report_public.html)
- [01. 논문 분석: Teaching Models to Express Their Uncertainty in Words (arXiv:2205.14334)](analysis/01_paper_analysis.md)
- [02. 계보와 이웃 분석](analysis/02_prior_work.md)
- [03. 재계산과 통계 검증](analysis/03_analysis.md)
- [04. 코드 대조와 주장 검증](analysis/04_code_verification.md)
