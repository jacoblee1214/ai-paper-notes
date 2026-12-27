---
title: "관측 스케일링 법칙은 공개 데이터에서 다시 나옵니다: 무엇을 예측하는지 따져 보기"
date: 2026-12-27
venue: "NeurIPS 2024 스포트라이트"
venue_note: "NeurIPS 2024 공식 목록(neurips.cc/static/virtual/data/neurips-2024-orals-posters.json, 2026-12-27 확인)에서 제목(목록에는 \"Langauge\" 오타)과 Accept (spotlight), neurips.cc/virtual/2024/poster/95350, proceedings.neurips.cc 2024 hash 1cded4f97cf5f01a284c574110b7e3b9가 확인됩니다."
tags: [스케일링 법칙, 창발, 에이전트, 검증 모드]
paper: "Observational Scaling Laws and the Predictability of Language Model Performance (arXiv:2405.10938)"
code: "https://github.com/ryoungj/ObsScaling"
summary: "관측 스케일링 법칙은 공개 모델의 벤치마크 점수에 PCA를 적용해 만든 능력 3개로 하류 성능을 시그모이드로 예측합니다. 저자 점수 표로 다시 계산하면 그림 2, 4(대부분), 5, 표 C.1 수치가 소수 둘째 자리까지 나옵니다. 다만 Persian QA의 PC3 계수는 식별되지 않아 시험 MSE가 4배 넘게 변하고, 산술 과제에서 PC 1-2개는 FLOPs보다 나쁘며, 에이전트 예측은 시험 모델이 1-2개입니다."
---

# 관측 스케일링 법칙은 공개 데이터에서 다시 나옵니다

*Observational Scaling Laws and the Predictability of Language Model Performance*(Ruan, Maddison, Hashimoto, NeurIPS 2024 스포트라이트)는 모델을 새로 학습하지 않고 공개 모델 약 100개의 벤치마크 점수만으로 하류 성능의 스케일링을 분석합니다. 저자가 공개한 점수 표 7개(약 270 KB)를 받아 같은 절차를 numpy로 다시 짜서 재계산했습니다. 저자 코드는 실행하지 않았고 모델 평가와 학습, 표본 추출은 없습니다. 논문이 CC BY 4.0이라 차트인 그림 2, 5, 6을 출처와 함께 넣었습니다.

## 방법

벤치마크 8개의 정확도에 PCA를 적용해 상위 3개 성분을 능력으로 쓰고, 하류 지표를 h·sigmoid(βᵀS + α)로 적합합니다. FLOPs 컷오프(Llama-2-7B)보다 작은 모델로 적합하고 큰 모델을 시험하며, Llama-2 세 모델로 P를 log FLOPs에 맞춰 "Llama-2 등가 FLOPs" 축을 만듭니다.

![PCA 설명분산과 성분 가중치](images/paper_fig2.png)

*논문 그림 2(출처 arXiv:2405.10938, CC BY 4.0).*

## 재현은 잘 됩니다

77개 모델에서 상위 3 성분 설명분산 0.9670(논문 0.967), PC1 0.8016, PC1 가중치 8개가 소수 둘째 자리까지 같습니다. 그림 4의 FLOPs 기준 MSE 네 개, 관측 기준 세 개, 에이전트 MSE 두 개, GSM8K의 MSE 여섯 개, 표 C.1의 벤치마크 가중치가 모두 다시 나옵니다. 그림 4의 MSE_test는 시험 30개가 아니라 시험 모델과 사전 등록 모델(10–12개)을 합친 값이라는 점도 이 재계산에서 확인됩니다. 표 C.1의 사전 등록 계수는 v3 데이터 재적합과 같아, 사전 등록한 예측이 시험 모델에 맞춰 조정되지 않았음을 확인할 수 있습니다.

## 그러나 세 군데가 약합니다

**1. Persian QA의 PC3 계수는 식별되지 않습니다.** 학습 모델 40개 중 정규화 점수 0.05를 넘는 모델은 하나뿐입니다. PC3 계수를 −3에서 2까지 고정해도 학습 SSE는 최소의 1% 안에서 같지만 시험 MSE는 2.9e-3에서 1.3e-2까지 변합니다. 논문의 3.2e-3은 이 평평한 방향의 한 점이고, 우리 최적화기는 5.8e-3에 멈췄습니다. FLOPs 기준 2.1e-2보다는 모두 낮아 방향은 유지됩니다.

![Persian QA 프로파일](images/own_persian_profile.png)

**2. "PC가 낫다"는 PC 3개일 때입니다.** 산술 과제에서 PC 1개나 2개는 FLOPs보다 크게 나쁩니다(3-Digit Subtraction 0.36 대 0.063). 3번째 성분(HumanEval 가중 0.83)이 들어갈 때 1.3e-2가 됩니다. 입력이 시험 모델의 벤치마크 점수라서 FLOPs 기준선과 담긴 정보가 다르고, 2-Digit Multiplication에서는 MMLU 하나로 적합한 시그모이드(1.6e-2)가 PC3(9.9e-3)에 가깝습니다. 모델별 제곱오차 쌍 비교에서는 PC3이 FLOPs보다 낫습니다(부호 검정 p ≤ 0.015). 다만 시험 모델이 같은 계열에 몰려 있어 이 p값은 낙관적입니다.

![예측기별 MSE](images/own_mse_by_predictor.png)

**3. 에이전트 예측은 시험 모델이 1–2개입니다.** AgentBoard는 GPT-4 하나이고 예측 0.419, 실제 0.479(12.5% 낮음)입니다. AgentBench의 시험 모델은 GPT-4와 Claude-2.0인데 후자는 학습 최댓값(0.244)과 0.249로 0.005 차이라 외삽이 아닙니다. 학습 집합에 GPT-3.5와 Claude-1.3이 이미 있어 "GPT-3.5 미만 모델로 예측"도 아닙니다. 시험을 상위 20–30%로 늘리면 MSE가 6–140배 커집니다. 하나 빼기 교차검증으로 보면 AgentBench는 PC2–3이 낫고 AgentBoard는 PC2가 최선이며 PC3과 MMLU 단독이 비슷합니다. GPT-4와 Claude의 벤치마크 값은 공식 발표 값이고 오픈 모델은 리더보드 값이라 입력의 척도가 같지 않습니다.

![에이전트 LOO](images/own_agent_loo.png)

![에이전트 예측](images/paper_fig5.png)

*논문 그림 5(출처 같음, CC BY 4.0).*

## PCA와 계열 안 선형성

저차원성은 표준화해도 유지됩니다(상위 3 성분 0.949). 계열 하나씩 빼도 0.964–0.974이고 성분 방향 코사인은 0.99 이상입니다. 그러나 "PC1은 모든 지표의 가중 평균"은 정확도를 그대로 쓸 때 GSM8K 0.55, TruthfulQA 0.08이라 균등하지 않습니다. 그림 3의 계열 12개는 모두 R² > 0.9이지만 7개 계열은 모델이 3–4개뿐이라 관계가 없어도 R² > 0.9일 확률이 0.05–0.20입니다. HellaSwag 하나도 11개 계열에서 R² 0.93 이상이라, 이 선형성이 PC에 고유한 증거는 아닙니다.

![계열 R²](images/own_family_r2.png)

## 사후 학습과 그림 6b

GSM8K에서 CoT는 Naive보다 평균 +37.8%p, SC(5표본)는 CoT보다 +3.2%p입니다(표준오차 2.1, 0.4). 그림 6b의 가중치는 K=3 보류 적합이 아니라 K=2로 77개 모델 전체를 적합한 값과 일치하고, 표 C.1과 값이 다릅니다. K=3에서 CoT의 MMLU 가중치 상승(1.53 → 5.03)은 유의하지만 HumanEval(1.92 → 2.59)은 구별되지 않습니다.

![CoT와 SC 예측](images/paper_fig6.png)

*논문 그림 6(출처 같음, CC BY 4.0).*

## 인용할 때

- "벤치마크 점수에서 하류 점수를 예측하는 법칙"으로 인용하고, 계산량 예측으로 쓰지 않습니다.
- 에이전트 결과는 시험 모델 수와 학습 집합의 GPT-3.5 급 모델을 함께 적습니다.
- 재계산하지 않은 것: V-최적성 모델 선택(그림 7, 표 1), 부록 C.4의 컷오프 스윕, 새 모델의 점수.

## 자료

- [통합 리포트(HTML)](report/report_public.html)
- [01. 논문 분석: Observational Scaling Laws and the Predictability of Language Model Performance](analysis/01_paper_analysis.md)
- [02. 계보와 가까운 연구](analysis/02_prior_work.md)
- [03. 재계산과 통계 점검](analysis/03_analysis.md)
- [04. 코드 대조(D)와 주장 검증(C)](analysis/04_code_verification.md)
