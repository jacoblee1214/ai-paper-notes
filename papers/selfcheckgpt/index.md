---
title: "SelfCheckGPT의 문장 단위 AUC-PR은 무엇을 재고 있나: 공개 주석 자료로 다시 계산했습니다"
date: 2026-12-24
venue: "EMNLP 2023"
venue_note: "ACL Anthology 2023.emnlp-main.557(Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing, 쪽 9004-9017)에서 제목과 저자를 확인했습니다(2026-12-24). 분석 판은 Anthology PDF이고 arXiv v3와 본문이 같습니다."
tags: [환각 검출, 표본 일관성, 불확실성, 평가 통계, 군집 부트스트랩, 검증 모드]
paper: "SelfCheckGPT: Zero-Resource Black-Box Hallucination Detection for Generative Large Language Models (arXiv:2303.08896)"
code: "https://github.com/potsawee/selfcheckgpt"
summary: "같은 질의의 표본 20개와 어긋나는 문장을 환각으로 보는 SelfCheckGPT(Manakul, Liusie, Gales)를 저자 공개 주석 자료(238 문단, 1,908 문장)와 논문 표로 다시 계산했습니다. 기준률과 표 수치는 일치하고 단어 개수 Unigram 변형이 표 2의 AUC-PR을 0.8 이내로 재현됩니다. 그러나 문장이 문단에 묶여 유효 표본이 약 571이고, 문단 정보만 아는 오라클이 NLI, Prompt와 같은 AUC-PR을 내며, BERTScore와 QA의 문단 상관 우위는 구분되지 않습니다. 모델 추론은 하지 않았습니다."
---

# SelfCheckGPT의 AUC-PR을 공개 주석 자료로 다시 계산했습니다

*SelfCheckGPT*(Manakul, Liusie, Gales, EMNLP 2023)는 LLM 응답의 문장마다 같은 질의로 뽑은 표본 N=20개와의 일관성을 점수로 매기고(BERTScore, 문항 생성·답변, n-gram, NLI, 프롬프트 5종), 일관성이 낮은 문장을 환각으로 봅니다. GPT-3가 쓴 위키 형식 인물 문단 238개의 문장 단위 사람 주석(공개)에서 GPT-3 토큰 확률(grey-box)보다 AUC-PR과 문단 상관이 높다고 보고합니다.

저자가 주석 자료(문장, 표본 20개, 사람 라벨)와 코드를 공개해서, 모델을 돌리지 않고 확인할 수 있는 것을 다시 계산했습니다. 방법별 점수는 자료에 없어 모델이 필요한 변형은 만들지 못했고, 단어 개수만 쓰는 Unigram 변형만 다시 구현했습니다. 데이터셋의 문장 예시는 옮기지 않았고, 논문 그림은 PDF에 ©ACL 고지가 있어 쓰지 않았습니다.

## 인쇄 수치는 일치합니다

- 문장 1,908개, 라벨 761 / 631 / 516(major / minor / accurate), 비사실* 206 문단 1,632 문장이 재계산과 일치합니다. 무작위 AUC-PR 바닥 72.96 / 29.72 / 27.04도 같습니다.
- 표 3·4·5·7·8의 같은 칸은 표 2와 같은 값입니다(전사 오류 징후 없음).
- 단어 개수만 쓰는 Unigram(max) 변형을 공식 코드대로 다시 구현하니 표 2의 AUC-PR 세 값을 비사실 85.63 대 85.63, 비사실* 40.88 대 41.04, 사실 57.70 대 58.47로 재현합니다. 주석 자료와 평가 정의를 같게 이해했다는 확인입니다.

![표 2 인쇄값의 기준률 대비 기술 점수](images/own_skill_table2.png)

AUC-PR은 기준률에 따라 움직일 폭이 다릅니다. (AUC-PR − 기준률)/(100 − 기준률)로 보면 비사실 탐지에서 Prompt 75.7, NLI 72.3, grey-box 최고 53.8이고, 비사실*(전체 환각 문단 제외)에서는 가장 좋은 Prompt도 33.4입니다.

## 문장이 문단에 묶여 있습니다

![문단 평균 라벨 분포](images/own_passage_hist.png)

- 문단 내 상관(ICC) 0.33, 평균 문단 크기 8.02, 설계 효과 3.3이라 **유효 문장 수는 1,908이 아니라 약 571**입니다. 문단 군집 부트스트랩 구간은 문장 독립 구간의 1.5배입니다.
- 같은 Unigram 구현의 문단 군집 95% 반폭은 비사실 ±3.1, 비사실* ±5.3, 사실 ±5.9, 문단 Pearson ±8.0입니다. 논문 표 2의 이웃 변형 격차 상당수(QA와 BERTScore의 비사실*, Prompt와 NLI의 비사실·사실 등)가 이 폭 안입니다. 논문에는 구간과 검정이 없습니다.

![Unigram 근사 구현과 표본 오차, 문단 오라클](images/own_replicate_ci.png)

## 문장 수준 AUC-PR은 문단 수준 변별로 대부분 설명됩니다

문장을 구분하지 못하고 "자기 문단의 나머지 문장 라벨 평균"만 점수로 쓰는 오라클(실제로는 알 수 없는 한계 점수)은 비사실 AUC-PR 92.49, 비사실* 53.10, 사실 62.13입니다. 논문의 SelfCheck-NLI(92.50, 45.17, 66.08)와 Prompt(93.42, 53.19, 67.09)가 같은 수준입니다. 이 방법들이 문장 안의 환각을 얼마나 짚는지는 이 숫자로 가려지지 않습니다. 문장 위치만 쓰는 점수도 비사실* 37.1로, Unigram(41.0)과의 짝 차이 구간이 0을 포함합니다.

## 문단 순위의 "모든 변형이 훨씬 낫다"는 약합니다

같은 238 문단 위의 두 상관은 짝지은 검정(Williams)이 필요하고 두 점수의 상관 r12는 자료에 없어 감도 표를 만들었습니다. BERTScore의 문단 Pearson 58.18은 GPT-3 Avg(−logp) 57.04보다 +1.1(최고 grey-box 57.83보다 +0.35)이고 r12가 어떤 값이어도 구분되지 않습니다(p ≥ 0.5). QA는 r12 ≤ 0.8에서 구분되지 않습니다. 문단 순위에서 확실히 앞서는 것은 Unigram(r12 ≥ 0.7), NLI, Prompt입니다. Prompt와 NLI의 차이 4.18도 r12가 0.9 이상이어야 구분됩니다.

대리 LLM(표 8)은 "무작위 근처"가 아니라 36행 중 23행의 문단 상관이 음수이고 17행은 유의한 음수입니다.

## 표본 수와 비용

![표본 수 곡선](images/own_n_curve.png)

Unigram은 N=4에서 비사실 AUC-PR 83.4로 grey-box Avg(−logp) 83.21과 같고, 사실은 N=20에서 57.8로 53.97을 넘습니다. 논문의 비교는 grey-box 한 번 통과 대 표본 20개(Prompt는 문장 x 표본 38,160회 호출)라 비용이 같지 않습니다. Prompt의 최고치는 생성 모델(GPT-3)과 다른 ChatGPT가 판정한 값이어서 "자기 점검"이 아니라 교차 모델 점검입니다.

## 코드 대조에서 확인할 것

NLI 변형은 논문이 (표본, 문장)을 premise와 hypothesis로 쓴다고 하는데 공개 코드는 (문장, 표본) 순서로 넣습니다. 프롬프트 템플릿의 구두점과 개행 치환, BERTScore의 F1·재스케일, 단어 토큰화(spaCy)는 논문에 적혀 있지 않습니다. 이 입력 순서가 결과를 바꾸는지는 NLI 모델을 돌려야 알 수 있어 제안으로 남겼습니다.

## 한계

방법별 문장 점수가 자료에 없어 모델이 필요한 변형(BERTScore, QA, NLI, Prompt)과 grey-box 사이의 짝지은 군집 부트스트랩은 못 했습니다. Unigram 구간의 폭은 하한 성격의 대용입니다. 주석자별 라벨이 없어 κ(0.595, 0.748, 201 문장)를 다시 계산하지 못했고, 근사 구간은 ±0.10입니다. 평가는 인물 전기 문단 238개와 GPT-3 한 모델에 한정되고, 표본이 일관되게 틀리는 환각은 정의상 이 방식이 잡지 못합니다.

분석 코드와 결과는 함께 올린 `analysis/`(결정적, 고정 시드 군집 부트스트랩)에 있습니다.

## 자료

- [통합 리포트(HTML)](report/report_public.html)
- [01. 논문 분석: SelfCheckGPT (arXiv:2303.08896, EMNLP 2023)](analysis/01_paper_analysis.md)
- [02. 계보와 관련 분석](analysis/02_prior_work.md)
- [03. 재계산과 통계 검정](analysis/03_analysis.md)
- [04. 논문 ↔ 코드 대조(D1–Dn)와 주장 판정(C1–Cn)](analysis/04_code_verification.md)
