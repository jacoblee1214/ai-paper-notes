---
title: "Molmo and PixMo 분석: 사람 선호 Elo의 구간, 자기 분포 벤치마크, 공개 주석을 열어 본 결과"
date: 2026-12-26
venue: "CVPR 2025"
venue_note: "CVPR 2025 포스터. cvpr.thecvf.com/virtual/2025/poster/33073의 제목이 같고, CVF Open Access의 서지(openaccess.thecvf.com/content/CVPR2025/, pp. 91-104)와 저자 50명이 arXiv 판과 일치함(2026-12-26 확인). CVF 판은 본문 14쪽이고 부록이 없으며 표 1 행이 arXiv v2와 같음. arXiv에는 학회 표기가 없음"
tags: [VLM, Molmo, PixMo, 사람 평가, Elo, 포인팅, 데이터 수집, 재계산]
paper: "Molmo and PixMo: Open Weights and Open Data for State-of-the-Art Vision-Language Models (arXiv:2409.17146)"
project: "https://molmo.allenai.org/blog"
code: "https://github.com/allenai/molmo"
summary: "Molmo와 PixMo의 사람 선호 Elo(평가자 870명, 평가 325k), 표 1의 평균, 소거 표와 그림 9의 상관, 공개 PixMo 주석, 공식 코드를 다시 계산하고 대조했습니다. Elo에는 구간과 일치도가 없고 규모 수치가 서로 맞지 않으며, 학술 평균 1위는 저자가 만든 PixMo-Count를 넣을 때만 성립하고, 그림 9의 상관 0.82는 점 하나에 크게 의존하며, 공개 PixMo-Count 테스트의 2.8%가 훈련과 같은 이미지입니다."
---

# Molmo and PixMo 분석: 사람 선호 Elo의 구간, 자기 분포 벤치마크, 공개 주석을 열어 본 결과

*Molmo and PixMo* (Deitke, Clark 외 48명, Allen Institute for AI, arXiv v2, CVPR 2025)는 외부 VLM 없이 모은 데이터 PixMo와 그 위에서 학습한 오픈 VLM 가족 Molmo를 내고, 학술 벤치마크와 사람 선호 평가에서 상용 모델에 근접한다고 보고합니다. 이 글은 논문 표를 다시 계산하고, 논문 PDF의 그림 9에서 점을 읽어 상관을 재계산하고, 공개된 PixMo 주석(PixMo-Count, PixMo-Points-Eval)을 직접 열어 보고, 공식 코드를 정적으로 대조한 결과입니다. 모델 추론, 학습, 가중치와 이미지 내려받기, 코드 실행은 하지 않았습니다. 논문은 arXiv 비독점 배포 라이선스라서 논문 그림은 싣지 않았고 아래 그래프는 모두 직접 그린 것입니다.

## 1. 사람 선호 Elo에는 구간과 일치도가 없다

논문은 15k 이미지-질문, 약 870명의 평가자, "325k 평가, 쌍당 약 450"으로 27개 모델의 Elo를 매겼고 Molmo-72B가 1077로 GPT-4o(1079) 다음 2위라고 말합니다(표 1). 그런데 Elo 점수에 신뢰구간이 없고, 평가자 일치도, 위치 무작위화, 시드도 적혀 있지 않습니다.

- 27개 모델은 351쌍입니다. "쌍당 450"이면 총 157,950개이고 "325k"이면 쌍당 926개로 2배 가까이 어긋납니다. "450 대결에 평가 2개씩"이면 315,900으로 맞습니다. 이 해석이면 독립 단위는 대결입니다.
- 평가가 독립이라는 하한으로 Bradley-Terry의 Elo 차 표준오차를 구하면 약 2.4–4.5점입니다. 그러면 Molmo-72B와 GPT-4o(차 2점), Gemini 1.5 Pro(3점)는 구별되지 않고 Claude 3.5 Sonnet(8점)은 경계, Gemini 1.5 Flash(23점)는 확실합니다.

![자체 Elo 대 독립 Arena](images/own_elo_vs_avg_arena.png)

같은 모델 10개를 표 9의 Chatbot Arena 점수와 비교하면 Spearman은 0.69이고, Molmo-72B의 GPT-4o 격차는 자체 Elo에서 −2, Arena에서 −98입니다. 평가 질문을 PixMo 주석에 쓴 같은 일꾼 집단이 만든 점이 이 차이의 후보 원인이지만 분리되지는 않았습니다. 같은 학술 평균의 다른 모델보다 Molmo의 자체 Elo가 14–22점 높게 나옵니다.

## 2. 학술 평균 1위는 저자가 만든 벤치마크에 달려 있다

표 1의 평균은 10개 공개 벤치마크와 저자가 만든 PixMo-Count의 평균이고 27행 모두 재계산과 일치합니다. 그런데 PixMo-Count를 평균에서 빼면 Qwen2-VL-72B가 81.80으로 1위이고 Molmo-72B는 80.77로 2위입니다. 11개 열 중 Molmo-72B가 단독 최고인 것은 4개(AI2D, VQA v2, CountBenchQA, PixMo-Count)뿐입니다. 열별 비교(문항 수 가정, Holm)에서 GPT-4o 대비 Molmo가 확실히 앞서는 것은 5개, 뒤지는 것은 MMMU 하나입니다. RealWorldQA는 논문이 "모든 모델과 같거나 앞선다"고 했지만 Qwen2-VL-72B가 77.8로 더 높습니다(표본 오차 ±3.1 안).

## 3. 소거 표의 승률과 잡음

![표 5 승률의 구간](images/own_table5_ci.png)

표 5의 승률(동점 제외)은 그림 8의 수치와 9행 모두 맞습니다. 쌍당 표본 수가 적혀 있지 않아 500, 1000을 가정해 구간을 그리면, PixMo-Cap 제거(35%)와 학술 데이터만(17%)은 50%와 구별되지만 GPT-4o 캡션(55%)과 DINOv2(45%)는 구별되지 않습니다. "GPT-4o 캡션과 동등"은 증거가 아니라 차이를 못 본 것입니다. 소거 표의 11-avg는 문항 표집만으로 95% 최소 검출 차이가 약 0.53점(정답 상관 0.7 가정)이고 학습 시드 변동은 측정되지 않았습니다.

## 4. 그림 9: cap F1과 하류 성능의 상관 0.82

![그림 9 재계산](images/own_fig9_recompute.png)

논문은 소거 실험 22개에서 cap F1과 11-avg의 Pearson 상관이 0.82라고 하고, 모델 설계 결정의 대부분을 cap F1로 내렸다고 말합니다. PDF 그림 9의 벡터 도형에서 점 22개를 읽어 다시 계산하면 0.821로 재현됩니다. 그러나 가장 낮은 점(단일 crop) 하나를 빼면 0.39(95% 구간 −0.05–0.70)로 떨어지고, 하나씩 빼면 0.39–0.91입니다. 설계 결정이 일어나는 좁은 구간에서는 대리 지표로 쓰기에 근거가 약합니다.

## 5. PixMo 수집 방식과 공개 주석

음성 설명(60–90초)으로 모은 PixMo-Cap은 "음성 수령증으로 VLM 미사용을 증명"한다고 하지만, 수령증을 실제로 감사한 비율, 주석자 간 일치도, 잔여 오류율은 논문에 없습니다. 초기에는 이미지당 3명이 설명했으므로(전사 1.3M, 712k 이미지에서 약 41%가 3명) 일치도를 계산할 수 있었을 것입니다. PixMo-Cap의 증거는 규모에 따른 향상과 GPT-4o 캡션과의 동등성(표 3b)입니다.

![PixMo 공개 주석 구성](images/own_pixmo_composition.png)

공개된 PixMo-Count(5.2 MB)와 PixMo-Points-Eval(3.2 MB)의 주석을 직접 열었습니다.

- PixMo-Count 검증·테스트는 개수 2–10이 각 60개씩 540장으로 균형입니다. 그러나 `people` 클래스가 검증 52%, 테스트 52%, 훈련 66%이고 상위 2개 클래스가 테스트의 66%입니다.
- 테스트 15장(2.8%)이 훈련 분할과 이미지 바이트(sha256)가 같습니다(14장은 개수도 같음). 모두 누출 덕에 맞았다고 가정한 정확도 부풀림 상한은 약 0.4점입니다. 훈련 분할에는 "개수 0–10"과 달리 개수 10 초과가 1,026행(최대 255) 있습니다.
- 공개 PixMo-Points-Eval은 436항목으로 논문의 493과 다릅니다. 72%가 점 1개짜리이고 10%가 대상 없음이라, 이 포인팅 평가는 사실상 단일 대상 지칭입니다. 표 11에는 기준선이 없어 "Molmo의 포인팅 우월"은 표만으로는 근거가 없고, 모델 크기 간 차이도 없습니다(7B-D 74.3 대 72B 75.2, z −0.3).

## 6. 공식 코드와의 대조

공식 코드(allenai/molmo, Apache-2.0)는 구조와 사전학습 설정(겹침 56 px, 12 crop, 어텐션 풀링, 길이 힌트, 텍스트 한정 dropout)에서 논문과 일치합니다. 어긋남은 다음과 같습니다.

- 점 정렬: 논문은 "top-down, left-to-right"라고 쓰지만 코드는 x 우선, 동률일 때 y로 정렬합니다.
- 학습 혼합: 공개 스크립트의 규칙(묶음 안 크기의 제곱근)은 Clocks 줄이 주석 처리된 상태에서만 표 7의 PixMo-Docs 표집률(5.2, 3.3, 4.0, 1.9)을 재현합니다(5.21, 3.26, 4.00, 1.90). Clocks를 넣으면 4.53, 2.83, 3.48, 1.65입니다.
- 평가 크기와 누출 제외: 포인팅 평가는 공개 436개, 내려받지 못한 이미지는 조용히 빠지고, 훈련에서는 URL이 같은 이미지만 제외합니다.
- 사람 평가(Elo)와 cap F1을 계산하는 코드는 저장소에 없어서 논문의 가장 큰 두 평가는 외부에서 재현할 수 없습니다.

## 7. 정리

- 구조·데이터 목록·소거 중 큰 효과(단일 crop 대비 다중 crop −14.1, 학술만 대비 PixMo 혼합 +4.4, PixMo-Count의 점 먼저 개수 나중 +6.1)는 지지됩니다.
- "Elo 2위", "Claude·Gemini 능가", "학술 평균 최고", "포인팅 우월", "캡션 지표가 하류 성능의 대리"는 구간과 민감도 단서를 붙여서 인용해야 합니다.
- 계산은 모두 CPU에서 수 초이고 표 값은 논문 v2에서 옮겼습니다. 벤치마크 문항 수는 일부 일반 지식으로 가정했습니다(자세한 표시는 `analysis/03_analysis.md`). 공개 주석은 ODC-BY 라이선스(Allen Institute for AI)입니다.

## 자료

- [통합 리포트(HTML)](report/report_public.html)
- [01. 논문 분석: Molmo and PixMo (arXiv:2409.17146)](analysis/01_paper_analysis.md)
- [02. 계보와 관련 연구: Molmo and PixMo](analysis/02_prior_work.md)
- [03. 재계산과 통계 점검: Molmo and PixMo](analysis/03_analysis.md)
- [04. 논문 대 코드 대조: Molmo and PixMo](analysis/04_code_verification.md)
