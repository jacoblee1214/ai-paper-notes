---
title: "가장 좋은 특징이 마지막 층에 없다는 주장은 맞지만, '필적한다'와 '끌어올린다'는 범위를 좁혀야 합니다"
date: 2026-12-25
venue: "NeurIPS 2025 구두"
venue_note: "NeurIPS 공식 페이지(neurips.cc/virtual/2025/poster/118805, neurips.cc/virtual/2025/oral/118806)에서 제목 \"Perception Encoder: The best visual embeddings are not at the output of the network\"을 확인했습니다(2026-12-25). 분석한 판은 arXiv v2(2025-04-28)이고 최종본과의 차이는 확인하지 못했습니다."
tags: [비전 인코더, 대조 학습, 층별 탐침, 정렬 튜닝, 평가 통계, 코드 대조, 검증 모드]
paper: "Perception Encoder: The best visual embeddings are not at the output of the network (arXiv:2504.13181)"
code: "https://github.com/facebookresearch/perception_models"
summary: "Bolya 외의 Perception Encoder(PE)는 대조 학습 인코더의 가장 좋은 특징이 마지막 층이 아니라 중간 층에 있고, 이를 끌어올리는 언어 정렬(PElang)과 공간 정렬(PEspatial)을 제안합니다. 인쇄된 표로 다시 계산하니 마지막 층이 나쁘다는 결론은 크게(DAVIS 14점) 지지되지만, 층 선택이 모두 평가 집합에서 이뤄졌고 시드·구간이 없으며, AIMv2·DINOv2에 필적한다는 서술은 과제 선택에 의존하고(ADE20k 분할은 DINOv2-g보다 7.2점 낮음), 정렬은 새 데이터·교사의 정보가 섞여 있습니다. 공개 코드에는 층 스윕과 공간 정렬 학습 코드가 없습니다. 모델 추론, 학습, API 호출, 설치는 하지 않았습니다."
---

# 가장 좋은 특징이 마지막 층에 없다는 주장은 맞지만, '필적한다'와 '끌어올린다'는 범위를 좁혀야 합니다

*Perception Encoder: The best visual embeddings are not at the output of the network*(Bolya, Huang, Sun, Cho, Madotto 외, Meta FAIR, NeurIPS 2025 구두, arXiv:2504.13181)는 순수 대조 학습으로 만든 비전 인코더 PEcore의 **중간 층**이 OCR, VQA, grounding, 검출, 깊이, 추적에서 캡션 학습(AIMv2)·공간 자기지도(DINOv2) 인코더에 필적하지만 마지막 층에서는 사라진다고 보고합니다. 이 특징을 마지막 층으로 올리는 정렬 튜닝(언어: PElang, 공간: PEspatial)도 제안합니다. 논문의 인쇄된 표·그림 값과 공개 코드(`facebookresearch/perception_models`)로 주장을 다시 확인했고, 모델 추론, 학습, API 호출, 설치, 체크포인트·데이터 다운로드는 하지 않았습니다.

## 마지막 층이 나쁘다는 것은 큰 효과입니다

표 13의 최적 층과 마지막 층 차이를 모델별로 보면 PEcore G의 DAVIS 추적은 56.8 대 42.8(−14.0), ADE20k는 41.5 대 38.6, NYU 깊이 RMSE는 0.249 대 0.309입니다. SE의 수 배라 선택 편향으로 설명되지 않습니다. 다만 크기는 모델마다 다릅니다.

![최적 층과 마지막 층의 차이](images/own_best_vs_last.png)

- 정렬 전 PE(14.0)보다 AIMv2(25.4)가 마지막 층 손실이 더 크고, DINOv2-g는 거의 0입니다. "마지막 층 가정"의 문제는 사전학습 방식에 따라 다릅니다.
- 사전학습 레시피 개선(그림 9)은 최적 층 COCO AP를 28.6 → 38.2(+9.6) 올리고 마지막 층은 32.3 → 32.7로 정체합니다. 재계산이 일치하지만 단계마다 한 번 학습한 값이고 시드·구간이 없습니다.

![그림 9 재구성](images/own_fig9_layers.png)

## 층은 평가 집합에서 골랐습니다

그림 8과 표 13의 `Best`는 평가 벤치마크에서 모든 층(24, 40, 50개) 중 최대값을 고른 것이고, 표 9의 출력 층 47은 표 10과 같은 벤치마크에서 후보 3개 중, 표 10 기준선의 층은 후보 12개 중 4범주 평균으로 골랐으며 선택된 층은 인쇄되지 않았습니다. NYU 깊이는 20 에폭 중 "검증 손실 최저"입니다. 독립을 가정한 선택 편향 상한은 50층에서 약 2.25 표준오차, 24층에서 1.95 표준오차입니다. 논문이 점수의 표준오차를 적지 않아 점수 단위로는 환산할 수 없으므로, 수 점의 차이는 안전하고 1점 안팎은 판단할 수 없습니다.

## "필적한다"는 과제에 따라 다릅니다

| 과제 | AIMv2 | DINOv2 | PEcore G | PE − AIMv2 | PE − DINOv2 |
|---|---|---|---|---|---|
| 시각 Q&A 평균 | 77.5 | 63.7 | 75.3 | **−2.2** | +11.6 |
| grounding | 67.9 | 70.6 | 68.7 | +0.8 | **−1.9** |
| COCO 검출 AP | 39.1 | 42.9 | 43.2 | +4.1 | **+0.3** |
| DAVIS 추적 | 54.7 | 58.5 | 56.8 | +2.1 | **−1.7** |

검출의 +0.3 AP는 점수 표준오차가 약 0.11 AP보다 작아야 구분되므로 동률입니다. 그리고 그림 8에 없는 **ADE20k 선형 분할**에서는 PEcore G의 최적 층이 41.5로 DINOv2-g의 48.7보다 7.2점 낮습니다(표 13). 초록의 "DINOv2에 필적하는 공간 특징"은 검출과 깊이에 한정됩니다.

## 정렬은 끌어올림만이 아닙니다

PEspatial G의 ADE20k 49.3과 DAVIS 61.5는 PEcore G의 최적 층(41.5, 56.8)을 넘습니다. SAM 2.1 마스크 로짓이라는 새 교사의 정보입니다. 반대로 깊이는 마지막 층 0.275(최적 0.262)로 PEcore의 최적 0.249보다 나쁩니다. 언어 쪽에서 PElang의 OCR 평균 72.4는 PEcore 최적 탐색의 60.8보다 11.6점 높고, 정렬 데이터에 문서·차트가 들어 있어 저자도 이를 인정합니다. 정렬 데이터에 없는 grounding이 올라간 것이 "끌어올림" 가설의 더 깨끗한 증거입니다.

표 10에서 PElang G를 SigLIP2-so(1,024 토큰)와 비교하면 우위는 OCR·차트·문서에 집중됩니다. 문항 수를 표준 분할 크기로 가정한 비짝지음 z로 보면 ChartQA +8.4, DocVQA +15.1, InfoVQA +9.3은 구분되고 TextVQA, OK-VQA, VQAv2, VideoMME는 구분되지 않습니다.

![표 10 z](images/own_table10_z.png)

## 그 밖에 확인한 것

- 표 5·9·10·26의 평균 열은 하위 값의 평균과 일치합니다(최대 0.07). §2.1 본문 증분(+0.6/+1.1 등)도 일치하며, 8단계 증강의 val +0.1과 9단계 마스크 정규화의 평균 +0.1은 ImageNet val 5만 장의 표준오차(차이 기준 약 0.25%p) 안입니다.
- 비전 G 파라미터는 1.89B(표 1.88B), PElang G는 47층이라 1.74B(논문 1.7B)로 일치합니다.
- 정렬 비용은 샘플로 사전학습의 0.08%, FLOPs로 0.2–3.9%입니다(가정 하 산술).
- v2(2025-04-28)의 COCO 66.0은 직전 EVA02-L(CoDETR) 65.9에 +0.1이고 TTA를 쓰며, TTA 없이는 65.2입니다(v1은 65.5).
- 공개 코드에는 **층별 스윕과 공간 정렬 학습 코드가 없습니다**(체크포인트, PLM 학습, 검출 구성, 제로샷 평가만). 논문 "층 47"은 1-기반이라 `forward_features(layer_idx=)`에서는 46이고, 기본값은 `ln_post` 없이 잔차 흐름을 줍니다.

## 인용·활용할 때

"중간 층이 마지막 층보다 크게 좋다"와 "정렬 비용이 작다"는 인용해도 됩니다. "AIMv2·DINOv2에 필적한다", 1점 안팎의 차이, "새 SOTA"는 범위를 좁히거나 인용하지 마세요. 층을 고르는 후속 연구는 학습/검증 분할에서 층을 고르고 별도 자료로 평가하는 것이 이 논문에서 가장 쉽게 개선할 수 있는 점입니다.

## 자료

- [통합 리포트(HTML)](report/report_public.html)
- [01. 논문 분석: Perception Encoder (arXiv:2504.13181)](analysis/01_paper_analysis.md)
- [02. 계보와 관련 연구, 자료 표](analysis/02_prior_work.md)
- [03. 재계산과 통계 점검](analysis/03_analysis.md)
- [04. 코드 대조와 주장 검증](analysis/04_code_verification.md)
