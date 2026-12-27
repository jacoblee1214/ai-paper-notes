---
title: "ViT의 register 토큰: 고노름 artifact 주장의 근거와 이득의 크기를 다시 계산했습니다"
date: 2026-11-30
venue: "ICLR 2024 구두, Outstanding Paper"
venue_note: "iclr.cc 공식 수상 페이지(iclr.cc/virtual/2024/awards_detail)에서 Outstanding Paper 5편 중 하나로, 구두 발표 세션으로 연결됨을 확인(2026-11-30). 분석 판은 arXiv v2(2024-04-12)."
tags: [비전 트랜스포머, register, 고노름 토큰, attention sink, DINOv2, 통계, 검증 모드]
paper: "Vision Transformers Need Registers (arXiv:2309.16588)"
code: "https://github.com/facebookresearch/dinov2"
summary: "큰 ViT의 출력에는 정보량이 낮은 배경 패치가 노름이 약 10배인 토큰으로 바뀌는 현상이 있고, 입력에 학습 토큰(register) 몇 개를 더하면 사라진다는 논문을 다시 계산했습니다. 고노름 정의의 임계값(150)은 손으로 고른 값이고, 이미지당 고노름 토큰은 register 4개보다 많은데 1개로 해소됩니다. 전역 정보 주장은 14개 중 12개 데이터셋에서만 강하고 ImageNet-1k와 Places205에서는 약합니다. 표 2의 이득은 작고 시드가 없으며, LOST는 DINOv2와 DeiT-III에서 15~20 corloc 오르지만 OpenCLIP에서는 오히려 낮아집니다. 비용은 224 px에서 4개당 FLOPs 1.6%입니다. 공개 코드는 register에 위치 임베딩을 주지 않고, 공개 모델은 논문 실험 모델과 다르며 공개 쌍에는 보간 설정이 섞입니다."
---

# ViT의 register 토큰: 고노름 artifact 주장의 근거와 이득의 크기를 다시 계산했습니다

*Vision Transformers Need Registers*(Darcet, Oquab, Mairal, Bojanowski, ICLR 2024 구두·Outstanding Paper, arXiv:2309.16588)는 DINOv2, DeiT-III, OpenCLIP 같은 큰 ViT의 최종 출력에 노름이 다른 토큰의 약 10배인 "고노름 토큰"이 약 2% 생기고, 입력에 학습 토큰 몇 개(register)를 붙이면 이것이 사라진다고 보고합니다. 이 글은 그 근거가 어디까지 가는지, 이득이 표본 오차 안인지를 표와 그림에서 다시 계산한 기록입니다. 모델 추론·학습·가중치 다운로드·코드 실행은 하지 않았고, 표 재계산과 이항 표본 오차, FLOPs 계산만 했습니다. 논문 그림은 라이선스상 넣지 않았고 우리가 그린 그래프만 실었습니다.

## 방법은 한 줄입니다

패치 임베딩 뒤에 학습되는 입력 토큰 N개(기본 4)를 붙이고 최종 출력에서 버립니다. 공식 코드(`facebookresearch/dinov2`)를 읽으면 시퀀스는 `[CLS]`, registers, 패치 순이고, 위치 임베딩은 `[CLS]`와 패치에만 더한 뒤에 registers를 붙이므로 registers는 위치 임베딩이 없습니다. 초기화는 표준편차 1e-6의 정규분포이고 손실에는 쓰이지 않습니다. 이 세 가지는 논문 본문에 없습니다.

## 고노름 토큰의 근거

- 노름 150 초과를 "고노름"으로 정의하고 DINOv2 ViT-g/14에서 2.37%입니다(그림 3). 150은 쌍봉 분포의 골에서 손으로 고른 값이고 모델마다 다를 수 있다고 논문이 씁니다.
- 이 비율을 224 px(패치 14, 256개)에 곱하면 이미지당 약 6개, 518 px(1,369개)면 약 32개로 register 4개보다 많습니다. 그런데도 register 1개로 artifact가 사라집니다(그림 8). 고노름 토큰이 register와 1대 1로 대응하는 것이 아니고 정보가 소수 토큰에 모이면 충분하다는 해석과 맞습니다(추정).
- "큰 모델에서만 생긴다"는 DINOv2 한 학습법의 그림 4c이고, 같은 논문 §2.2가 OpenCLIP과 DeiT-III는 B 크기에서도 나온다고 씁니다.

**"고노름 토큰은 전역 정보를 담는다"는 데이터셋에 따라 다릅니다.** 표 1·6의 선형 탐침에서 고노름 토큰은 14개 중 12개 데이터셋에서 일반 패치와 `[CLS]`의 정확도 격차의 약 88~103%를 메웁니다. 그러나 ImageNet-1k는 69.0 대 65.8(CLS 86.0)로 격차의 15.8%, Places205는 55.1 대 53.1(CLS 66.4)로 15.0%입니다. 클래스가 많고 거친 구분이 어려운 두 데이터셋에서 약합니다. 표 6의 표준편차는 토큰 선택만의 분산이고 학습 시드는 아닙니다.

## 표 2: 이득은 작고 시드가 없습니다

| | ImageNet | ADE20k mIoU | NYUd rmse |
|---|---|---|---|
| DeiT-III | 84.7 → 84.7 | 38.9 → 39.1 | 0.511 → 0.512 |
| OpenCLIP | 78.2 → 78.1 | 26.6 → 26.7 | 0.702 → 0.661 |
| DINOv2 | 84.3 → 84.8 | 46.6 → 47.9 | 0.378 → 0.366 |

ImageNet 검증 50,000장(가정)에서 정확도 하나의 표준오차는 0.16 %p이고 두 모델 차이의 비짝지음 표준오차는 0.23 %p입니다. DINOv2 +0.5는 z = 2.2(p = 0.029)이고 두 모델의 예측이 다른 비율을 4~8%로 가정한 짝지음 검정에서는 z = 3.9~5.6입니다. 한편 같은 4 register 설정의 ImageNet이 그림 8에서는 약 84.60(눈금에서 읽은 값)이어서 표 2의 84.8과 0.2 %p 다릅니다. 따라서 ImageNet 이득은 "있다면 0.2~0.5 정도"로 읽는 것이 안전합니다. ADE20k +1.3 mIoU와 NYUd 개선은 이미지별 값이 없어 검정할 수 없습니다. 공식 모델 카드(LVD-142M, S/B/L은 증류)의 ImageNet 선형 정확도는 S −0.2, B +0.1, L +0.4, g +0.6이고 DINOv3 부록 그림 20b에서는 7B의 ADE20k가 53.2에서 53.0입니다.

## register 개수: 1개로 대부분입니다

그림 8에는 값 표가 없어 눈금에서 읽었습니다(오차 ±0.02 mIoU).

![register 개수별 값](images/own_fig8_values.png)

그래프: 우리가 그림 8의 눈금에서 읽은 근사값을 다시 그렸습니다. 단일 실행입니다.

register 0개에서 1개로 분할 mIoU가 66.00에서 66.67이고, 4개에서 66.88입니다. 즉 1개가 분할 이득의 약 76%를 얻고 깊이 rmse는 1개(2.75)가 4개(2.755)보다 낮습니다. 4개 이후는 평평하거나 비단조라서 "최적 개수가 4~8개"는 근거가 약합니다. ImageNet만 개수에 따라 계속 오릅니다(84.36에서 84.79).

## LOST 객체 발견: 한 모델에서는 반대입니다

![표 3의 변화](images/own_table3_ci.png)

그래프: 우리가 그린 표 3의 corloc 변화와 이항 95% 구간(이미지 수 가정, 학습 시드 분산 제외).

DeiT-III는 +15.4, DINOv2는 +20.1(VOC07), 모두 표본 오차의 열 배 이상입니다. OpenCLIP은 VOC07 −1.7(구분 불가), VOC12 −2.3, COCO20k −3.1로 반대 방향이 일관됩니다. 논문은 본문에서 "slightly worse"라고만 쓰고 부록 C에서 value 투영이 이상치를 거르기 때문이라고 설명합니다. 또 LOST 입력이 모델마다 다르고(DINOv2는 keys, 나머지는 values) gram 행렬 편향을 손으로 더했으며, DINOv2+reg의 55.4는 DINO(v1)의 61.9에 못 미칩니다.

## 비용은 작습니다

![register 수에 따른 FLOPs 증가](images/own_flops.png)

그래프: 우리가 계산한 register 수에 따른 FLOPs 증가(식: 층당 12 d² T + 2 d T²).

224 px(257 토큰)에서 n=4는 ViT-S 1.72%, ViT-B 1.64%, ViT-L 1.62%, ViT-g 1.60%이고 n=16은 6.4~6.9%입니다. 518 px에서는 n=4가 0.33~0.40%입니다. 파라미터는 n × d 개라 n=4에서 0.0005~0.007%입니다. 논문의 "4개에서 2% 미만, 16개에서 최대 6%"와 224 px 패치 14에서 일치합니다. register 출력은 버려지므로 비전 인코더 뒤의 언어 모델에 넘기는 시각 토큰 수는 늘지 않습니다.

## 공개 코드와 후속

- 공개 non-reg 모델은 `interpolate_antialias=False`이고 reg 모델만 `True`여서(논문 부록 A는 항상 켠다고 씀) 공개 쌍을 비교하면 register와 보간 설정이 섞입니다.
- 공개 register 모델은 LVD-142M ViT-g(와 증류 S/B/L)이고 논문 실험은 ViT-L ImageNet-22k입니다. register 학습 설정 yaml과 고노름 분석·탐침·LOST 코드는 저장소에 없습니다.
- 후속: Jiang 외(arXiv:2506.08010, NeurIPS 2025 스포트라이트)는 재학습 없이 test-time register로 같은 효과를 낸다고 주장합니다. DINOv3(arXiv:2508.10104)는 register 4개를 쓰지만 7B에서 새로운 채널 이상치가 생긴다고 보고합니다.
- LLM의 attention sink와 닮았지만 같은 메커니즘이라는 증거는 이 논문에 없습니다.

## 인용할 때

- 인용 가능: register 추가가 DINOv2 ViT-L에서 고노름 토큰을 없애고 LOST를 +20 corloc 올린다, 4개의 추가 FLOPs는 224 px에서 약 1.6%, 1개로도 artifact가 사라진다.
- 인용하지 말 것: "큰 모델에서만 생긴다"의 일반화, ImageNet-1k·Places205에서의 전역 정보 주장, 모든 하류에서의 이득.
- 한계: 단일 실행, 시드 없음, 임계값 손선택, 통계는 표준 평가 세트 크기 가정.

분석 파일과 재계산 스크립트는 `analysis/`에 있습니다(`table_check.py`).

## 자료

- [통합 리포트(HTML)](report/report_public.html)
- [01. 논문 분석: Vision Transformers Need Registers (arXiv:2309.16588)](analysis/01_paper_analysis.md)
- [02. 계보, 후속 문헌, 이 저장소와의 관계](analysis/02_prior_work.md)
- [03. 재계산과 통계 검증](analysis/03_analysis.md)
- [04. 논문 대 공식 코드, 주장 검증](analysis/04_code_verification.md)
