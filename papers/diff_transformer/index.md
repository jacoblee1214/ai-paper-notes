---
title: "Differential Transformer를 학습 없이 순전파로 확인하기: 행 합 1 − λ, FlashAttention 분해의 비용, 잡음 상쇄 해석의 증거 수준"
date: 2026-12-27
venue: "ICLR 2025 구두"
venue_note: "ICLR 2025 구두 발표. iclr.cc 공식 목록(iclr-2025-orals-posters.json)에서 제목·저자 7명·Accept (Oral)·구두 항목 id 31859(/virtual/2025/oral/31859)를 직접 확인(2026-12-27). arXiv v2 comment는 Accepted as an Oral Presentation at ICLR 2025"
tags: [attention, Differential Transformer, attention noise, attention sink, FlashAttention, 구현 모드]
paper: "Differential Transformer (arXiv:2410.05258)"
code: "https://github.com/microsoft/unilm/tree/master/Diff-Transformer"
summary: "Ye 외의 Differential Transformer(두 softmax 지도의 차)를 학습 없이 PyTorch 순전파로 짜서(pytest 75개) 확인했습니다. 차분 지도의 행 합은 1 − λ이고, λ = 0이면 QK 차원 d·V 차원 2d인 표준 attention이며, 두 지도가 같고 λ = 1이면 출력이 0입니다. 파라미터는 같은 크기 Transformer와 층당 6d개만 다르고 KV 캐시는 같습니다. FlashAttention 호환 분해는 직접 계산과 1e-15에서 같지만 attention 행렬곱은 1.5배(커스텀 커널) 또는 2배(원본 커널)입니다. '잡음을 상쇄해서 성능이 좋아진다'는 해석은 두 지도의 잡음이 비례할 때만 정확히 성립하고(닫힌 식), 논문에는 인과 증거가 없으며, 저자 자신의 후속 V2가 head 정규화·스칼라 λ·attention 모듈의 파라미터 일치를 모두 바꿨습니다. 3.1절의 '약 2.8B'는 구성으로 계산하면 3.17B(비임베딩)입니다."
---

# Differential Transformer를 학습 없이 순전파로 확인하기

Differential Transformer(Ye, Dong, Xia, Sun, Zhu, Huang, Wei, ICLR 2025 구두)는 head마다 softmax 지도 두 개를 만들어 뺍니다.

> DiffAttn(X) = (softmax(Q1K1ᵀ/√d) − λ softmax(Q2K2ᵀ/√d)) V,  λ = exp(λ_q1·λ_k1) − exp(λ_q2·λ_k2) + λ_init   (식 (1), (2))

head 수는 같은 크기 Transformer의 절반(h = d_model/2d)이고 head별 RMSNorm과 배율 (1 − λ_init)이 붙습니다(식 (3)). 이 글은 핵심 계산을 PyTorch로 직접 짜서(`minimal_impl.py`, CPU, 테스트 75개) **학습 없이 순전파 성질만** 확인한 기록입니다. 입력은 무작위, 크기는 차원 ≤ 256, 길이 ≤ 512, float64입니다. 논문 그림은 쓰지 않았고(arXiv 비독점 배포 라이선스) 공식 코드(MIT)는 읽기만 했습니다. 품질과 속도 주장은 학습·GPU가 필요해 재현하지 않았습니다.

## 차분 지도의 성질

- **행 합이 1 − λ입니다.** 두 softmax의 행 합이 1이므로 차분 지도의 행 합은 1 − λ이고, 인과 마스크에서도 같습니다(λ ∈ {−0.3, 0, 0.2, …, 1.7}에서 1e-12). 첫 토큰 행은 (1 − λ)v₀입니다.
- **λ = 0이면 QK 차원 d, V 차원 2d인 표준 attention**이고, 두 지도가 같고 λ = 1이면 출력이 0, 두 지도가 같고 λ가 임의면 (1 − λ)배한 표준 attention입니다. head별 RMSNorm은 이 전체 배율을 지웁니다(eps = 0이면 정확히). 그래서 (1 − λ_init)을 정규화 뒤에 곱하는 것은 **깊은 층의 출력을 0.8 → 0.2로 줄이는 층별 스케줄**이고, 초기화 시점의 기울기 노름 비도 28층 대 1층이 0.251로 (1 − 0.8)/(1 − 0.2) = 0.25와 같았습니다.
- **음의 가중치**가 일반 입력에서 생기므로 출력은 value의 볼록 결합이 아닙니다. λ의 범위는 제한이 없어 λ > 1이면 행 합이 음수입니다. 후속 DIFF V2는 λ를 sigmoid로 바꿔 행 합을 (0, 1)에 둡니다.

## 파라미터, KV 캐시, 비용

- 투영 Q, K, V, O는 모두 d_model × d_model이라 **파라미터가 정확히 같고**, 더 갖는 것은 λ 벡터 4d개와 head 정규화 2d개(공식 코드는 head 사이 공유)로 층당 6d(d = 128이면 768)개입니다. **KV 캐시도 토큰·층당 2·d_model로 같아**서 차분 attention이 KV 캐시를 줄이지 않습니다.
- FlashAttention은 softmax와 V 곱을 한 커널에서 하므로 지도를 먼저 뺄 수 없습니다. 논문 부록 A의 분해(A1V − λA2V, 또는 V를 쪼개 커널 네 번)는 직접 계산과 float64에서 1.3e-15 안으로 같지만(타일 온라인 softmax 참조 구현으로 확인), **attention 행렬곱이 표준의 1.5배(FlashDiff_1) 또는 2배(FlashDiff_2)**입니다. 층 전체 FLOPs로는 3B 2K에서 +5%, 4K에서 +9%이고, 논문 Table 7의 측정(−9%, −12%)과 방향이 같습니다. 4K 행의 인쇄 감소율(−12%, −10%)은 인쇄된 처리량으로 다시 계산하면 −10.3%, −8.7%입니다.
- 논문 3.1절의 "총 파라미터 약 2.8B"는 같은 절의 구성(hidden 3072, 28층, FFN 8192, 어휘 100,288)으로 계산하면 **비임베딩 3.17B, 임베딩 포함 3.48B**입니다. 부록 E Table 10의 다섯 크기는 같은 산식으로 이름 크기와 1% 안에서 맞습니다.

## "잡음 상쇄" 해석은 어디까지 맞는가

공통 잡음 모형: 두 지도의 로짓이 같은 잡음 z를 공유하고 지도 1에만 위치 s에 신호 δ가 더해지면, s가 아닌 모든 위치에서 A1_j / A2_j = Z/(Z + (e^δ − 1)w_s) = r로 위치와 무관합니다. 그래서 **λ = r이면 잡음 위치의 차분 가중치가 정확히 0**이고 신호 위치는 양수로 남습니다(시험, 오차 < 1e-14). 반대로 잡음이 두 지도에서 독립이면 크기가 1 + λ²배로 커집니다(상관 ρ에서 1 + λ² − 2λρ). 즉 상쇄는 **두 지도의 잡음이 비례할 때만** 성립하는 조건부 성질입니다.

논문의 증거는 3B 한 쌍에서 바늘 과제의 정답 구간·잡음 구간 normalized attention score(Table 3)이며, 정규화 방식이 적혀 있지 않고 개입 실험이 없습니다. 절제(Table 6)에는 λ를 0으로 고정한 같은 head 구성이나 두 지도의 합 같은 대조가 없어, 이득이 뺄셈 때문인지 Q·K 투영 쌍이 하나 더 있기 때문인지 가려지지 않습니다. 이후 문헌 세 편은 본문을 다시 읽었습니다. DEX(arXiv:2505.16333, NeurIPS 2025)는 직접 학습한 0.4B 모델 한 쌍에서 두 지도가 비현저 토큰에서 강하게 상관하는 것(상쇄 조건과 같은 방향)과 차분 attention이 오히려 덜 희소한 것을 관찰하고, 이득 요인을 음수 attention의 표현력, head 중복 감소, 학습 동역학으로 제안합니다. 모두 관찰 비교라 뺄셈의 인과 효과를 분리하지는 않습니다. 독립 통제 연구(arXiv:2605.20798, 1.2B, 같은 데이터·레시피, 기준선만 3시드)에서는 Diff-Attn(시드 1개)의 하류 평균 정확도가 기준선보다 0.005 낮습니다(z −2.45). Bonferroni·Holm 보정 후에는 비유의, BH에서는 유의입니다. 그 구현은 head 수 반감과 지도당 QK 차원이 적혀 있지 않아 공식 구성인지 확인되지 않습니다. **저자 자신의 DIFF V2는 head별 정규화를 제거하고 λ를 토큰별 sigmoid로 바꾸고 attention 모듈의 파라미터 일치를 포기했으며, 동기 설명에서 잡음 상쇄 대신 softmax의 크기 제약과 sink 제거를 듭니다.** "잡음을 상쇄해서 좋아진다"는 가설이고, 인용할 때는 "저자들은 … 라고 해석한다"가 안전합니다.

## 표 재계산

- 평균(Table 1, 8)은 반올림 안에서 맞고, Fig. 5의 평균 행도 최대 0.004 안에서 맞습니다.
- 350B 토큰 통제 비교(Table 8): 0-shot에서 항목별 Diff − Transformer는 +0.8, +1.5, **BoolQ −2.8**, HellaSwag +2.8, +1.4, +1.0, +1.1이고 평균 +0.83(표준 분할 문항 수를 가정한 z 1.3), 5-shot은 평균 +1.59(z 2.4)입니다. 모두 한 번 학습한 모델 하나씩이라 학습 시드 변동은 반영되지 않습니다.
- 환각(Table 4, n = 100, GPT-4o 판정): 6칸이 모두 +7–+19점으로 같은 방향이지만 Holm 보정 후 유의한 것은 MultiNews 한 칸입니다. 4K 다중 바늘(칸당 250문항)은 N = 4, 6에서 z 5.5, 7.3으로 표본 오차 밖입니다.
- 상위 활성 값(Table 5)은 attention 로짓 8.2배, 은닉 2.1배 줄지만 중앙값은 Diff가 더 큽니다(은닉 1.2 대 0.6). 논문 본문에 attention sink라는 말이 없어, sink 문헌과의 연결은 해석입니다.

## 공식 코드 정적 대조에서 본 것

`multihead_diffattn.py`는 논문 식과 같습니다(λ는 층마다 스칼라, head별 RMSNorm의 가중치는 head 사이 공유). 다만 GQA를 쓰면 naive 경로는 Q의 두 덩이가 같은 K 덩이에 대응(K1 = K2)하고 FlashAttention 경로는 서로 다른 덩이를 써서 같은 가중치가 다른 함수를 냅니다(색인 규칙만 확인, 실행하지 않음). 논문 결과는 GQA를 쓰지 않아 영향이 없습니다.

## 한계

학습, 품질·장문맥·환각·ICL의 재현, 처리량 측정, 학습된 모델의 sink 비율과 두 지도의 잡음 상관은 확인하지 못했습니다. 이후 문헌은 DEX, 통제 연구, V2 블로그만 본문을 읽었고 나머지는 초록 수준입니다.

## 재실행

```bash
pip install torch scipy pytest
python3 -m pytest analysis/test_minimal_impl.py -q -p no:cacheprovider   # 75개, 약 1초
cd analysis && python3 run_checks.py                                   # results.json
```

## 자료

- [최소 구현](analysis/minimal_impl.py)
- [01. 논문 분석: Differential Transformer (arXiv:2410.05258)](analysis/01_paper_analysis.md)
- [02. 계보, 이후 변형, 이 저장소의 다른 분석과의 관계](analysis/02_prior_work.md)
- [03. 식 유도 검산, 최소 구현, 산술, 표 재계산](analysis/03_analysis.md)
- [04. 이후 문헌의 확인·수정·반박 (C1–C10)과 공식 코드 정적 대조 (D1–D6)](analysis/04_claim_verification.md)
