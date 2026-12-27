# 01. 논문 분석: Root Mean Square Layer Normalization (RMSNorm, arXiv:1910.07467)

Biao Zhang(Edinburgh), Rico Sennrich(Zurich·Edinburgh). NeurIPS 2019(포스터, 학회 확인은 README). 분석 판은 arXiv v1(2019-10-16)이며 **v2 이후가 없습니다**(abs 페이지의 제출 이력은 v1 하나). 쪽·절·표·식 번호는 이 판 기준입니다. 분석일 2026-12-27.

## 1. 문제와 동기 (1절)

LayerNorm은 층 안의 평균·분산으로 합산 입력을 정규화해 학습을 안정시키지만, 정규화 층이 많은 깊은 모델·RNN에서는 단계당 계산이 늘어 "학습 스텝 수로 본 이득이 단계당 비용 증가로 상쇄"됩니다(그림 1: GRU RNNSearch에서 기준선 손실 7.0에 이르는 시점에 LayerNorm은 같은 스텝 수에서 5.4, 같은 시간에서 5.9). 저자들의 가설은 **LayerNorm의 성공은 재중심 불변성이 아니라 재척도 불변성 덕분**이라는 것이고(4절), "평균 정규화는 은닉 상태나 기울기의 분산을 줄이지 않는다"(1절)는 주장은 본문에 검증이 없습니다.

## 2. 방법

| 식 | 내용 | 위치 |
|---|---|---|
| (1) | a_i = Σ_j w_ij x_j, y_i = f(a_i + b_i) | 3절 |
| (2)–(3) | LayerNorm: ā_i = (a_i − μ)/σ · g_i, μ = 평균, σ = 1/n 분산의 제곱근(편향 추정) | 3절 |
| (4) | **RMSNorm**: ā_i = a_i / RMS(a) · g_i, RMS(a) = sqrt(1/n Σ a_i²) | 4절 |
| (5) | 일반형 y = f(Wx / RMS(a) ⊙ g + b) | 4.1절 |
| (6)–(7) | RMS(αx) = αRMS(x), 가중치 행렬을 δ배 해도 출력 불변 | 4.1절 |
| (8) | ∂L/∂b = ∂L/∂v, ∂L/∂g = ∂L/∂v ⊙ Wx/RMS(a) | 4.2절 |
| (9)–(10) | ∂L/∂W = Σ_i x^T ⊗ (diag(g) ∂L/∂v × R)_i, R = (1/RMS)(I − (Wx)(Wx)^T / (n RMS²)). 배율 δ에서 R' = R/δ | 4.2절 |
| 5절 | **pRMSNorm**: 앞 k = ⌈n·p⌉개 원소만으로 RMS를 추정 | 5절 |

- **평균이 0이면 RMSNorm = LayerNorm**이라고 4절이 직접 씁니다. RMS는 구 √n의 반지름 위로 입력을 보내고, L2 노름(RMS의 √n배)은 "경험적으로 층 정규화로 작동하지 않았다"고 서술합니다(4절, 표 2의 L2-Norm).
- 표 1: BatchNorm, WeightNorm, LayerNorm, RMSNorm, pRMSNorm의 여섯 불변성(가중치 행렬·벡터 재척도, 가중치 재중심, 데이터 재척도·재중심, 한 표본 재척도)을 ✓·✗로 정리합니다. RMSNorm은 LayerNorm에서 **가중치 재중심 ✓ 한 칸만** 잃는다고 주장합니다(표 1). 이 표는 우리가 여섯 칸 모두 수치로 재현했습니다(`03` §1).
- 4.2절의 "negative correlation"은 통계적 상관이 아니라 **반비례**(∂L/∂W ∝ 1/δ)를 뜻합니다(`03` §3). 이를 근거로 "암묵적 학습률 조정"이라고 부르는데, 논문은 이 효과를 측정하지 않습니다.
- 5절: pRMSNorm은 뉴런이 iid라는 가정에서 앞 k개를 씁니다. "RMS는 RMS의 편향 추정이고 부정확하며 작은 m에서 기울기가 폭주한다"고 쓰지만 **m은 정의되지 않았고**(k의 오기로 읽힘) 첫 문장은 모자(hat) 기호가 빠졌습니다. 실제로는 p = 6.25%를 모든 실험에 씁니다(그림 3은 RNNSearch에서 p를 10%씩 바꿔 BLEU 변화가 작다고 보고).

## 3. 실험 (6절, 부록 A)

| 표·그림 | 과제·모델 | 내용 | 핵심 수치 |
|---|---|---|---|
| 그림 2, 표 2 | WMT14 En-De, RNNSearch(Nematus, TensorFlow) | BLEU와 1k 스텝당 시간(3회 평균 ± 표준편차) | LN 665 s, RMS 501 s(24.7%), pRMS 493 s(25.9%), 기준선 399 s |
| 그림 3·7, 표 3 | RNNSearch(Theano, PyTorch) | 같은 과제 | Theano RMS 34.0%, PyTorch RMS 11.0%, pRMS 12.0% |
| 표 4 | Transformer base, 300K 스텝, V100 | 정규화 없는 기준선은 학습 실패(BLEU 0) | RMS 6.9%, pRMS 9.3% |
| 표 5 | RNNSearch 디코더 GRU 은닉 | 토큰 위치별 평균·표준편차 | 기준선 S 3.04, LN 1.51, RMS 1.50. 평균은 기준선 −1.60, LN −0.51, RMS −0.73 |
| 그림 4 | 초기화 중심 0.2 | LayerNorm이 불안정하고 RMSNorm이 더 견고 | 그림만 있음 |
| 그림 5, 표 6 | CNN/Daily Mail 독해(attentive reader) | 검증 오류율, 0.1k 스텝 시간 | RMS 15.1%, pRMS 15.8% |
| 그림 6, 표 7·8 | 이미지-캡션 검색(order-embedding, Theano) | R@K와 시간 | RMS 40.8%, pRMS 63.9% |
| 그림 9, 표 10 | CIFAR-10, ConvPool-CNN-C, 2080 Ti | 테스트 오류 | 기준선 8.96, BN 8.25, WN 8.28, LN 10.49, RMS 8.83, pRMS 10.37 |

부록 A: Adam, RNNSearch 학습률 1e-4 배치 80, Transformer 4000 워밍업·배치 25,000 토큰, CIFAR p = 12.5%.

## 4. 주장과 근거 위치 (P1–P8)

- **P1.** RMSNorm은 LayerNorm과 비슷한 품질에 7–64% 빠르다(초록, 결론). 근거: 표 2–4, 6, 8, 10의 시간. **우리 재계산(`03` §6)**: 괄호 속 백분율은 모두 맞고, 낮은 쪽 6.9는 RMSNorm(Transformer), 높은 쪽 63.9는 **pRMSNorm**(order-embedding)입니다. RMSNorm만 보면 6.9–40.8입니다. 속도는 단계당 시간이고 구현·프레임워크·GPU가 표마다 다릅니다.
- **P2.** 재척도 불변성이 LayerNorm 성공의 핵심이다(4절, 가설). 근거: 표 2·4·6–10에서 RMSNorm ≈ LayerNorm. 직접 검증(재중심 제거 대 재척도 제거 절제)은 없습니다.
- **P3.** 입력·가중치 재척도 불변(식 (6), (7), 표 1). **우리 검증: 일치**(`03` §1).
- **P4.** ∂L/∂g, ∂L/∂b는 W·x의 재척도에 불변이고, ∂L/∂W는 입력 재척도에 불변이며 가중치 재척도에 반비례해 "암묵적 학습률 조정기"가 된다(식 (8)–(10)). **우리 검증: 일치**, 다만 효과의 크기는 측정되지 않았고 우리는 한 스텝 상대 크기가 1/δ²임을 보였습니다(`03` §3).
- **P5.** pRMSNorm은 p = 6.25%에서도 경쟁력이 있다(그림 3, 표 3·4·6–10). 속도는 일관되지 않다고 저자들도 인정합니다(6.1절 "sometimes tends to be slower", 결론).
- **P6.** RMSNorm은 평균을 정규화하지 않아도 평균이 기준선보다 안정적이다(표 5). 단일 모델·단일 실행의 요약 통계입니다.
- **P7.** 초기화 중심이 비정상(0.2)일 때 RMSNorm이 LayerNorm보다 견고(그림 4). 그림 하나, 단일 실행.
- **P8.** RMSNorm은 LayerNorm의 drop-in 대체다(결론). 논문 시험 범위는 아래 한계를 보십시오.

## 5. 논문 자체의 오기·불일치 (I1–I6)

| ID | 내용 | 위치 |
|---|---|---|
| I1 | "RMSNorm surpassing the Baseline by **0.013%**"는 표 10에서 8.96 − 8.83 = **0.13**%p(자릿수 오기) | 6.4절 끝 |
| I2 | "pRMSNorm ... sacrificing test accuracy of 1.54%"의 1.54는 RMSNorm 대비(10.37 − 8.83). 같은 문단의 LayerNorm 1.53은 기준선 대비(10.49 − 8.96)이고 pRMSNorm의 기준선 대비는 1.41 | 6.4절 |
| I3 | 5절 "RMS is a biased estimation of the RMS"(hat 누락), "small m"의 m 미정의 | 5절 |
| I4 | 식 (9)는 합의 상한과 출력 차원 모두를 n으로 쓰고 항 R_i의 첨자 정의가 없음. 한 표본에 대해 R^T(g ⊙ ∂L/∂v)x^T로 읽으면 autograd와 3e-16에서 일치(`03` §3) | 4.2절 |
| I5 | 표 8 설명 "RMSNorm accelerates training speed by 40%∼64% compared with LayerNorm"에서 64는 pRMSNorm의 값(RMSNorm은 40.8) | 6.3절 |
| I6 | 표 3 pRMSNorm PyTorch 속도 향상 12.0%는 RMSNorm 11.0%와 같은 오차 안(754 ± 36.1 대 763 ± 16.2 s)인데 본문은 "pRMSNorm sometimes tends to be slower"로 서술 | 6.1절 |

## 6. 한계 (논문의 시험 범위)

- 모델·규모: 대부분 RNN(GRU, LSTM)과 Transformer base(d=512, FFN 2048, 8 head, 단일 크기), 소형 CNN. **사전정규화(pre-norm) Transformer, 수십억 매개변수 LLM, 손실 대 연산량(compute) 곡선은 시험하지 않았습니다.** 표 4의 Transformer는 "base setting as in [31]"이라 원형의 사후 정규화 구조로 읽히나 논문이 위치를 명시하지는 않습니다.
- 품질 비교: BLEU·R@K·오류율은 **단일 실행**이고 시드 분산이 없습니다. RMSNorm − LayerNorm BLEU 차이는 8칸에서 −0.6 ~ +0.2, 평균 −0.05입니다(`03` §6). "comparable"은 동등성 검정이 아니라 차이가 작다는 서술입니다.
- 속도: 시간은 3회 평균 ± 표준편차이고 구현이 모델마다 다르며(Nematus TF, Theano, 직접 구현 PyTorch), GPU도 TITAN X, V100, 2080 Ti로 다릅니다. 커널 융합 전 구현입니다(결론은 융합과 "직교하리라 기대"한다고만 씀).
- 매개변수 효과: gain g의 초기값 1과 optimizer(Adam)의 상호작용은 다루지 않습니다. L2-Norm 실패는 `03` §5에서 gain 매개변수화 문제와 구분해 다룹니다.
- eps: 식 (4)에 eps가 없습니다. 공식 코드 세 구현의 eps 위치가 서로 다릅니다(`04` D1–D4).
