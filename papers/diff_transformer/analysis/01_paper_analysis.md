# 01. 논문 분석: Differential Transformer (arXiv:2410.05258)

- 저자: Tianzhu Ye, Li Dong, Yuqing Xia, Yutao Sun, Yi Zhu, Gao Huang, Furu Wei (Microsoft Research, Tsinghua University)
- 분석 판: arXiv v2(2025-04-07, 최신, ICLR 2025 서식)입니다. v1은 2024-10-07입니다. 제목은 arXiv API로 확인했고 표와 같습니다(`Differential Transformer`).
- 학회: **ICLR 2025 구두 발표**입니다. `iclr.cc/static/virtual/data/iclr-2025-orals-posters.json`에서 제목 일치, 저자 7명 일치, `Accept (Oral)`, 구두 항목 id 31859(`/virtual/2025/oral/31859`)와 같은 논문의 포스터 항목 id 29792를 확인했습니다(2026-12-27, 받은 JSON은 확인 뒤 삭제). arXiv v2 comment는 "Accepted as an Oral Presentation at ICLR 2025"입니다.
- 코드: `github.com/microsoft/unilm/tree/master/Diff-Transformer`(MIT)입니다. 정적으로만 읽었습니다(`04`).

## 1. 문제

softmax attention은 모든 키에 0이 아닌 가중치를 주므로, 관련 없는 문맥에도 attention이 새어 정답 구간이 묻힌다는 주장입니다(1절, Fig. 1). 논문은 이 새는 몫을 **attention noise**라 부르고, 바늘 찾기 과제에서 정답 구간 주변의 attention 점수를 시각화해 근거로 듭니다. "noise"는 정의된 양이 아니라 **정답 구간이 아닌 문맥에 간 normalized attention score**(Table 3의 열 이름)입니다. 이 정의에서 attention sink(첫 토큰 쏠림)나 구두점 같은 구조적 토큰의 몫과 정답과 무관한 의미 있는 문맥의 몫은 구분되지 않습니다. 본문에는 "sink"라는 단어가 한 번도 나오지 않습니다(Fig. 1의 `<BOS>` 표기뿐, `02`·`04`에서 연결).

## 2. 방법

### 2.1 차분 attention (식 (1), (2))

입력 X의 선형 투영을 두 덩이로 나눕니다: [Q1; Q2] = XW^Q, [K1; K2] = XW^K, V = XW^V. 여기서 W^Q, W^K, W^V ∈ R^{d_model × 2d}(head 하나 기준)이고 Q·K 덩이는 각각 N×d, V는 N×2d입니다.

- 식 (1): DiffAttn(X) = (softmax(Q1 K1ᵀ/√d) − λ softmax(Q2 K2ᵀ/√d)) V
- 식 (2): λ = exp(λ_q1·λ_k1) − exp(λ_q2·λ_k2) + λ_init, λ_q1, λ_k1, λ_q2, λ_k2 ∈ R^d는 학습 벡터이고 λ_init ∈ (0, 1)은 상수입니다.
- λ_init = 0.8 − 0.6·exp(−0.3·(l − 1)), l ∈ [1, L]은 층 번호입니다(2.1절). 같은 값을 모든 층에 쓰는 대안(0.8, 0.5)은 Table 6에서 거의 같습니다.
- λ는 **층마다 스칼라 하나**이고 같은 층의 head들이 공유합니다(2.1절 "Multi-Head").

### 2.2 다중 head, head별 정규화 (식 (3))

head_i = (1 − λ_init)·LN(DiffAttn(X; W_i^Q, W_i^K, W_i^V, λ)), MultiHead = Concat(head_1, …, head_h) W^O. LN은 head마다 따로 쓰는 RMSNorm이고 Fig. 2는 이를 GroupNorm으로 그렸습니다. 고정 배율 (1 − λ_init)은 "기울기 흐름을 Transformer와 맞추기" 위한 것이며 부록 G가 증명이라고 부릅니다.

- **head 수 h = d_model / 2d**: 같은 d(= Transformer의 head 차원)를 쓰므로 Transformer의 절반입니다. 그러면 Q, K, V, O 투영이 모두 d_model × d_model이라 **파라미터와 투영 FLOPs가 같습니다**(2.1절 끝). 3B 구성: d = 128, Transformer 24 head, Diff 12 head(3.1절).
- 층: Y = MultiHead(LN(X)) + X, X' = SwiGLU(LN(Y)) + Y (식 (4), (5)). SwiGLU 은닉은 8/3·d_model입니다. 즉 LLaMA 구성에서 attention만 바꾼 것입니다.

### 2.3 FlashAttention 호환 (부록 A)

차분 지도를 만들지 않고 softmax(·)V를 따로 계산해 뺍니다. Q/K 차원과 V 차원이 다른 커널(xformers, 저자의 customized-flash-attention)이면 `A1 = flash(Q1,K1,V)`, `A2 = flash(Q2,K2,V)`, 출력 `A1 − λA2`(FlashDiffAttn_1)이고, 같아야 하는 커널(원본 flash-attention)이면 V를 둘로 쪼개 커널을 네 번 부릅니다(FlashDiffAttn_2). 두 분해가 직접 계산과 같음은 `analysis/test_minimal_impl.py`가 확인합니다(`03` §3).

## 3. 실험 (표 번호는 v2)

| 절·표 | 내용 | 설정 | 비고 |
|---|---|---|---|
| 3.1, Table 1 | 3B, **1T 토큰**, LM Eval Harness 0-shot 7과제 | hidden 3072, 28층, d = 128, 4096 길이, 배치 4M 토큰, AdamW, lr 3.2e-4 | 비교 대상 OpenLLaMA-3B-v2, StableLM-base-alpha-3B-v2는 **다른 모델에서 옮긴 값**이고 StableLM-3B-4E1T는 일부 칸이 비어 있음 |
| 부록 B, Table 8 | **같은 설정 350B 토큰** Transformer-3B 대 Diff-3B, 0-shot과 5-shot | 3.1절과 같은 recipe | 이후 모든 실험(3.3–3.7)이 이 체크포인트를 씀. 직접 통제 비교는 이 표 하나 |
| 3.2, Fig. 3 | 모델 크기(830M–13.1B, 40K 스텝, 길이 2048, 배치 0.25M)와 3B의 학습 토큰 수에 따른 검증 손실 | 부록 E Table 10 | 점 값은 표가 아닌 그림. 적합 곡선으로 "62.2%(6.8B 대 11B), 59.5%(7.8B 대 13.1B), 63.7% 토큰" |
| 3.3, Fig. 4 | 64K 길이 확장(추가 1.5B 토큰, RoPE θ 640,000), 책 데이터의 누적 평균 NLL | 3B 350B 체크포인트에서 이어서 | 그림 |
| 3.4, Table 2, Fig. 5, Table 3 | 다중 바늘 검색(N개 바늘, R개 질의, 깊이 5개 × 길이, 칸당 50문항). 4K와 64K. 정답 구간과 잡음 구간의 attention 점수 | 3B | Table 3: 정답 0.03–0.09 대 0.27–0.40, 잡음 0.49–0.54 대 0.01–0.02 |
| 3.5, Fig. 6, 7, 부록 F Fig. 11 | 다샷 ICL(TREC 6, TREC-fine 50, Banking-77, Clinic-150, 64K까지)과 예시 순서 순열(시드 10개 또는 30개)의 정확도 폭 | 3B 64K | 그림만, 값 표 없음 |
| 3.6, Table 4 | 맥락 환각(요약 3개, QA 3개), **GPT-4o 이진 판정**, 데이터셋당 100개 | 3B | Chuang 외(Lookback Lens)의 프로토콜 |
| 3.7, Table 5, Fig. 8 | 상위 활성 값(attention 로짓, 은닉 상태, 0.4M 토큰)과 attention 로짓 absmax 양자화(HellaSwag) | 3B | |
| 3.8, Table 6 | 1.4B 절제: head 수·차원, GroupNorm, λ_init | 1.4B, 검증 손실을 AR-Hit과 Others로 분해 | 한 번 실행 |
| 부록 A, Table 7 | 처리량(토큰/초, H100-80GB, customized-flash-attention) | 3B 2K, 3B 4K, 13B 2K | −5%–−12% |
| 부록 C, Fig. 9, 10 | 수학 추론(합성 수학 20B 토큰 연속 학습, DeepSeek-R1 증류 SFT 2B 토큰) 8개 벤치 | 3B 64K 체크포인트 | **v2에서 추가**. 평균 +7.5%, 20B 토큰 지점 +11.3% |
| 부록 G | 기울기 흐름: A1, A2, A의 기울기 크기가 같은 차수라는 논증 | | `03` §4에서 식을 autograd로 검산 |

## 4. 주장과 근거 위치

| 주장 | 위치 | 근거의 성격 |
|---|---|---|
| 차분 attention은 잡음 attention을 상쇄한다 | 초록, 1절, Fig. 1, Table 3 | 한 모델 쌍의 검색 과제에서의 attention 점수. 인과 개입 없음 |
| 65% 모델 크기·토큰으로 같은 손실 | 1절, 3.2절, Fig. 3 | 한 번 실행한 5개 크기, 적합 곡선 |
| 장문맥, 검색, 환각, ICL, 이상치에서 우위 | 3.3–3.7절 | 3B 한 쌍(350B 토큰) |
| head별 정규화는 필수, λ_init은 둔감 | 3.8절, Table 6 | 1.4B 한 번 실행 |
| 처리량 손실은 허용 범위 | 부록 A, Table 7 | H100 측정, customized 커널 |
| 훈련 안정성: 기울기 흐름이 Transformer와 같다 | 2.2절, 부록 G | 휴리스틱 크기 논증(A1 = A2 = Θ(A)) |

## 5. 한계 (논문과 우리가 본 것)

- 논문 본문의 한계 서술은 결론 한 단락(저비트 attention 커널, KV 캐시 압축은 미래 과제)이 전부입니다.
- **통제 비교가 3B 350B 토큰 한 쌍과 1.4B 절제 한 벌**이고 모든 표가 한 번 실행입니다. 시드 변동이 없습니다.
- 장문맥·검색·ICL·환각 실험의 모델은 모두 350B 토큰 3B 한 쌍입니다. 1T 모델(Table 1)은 외부 모델과만 비교합니다.
- "noise"가 정의된 양이 아니고 normalized score의 정규화 방법이 적혀 있지 않습니다(I3).
- 절제에 **같은 softmax 지도 구성을 쓰는 비차분 대조(예: λ를 0으로 고정, 두 지도의 합)가 없습니다**(`03` §1.4, `04` C1).
- 환각 판정은 GPT-4o 이진 판정이고 판정자 일치도는 인용으로만 대신합니다.

## 6. 판본 차이 (v1 → v2)

텍스트를 줄 단위로 대조했습니다. 모든 표의 값(Table 1–7)은 v1과 v2가 같습니다.

- **부록 C(수학 추론)가 v2에서 새로 생겼습니다**(Fig. 9, 10). 초록, 서론, 결론에 수학 추론이 추가되었습니다.
- 2.1절에 Naderi 외(2024)의 "차분 attention이 attention 행렬의 스펙트럼 분포를 균형 있게 해 rank collapse를 해소한다"는 문장이 추가되었습니다(인용으로만, 증명은 없음).
- 부록 번호가 바뀌었습니다(v1의 부록 C–F가 v2의 D–G). 기울기 흐름 증명은 v1 부록 F, v2 부록 G입니다.
- ICLR 2025 서식으로 바뀌었습니다.

## 7. 논문 안의 불일치 I1–I6

| 번호 | 내용 | 근거 |
|---|---|---|
| I1 | 3.1절은 3B 모델의 총 파라미터가 "약 2.8B"라 하지만, 같은 절과 Table 9의 구성(hidden 3072, 28층, FFN 8192, 어휘 100,288)으로 계산하면 **비임베딩 3.17B, 임베딩 하나를 더하면 3.48B**(입출력 임베딩을 따로 두면 3.79B)입니다. Table 10의 다섯 크기는 같은 산식으로 이름 크기와 1% 안에서 맞습니다(833.6M, 1.41B, 2.77B, 6.85B, 13.10B). 2.8B는 StableLM-3B-4E1T의 크기(hidden 2560, 32층)와 같아 그 설정의 수치가 옮겨 온 것으로 보입니다(추정). | `03` §2, `results.json` |
| I2 | Table 7의 감소율이 손실과 맞지 않는 칸이 있습니다: 3B 2K 학습 −8.4%(인쇄 −9%), **3B 4K 학습 −10.3%(인쇄 −12%)**, **3B 4K 순전파 −8.7%(인쇄 −10%)**. 나머지 세 칸은 반올림 안에서 맞습니다. 인쇄가 실제보다 나쁘게 적혀 있어 방향은 보수적입니다. | `03` §6.1 |
| I3 | Table 3 / Fig. 1의 "normalized attention score"가 어떻게 정규화되는지 적혀 있지 않습니다. 차분 지도의 행 합은 1 − λ이고 음수 원소가 있어 보통의 정규화가 정의되지 않습니다. Diff의 "정답 + 잡음" 합은 0.28–0.41, Transformer는 0.54–0.58로 두 모델의 나머지(제3 토큰) 몫이 다릅니다. | `03` §1.3 |
| I4 | 3.2절의 "약 65%"는 서론에서 쓰이지만 본문의 수치는 62.2%, 59.5%, 63.7%입니다. 11B(62.2%의 분모)는 적합 곡선에서 읽은 값이고 점 표가 없어 재적합할 수 없습니다. Fig. 3 주석은 "38% fewer params"(= 62%)와 "36% fewer tokens"(= 64%)입니다. | `03` §6.2 |
| I5 | 부록 E Table 10의 830M 모델은 hidden 1536, 8 head라 d = 1536/(2·8) = 96입니다. 3.1·3.8절의 d = 128 서술과 다릅니다(크기 표 안에서는 d를 적지 않음). | `03` §2 |
| I6 | 서론과 부록 B는 Diff가 "다양한 과제에서 Transformer를 앞선다"고 쓰지만, Table 8 0-shot의 **BoolQ는 Diff가 2.8점 낮습니다**(60.1 대 62.9, 우리 가정 n에서 z −2.3). 평균은 +0.83(z 1.3)입니다. | `03` §6.3 |
