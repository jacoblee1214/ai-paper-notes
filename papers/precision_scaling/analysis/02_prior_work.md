# 02. 계보, 가까운 대안, 자료 (Scaling Laws for Precision)

선행 연구 서술은 논문 본문(§1, §2.2, 부록 B)과 참고문헌에서 읽은 것입니다. 이후 문헌은 arXiv API(초록·제목, 2026-12-27)로 찾았고 **본문은 읽지 않았으므로 모두 초록 수준**입니다. 이 저장소의 다른 폴더(`gptq/`, `awq/`, `chinchilla/`, `data_constrained/`, `massive_activations/`)는 README 인용 카드와 분석 문서로 확인했습니다.

## 1. 계보

```
Kaplan(2020)·Chinchilla(2022): L(N, D) = A N^-α + B D^-β + E, 계산 최적 배분
   ├ Muennighoff(2024, data_constrained/): 반복 데이터를 유효 데이터 D_eff로 환산, α = β 묶기, 포화 지수 꼴
   ├ Sardana & Frankle(2023)·Gadre(2024): 추론 비용을 넣으면 과훈련(D/N ≫ 20)이 최적
   └ 이 논문: 정밀도를 유효 매개변수 N_eff = N·Π(1 − e^(−P/γ))로 넣고, 사후 양자화 열화 항 δ_PTQ를 더함
양자화 쪽
   ├ Dettmers & Zettlemoyer(2022, arXiv:2212.09720): 총 비트 수 기준의 k-비트 추론 스케일링(제로샷 정확도), 4비트가 보통 최적
   ├ LLM.int8, GPTQ(gptq/), AWQ(awq/), SmoothQuant: 사후 양자화 방법
   ├ BitNet b1.58(Ma 외 2024): 구조·학습률을 바꾼 3진 가중치 QAT
   └ FP8 학습(Micikevicius 2022)
```

이 논문의 새로움은 ① 정밀도를 스케일링 식의 연속 변수로 넣은 것, ② PTQ 열화가 D/N에 대한 거듭제곱으로 **학습 데이터와 함께 커진다**는 식 2, ③ 두 가지를 하나의 식(식 9–11)으로 묶은 것입니다(§1, §5).

## 2. 구성 요소별 출처

| 구성 요소 | 출처 | 이 논문의 사용 |
|---|---|---|
| Chinchilla 함수꼴과 α = β 묶기 | Hoffmann 외 2022, Muennighoff 외 2024b | 부록 K. α = β = 0.4965 |
| 계산 비용 6ND | Chinchilla | 6/16 · N D P로 일반화(식 5), 정밀도에 선형 |
| 비용이 정밀도에 선형 | Abdelkhalik 외 2022 | 각주 2에서 "실제로는 선형보다 이득이 작다"고 인정 |
| PTQ 방법 | GPTQ(주 실험), AWQ·RTN(부록 F) | δ_PTQ 측정 |
| 깊이 µP | Yang 외 2022, Bordelon 외 2023 | 학습률 규칙(부록 A) |
| 투영 앞 LayerNorm | Ma 외 2024(BitNet) | 저정밀도 안정화 |
| 포화 지수꼴 N_eff | 저자들이 대안과 비교해 선택(부록 C 표 1) | 식 3·4 |

## 3. 이 저장소 안의 관련 분석과의 관계

| 폴더 | 관계 | 이 분석에서의 연결 |
|---|---|---|
| `chinchilla/` | 이 논문의 기준 식과 같은 꼴. 그쪽은 Besiroglu 점 245개로 재적합하고 적합 흔들림을 확인했음 | 표 2의 A, B, E, α는 Chinchilla 상수와 다른 데이터·구조에서 나온 값이라 비교 불가(`03` §1). 외삽 점검 기준 |
| `gptq/` | 논문 §3의 PTQ 방법 | 우리 GPT-2·Pythia-160M 실험에서 4비트도 FP32보다 유의하게 나쁨(+4–44%)이라, 식 2의 열화가 0이 아니라는 방향과 일치. 단 D/N 의존성은 그쪽에서 다루지 않음 |
| `awq/` | 부록 F의 AWQ 복제 | 그쪽 W4에서 AWQ가 GPT-2에서 RTN과 구분되지 않았음. 논문은 "세 방법이 같은 실패 양상"이라고 주장하는데 그림으로만 제시(`04` C6) |
| `data_constrained/` | 공저자(Muennighoff)의 반복 데이터 법칙 | α = β 묶기와 포화 지수 꼴이 같은 방법론 계열. 반복 데이터와 정밀도의 상호작용은 어느 쪽도 다루지 않음 |
| `massive_activations/` | 활성값의 소수 거대 값 | 부록 L의 "활성값이 더 민감하다"(P_a ≤ 3이면 발산)의 원인 후보. 논문은 granularity 차이로 가능성을 남김 |
| `kv_transform_coding/`, `h2o_kv/`, `resque_kv/` | KV 캐시 압축 | P_kv의 γ_kv = 0.9578이 작아 KV는 4–5비트까지 둔감하다는 서술(부록 M)과 같은 방향 |
| `small_scale_proxies/`, 224 `overtraining_scaling/`(진행 중) | 작은 모델 적합으로 큰 모델을 예측 | 이 논문도 220M 적합 → 1.76B 검증이라 같은 외삽 문제(`03` §8) |

## 4. 이후 문헌 (초록 수준, 본문 미확인)

| 논문 | arXiv | 초록의 서술 | 이 논문과의 관계 |
|---|---|---|---|
| Scaling Laws for Floating Point Quantization Training | 2501.02423 | FP 양자화 대상, 지수·가수 비트, 스케일 입도를 넣은 통합 법칙. 저정밀도 학습에서 임계 데이터 크기가 생기고 이를 넘으면 성능이 나빠짐. 최고 비용 대비 성능 정밀도는 4–8비트 | 임계 데이터 크기와 4–8비트 결론이 비슷한 방향(독립 데이터인지는 미확인) |
| Scaling Law for Quantization-Aware Training | 2505.14302 | 268개 QAT 실험, 양자화 오차가 모델 크기로 줄고 학습 토큰과 거친 입도로 커짐. 가중치 오차가 토큰에 더 빨리 증가 | 식 2의 D 의존성이 QAT에서도 나타난다는 방향(초록) |
| Compute-Optimal Quantization-Aware Training | 2509.22935 | 86M–2.2B, 손실 최적 QAT 비율이 총 계산량과 함께 증가, "토큰/매개변수 바이트" 통계로 예측 | 계산 최적 정밀도가 계산량에 무관하다는 P4와 다른 설계(QAT 단계 배분) |
| Mixed Precision Scaling Laws for Quantized Pretraining | 2610.17637 | 순전파·역전파 혼합 정밀도 법칙. 초록: 기존 정밀도 스케일링 법칙과 달리 최적 정밀도가 계산 예산과 함께 증가한다고 예측하고, 기존 법칙 대비 MSE 최대 11배 낮다고 보고 | P4(계산량과 무관한 7–8비트)와 대립하는 주장이나 2026-12-27 본문 확인에서 정밀도 정의(MXFP8/NVFP4 블록 비율)와 비용 모형(하드웨어 속도 향상)이 달라 직접 반박은 아님(`04` C16) |
| Scaling Laws for Precision in High-Dimensional Linear Regression | 2602.19241 | 곱셈형·덧셈형 양자화를 이론으로 분석. 둘 다 덧셈형 오차를 내고 유효 데이터 크기를 줄이며 유효 모델 크기에는 곱셈형은 유지, 덧셈형은 줄임 | N_eff 곱 꼴이 어떤 양자화에서 성립하는지에 대한 이론적 후보(초록) |
| The case for 4-bit precision: k-bit Inference Scaling Laws | 2212.09720 | 총 비트 기준 제로샷 스케일링, 3–8비트, 19M–176B | 이 논문 이전의 비트-성능 교환(이 논문이 D 축을 추가) |
| ParetoQ | 2502.02631 | 1–4비트를 통일 비교. 2비트와 3비트 사이에서 학습 전이가 생김 | 3비트 이하에서 식이 바뀔 수 있다는 방향 |
| An empirical study of LLaMA3 quantization | 2404.14047 | 15T 토큰 학습 Llama3의 저비트 양자화를 점검 | 논문 §3이 인용한 과훈련 모델의 양자화 어려움과 같은 맥락(초록, 수치 미확인) |

## 5. GitHub·자료 표

| 항목 | 내용 | 확인 |
|---|---|---|
| 공식 코드 | 없음(논문에 링크 없음) | `gh search repos "scaling laws for precision"` 2026-12-27, 공식 저장소 없음. 제3자 발표 자료 저장소 1개만 나옴 |
| 학습 로그·실험 표 | 없음 | 논문은 그림과 부록 표 2(상수 15개)만 제공 |
| 논문 라이선스 | CC BY 4.0 | arXiv abs 페이지, 2026-12-27 |
| 학습 데이터 | Dolma V1.7 | 공개 데이터(받지 않음) |
