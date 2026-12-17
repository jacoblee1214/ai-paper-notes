# 02. 계보와 관련 분석: Signal and Noise

## 1. 계보

| 선행 | 이 논문이 가져온 것 / 바꾼 것 |
|---|---|
| DataDecide (Magnusson 외, 논문에서 "under submission") | 25개 코퍼스 × 규모 모델과 결정 정확도(식 1)를 그대로 씀. 이 논문의 신호·잡음은 그 위에 얹은 진단 |
| Bhagia 외 2024 (arXiv:2412.04403) 모델 사다리 | 스케일링 법칙 적합 방식(A.1)과 25개 사다리 모델 |
| Gadre 외 2024 (arXiv:2403.08540) | 하류 과제를 손실에서 거쳐 예측하는 법칙, 다중과제 평균 |
| Madaan 외 2024 (arXiv:2406.10229) | 단일 모델의 SNR과 시드 10개 잡음. 이 논문은 "모델 집단의 신호 / 단계 간 잡음"으로 바꿈 |
| Schaeffer 외 2024 (arXiv:2406.04391), Huang 외 2024 | 연속 지표(손실·BPB)가 예측에 낫다는 주장. 5.3절이 그 일반화 |
| 문항 표본 오차 문헌 (Card 외 2020, Miller 2024, Bowyer 외 2025) | 문항 수에 의한 **내재 잡음**. 이 논문은 모델 쪽 잡음만 다룸 |
| tinyBenchmarks, MMLU Redux, AutoBencher | 부분집합·오류 제거·합성 벤치마크. SNR로 검증하자고 제안 |

## 2. 구성 요소별 출처

신호 = 상대 분산도(수치적분 문헌의 dispersion), 결정 정확도 = 켄달 τ의 선형 변환(A.2, 우리 03에서 실제 점수로 확인), 잡음 추정의 n 선택 = 카이제곱 논증(A.3.2).


| 폴더 | 관계 |
|---|---|
| `little_power/`, `eval_error_bars/` | 같은 문제의 **문항 표본 오차** 쪽. 이 논문의 잡음은 모델·학습 쪽이라 합쳐 읽어야 함 |
| `small_scale_proxies/` | 작은 모델이 큰 모델을 예측하는 또 다른 사례(학습 불안정). 한 번 실행 한계가 같음 |
| `emergence_mirage/` | 연속 지표가 급함을 줄인다는 같은 줄기. BPB 개선(5.3절)의 이론적 배경 |
| `kaplan_scaling/`, `chinchilla/`, `data_constrained/`, `dclm/`, `olmo/` | 스케일링 법칙·사전학습 데이터 결정의 문맥 |
| `statistical_precipice/`, `agentic_eval_randomness/`, `llm_nondeterminism/` | 반복 실행과 분산 보고. 체크포인트 잡음은 에이전트 쪽의 실행 간 분산에 대응 |
| `benchmark_health_index/`, `construct_validity/`, `gsm_symbolic_reeval/` | 벤치마크 건강·타당도. SNR은 "변별력"의 다른 정의 |

## 4. 이후 문헌

웹 검색 1회(2026-12-17)에서 이 논문을 인용한 2026년 후속 연구는 찾지 못했습니다. Semantic Scholar API는 429로 막혔습니다. 후속 논문 확인은 05 R로 넘깁니다.

## 5. 자료 표

| 자료 | 위치 | 라이선스 | 크기 | 비고 |
|---|---|---|---|---|
| 논문 | arxiv.org/abs/2508.13144 | CC BY 4.0 | PDF 2.9 MB | v1만 존재 |
| 코드 | github.com/allenai/signal-and-noise | Apache-2.0 | 클론 1 MB(저장소 메타 18 MB) | 별 32, push 2025-08-19, 커밋 `48fbb34` |
| 평가 결과 core | HF allenai/signal-and-noise | 카드: apache-2.0, "연구·교육 용도" 문구 | 24 MB | 388,924행(모델 × 과제), 받아서 사용 |
| random_seeds | 같은 곳 | 같음 | 3.4 MB | 시드·데이터 순서 20모델 |
| datadecide_intermediate | 같은 곳 | 같음 | 58 MB | **50 MB 초과라 받지 않음**(05 R1) |
| AutoBencher 33K | HF allenai/autobencher-qa-33k | 미확인 | 미확인 | 받지 않음 |
