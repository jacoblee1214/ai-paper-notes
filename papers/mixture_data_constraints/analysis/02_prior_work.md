# 02. 계보와 관련 분석 (Scaling Laws for Mixture Pretraining Under Data Constraints)

## 1. 구성 요소별 출처

| 구성 | 논문이 쓰는 출처 | 이 논문에서 바뀐 점 |
|---|---|---|
| 스케일링 법칙의 골격 | Kaplan 외 2020, Hoffmann 외 2022(Chinchilla) | 고정 N에서 E + A/D_eff^α로 쓰고, N을 넣을 때 C/N^β와 B·N^δ 결합항을 더함(식 5.3) |
| 반복 토큰의 감쇠 | Muennighoff 외 2023 (`data_constrained/`) | 같은 포화 꼴 U + U·R*(1 − e^{−R/R*})를 목표 도메인 토큰에만 적용(식 5.1). 일반 도메인은 감쇠 없이 선형으로 더함 |
| 혼합의 유효 데이터 | Shukor 외 2025 (식 J.1) | 목표 토큰 가치 τ를 (1−h)D 옆에 더하는 꼴을 가져오되 반복 감쇠를 추가 |
| 혼합 비율 최적화의 배경 | DoReMi(`doremi/`), Data Mixing Laws(`data_mixing_laws/`), DoGE | 모두 출처별 데이터가 무한하다고 가정. 이 논문은 한 출처가 유한한 경우 |
| 효용 감쇠 기준선 | Goyal 외 2024 (식 J.3) | 비교 대상 |
| 데이터 크기를 바꾸는 선택지 | 품질 필터링(DCLM, `dclm/`), 재작성(WRAP, Maini 외 2024) | 풀 크기와 품질의 교환을 반복 횟수 관점에서 봄(§4, 그림 7, 8) |
| 같은 저자들의 직전 연구 | Seto 외 2025(Findings of ACL 2025, 목표 언어 데이터가 제한된 이중 언어 학습) | 같은 문제의 첫 연구. 이 논문은 반복과 법칙을 체계화 |

## 2. 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `../data_constrained/` | 식 5.1이 같은 꼴(r1 ↔ R*_D, r−1 ↔ R). 그쪽에서 R*_D=15.39는 한 골짜기에서 6 이상으로만 식별된다는 점(`data_constrained/analysis/03` 2.3)이 이 논문의 r1에도 적용됩니다. 이 논문은 r1 값을 보고하지 않아 비교할 수 없습니다. 단일 출처 "4에폭"과 이 논문의 "15–20"은 같은 양이 아닙니다(`03` 1.2) |
| `../data_mixing_laws/` | 혼합 비율에 대한 손실 법칙의 직전 세대(식 L = c + k·exp(Σ t r))이고 출처가 무한한 경우. 이 논문의 식은 h에 대해 선형 패널티와 D_eff를 통해 들어가는 다른 꼴입니다. 두 식의 직접 비교 실험은 없음 |
| `../doremi/` | 도메인 비율을 최적화하는 프록시 기반 방법. 반복은 다루지 않음 |
| `../mixing_laws_explained/` | 다른 에이전트가 작업 중(2026-12-27). 데이터 혼합 법칙의 이론적 설명으로 이 논문과는 직접 겹치지 않음 |
| `../chinchilla/`, `../kaplan_scaling/` | 식 5.3의 골격 |
| `../wsd_scaling/` | 이 논문이 상수 학습률을 쓰는 근거(Hägele 외 2024)와 감쇠 일정에서의 차이를 이해하는 데 필요(`04` C8) |
| `../dclm/`, `../fineweb/` | 일반 데이터와 품질 분류기(fasttext)의 출처 |
| `../small_scale_proxies/` | 100M–800M 규모에서 읽은 결론의 이전 가능성 |

## 3. 이후 문헌 (초록·제목 수준, 본문 미확인)

2026-12-27에 arXiv API(제목·초록)와 ICML 2026·NeurIPS 2026 공식 목록으로 찾았습니다. 아래는 모두 초록 수준이며 이 논문의 주장을 확인하거나 반박하는지는 본문을 읽지 않았습니다.

| 논문 | 무엇인가 | 이 논문과의 관계 |
|---|---|---|
| InfoLaw (arXiv:2605.02364, ICML 2026 포스터) | 품질 가중 혼합과 반복을 함께 다루는 정보 스케일링 법칙. 7B, 425B 토큰까지 외삽해 평균 절대 손실 오차 0.15%(초록) | 같은 문제를 더 큰 규모에서 다룸. 이 논문(100M–800M, 100×N 토큰)의 외삽 범위와 비교 대상 |
| Data-Constrained Language Model Pretraining: Improved Regularization and Scaling Laws (arXiv:2606.06888, NeurIPS 2026 포스터) | 강한 weight decay 위에 마스크 입력 정칙화를 얹고 SoftQ 법칙을 제안(초록). 72M–1.4B | 정칙화가 반복 허용치를 바꿀 수 있음을 시사. 이 논문은 weight decay 0.01 고정 |
| Demystifying Training-Time Augmentation for Data-Constrained Language Model Pretraining (arXiv:2606.16246) | 증강으로 수백 에폭까지 학습 가능하다는 주장(초록) | 단일 출처 쪽의 반복 상한을 올리는 방향 |
| Optimal Splitting of Language Models from Mixtures to Specialized Domains (arXiv:2603.19149, ICML 2026 포스터) | 같은 저자 일부. 혼합 사전학습 뒤 전문 도메인 특화의 계산 배분 | 이 논문의 "목표 도메인" 설정과 이웃 |
| Mix, Don't Tune: Bilingual Pre-training Outperforms Hyperparameter Search in Data-Constrained Settings | 이 논문이 "Anonymous (2026)"로 인용한 NeurIPS 2026 투고본 | NeurIPS 2026 공식 목록에서 제목으로 찾지 못했고 arXiv 제목 검색에도 나오지 않음(확인 못 함) |

## 4. 자료 표

공식 코드, 실행별 손실, 적합 모수 표, 체크포인트는 공개되어 있지 않습니다(2026-12-27 본문·부록 확인). 데이터 출처는 모두 공개 코퍼스입니다.

| 자료 | 라이선스·비고 |
|---|---|
| FineWeb, FineWeb2 | 공개 웹 코퍼스(ODC-BY). 이 폴더에서 받지 않음 |
| DCLM, OpenWebMath, peS2o, Nemotron-CC | 공개 코퍼스. 이 폴더에서 받지 않음 |
| 논문 | arXiv 비독점 배포 라이선스 1.0. 그림 게시 불가 |
