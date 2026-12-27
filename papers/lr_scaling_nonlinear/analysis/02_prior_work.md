# 02. 계보, 가까운 대안, 자료 (On the Nonlinearity of LR Scaling)

## 1. 계보

| 흐름 | 대표 논문 | 이 논문과의 관계 |
|---|---|---|
| 스케일링 법칙(손실) | Kaplan 외 2020 (arXiv:2001.08361, 이 저장소 `kaplan_scaling/`), Hoffmann 외 2022 (`chinchilla/`) | 계산량 C = 6ND(식 12의 기준 계산)를 쓰는 틀. 학습률은 스케일링 법칙이 다루지 않는 변수입니다 |
| 폭 전이(μP) | Yang 외 2021 (arXiv:2203.03466, `mup/`), u-μP, CompleteP, depth-μP | 모델 크기축 전이. 이 논문은 μP가 가중치 노름이 변하는 설정에서 부정확할 수 있다는 후속 연구[20, 48]를 인용하고 D축 전이를 더합니다 |
| 학습률 지수의 이론 | Everett 외 2024 (`scaling_exponents/`) | 매개변수화별 학습률 지수를 폭 N에 대해 유도. 이 논문은 데이터량 D까지 경험적으로 봅니다 |
| 학습률의 로그 선형 스케일링 | Bjorck 외 2025(ICLR, "Scaling optimal LR across token horizons"), Li 외 2025(Step Law, arXiv:2503.04715), Wang 외 2025(MoE 포함 법칙) | 식 2의 가정의 출처. 이 저장소에는 해당 분석이 없습니다 |
| AdamW 평형과 유효 학습률 | Li·Lyu·Arora 2020(intrinsic LR), Kosson 외 2024(Rotational Equilibrium, ICML), Kosson 외 2026(`wd_lr_transfer/`) | §6과 부록 C의 식 13–16은 이 흐름의 식을 이 논문의 표기로 다시 유도한 것이라고 밝힙니다([19, 20, 23, 42]) |
| 가중치 노름·갱신 노름 제어 옵티마이저 | nGPT, Hyperball(Wen 외 2026, "Fantastic Pretraining Optimizers II", arXiv:2606.16899), Spectral Sphere | AdamH(알고리즘 1)의 출처. 이 저장소의 `fantastic_optimizers/`는 I편입니다 |
| 학습률 일정과 손실 예측 | Hu 외 2024(MiniCPM의 WSD), Hägele 외 2024(`wsd_scaling/`), Luo 외 2025, Tissue 외 2026 | WSD로 여러 D의 손실을 한 번의 안정 구간에서 얻는 기법(부록 B) |
| 학습률 외 하이퍼파라미터 전이 | Mlodozeniec 외(ICLR 2026, 폭·깊이·배치·기간 동시 전이), Zhang·Wen·Ma 2026 | §A의 관련 연구 |

## 2. 구성 요소별 출처

| 구성 요소 | 출처 |
|---|---|
| 3차 적합과 pairs bootstrap | 일반 통계(논문은 출처를 적지 않음) |
| 유효 학습률 ‖ŵ_{t+1} − ŵ_t‖ | Wen 외 2026[42], 스케일 불변 가중치의 걸음 크기 Hoffer 외 2018, Van Laarhoven 2017 |
| 식 13, 14(η_eff 닫힌 식) | Kosson 외[19, 20], Li 외[23], Wen 외[42]의 AdamW 평형 유도 |
| 학습·평가 코드 | nanoGPT(Karpathy, MIT), 논문 코드 `ZaiwenYang/LRTransfer`(MIT) |
| 데이터 | FineWeb-100B(Penedo 외, NeurIPS 2024 D&B) |
| 계산 예산 정의 C = 6ND | Kaplan 외 2020 |

## 3. 가장 가까운 대안

- **μP / 폭 전이**(`mup/`): N축 전이를 이론으로 보장하려 합니다. 이 논문의 결과(모델축 곡률이 D축보다 크다, 표 1)는 폭 전이가 같은 LR을 유지해도 AdamW + 고정 가중치 감쇠에서는 최적 학습률이 N에 따라 움직인다는 `wd_lr_transfer/`의 결론과 같은 방향입니다.
- **감쇠를 함께 스케일링(`wd_lr_transfer/`)**: 이 논문은 λ = 0.1을 모든 N, D에서 고정해 ηλ가 η와 함께 변합니다. Kosson 외의 처방(독립 감쇠로 ηλ 고정)은 η*가 폭에 대해 평평해지는 설정이므로 이 논문의 η* 곡률이 감쇠 설정의 산물일 가능성을 열어 둡니다(`04` D5).
- **WSM·체크포인트 병합(`wsm_merging/`)**: 학습률 감쇠를 사후 병합으로 대체합니다. 이 논문은 감쇠 구간을 5,000 스텝으로 고정한 WSD 분기를 쓰므로, 감쇠 비율이 D에 따라 변하는 교란(`01` §5)이 병합 기반 일정에서는 다르게 나타날 수 있습니다.
- **`wsd_scaling/`**: 한 번의 안정 구간과 사후 냉각으로 여러 D의 손실을 얻는 같은 방법입니다. 이 논문은 냉각을 5,000 스텝으로 고정했고 `wsd_scaling/`은 비율 개념을 다룹니다.
- **`scaling_exponents/`**: 학습률 지수를 이론과 표로 다룹니다. 이 논문의 경험적 지수(우리 직선 기울기: log₂ η* 대 log₂ D가 22M −0.44, 64M −0.57, 124M −0.55, 203M −0.56, 417M −0.54, 707M −0.54)는 곡률이 있어 구간에 따라 달라지는 값입니다.

## 4. 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `mup/` | 폭 전이의 원 논문. 이 논문의 §1이 인용하는 비교 대상 |
| `wd_lr_transfer/` | AdamW 평형, 상대 갱신 √(ηλ), 감쇠 설정이 LR 전이를 좌우한다는 같은 계열. 식 14는 그쪽 식 28–35와 같은 재귀에서 나옵니다 |
| `scaling_exponents/` | 학습률 지수의 이론적 유도. 이 논문은 데이터 경험 측면 |
| `wsm_merging/`(265) | 감쇠 없는 일정. 같은 묶음의 일정 논문 |
| `wsd_scaling/`, `schedule_free/` | WSD와 일정 없는 방식. 이 논문의 D 스윕이 WSD의 사후 냉각에 의존 |
| `fantastic_optimizers/`, `optimizer_comparison/`, `adamw/` | 옵티마이저별 학습률 조정과 AdamW 정의. AdamH(Hyperball)는 이 저장소에 없음 |
| `chinchilla/`, `kaplan_scaling/` | 계산 예산 C = 6ND |
| `why_adam_hessian/`, `muon_scalable/` | 같은 묶음의 옵티마이저 논문(참고) |

## 5. 자료 표

| 자료 | 주소 | 라이선스 | 비고 |
|---|---|---|---|
| 논문 | arxiv.org/abs/2606.29158 (v2, 2026-12-16) | CC BY 4.0 | v1은 2026-06-28 |
| 코드 | github.com/ZaiwenYang/LRTransfer, 커밋 `1a84d345` | MIT | 별 1, 마지막 push 2026-11-07, 134 KB. nanoGPT 기반 학습 코드(`train.py`, `optim/adamh.py`, `models/`), 분석 스크립트 없음 |
| 데이터 | huggingface.co/datasets/neurips2026lrtransfer/LR-Transfer-Trajectory | CC BY 4.0 | 142개 파일 3.8 GB. `adamw_wsd`(57개, 36 MB)만 받아 재계산에 사용. 큰 파일(`*_ws`, 파일당 33–56 MB)은 64M `adamw_ws` 10개(451 MB)만 2026-12-28에 받음(`03` §6.1), 나머지는 받지 않음 |
| 학회 | neurips.cc/virtual/2026/poster/155689 | | NeurIPS 2026 스포트라이트 |

- 코드 저장소에는 학습·감쇠 분기·수집(`collect.py`) 스크립트가 있고 최적점 추정(3차 적합, 부트스트랩), 곡률, 외삽(R²_OOD, ECR) 스크립트는 없습니다. 정적으로만 읽었고 실행하지 않았습니다.
