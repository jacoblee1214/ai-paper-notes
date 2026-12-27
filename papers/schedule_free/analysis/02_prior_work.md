# 02. 계보와 자료

## 1. 계보: 이 논문이 이어 붙인 것

| 구성 요소 | 출처 | 이 논문에서의 역할 |
|---|---|---|
| Polyak-Ruppert 평균 | Ruppert(1988), Polyak(1990) | β = 0 극단. 이론상 최적이나 실제로는 마지막 반복점보다 못하다는 "folk-law"(§1) |
| 원시 평균화(primal averaging) | Nesterov·Shikhman(2015), Tao 외(2018), Cutkosky(2019), Kavis 외(2019), Defazio(2020), Defazio·Gower(2021) | β = 1 극단. heavy-ball과 동치로 알려짐(§2.1). 수렴이 느리다고 평가(§2) |
| 온라인-배치 변환 | Cesa-Bianchi 외(2004), Zinkevich(2003) | 정리 2가 이 변환을 일반화해 위 둘과 선형 감쇠를 한 식에 묶음(§2.1) |
| 선형 감쇠가 마지막 반복점에서 최적 | Zamani·Glineur(2023), Defazio 외(2023, arXiv:2310.07831) | 정리 2에서 w_t = 1, β_t = t/T(부록 B.1). 이 논문의 직접적 이론 선배 |
| 큰 보폭의 실제 성능 | Defazio·Mishchenko(2023, D-Adaptation) | 정리 3의 γ = D/G와 조건(식 15)의 근거(§2.2, 부록 F) |
| Nesterov 가속(AC-SA 꼴) | Nesterov(1983), Lan(2012) | 식 17-19. 세 수열 구조는 같고 가중치가 다름(§3). 식 20의 r = 1이 c = 2/(t+2) |
| 계승 거듭제곱 평균 | Shamir·Zhang(2013), Defazio·Gower(2021) | 식 20. 공식 코드는 일반 거듭제곱 (k+1)^r을 씀(`04` D6) |
| 꼬리 평균·가중치 평균 | SWA(Izmailov 외 2018), LAWA(Kaddour 2022, Sanyal 외 2023), Lookahead(Zhang 외 2019) | 일정을 대신하지 못하고 하이퍼파라미터·메모리를 더함. SF 위에 얹을 수 있다고 함(§3) |
| 순환 학습률로 파레토 곡선 | Portes 외(2022) | SF는 곡선 전체를 한 번에 따라간다고 주장(그림 1) |

## 2. 가까운 대안

| 대안 | 내용 | 이 논문과의 관계 |
|---|---|---|
| WSD(상수 + 짧은 냉각) | Hägele 외(2024, arXiv:2405.18392). 이 저장소의 [`wsd_scaling/`](../../wsd_scaling/)(205)가 분석함 | 같은 질문(T 없는 학습)의 일정 쪽 답. 그 논문 §4.2가 SF-AdamW를 같은 설정에서 비교(아래 §3) |
| 체크포인트 병합·가중치 평균 | SWA, LAWA, WSM(arXiv:2507.17634) | SF는 평균화를 갱신에 내장(추가 메모리 없음). ScheduleFree+가 병합의 이론적 근거라고 주장 |
| 선형 감쇠 | Defazio 외(2023) | T를 알아야 하지만 SF의 비교 기준(DLRM, fastMRI) |
| cosine | Loshchilov·Hutter(2017) | 본문 주 기준선 |
| 학습률 없는 방법 | D-Adaptation, Prodigy(Mishchenko·Defazio 2024) | 같은 저자. AlgoPerf에 Schedule-Free Prodigy도 제출(외부 조정 −15.68%, 아래 §3) |

## 3. 이후 문헌(2024-10 이후, 확인한 것)

arXiv 번호는 arXiv API(제목·초록)로 확인했고, 아래 인용 문장은 해당 논문 본문에서 직접 읽었습니다(2026-12-27).

| 논문 | 내용 | 이 논문의 주장에 대한 의미 |
|---|---|---|
| Kasimbeg 외, ICLR 2025, arXiv:2502.15015 (AlgoPerf 대회 결과) | 자체 조정 트랙 우승이 Schedule-Free AdamW(점수 0.8542, 기준선 0.8194), 기준선을 넘은 유일한 제출. 기준선보다 약 7.76%(Table 6) 빠름. 외부 트랙에서도 기준선과 같은 조건으로 돌리면 8위에 해당(0.4804) | 우승 주장 확인. 작업별로는 WMT·DeepSpeech에서 기준선보다 느림(`03` §9) |
| Kasimbeg 외, arXiv:2610.13036 (AlgoPerf v1 결과) | Schedule-Free AdamW v2(PyTorch)가 13개 제출 중 1위(0.5679). 원 제출의 BN 통계를 y에서 모아 x로 평가해 어긋났고, v2는 x에서 3스텝마다 보정, weight decay를 y에 두고, r = 0.5 계승 거듭제곱 가중을 학습률 가중 평균으로 교체 | 논문 §4.2의 BN 한계 진단이 맞았고 고쳐짐. v1 제출의 r을 0.5로 적어 코드·논문(0.75)과 다름(`04` D4) |
| Hägele 외, NeurIPS 2024, arXiv:2405.18392, §4.2 | 210M 모델에서 SF-AdamW (β₁, β₂) = (0.9, 0.95)는 크게 나쁘고 학습 끝에서 손실이 오르며, (0.95, 0.99)는 좋음. 그래도 냉각 일정이 같은 모멘텀 설정에서 같거나 앞섬. **조정 시도 수:** 기준선과 SF 모두 (β₁, β₂) 두 쌍 외에 추가 하이퍼파라미터 조정을 하지 않았다고 §4.2 마지막 문장이 적음(시드 1개, 모델 1개). SF 저자 논문은 SF의 β를 {0.9, 0.98}로 추가 스윕하고 기준선 모멘텀을 0.9로 고정해(`04` D16) 두 비교의 조정 시도 수 조건이 서로 다름 | "하이퍼파라미터 추가 없음" 주장의 단서: β가 사실상 새 하이퍼파라미터 |
| Song 외, arXiv:2507.09846 ("Through the River") | SF-AdamW는 감쇠·평균 없이 손실 지형의 river를 따라가며, 별도 감쇠 단계나 EWA가 이득을 주지 못함. β가 y의 모멘텀과 x의 평균 창을 동시에 정해 작은 β에서 x가 river를 못 따르고 큰 배치에서 열세. 평균 가중 c를 바꾼 개선판 제안 | SF의 작동 이유에 대한 가장 가까운 분석. 큰 배치·β 민감도 단서 |
| Morwani 외, arXiv:2502.02431 | SF-SGD가 가속 SGD(+가중치 평균)와 수학적으로 동치임을 보임. 큰 배치에서 SF-AdamW가 cosine 감쇠 AdamW보다 크게 나쁨(150M 모델, 저자들은 모멘텀과 평균 계수의 결합 탓으로 봄) | 정리 2와 겹치는 관계의 재해석, 큰 배치 한계 |
| Defazio, arXiv:2605.19095 (ScheduleFree+) | 큰 배치에서 SF가 "scaling cliff"(2M 토큰 배치)에 부딪히고 내부 모멘텀 재도입으로 해결. 20–100 TPP에서는 최종 손실 이점 없고 1000 TPP에서 SOTA 일정보다 31% 학습 시간 절감, 학습률 없는 Polyak 스텝 변형 | 원 논문 결과가 작은 규모 한정이었음을 저자가 인정. "항상 일정과 같거나 낫다"의 범위 |
| Ahn·Cutkosky, arXiv:2411.07061 | SF-SGD가 비매끄러운 비볼록 최적화에서 최적 반복 복잡도 | 정리 2의 볼록 한계를 비볼록으로 확장 |
| arXiv:2508.06743 | 매끄러운 비볼록 SF의 Lyapunov 분석, 상수 보폭 + PR 평균은 O(1/log T) | 이론의 한계가 비볼록에서 드러남 |
| arXiv:2511.07767 | SF-SGD·Adam용 Polyak 스텝(학습률 계산) | 학습률 스윕 필요(§6 한계)에 대한 후속 |

## 4. 이 저장소의 다른 분석과의 관계

- `adam/`, `adamw/`: SF-AdamW는 Adam의 지수 이동 평균 모멘텀을 보간으로 바꾸고 weight decay를 y에서 계산합니다. `adamw/`가 다룬 "L2 정규화와 분리된 decay"가 SF에서는 y/z/x 중 어디서 계산하느냐는 새 선택이 됩니다(`04` D3).
- `fantastic_optimizers/`: 옵티마이저 10종을 다시 조정해 비교한 논문입니다. 비교 대상에 Schedule-Free가 없고 일정(cosine, Muon·Scion만 선형 감쇠 비율 조정)이 고정 변수입니다. SF의 "일정과 같거나 낫다"를 조정된 AdamW+WSD·cosine과 비교한 근거는 이 저장소에 없고 후속 논문들(§3)에 있습니다.
- `muon_scalable/`, `muon_heavy_tail/`: 행렬 직교화 계열은 SF와 직교하는 축(방향 vs 일정)입니다. AMUSE(arXiv:2605.22432)와 Schedule-Free Spectral(arXiv:2605.23061)이 결합을 시도했다는 제목을 확인했을 뿐 읽지 않았습니다.
- [`wsd_scaling/`](../../wsd_scaling/)(205)가 같은 질문의 일정 쪽 답입니다. 그쪽 `04` C7이 Hägele 외 §4.2의 SF 비교를 같은 조건 표현(아래 "조정 시도 수")으로 다룹니다. 두 폴더를 묶으면 SF와 WSD를 "T 없는 학습" 한 절로 쓸 수 있습니다.

## 5. 자료

| 자료 | 내용 | 라이선스 | 별 | 마지막 push |
|---|---|---|---|---|
| github.com/facebookresearch/schedule_free | PyTorch 구현(SGD, AdamW, RAdam, wrapper, closure 판, reference 판)과 AlgoPerf 제출 코드. 분석 커밋 `70785b5`(2026-07-28, "Fixed typo") | Apache-2.0(`gh api`, LICENSE 전문 확인) | 2,339 | 2026-07-28 |
| Optax `contrib.schedule_free` | JAX 구현(README 서술) | 확인하지 않음 | - | - |
| AlgoPerf(mlcommons/algorithmic-efficiency) | 대회 harness | 확인하지 않음 | - | - |

- 논문 라이선스: CC BY 4.0(arXiv abs, 2026-12-27).
- 공식 코드는 `repo/`(gitignore)에 얕게 clone했습니다. 정적으로 대조한 뒤 맥 CPU에서 옵티마이저 갱신만 10스텝 실행해 확인했습니다(`04` §4).
