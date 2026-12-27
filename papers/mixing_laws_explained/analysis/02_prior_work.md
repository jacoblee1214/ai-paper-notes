# 02. 계보와 관련 분석 (Explaining Data Mixing Scaling Laws)

## 1. 계보: 구성 요소별 출처

| 구성 요소 | 출처(논문이 인용) | 이 논문에서의 쓰임 |
|---|---|---|
| 신경 스케일링 법칙 L(N, D) = A/N^α + B/D^β + E | Kaplan 외 2020, Hoffmann 외 2022 | 단일 도메인 기준(§3.1). 혼합 법칙은 이 꼴에서 벗어나 도메인 상호작용이 있다고 서술 |
| 양자화 모형(기술이 Zipf 분포, 빈도 순으로 학습) | Michaud 외 2023, Liu 외 2025b(Physics of skill learning) | 식 1의 용량 배분 문제로 확장(§4.2) |
| 투영 선형 회귀 + 일회 통과 SGD, 고유값 멱법칙 | Lin 외 2024a, Bordelon 외 2024, Li 외 2026a(함수적 스케일링 법칙), Paquette 외 2024(4+3 phases) | 부록 D의 상위 N 스케치와 SDE 근사. 코사인 학습률 처리는 Li 외 2026a를 따름 |
| "공유된 머리, 서로소인 꼬리" | Pan 외 2026(압축으로 본 LLM 행동) | 가정으로 채택(§4.1) |
| 경험적 혼합 법칙 | Ye 외 2025(지수), Shukor 외(Additive), Ge 외 2025(BiMix), Liu 외 2025a(RegMix), Kang 외 2025(AutoScale), Hamidieh 외 2025 | 표 1·3과 표 2·그림 2의 비교 대상 |
| 프록시 기반·온라인 혼합 | Xie 외 2023(DoReMi), Fan 외 2023(DoGE), ODM, Skill-it, Aioli, ADO | 관련 연구에서 서술만 하고 실험 비교는 없음 |
| 이중 수준 최적화와 온라인 미러 디센트 | 표준 도구 | 알고리즘 1(부록 B) |

새로운 점은 (a) 혼합 법칙의 함수꼴을 "용량 경쟁 + 데이터량 항"의 이론 모형에서 끌어낸 것, (b) 모수를 도메인당 3–5개로 줄인 모형을 비볼록 적합으로 맞춘 것, (c) 규모 외삽을 N과 D를 식에 직접 넣어 한 것입니다.

## 2. 가까운 대안과 이후 문헌 (arXiv API 초록 수준, 2026-12-27 확인)

| 논문 | 한 줄 | 확인 수준 |
|---|---|---|
| Data Mixing Laws (Ye 외, arXiv:2403.16952, ICLR 2025) | L_i = c_i + k_i exp(Σ t_ij h_j)를 모든 규모에서 쓰고 스텝·모델 크기 법칙을 겹쳐 외삽. 이 논문은 이 식을 표 2의 "Exponential" 기준선으로 씀 | 이 저장소 `data_mixing_laws/`가 분석을 마쳤고(2026-12-27 기준 `03` §9) 같은 식을 RedPajama 7도메인 20개 혼합의 보유 혼합 교차 검증에 넣으면 명시적 식 7(계수 M+2개)은 평균 예측 수준이고 M1(계수 15개)이 가장 낫습니다. 이 논문의 Exponential 기준선(도메인마다 따로 맞춘 k = 1 꼴)과는 구조가 달라 직접 비교는 아닙니다. 이 폴더 `03` §10.1은 같은 꼴의 17도메인 LOO 오차가 2.37%(식 1 1.79%)임을 보입니다 |
| Scaling Laws for Optimal Data Mixtures (Shukor 외) | Additive 법칙, N·D·혼합을 한 식에. 이 논문의 7도메인 자료(`dmsl_llm_slimpajama.csv`)와 4도메인 설정의 원천 | 이 논문 본문의 서술만 씀(원문 미확인) |
| RegMix (Liu 외, arXiv:2407.01492) | 작은 모델 다수로 회귀해 혼합 예측. 17도메인 Pile 1B 자료의 원천 | 이 논문 본문의 서술만 씀 |
| DoReMi (Xie 외, arXiv:2305.10429) | 프록시 모델 Group DRO | 이 저장소 `doremi/`. 이 논문은 비교 실험을 하지 않음 |
| When do data mixtures improve scaling laws? (arXiv:2609.38011, 2026-09-29) | 고차원 회귀 모형으로 혼합이 스케일링 법칙을 언제 개선하는지 분석(미니맥스 위험, 확정적 등가). 이 논문과 같은 방향의 이론 | 초록만 읽음. 이 논문을 인용하는지, 결론이 겹치는지는 확인하지 못함 |
| Scaling Laws for Multimodal Data Mixtures (arXiv:2610.14423, NeurIPS 2026 스포트라이트) | 텍스트·비전·오디오 혼합 법칙을 MoE 268개 실험으로 유도 | 초록만 읽음. 경험 법칙 쪽 이후 문헌 |

이 논문을 직접 재현하거나 반박한 문헌은 찾지 못했습니다(arXiv API 제목 검색, Semantic Scholar 인용 조회는 속도 제한으로 실패). 따라서 `04`의 C 항목은 후속 문헌이 아니라 이 분석의 직접 검산에 근거합니다.

## 3. 공식 코드·자료

| 항목 | 값 |
|---|---|
| 저장소 | github.com/meiqwq/Explaining-Data-Mixing-Scaling-Laws |
| 라이선스 | 없음(GitHub API license null, 저장소에 LICENSE 파일 없음) |
| 커밋(clone 시점 최신) | `c2bf110` (2026-06-05) |
| 별, 이슈 | 별 4, 열린 이슈 0, 마지막 push 2026-06-05 |
| 크기 | 약 1.9 MB(clone) |
| 구성 | numpy·scipy 적합(`fitting_4domains.py`, `fitting_17domains_eq1.py`, `fitting_17domains_eq3.py`), JAX 7도메인(`fitting_7domains.py`), 최적 혼합(`optimal_mixture.py`), 적합 알고리즘(`utils/fitting_algos/law1.py`, `law2.py`, `law2init.py`, `law_exp.py`) |
| 자료 | `data/test_mixture_1B.csv`(62행 × 17), `data/test_pile_loss_1B.csv`(62행 × 13), `data/eval.jsonl`(248행 = 62 × 4개 도메인), `data/dmsl_llm_slimpajama.csv`(2,452행, 66개 (N, D) 설정), 4도메인 손실은 `utils/datas/domain4.py`에 내장 |
| 없는 것 | Additive, BiMix, RegMix 기준선 코드, 합성 실험(그림 1) 코드, 그림 3–5의 학습 스크립트와 곡선 자료, 체크포인트 |

공개 자료의 출처 표기와 사용 조건은 저장소에 없습니다. 이 분석은 CSV를 읽어 재계산만 했고 공개본에는 넣지 않았습니다(라이선스 불명).

## 4. 이 저장소의 다른 분석과의 관계

- `doremi/`: 같은 문제(혼합 비율 정하기)의 프록시 방식. DoReMi는 학습 중 가중치를 구하고 이 논문은 소규모 학습 손실로 식을 맞춰 가중치를 구합니다. 두 논문 모두 이득의 근거가 단일 학습이라는 점이 공통입니다.
- `data_mixing_laws/`: 이 논문이 이론으로 설명하려는 경험식의 출처. 그쪽 분석(`03` §2·§9, `04` C3)은 식 7의 단순함(계수 M+2개)이 보유 혼합 예측에는 충분하지 않음을 보이고, 이 폴더 `03` §10.1은 도메인별 지수 꼴이 17도메인 LOO에서 평균 예측(8.35%)보다 크게 낫지만(2.37%) 식 1(1.79%)보다는 못함을 보입니다. 두 결과 모두 단일 시드·단일 분할 계열이므로 "이론이 경험식을 설명한다"(`04` C13)의 근거로는 쓰지 않습니다.
- `chinchilla/`, `kaplan_scaling/`: 단일 도메인 법칙. 이 논문의 확장 대상이며 A/N^α + B/D^β 꼴은 이 논문에서 N과 D가 각각 용량 N과 (D h_i)^{-a_i}로 바뀌어 들어옵니다.
- `data_constrained/`: D를 반복 횟수로 확장한 법칙으로, 이 논문의 (D h_i) 꼴과 도메인별 유효 토큰 수가 개념상 이웃합니다.
