# 02. 선행 연구와 이 저장소의 다른 분석과의 관계

## 1. 계보

| 줄기 | 논문 | 이 논문과의 관계 |
|---|---|---|
| 데이터 제약 스케일링 | Muennighoff 외 2023(`data_constrained/`) | 반복이 가치를 깎는다는 기반. 이 논문은 "최대 약 4회 반복은 신선한 데이터와 같다"(§2.2)를 인용하고, 30M·124M의 최적 반복 수 약 24·11이 이를 넘으니 임계값이 모델 크기에 의존한다고 해석(§4.1). 반복 가치 식(그쪽 식 14)은 쓰지 않음 |
| 혼합 최적화 | RegMix(Liu 외 2025b), DoReMi(Xie 외 2023), DOGE(Fan 외 2024), Data Mixing Laws(Ye 외 2025), BiMix(Ge 외 2025), 규모 인지 혼합 AutoScale(Kang 외 2025), 공동 법칙(Shukor 외 2025) | 이들이 반복을 입력 변수로 두지 않는다는 것이 논점(§2.3, Limitations). 직접 비교는 없음. 비교 기준선은 저자가 정한 "혼합 비율의 로그-로그 회귀 외삽" 하나 |
| 부분표본 절차 | Li 외 2025(MiniMax-01, arXiv:2501.08313; 참고문헌 확인) | 반복 인지 부분표본은 거기서 가져옴. 이 논문의 기여는 이를 "반복 불일치"로 이름 붙이고 SL 기준선과 비교한 것(§2.3) |
| 반복 영향의 크기 | Xue 외 2023 | 큰 모델이 작은 자료 반복에 더 취약하다는 근거(§2.2) |

Xue 외 2023은 "To repeat or not to repeat: insights from scaling LLM under token-crisis"(NeurIPS 2023)입니다. 참고문헌 목록으로 확인했습니다.

## 2. 이 저장소의 관련 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `data_constrained/` (Muennighoff 2023) | 같은 문제의 기반 논문. 그쪽은 "반복 가치의 모수 R*_D"를 구간 없이 쓰지 말라는 결론(R*_D 구간 6.0~8103). 이 논문은 반복 가치 식을 쓰지 않고, "혼합 비율의 최적"이 예산에 따라 이동한다는 현상을 직접 짚는다. 두 논문의 공통 약점은 단일 실행과 단일 하이퍼파라미터 |
| `compute_data_optimal/` (344, Qin 외) | 같은 축 3의 동시기 논문. 반복 가치의 포화 한계 R*가 N과 TPP에 의존한다는 점이 이 논문의 "최적 반복 수가 크기마다 다르다"(그림 1)와 같은 방향. 344는 점 단위 재적합으로 σ<0을 확인했고 345는 최적 반복 수 5(1.17B)→24(30M)를 보고해 둘이 일치하는 방향(모델이 클수록 반복 한계가 작음). 단 345의 최적 반복 수는 손실 최소의 위치이고 344의 R*는 가치 포화 지점이라 같은 양이 아님 |
| `small_scale_proxies/` | "작은 모델로 큰 모델의 거동을 예측" 계열이지만 그쪽은 학습 불안정(학습률 민감도)이고 이쪽은 혼합 비율. 공통 약점: 학습률이 규모에 따라 달라지는데 한 값으로 외삽(345는 757M·1.17B에서 학습률 하나, 부록 C.1) |
| `dclm/` | 작은 규모 데이터 순위가 큰 규모에서 유지되는지의 직접 사례. dclm은 약한 기준 4개와 변형 6개의 격차에서 상관이 나오고 변형끼리는 약했음(`dclm` 핵심 발견). 345는 순위 상관을 보고하지 않고 "최적 비율과의 거리"만 보고함. 우리는 구성 10개의 순위 상관을 따로 계산함(`03` §3) |
| `fineweb/` | 웹 크롤 자료의 원천. 345는 FineWeb-10BT를 반복 없는 기준으로 씀(§3.1). fineweb의 "공개 데이터 중 최고는 표본 오차 안" 교훈과 달리 345의 평가는 고품질 도메인 손실만이라 웹 품질 차이는 보지 못함 |

## 3. GitHub와 자료

| 항목 | 값 (2026-12-24, `gh api`) |
|---|---|
| 저장소 | `kevinzhou497/data-mixing-language-models` |
| 라이선스 | **없음**(API `license: null`). 재배포 불가로 보고 `repo/`(gitignore)에만 두고 게시본에 넣지 않음 |
| 별 / 마지막 push / 크기 | 2 / 2026-09-03 / 약 310 MB(주로 git 기록. 파일 트리의 blob은 9개, 합 약 140 KB) |
| 커밋 | `551cee329438768da362a39f0f3cb29047604416` |
| 받은 것 | README, `train_gpt.py`, `repeat_aware_docs.py`, `repeat_aware_documents_pubmed.py`, `create_subset.py`, `create_subsamples_subset.py`, `results_viz.ipynb`, `requirements.txt` (정적으로만 읽음, clone 아님) |
| 없는 것 | `train_gpt_1B.py`(README가 언급), 혼합 비율별 원 로그(README: "raw results aren't checked in") |
| 데이터 | WikiText-103(Salesforce/wikitext), PubMed 초록(ncbi/pubmed), FineWeb-10BT(HuggingFaceFW). 받지 않음(수 GB~수십 GB) |
| 학습 데이터·가중치 | 받지 않음 |

README는 "30M–757M"으로 쓰고 헤드라인인 1.17B는 코드·로그가 없습니다(`04` D3).
