# 02. 계보와 관련 연구

## 1. 계보

| 갈래 | 대표 | 이 논문과의 관계 |
|---|---|---|
| 반복 트랜스포머 | Universal Transformers(Dehghani 외 2019, 주 [1]), Looped transformers as programmable computers(Giannou 외 2023, 주 [2]) | 가중치 공유로 깊이를 늘린다는 아이디어. 이 논문은 언어 모델링에서 공유의 **용량 비용**을 잽니다 |
| 반복 언어 모델 | Huginn(Geiping 외 2025, 주 [3]), Ouro(Zhu 외 2025, 주 [4]), Mixture-of-Recursions(주 [5]), retrofitted recurrence(주 [7, 8]) | prelude–recur–coda 구조와 선형 주입을 Huginn에서 가져옴(부록 C.1). Huginn의 반복 수 표집, 무작위 상태 초기화, truncated BPTT는 쓰지 않음 |
| 반복 모델의 스케일링 법칙 | Parcae(Prairie 외 2026, 주 [9], arXiv 2604.12946) | **동시 연구.** 고유 파라미터를 고정(iso-parameter)하고 반복 수를 계산 최적화. 이 논문은 iso-depth로 추론 비용을 고정(부록 A, D). 두 법칙은 다른 질문에 답한다고 논문이 정리 |
| 스케일링 법칙 | Kaplan 외 2020(주 [13]), Chinchilla(Hoffmann 외 2022, 주 [10]) | 식 2를 N_eff로 확장하고 적합 프로토콜(Huber, L-BFGS, 500 시작)을 Chinchilla에서 가져옴 |
| 유효량으로 바꾸는 법칙 | Muennighoff 외(데이터 제약, 반복 에포크의 유효 데이터) | 같은 발상: 파라미터나 데이터를 "유효량"으로 바꿔 식에 넣음. 이 논문은 인용하지 않음(참고문헌 56개에 없음, 본문 grep) |
| 잔차 흐름 변형 | Hyper-connections(Zhu 외 2025, 주 [11]), Hyperloop Transformers(Zeitoun 외 2026, 주 [16], arXiv 2604.21254) | 사례 연구 2의 대상. [16]은 반복 경계 hyperconnections가 층 단위보다 낫다고 보고(§5.2) |
| 옵티마이저·전이 | MuonH(Wen 외 2026), HyperP(Ren 외 2026), muP(Yang 외 2021) | 학습률 0.014 전이. 이 논문의 모든 수치가 이 레시피 안에서의 값 |

## 2. 구성 요소별 출처

- 결합 법칙의 틀: Chinchilla 식 2(Hoffmann 외 2022). r^φ 항과 N_once/N_rec 분할은 이 논문의 기여입니다.
- 코드 기반: nanochat(Karpathy 2025)의 수정판입니다(MIT 라이선스, 아래 자료 표).
- 하류 평가: CORE(DCLM, Li 외 2024)와 Saunshi 외(주 [12, 56])의 변수 할당 과제, 지속 손실을 쓰는 평가 방식은 Heineman 외(2025)의 "Signal and Noise"를 따름(부록 I.1).
- 추론 비용 틀: Sardana 외(주 [35], ICML 2024)와 Roberts 외(주 [36])의 추론 인식 스케일링을 인용하지만 법칙에 넣지는 않음(부록 A).
- 식별 한계의 출처: A, B가 iso-compute 설계에서 약하게 식별된다는 말은 Besiroglu 외(주 [33], Chinchilla 재현 시도)를 인용합니다. 이 저장소의 `chinchilla/`가 같은 논문의 점으로 작업한 폴더입니다.

## 3. 가까운 대안과의 차이

- **Parcae(iso-parameter)**: 반복 수를 샘플링하고 truncated BPTT를 쓰며 대각 주입을 씁니다(부록 A의 세 가지 차이). 그래서 φ를 Parcae의 데이터로 직접 재서 비교할 수 없습니다. 이 논문이 말하는 "상호 보완"은 설계가 달라 수치 비교를 못 한다는 뜻이기도 합니다.
- **per-architecture Chinchilla**(표 1): 아키텍처마다 α, β를 따로 맞추면 20모수이고 서로 비교가 어렵습니다(iso-FLOPs 표집에서 α, β가 약하게 식별, 주 [33]). 결합 법칙은 6모수로 줄입니다(`03` §2에서 두 방식을 같은 점에서 비교).
- **다른 r 의존 꼴**: 논문은 r^φ만 씁니다. 로그, 선형, 포화, 자유 계수 꼴과의 비교는 논문에 없고 `03` §4에서 했습니다.

## 4. 이 저장소·이웃 저장소와의 관계

| 폴더 | 관계 |
|---|---|
| `kaplan_scaling/`(96번) | 비임베딩 N 정의와 N, D, C 식의 원전. 이 논문은 비임베딩 N을 쓰고 임베딩·unembedding 파라미터를 법칙 밖에 둡니다(`03` §6에서 임베딩을 N_once에 넣으면 φ가 0.43 → 0.27) |
| `chinchilla/` | 같은 식 2와 적합 프로토콜. 그쪽은 그림 4의 SVG에서 복원한 245점으로 접근 3을 재적합했고, 여기는 그림 3의 마커에서 116점을 읽어 같은 방법을 적용했습니다. 핵심 교훈(점 읽기 잡음, 최적화 설정, 부트스트랩 폭)이 그대로 적용됩니다 |
| `data_constrained/` | 반복 에포크를 "감쇠하는 유효 데이터"로 바꾸는 법칙(식 14). 이 논문의 r^φ는 같은 종류의 유효량 보정(반복 파라미터의 유효 배수)이고, 감쇠 대신 단일 거듭제곱입니다 |
| `small_scale_proxies/` | 작은 규모 결과가 큰 규모로 옮겨지는지의 점검 방법. 여기서는 s=34, 47B 토큰 한 쌍이 유일한 외삽 점입니다 |
| `dclm/` | 하류 평가 CORE 묶음의 출처 |

## 5. 자료 표

| 항목 | 값 | 확인 |
|---|---|---|
| 논문 | arXiv 2604.21106 v4, CC BY 4.0 | arXiv abs 2026-12-24 |
| 학회 | NeurIPS 2026 스포트라이트, 포스터 150418, OpenReview iBvm5lCnAJ | 공식 목록 JSON, 2026-12-24 |
| 공식 코드 | github.com/kschwethelm/looped-lm-scaling, MIT, 별 14, 마지막 push 2026-10-30, 커밋 46d8cc8, 크기 656 KB | `gh api`, 얕은 clone 2026-12-24 |
| 프로젝트 페이지 | kschwethelm.github.io/looped-lm-scaling | 2026-12-24 |
| 보관 | Zenodo 10.5281/zenodo.19916086 (소스 zip 601 KB, 결과 파일 없음) | Zenodo API |
| "data" 링크 | HF `KristianS7/prepacked-fineweb-edu-llama2-32K-T2048`, 라이선스 odc-by, **학습 데이터**이고 약 119 GB(2,066 파일). 받지 않음 | HF API |
| 결과 파일 | 실행별 손실 표, 스케일링 법칙 적합 코드, 부트스트랩 코드가 **저장소에도 Zenodo에도 없음** | 저장소 전체 grep, `04` D1 |
