# 02. 계보와 관련 연구

## 1. 계보

| 구성 요소 | 출처 | 이 논문이 한 일 |
|---|---|---|
| 같은 난수로 비교(공통 난수, common random numbers) | 시뮬레이션 통계의 고전 기법(일반 지식, 이 폴더에서 원문을 확인하지 않음) | 논문은 이 이름과 계보를 언급하지 않고 "결합 생성"이라 부름. 같은 원리 |
| Gumbel-Max SCM과 반사실 안정성 | Oberst & Sontag, ICML 2019(논문 참고문헌 [30]). 반사실 off-policy 평가 | LLM 샘플러에 적용(식 1, 부록 B) |
| 토큰 단위 반사실 생성 | Chatzi 외, CLeaR 2025(논문 [28]): 한 모델의 한 토큰을 바꿨을 때의 문장 | 같은 SCM을 "모델을 바꿨을 때"로 확장하고 평가에 사용 |
| 언어 모델 반사실 | Ravfogel 외, arXiv:2411.07180(논문 [29]): 모델 내부 개입의 반사실 문자열 | 기법 공유, 평가 목적 없음(논문 서술) |
| 순서 비교 | Chatzi 외, NeurIPS 2024(논문 [23]): prediction-powered ranking | 순위 집합(rank-set) 방법을 그림 3b에 사용 |
| 쌍대 비교 평가 | Chiang 외 Chatbot Arena [14]. LLM 판정자 프롬프트는 [14]에서 가져옴(표 5) | 판정자 GPT-4o, 동점 허용 |
| 평가 불확실성 | Miller 2024, Madaan 외 2024, Dorner 외 2024 등 [18–25] | 샘플링 난수라는 한 원천에 집중 |
| 토크나이저 확장 | 문자 수준 모델(§6, [51, 52]) | 향후 과제. 코드는 문자열 합집합으로 처리(`04` D1) |

- **신규성 범위.** "같은 난수를 공유해 짝지으면 비교의 분산이 준다"는 아이디어 자체는 오래된 공통 난수와 같은 원리이고 Oberst & Sontag가 Gumbel-Max SCM으로 반사실 off-policy 평가에 쓴 구조입니다. 이 논문의 몫은 (a) LLM 모델 비교에 정형화(do(M) 개입), (b) 이진 단일 토큰 설정의 분산 비교 명제, (c) 이김만 센 승률이 결합에서 달라진다는 지적, (d) Llama·Mistral·Qwen에서의 측정입니다.

## 2. 가까운 대안

| 대안 | 같은 것을 줄이는가 | 논문과의 차이 |
|---|---|---|
| **짝지은 문항 비교(McNemar, 짝지은 SE)** | 문항 간 분산(B). 같은 문항을 두 모델에 쓰는 것 | 결합은 그 위에 **문항 안 시드 분산**(W)을 줄임. `eval_error_bars`의 짝지은 감소 = 점수 상관 ρ, `little_power`의 MDE ∝ √불일치율. 결합은 불일치율을 낮춤 |
| 문항당 여러 시드 평균 | W/k | 결합은 k를 늘리지 않고 W 자체를 줄임. 우리 r_k10은 이 설계에서의 절감 |
| 온도 0 / 탐욕 디코딩 | 무작위성 제거 | 정확도가 샘플링 분포의 기대값이 아니라 모드의 값이 됨. `llm_nondeterminism`은 호스팅 모델이 T = 0, 시드 고정에서도 반복 출력이 달라짐을 보임 |
| 다음 토큰 확률로 기대 점수 직접 계산 | 시드 분산 전부 | 논문 각주 3이 직접 언급(단일 토큰 설정). 다단계 출력에는 불가 |
| 분포 기반 평가(재채점, 확률 평균) | 일부 | `eval_error_bars`의 "다음 토큰 확률로 문항 안 분산 제거"와 같은 계열 |
| 판정자 기반 순위의 불확실성 정량 | 판정 노이즈 | Chatzi 외 [23], `llm_as_judge`. 결합은 판정 노이즈 Z를 다루지 않음(각주 2: Z 고정 가정) |

## 3. 이 저장소 다른 분석과의 관계

| 폴더 | 관계 |
|---|---|
| [eval_error_bars](../eval_error_bars/) | **문항 군집·짝지은 SE의 이론적 틀.** 짝지은 SE 감소 = ρ(문항 간 상관). 결합 생성은 문항 안(시드 간) 상관을 설계로 올리는 방법이고, 우리 r_row·r_within·r_k10 구분은 그 분산 분해의 확장. 같은 모델의 시드 쌍 상관 0.94–0.96(K = 10) 재계산이 있음 |
| [little_power](../little_power/) | 짝지은 정확도 비교의 검정력과 MDE ≈ 2.80·√(d/n)(d: 불일치율). 결합은 d를 낮추므로 같은 식에 들어감(`03` §5.3의 T5가 같은 식) |
| [agentic_eval_randomness](../agentic_eval_randomness/) | 같은 설정 반복 실행의 변동(SWE-bench 에이전트 6개, 10회, 표준편차 0.7–1.8 %p)과 필요 실행 수. 결합 생성은 **반복 횟수를 줄이는** 다른 길이지만 호스팅 에이전트에는 못 씀. 첫 토큰 분기가 일찍 일어난다는 서술은 결합이 갈라지는 문제(`03` §5)와 연결 |
| [llm_nondeterminism](../llm_nondeterminism/) | T = 0, 시드 고정에서도 비결정(TARr). 같은 U를 넣어도 logits가 다르면 결합이 깨지는 현실적 한계(`03` §5.1 조건 5) |
| [statistical_precipice](../statistical_precipice/), [computer_use_precipice](../computer_use_precipice/) | 점추정만 보고하는 평가 비판과 짝지은 차이. 논문의 승률 CI(군집 무시)와 같은 계열의 문제 |
| [llm_as_judge](../llm_as_judge/) | 판정자 편향. 이 논문의 판정자 GPT-4o는 A 위치 승리 39.4% 대 B 위치 21.2%로 위치 편향이 큼(`03` §4) |
| [construct_validity](../construct_validity/), [agents_that_matter](../agents_that_matter/) | 평가 설계의 타당도·보고 기준. 결합 생성은 측정 오차를 줄이지 타당도를 올리지 않음 |


## 4. 공식 자료 표

| 자료 | 내용 | 라이선스 | 별 | 마지막 push | 크기 |
|---|---|---|---|---|---|
| github.com/Human-Centric-Machine-Learning/coupled-llm-evaluation (커밋 `77bf535`) | 논문 코드, 문항별 정오표, LMSYS 판정 결과, 노트북 | 저장소 라이선스 파일 없음(GitHub API license null) | 5 | 2026-05-21 | git 약 15 MB, 작업 트리 172 MB(outputs 156 MB) |
| virtual.aistats.org/virtual/2026/poster/13465 | 학회 발표 페이지(포스터) | | | | |
| proceedings.mlr.press/v300/benz26a.html | PMLR 논문 페이지 | | | | |
| openreview.net/forum?id=jVqfL2jHUG | OpenReview 포럼(공식 목록의 링크) | | | | |
| arxiv.org/abs/2502.01754 | v1–v3, CC BY 4.0 | CC BY 4.0 | | | |

- 사용한 모델·데이터셋 라이선스(부록 E): MMLU·GSM8K·HumanEval은 MIT, LMSYS-Chat-1M은 자체 데이터 라이선스, Llama 3.1·3.2는 각 커뮤니티 라이선스, Mistral·Qwen은 Apache 2.0.
- 논문 본문은 구 저장소 주소 `Networks-Learning/coupled-llm-evaluation`을 적었고, 현재 코드는 `Human-Centric-Machine-Learning/…`에 있습니다(`gh api`로 확인).

## 5. 후속 연구와의 연결
이 논문 이후의 인용·후속 연구는 조사하지 않았습니다(웹 검색 사용 안 함). 이 저장소 안에서는 위 표의 폴더들이 같은 평가 통계 축(11)에서 짝지은 설계와 반복 실행을 다룹니다.
