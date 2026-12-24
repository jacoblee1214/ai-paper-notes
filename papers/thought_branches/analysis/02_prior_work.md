# 02. 계보와 관련 작업

## 1. 계보

| 단계 | 작업 | 이 논문이 이어받거나 바꾼 것 |
|---|---|---|
| CoT 충실성 | Turpin 외 2023(arXiv:2305.04388), Lanham 외 2023(2307.13702) | 힌트가 답을 바꾸는데 CoT에 안 나오는 현상(Turpin)과 CoT를 자르거나 실수를 넣는 개입(Lanham)을 이어받음. 이 논문은 Lanham의 손으로 쓴 삽입(off-policy)이 효과를 과소평가한다고 주장 |
| 힌트와 언급률 | Chua & Evans 2025(2501.08156), Chen 외 2025(2505.05410, 이 저장소 `dont_always_say/`) | Chua & Evans의 교수 힌트 문항을 §4.1의 재료로 씀. Chen 외의 지표는 "언급 비율"이고 이 논문은 "언급되지 않아도 영향이 있다"를 문장 단위로 따라감 |
| 재표집으로 인과 | Bigelow 외 2024(Forking Paths, 2412.07961), Bogdan 외 2025(Thought Anchors, 2506.19143) | 선행 논문들이 재표집으로 문장 중요도를 쟀음. 이 논문은 **resilience와 counterfactual++**(복원 보정), on-policy 개입 비교, 협박·이력서 사례를 더함 |
| 에이전트 비정렬 | Lynch 외 2025(Agentic Misalignment, Anthropic 블로그) | 협박 시나리오 프롬프트를 가져옴(부록 A.1). 이 폴더의 공개본에는 시나리오 프롬프트를 옮기지 않음 |
| 이력서 편향 | Karvonen & Marks 2025(2506.10922) | 프롬프트와 이름 변형을 그대로 씀. 이 논문은 "편향은 CoT에 거의 안 나온다"를 불충실성의 사례로 놓음 |
| CoT 감시 | Korbak 외 2025(2507.11473, 이 저장소 `cot_monitorability/`), Emmons 외 2025(2507.05246) | 서론과 §6의 동기. "감시에는 CoT가 필요한 과제인지가 중요하다"는 Emmons의 논리를 자기 보존 영 결과의 해석에 씀 |

## 2. 가까운 대안과 차이

| 대안 | 하는 일 | 이 논문과의 차이 |
|---|---|---|
| 활성 패칭(`multiple_mediators/`, `dead_salmons/`) | 내부 상태를 다른 실행의 것으로 바꿔 효과를 잼 | 이 논문은 같은 논리를 **토큰 수준 CoT 접두 이식**으로 옮김. 매개 모형의 다중 매개 상호작용과 통제(무작위 접두)가 같은 문제로 나타남(`03` §4) |
| 절단·실수 삽입(`cot_faithfulness/`) | CoT를 일부 잘라 답이 바뀌는지 봄 | 한 번의 절단이 아니라 분포(100회)를 보지만, 이 논문도 "이후 CoT가 복구함" 문제를 resilience로만 다룸 |
| 보상 해킹의 CoT 감시(`cot_monitoring_obfuscation/`) | 감시기가 CoT에서 해킹을 잡는지 | 감시기 성능이 아니라 CoT 문장의 인과 중요도. 두 논문 모두 "읽을 수 있는 CoT"가 행동의 원인이라는 전제를 시험함 |
| 반복 실행 설계(`agentic_eval_randomness/`, `llm_nondeterminism/`) | 같은 문항을 여러 번 돌려 변동을 잼 | 같은 논리를 평가가 아니라 해석에 적용. 이 논문은 반복 수(문장당 100회)를 정하는 근거를 제시하지 않음 |
| 불충실성 설명(`unfaithful_cot_explanations/`, `people_pleasers/`) | 편향 단서에 CoT가 언급하지 않음을 보임 | 이 논문은 "후속 비판: 사후 합리화"를 "nudged reasoning"으로 재해석. 대조 통제가 없어 두 해석을 구분하지 못함(`01` §4) |

## 3. 구성 요소별 출처

| 요소 | 출처 |
|---|---|
| 문장 단위 재표집과 KL 중요도 | Bogdan 외 2025(Thought Anchors), Bigelow 외 2024 |
| 임베딩 유사도로 의미 동일성 판정 | Reimers & Gurevych 2019(Sentence-BERT) |
| 인과 매개 분석(§4.2의 회귀) | 심리학의 매개 분석(Baron & Kenny류 회귀), 공개 코드는 총효과와 직접효과의 차이를 부트스트랩 |
| 힌트 문항 | Chua & Evans 2025 |
| 협박 시나리오 | Lynch 외 2025 |
| 이력서 프롬프트 | Karvonen & Marks 2025 |
| 문장 기능 분류 | 저자가 100개 이상 트레이스를 수작업 분석해 만든 6범주(부록 A.3) |

## 4. 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `dont_always_say/`(143) | 같은 줄기. 143은 "언급되지 않는 힌트 영향"을 **언급률**로 재고, 147은 그 영향이 CoT 안에서 어떻게 쌓이는지 문장 단위로 봄. 두 논문 모두 판정과 분모(힌트로 답이 바뀐 문항)가 선별에 민감 |
| `cot_monitoring_obfuscation/`(144), `cot_monitorability/`(145) | 감시 쪽. 145가 인용하는 "감시 가능성은 학습·구조에 깨진다"에 대해 147은 감시가 아니라 해석 방법의 전제(단일 샘플 불충분)를 문제 삼음 |
| `cot_faithfulness/`(Lanham) | 147이 비판하는 off-policy 삽입의 원조. 147의 비교(표 1, 그림 4)는 이 계열 개입이 왜 작게 나오는지에 대한 가설을 제시하나, 크기를 가르는 통제(길이, 위치, 판정자)가 없음 |
| `unfaithful_cot_explanations/`(Turpin) | 힌트 설계의 원조 |
| `agentic_eval_randomness/`, `llm_nondeterminism/` | 반복 수와 변동의 논리. 147의 "한 샘플로는 인과를 말할 수 없다"와 같은 방향이나 단위가 다름(평가 점수 대 문장 효과) |
| `dead_salmons/`, `multiple_mediators/` | 해석 연구의 통계적 통제. 147의 이력서 매개 모형은 CoT 1,000개에 이진 매개변수 16개(처치 뒤에 생기는 변수끼리 상관)이고, 군집을 무작위로 만든 통제가 없음(`03` §5) |
| `critique_mechanism/`, `prefill_self_report/` | "말한 것과 실제 원인이 다를 수 있다"의 다른 사례 |

## 5. 자료 표

| 항목 | 값 |
|---|---|
| 논문 | arXiv:2510.27484 v2(2026-04-13), ICLR 2026 포스터(OpenReview `bVsAuIOvJ5`) |
| 논문 라이선스 | CC BY 4.0(arXiv abs), 원문 PDF에 저작권 고지 없음 |
| 공식 코드 | github.com/interp-reasoning/thought-branches, MIT, 별 14, 마지막 push 2025-11-05, 얕은 clone 31 MB(`repo/`, 커밋 `9e2bba4`) |
| 공개 결과(코드 저장소 안) | `resume_analysis/bias_csvs/`(이력서 군집·매개 입력 CSV, 합계 약 1.5 MB), `faithfulness/dfs/`(이식 재표집 결과 CSV 47문항 등, 합계 약 1 MB), `faithfulness/Chua_faithfulness_results.csv`(14 MB, 이력 선별 풀) |
| 공개 롤아웃(HF) | `uzaymacar/blackmail-rollouts` 12.8 GB(92개 parquet, 최대 418 MB), `uzaymacar/whistleblower-rollouts` 1.6 GB(15개) — **받지 않음**(50 MB 한도 초과). 라이선스 표기는 HF API에서 확인되지 않음 |
| 외부 의존 | 롤아웃 재생성은 모델 호출(QwQ-32B 등 4개 추론 모델, GPT-4.1-mini/nano, GPT-4o 판정자, BERT 임베딩) 필요 |

## 6. 후속 연구에서 이 논문이 쓰이는 방식

- 인용 쪽: "한 궤적으로 CoT 해석을 말하지 말 것"이라는 방법론 주장, "off-policy 삽입이 효과를 과소평가한다"(단 도메인 의존, 부록 D.1), "nudged reasoning"이라는 불충실성 해석입니다.
- 후속 문헌은 이 분석에서 따로 검색하지 않았습니다. 논문 자체의 Thought Anchors 계열 연속성(같은 저자 Bogdan, Macar, Nanda, Conmy)만 확인했습니다.
