# 02. 계보와 이웃 분석

## 1. 계보

- **LLM-as-a-Judge**(Zheng 외 2023, MT-Bench; G-Eval, GPTScore, MLLM-as-a-Judge): LLM이 LLM 출력을 채점. 이 논문은 이를 "에이전트가 에이전트의 작업 공간과 궤적을 읽고 채점"으로 확장합니다(§1). 이 저장소의 `llm_as_judge/`가 원조 논문의 판정자 일치도를 군집과 우연 보정(κ)으로 다시 계산한 분석입니다.
- **다중 LLM 판정**(ChatEval 등): 여러 LLM이 토론해 판정(§5). 이 논문은 이들을 "사소한 에이전트 구조"라 부르고 차별점을 코드 작업 공간 탐색 모듈로 둡니다.
- **결과만 보는 코드 평가**(SWE-bench, HumanEval, MBPP, MLE-bench)와 **과정 신호를 쓰는 접근**(CodeR의 태스크 그래프, MASAI, 테스트 생성): DevAI는 요구 사항 DAG로 중간 신호를 주려는 설계입니다(§1, §2.2). 이 저장소에서 같은 문제의식의 다른 접근은 `swe_bench/`, `swebench_illusion/`, `swebench_plus/`(결과 판정 자체의 신뢰도)입니다.
- **AI 개발 벤치마크**(MLAgentBench, ML-Bench, SUPER, DSBench, MLE-Bench): 최종 성능이 기준. 논문은 DevAI가 사용자 질의와 요구 사항 계층 중심이라는 점을 차별점으로 듭니다(§5).
- **산업 선행:** 논문이 각주로 3주 전 Cognition 블로그("Evaluating coding agents")가 비슷한 생각을 냈다고 인정합니다(§6 각주 3, 확인하지 않음).
- **개발자 에이전트(평가 대상):** MetaGPT(Data Interpreter 버전), GPT-Pilot, OpenHands(CodeAct v1.9). 이 저장소의 `openhands/`가 OpenHands 분석입니다.

## 2. 구성 요소별 출처(논문이 밝힌 것)

| 구성 요소 | 출처 |
|---|---|
| 요구 사항 DAG와 7단계 과정 | KDD 과정(Fayyad 1996), CRISP-DM(Wirth 2000), AutoML 조사(He 2021)에서 영감 |
| search 모듈 | BM25(Robertson 2009), Sentence-BERT(Reimers 2019), 퍼지 검색(Levenshtein) 비교(부록 K.2) |
| 합의 형성 | 앙상블 분류기(Hastie 2009), 다수결 정리(Grofman 1983), 합의 예측 문헌(Clemen 1989) |
| 사람 평가 규모 권고 | 5명 이상(Hastie와 Kameda 2005, Larrick과 Soll 2006) |
| 중간 보상 제안 | 프로세스 보상 모델(Lightman 2023), 희소 보상 보조 함수(Agarwal 2019) |

## 3. 이 저장소의 관련 분석과의 관계

| 폴더 | 관계 | 이 논문과 겹치는 점 |
|---|---|---|
| `llm_as_judge/` | 선행 | 판정자-사람 일치도를 군집과 κ로 보는 틀. 이 논문의 정렬률은 같은 비교에서 바닥을 빠뜨림 |
| `rubric_judge_agentic/` | 같은 판정 단위 | 루브릭 항목별 충족 판정자의 민감도, FPR, J, 상수 바닥. 이 논문의 요구 사항 판정과 같은 구조이고 에이전트적 과제에서 판정자 오류를 양방향(거짓 충족, 거짓 미충족)으로 따로 봄 |
| `agentjudgebench/` | 후속 | 에이전트 도구 호출 판정자 벤치마크. 판정자 평가를 정확도가 아니라 난이도 층으로 나눔 |
| `simplex_judges/` | 이론 | 정답 없이 판정자 점수로 순위를 매길 때 식별 가능성. 이 논문은 사람 합의를 정답으로 둠 |
| `paichecker/` | 같은 형 | 사람 전수 라벨에 대한 LLM 에이전트 점검기의 혼동 행렬을 상수 바닥과 비교 |
| `ppi_evaluation/` | 방법 | 소수의 사람 라벨로 판정자 오류를 보정하는 예측 기반 추론. 이 논문의 366개 합의 라벨이 보정용 라벨 표본 역할 |
| `llm_not_fair_evaluators/` | 판정자 편향 | 위치 편향 등. Agent-as-a-Judge는 위치 편향이 없는 요구 사항별 절대 판정이지만 다른 편향(자기 선호)은 미검토 |
| `swebench_plus/`, `swebench_solved_issues/`, `swebench_illusion/` | 오라클 | "결과 판정(테스트)이 틀린다"를 다룸. 이 논문은 테스트 오라클이 없는 과제에서 판정을 에이전트로 대체하는 쪽 |
| `mast/` | 판정자 사용 | LLM 판정자(o1)로 실패 모드를 라벨링하고 사람 주석 κ를 함께 보고. 이 논문에는 없는 κ 보고의 비교 사례 |
| `agentic_benchmark_checklist/` | 타당도 | 채점기가 틀린 결과를 성공으로 센다는 점검표. DevAI의 요구 사항 판정자도 이 점검 대상 |
| `openhands/`, `swe_agent/` | 평가 대상 | 개발자 에이전트 쪽 분석 |


## 4. GitHub와 자료 표

| 자료 | 주소 | 라이선스 | 크기 | 상태(2026-12-18 `gh api`, HF API) |
|---|---|---|---|---|
| 코드와 판정 파일 | github.com/metauto-ai/agent-as-a-judge | MIT | 약 19 MB(clone 25 MB) | 별 856, 포크 110, 최종 push 2026-03-28, 열린 이슈 약 10개(#39: black-box 판정과 개별 라벨 요청, #24: PR 곡선 질문) |
| DevAI 데이터셋 | huggingface.co/datasets/DEVAI-benchmark/DEVAI | 카드 MIT | 파일 62개(instances 55개 + 문서) | 마지막 수정 2024-10-24, 다운로드 594 |
| ICML 2025 판 | proceedings.mlr.press/v267/zhuge25a.html (PMLR 267:80569-80611) | PMLR: The authors and PMLR | PDF 5.2 MB | 카메라 레디. 이 저장소에는 넣지 않음 |
| arXiv | arxiv.org/abs/2410.10934 (v1 2024-10-14, v2 2024-10-16) | CC BY 4.0 | PDF 5.5 MB | 분석 판 v2 |

- 저장소의 `benchmark/`에는 instances 55개, 판정 파일(`human_as_a_judge` 세 개발자 x 55, `agent_as_a_judge/gray_box` 세 개발자 x 55), 개발자 작업 공간과 궤적(`workspaces/`, `trajectories/`)이 있고, 판정 파일 합 약 0.4 MB. `trajectories/`와 `workspaces/` 전체는 크기가 커서(저장소 25 MB 중 대부분) 이 분석에서 읽지 않았습니다.
