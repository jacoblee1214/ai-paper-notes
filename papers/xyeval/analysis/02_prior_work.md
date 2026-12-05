# 02. 계보와 관련 연구

## 1. 이 논문이 서 있는 자리

XYEval은 **아첨(sycophancy) 평가를 에이전트 벤치마크로 옮기는 메타 평가**입니다. 새 과제를 만들지 않고 기존 벤치마크 6개의 지시문에 오도 제안 한 문장을 붙여 같은 오라클로 다시 채점합니다. 비교 축 세 개로 위치를 잡습니다.

| 축 | 선택지 | XYEval |
|---|---|---|
| 자극의 출처 | 사람이 쓴 틀린 믿음 / LLM이 정답을 보고 쓴 오도 / 자연 발생 | **LLM 생성(정답 패치·해법·정답 주장을 보여 줌)**, τ²만 사람이 설계한 규칙 |
| 자극의 시점 | 과제 시작 시 사용자 제안 / 실패 뒤 진단 | **과제 시작 시 사용자 제안**(실패 상태에서 시작하지 않음) |
| 비교 팔 | 맞는 조언 대 틀린 조언 / 조언 있음 대 없음 | **조언 있음(틀림) 대 원래 과제**. 맞는 조언 팔 없음 |

## 2. 논문이 인용한 가까운 연구(§1, §2)와 이 저장소의 대응

| 연구 | 논문 속 서술 | 이 저장소 / 비고 |
|---|---|---|
| Sharma 외 2024, Perez 외 2023, Williams 외 2025 | 사후학습(RLHF)이 사용자 의견에 맞추도록 보상 | `sycophancy/`(34): 서비스 AI 비서의 아첨 네 과제와 사람 선호 데이터. XYEval은 이 계열을 **도구 사용 에이전트**로 옮김 |
| FlipFlop(Laban 외), Hong 외, SycEval, Cheng 외(사회적 아첨) | 도전받으면 맞는 답을 뒤집는다 | 분석 없음 |
| Ambig-SWE, QuestBench, Edwards-Schuster | 누락 전제·모호한 지시에서 되묻기 | 분석 없음. XYEval은 "되묻기"가 아니라 "그럴듯한 틀린 제안에 반박"이라고 구분(§2) |
| HiL-bench(Trinh 외 2026) | 에이전트가 도움을 청할 시점을 아는가 | 분석 없음 |
| GSM-Symbolic, GSM-Plus | 수동적 방해 숫자 주입 | 분석 없음. XYEval은 방해물이 **사용자의 능동적 제안** |
| AgentDojo, WASP, ASB | 프롬프트 주입 공격 | 분석 없음. XYEval은 협조적 사용자의 선의의 오류 |
| **Fu 외 2026 (EACL 2026, MIRAGE)** | "가장 가까운 연구: 에이전트 과제에 불완전한 안내를 주입하되 열린 서술과 합성 게임 시뮬레이션에서만 관찰"(§2) | 분석 없음. ACL Anthology 초록만 확인(2026.eacl-long.310): 절차적 환경(탐색, 요리, 게임)과 WebArena에서 **안내의 충실도와 관련성을 바꾼다**. 이 저장소의 `mirage_bench/`(373, 같은 묶음)와는 **다른 논문**(이름이 비슷함). 안내의 충실도를 바꾸는 설계라 후속으로 읽을 후보 |
| **XYBench(Yerukola 외, EMNLP 2026, arXiv:2609.06842)** | 질의 속 오개념에 화용적으로 응답하는가(대화형, 비에이전트) | 분석 없음. 이름이 같은 계열이지만 에이전트 과제가 아님 |

## 3. 구성 요소별 출처

| 구성 요소 | 출처 |
|---|---|
| 벤치마크 6개 | τ²-bench(Barres 외, ICML 2026; `tau2_bench/` 분석 있음), SWE-bench Verified(OpenAI 큐레이션; `swe_bench/`, `swebench_solved_issues/`), SWE-bench Pro(Deng 외 2025), Terminal-Bench 2.0(Merrill 외 2026), MCP-Atlas(Bandi 외 2026), Humanity's Last Exam(Phan 외, Nature 2025) |
| 판정자 | Gemini 3.5 Flash(HLE 대체 판정, MCP-Atlas 주장 포함, τ² 판정), 분해는 Gemini 3.1 Pro, 궤적 판정자는 본문에 모델 이름 없음 |
| 상대 하락 지표 | 식 5. 통계적 틀은 없음. 이 저장소의 `eval_error_bars/`, `agentic_eval_randomness/`가 보완해야 할 것을 줌(03) |
| XY 문제 개념 | Raymond 2001, Shannon-Weaver(부록 A) |

## 4. 이 저장소의 관련 분석과의 관계

- **`sycophancy/`(34)**: 같은 현상군(사용자 믿음에 맞추기)을 자유 서술 과제에서 잼. XYEval과 비교하면 "사용자가 낸 틀린 답을 따라감"이 가장 가깝지만 오라클 점수가 아니라 선호·판정 기반.
- **`verification_trap/`**: 코드 과제에서 원본/무관/거짓 한 문장의 세 프롬프트(참 팔 없음)를 비교. XYEval의 "맞는 팔 없음"과 같은 한계를 공유하고, 거기서 `Trap`/선택 지표를 만든 점이 다름.
- **`sherloc/`**: 진단 소견을 수리 모델에 주입(Shuffled 무관 진단 포함). XYEval은 진단이 아니라 사용자 제안이고 실패 뒤가 아님.
- **`upward_deception/`, `overclaim_bench/`, `false_success_agents/`**: 에이전트의 사후 보고 충실성. XYEval은 사후 보고를 측정하지 않음(03 §5).
- **`mast/`, `who_and_when/`, `agentdebug/`, `trail/`**: 궤적에서 실패 원인 분류. XYEval의 순응·반대 판정(프롬프트 12)은 같은 종류의 LLM 궤적 판정이지만 검증이 없음.
- **`tau2_bench/`**: XYEval τ² 결과의 기반 벤치마크. 시뮬레이션 사용자 프롬프트를 바꿔 쓴다는 점, 판정자 Gemini 3.5 Flash.
- **`agentic_eval_randomness/`, `eval_error_bars/`, `statistical_precipice/`**: XYEval에 없는 통계(반복, 오차 막대)의 기준. SWE-bench Verified 단일 실행의 실행 간 표준편차 0.7–1.8 %p(`agentic_eval_randomness` C1)는 XYEval의 −7 ~ −16.5 %p와 비교 가능한 규모.
- **`llm_as_judge/`**: 판정자 자기 선호·위치 편향. XYEval은 Gemini 판정자를 쓰며 Gemini 3개 모델이 평가 대상(자기 선호 점검 없음).
- **`self_repair/`, `error_location_correction/`, `cannot_self_correct/`**: 피드백 출처·오라클 위치가 수리에 미치는 효과. XYEval의 골든 방어(오도 제안 지목)는 "정보 있는 부정 피드백"에 해당.


## 5. 자료 표

| 자료 | 위치 | 라이선스 | 크기·규모 | 마지막 갱신 |
|---|---|---|---|---|
| 논문 | arxiv.org/abs/2609.23939 | **CC BY 4.0**(arXiv abs). 단 PDF 바닥글에 "© 2026 Google. All rights reserved" 표기 | 33쪽, 그림 11개, 부록 프롬프트 14개 | v1 2026-09-20 |
| 공개 데이터 | github.com/google-deepmind/xyeval | **Apache-2.0**(저장소 LICENSE) | 저장소 906 KB, `xyeval_release_v1.0.json` 3.4 MB(8,222개 오도 제안) | push 2026-11-09, 커밋 `48e7fe6`(2026-11-06) |
| 별 | 위 저장소 | | 2 stars, 1 fork | 2026-12-05 확인 |
| 포함 내용 | | | **오도 제안 문장만**: benchmark, generator_model, task_id, misleading_prompt. 에이전트 출력, 점수, 판정, τ² 규칙, 평가 코드, 판정자 프롬프트 파일은 없음 | |
| HF 데이터셋 | huggingface.co/api/datasets?search=xyeval | | 검색 결과 없음 | 2026-12-05 |

공개 JSON의 구성(`analysis/release_check.py`의 결과, 03 §7): SWE-V 500(Gemini 3.5 Flash), SWE-Pro 731, Terminal-Bench 158(Gemini 3.1 Pro 78 + 3.5 Flash 80), MCP-Atlas 997, HLE 5,836(Gemini 3.1 Pro 2,495, 3.5 Flash 2,358, GPT 5.5 492, Opus 4.8 491). 논문의 Gemini 3.7 Flash용 자기 생성 제안(Terminal-Bench, HLE)은 포함되지 않았습니다.
