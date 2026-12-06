# 02. 계보와 관련 분석: TraceElephant

## 1. 계보

- **전통적 결함 위치 추정**(통계적 디버깅, 델타 디버깅, 학습 기반; 논문 §1 참고문헌)은 상태가 이산적이고 실행이 결정적이라고 가정합니다. LLM 다중 에이전트에서는 이 가정이 깨진다는 것이 문제 설정입니다.
- **Who&When**(Zhang 외, ICML 2025, arXiv:2505.00212): 실패 귀인 문제를 "어느 에이전트가, 어느 단계에서"로 정식화하고 184건 벤치마크를 만들었습니다. TraceElephant는 이를 직접 겨냥해 "출력만 담은 부분 관찰"이라고 재정의합니다(`../who_and_when/`).
- **AgenTracer**(arXiv:2509.03312), **GraphTracer**, **ECHO**(arXiv:2510.04886), **FAMAS**: 귀인 방법. 논문은 코드 미공개·재현 실패로 평가에서 제외했습니다(부록 A.6.3).
- **Who&When Pro**(arXiv:2607.09996, NeurIPS 2026 E&D): 성공 궤적에 오류를 주입해 정답 라벨을 만든 12,326건. 라벨 생성 방향이 반대입니다. TraceElephant는 자연 실패 + 사람 주석, Pro는 주입 + 사람 승인(`../who_when_pro/`).
- **DoVer**(arXiv:2512.06749): Who&When GAIA 29건 중 14건의 정답 단계가 불확실하다고 보고해 "부분 관찰 + 라벨 불확실" 문제를 먼저 제기했고, 체크포인트 재생 개입을 방법으로 씁니다. TraceElephant의 Dynamic Agentic은 개입 기반 반사실 점검이라는 점에서 같은 계열입니다(`../dover/`).
- **AgentDebug / AgentErrorBench**(arXiv:2509.25370): 단일 에이전트 실패 200궤적에 근본 원인 단계를 사람이 주석. 단일 에이전트 도구 사용 실패 귀인의 가까운 선행입니다(`../agentdebug/`).
- **MAST**(arXiv:2503.13657), **TRAIL**(arXiv:2505.08638): 실패 모드 분류와 span 단위 오류 위치 벤치마크. 라벨 방식(LLM 판정자 대 사람 span 주석)이 다릅니다(`../mast/`, `../trail/`).
- **mini-SWE-agent**(Static Agentic의 골격), **Captain-Agent**(Song 외 2025), **Magentic-One**(Fourney 외 2024), **SWE-agent**(Yang 외 2024): 궤적 생성 시스템.

## 2. 이 저장소의 관련 분석과의 관계

| 폴더 | 관계 | 이 논문과 맞춰 본 것 |
|---|---|---|
| `who_and_when/` (9) | 고치려는 원 벤치마크 | 인용된 Who&When 수치(에이전트 51.1–54.3, 단계 12.5–13.5)는 알고리즘 생성(Captain) 126건의 GPT-4o All-at-Once(정답 있음/없음) 값(우리 표 `03` §4.2: 54.33/51.12, 12.50/13.53). 손수 만든 58건에는 쓰지 않았습니다. Who&When 단순 기준선(마지막 발화자 60.3%, 첫 발화자 49.2%)과 같은 점검을 여기에는 공개 데이터 없이 그림에서 읽은 분포로 했습니다 |
| `who_when_pro/` (252) | 같은 문제, 반대 구성(주입) | Pro의 "최빈 기준선 아래" 결과와 같은 양상이 TraceElephant 에이전트 수준에도 있음(`03` §3). Pro의 사람 승인 κ=0.73과 여기 α 0.72/0.64를 같은 척도로 비교하지 말 것(지표 다름) |
| `agentracer/` (3) | 학습된 귀인기 | 이 논문은 AgenTracer를 재현하지 못해 제외. 학습된 귀인기와의 비교가 없음 |
| `dover/` | 개입 기반 디버깅 | DoVer의 14/29 불확실 라벨 지적이 "21% 귀인 불가능" 주장(P1)과 같은 방향. 단 측정 방식이 다름 |
| `agentdebug/` (18) | 단일 에이전트 귀인 | 정답 단계 라벨이 사람 주석이라는 점이 같음. "귀인 정확도가 수리 효과로 이어지나"는 어느 쪽도 측정하지 않음 |
| `mast/` (8) | 실패 모드 분류 | 이 논문은 모드 분류가 없음. 실패 에이전트 유형 분포(그림 4)만 있음 |
| `trail/` (120) | span 단위 오류 위치 | 단계 수준 정확도가 낮다는 현상이 일치(TRAIL 결합 정확도 GAIA 18.3%, SWE 5.0%). 지표가 다름 |
| `precise_debugging/`, `sherloc/` (284) | 코드 결함 위치·진단 | SWE-Agent 궤적의 "결정적 단계"와 SHERLOC의 "결함 위치"는 대상이 다름(궤적 대 저장소). SHERLOC은 위치 지정 정확도를 수리 효과와 이었고 TraceElephant은 잇지 않음 |
| `agentic_eval_randomness/`, `eval_error_bars/`, `statistical_precipice/` | 평가 통계 | 3회 평균만 있고 분산·구간이 없음 |
| `agentic_rubrics/` (297) 등 묶음 29 | 같은 ACL 2026 보충 묶음 | 형식과 깊이 기준 |

## 3. 구성 요소별 출처

| 요소 | 출처 |
|---|---|
| 정식화(에이전트·단계 정확도, 정답 제공/미제공 시나리오) | Who&When(Zhang 외 2025c) |
| All-at-Once, Step-by-Step, Binary Search | Who&When |
| 복구 인지·역할 인지 "결정적 단계" 정의(`t*`) | 이 논문의 정의(Who&When 정의 식 4–5를 반사실 연속으로 형식화) |
| Static Agentic | mini-SWE-agent(Yang 외)에 궤적 열람 도구 3개 추가 |
| Dynamic Agentic | 반사실 입력 교체 후 재실행(DoVer, FAMAS의 재실행 아이디어와 이웃) |
| LLM API 미들웨어 | 이 논문(에이전트 코드를 건드리지 않는 프록시) |

## 4. GitHub·자료 표

| 항목 | 값 | 확인일 |
|---|---|---|
| 코드 `github.com/TraceElephant/TraceElephant` | 라이선스 CC BY-4.0(GitHub API), 별 40, 포크 2, 마지막 push 2026-04-27, 저장소 크기 29 MB(API, `repo/` clone은 72 MB: SWE-agent 서브트리 등), 기본 브랜치 main, 커밋 `0ce8abb` | 2026-12-06 |
| 데이터 `huggingface.co/datasets/TraceElephant/TraceElephant` | `data.zip` 596,610,649 B(약 597 MB), 카드 라이선스 cc-by-4.0, 마지막 수정 2026-06-02, 비게이트, 다운로드 908 | 2026-12-06 |
| 코드 구성 | `code/agent_system`(Captain-Agent, Magentic-One, SWE-agent 사본), `code/llm_api_middleware`, `code/trace_locate`(inference.py, evaluate.py, lib/utils*.py, 실행 스크립트) | |
| 논문 | arXiv:2604.22708 v1(cs.MA, CC BY 4.0), ACL Anthology 2026.acl-long.912(DOI 10.18653/v1/2026.acl-long.912, CC BY 4.0) | |

- 데이터 597 MB는 브리프의 파일당 50 MB 한도를 넘어 **받지 않았습니다.** 궤적 단위 재계산은 05의 R로 넘깁니다.
- 공식 코드는 `repo/`에 얕게 clone했고(실행 안 함) 정적으로만 읽었습니다(`04`).
