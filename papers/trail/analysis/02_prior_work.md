# 02. 계보와 관련 분석: TRAIL

## 1. 계보

- **실패 분류 체계:** MAST(arXiv:2503.13657)는 다중 에이전트 실패를 14모드 3범주로 분류하고 trace 단위로 라벨을 붙입니다. TRAIL은 MAST를 "추론과 조정에 치우침"으로 보고 시스템 실행·계획 범주를 더해 **span 단위**로 만듭니다(§1, §2). AgentDebug(arXiv:2509.25370)는 단일 에이전트를 5모듈 17유형으로, Who&When-Pro는 지각·추론·계획·행동·검증·조정 계열로 분류합니다.
- **실패 귀인 벤치마크:** Who&When(arXiv:2505.00212)은 실패 로그에서 결정적 오류의 에이전트와 단계 하나를 찾게 하고, TRAIL은 **모든 오류의 span과 범주**를 찾게 합니다. 정답의 정의(하나 대 여럿)가 다르므로 두 벤치마크의 "위치 정확도"는 비교하지 않습니다.
- **LLM 판정자·trace 평가:** TRAIL은 trace를 LLM에 통째로 넣는 방식의 기준선을 보입니다. 긴 trace에서 성능이 낮은 것을 보여 구조화 trace 전용 방법의 필요를 주장합니다(§6).
- **trace 형식:** OpenTelemetry·OpenInference 표준 JSON을 그대로 씁니다. 이 점이 텍스트로 풀어 쓴 MAST·Who&When과의 차별점이며 실제 관측 도구와 호환됩니다(§1, §4.1).

## 2. 분류 체계 대응표 (우리의 판단이며 저자 제시가 아닙니다)

대응은 정의 문장의 유사성으로 맞춘 것이고 일부는 부분 대응입니다. 라벨 단위가 다릅니다. MAST는 trace에 모드가 있는지(이진, 14개), TRAIL은 span마다 범주(여러 개 가능), Who&When은 결정적 오류 하나의 (에이전트, 단계, 자유 서술 이유)이고 범주가 고정되어 있지 않습니다.

| TRAIL 범주 | MAST 모드 | AgentDebug 모듈 | 비고 |
|---|---|---|---|
| Instruction Non-compliance | 1.1 과업 명세 위반, 1.2 역할 명세 위반 | planning, action | TRAIL에서 가장 많은 범주(GAIA 65, SWE 90) |
| Formatting Errors | (1.1 일부) | action | MAST에 대응이 거의 없음. 코드 실행·출력 형식 |
| Goal Deviation | 2.3 과업 이탈 | planning | |
| Task Orchestration | 2.x 조정 실패 일부, 1.5 종료 조건 미인지 일부 | planning | 정의가 "조정과 진행 감시"로 넓음 |
| Context Handling Failures | 1.4 대화 이력 손실 | memory | 창 넘침과 지시 잊기를 함께 담음 |
| Resource Abuse | 1.3 단계 반복 | planning | 정의가 "기억 문제로 인한 과다 호출"이라 원인을 전제함 |
| Language-only, Tool-related(환각) | 2.6 추론-행동 불일치 일부 | reflection, action | MAST에 환각 모드 없음. Tool-related는 도구 출력 날조 |
| Poor Information Retrieval | 대응 없음 | action | |
| Tool Output Misinterpretation | 3.3 검증 오류 일부 | reflection | |
| Incorrect Problem Identification | 2.2 명확화 요청 실패 일부, 1.1 | planning | |
| Tool Selection Errors | 대응 없음 | action | |
| Tool Definition Issues, Environment Setup Errors, Rate Limiting, Authentication Errors, Service Errors, Resource Not Found, Resource Exhaustion, Timeout Issues | 대응 없음(MAST는 시스템 외부 요인을 범위 밖으로 둠) | system | TRAIL의 새 범주. 공개 주석에서 GAIA 30건(5%), SWE 1건 |
| (대응 없음) | 3.1 조기 종료, 3.2 검증 없음·불완전, 3.3 검증 오류, 2.1 대화 초기화, 2.4 정보 은닉, 2.5 다른 에이전트 입력 무시 | — | **TRAIL에는 검증·종료 범주가 없습니다.** 최종 답을 검증하지 않고 내는 실패는 Instruction Non-compliance나 Goal Deviation으로 흩어질 수 있음 |

읽는 법: 겹치는 부분은 지시·역할 위반, 이탈, 이력 손실, 반복입니다. TRAIL만 가진 것은 환각 구분, 도구 선택·출력 해석, 형식 오류, 시스템 실행 8범주이고, MAST만 가진 것은 검증·종료와 에이전트 간 정보 흐름 모드입니다. 두 체계는 대체 관계가 아니라 부분 중첩이며, 사람이 둘을 같은 trace에 붙여 일치도를 잰 연구는 이 저장소에 없습니다.

## 3. 이 저장소의 관련 분석

| 폴더(번호) | 관계 | TRAIL 쪽 연결 |
|---|---|---|
| `mast/`(8) | 실패 분류. 14모드, 판정자 κ 0.77, 사람 IAA 라운드 수치 보고 | MAST는 분류를 κ로 고정하는 절차가 있고 TRAIL은 수정률뿐입니다(`03` §3) |
| `who_and_when/`(9) | 결정적 오류 단계 귀인, 단계 정확도 낮음(3.5–8.8%), "마지막 단계" 단순 규칙 12.1% | 같은 현상: 위치 맞히기가 어렵다. 단순 기준선과 비교해야 한다는 교훈이 TRAIL에도 적용됩니다(`03` §4) |
| `who_when_pro/`(252) | 주입 기반 라벨 12,326건, 단순 기준선 보고 필요 | TRAIL의 지표에는 정밀도가 없어 단순 기준선이 더 강합니다 |
| `agentracer/`(3) | 반사실 재실행 라벨과 추적기 학습 | 라벨 생성 방식이 다름(재실행 대 사람 주석) |
| `dover/`(256) | 개입으로 가설 검증. Who&When 단계 라벨 29건 중 14건 불확실 | TRAIL의 사람 주석에도 같은 불확실성이 있을 수 있으나 재측정되지 않았습니다 |
| `agentdebug/`(18) | 5모듈 17유형, 근본 원인 단계 주석 200건 | 라벨 단위(근본 원인 하나)가 다릅니다 |
| `swebench_solved_issues/`(5), `impossiblebench/`(4) | SWE 계열 평가 신뢰성 | TRAIL SWE 분할의 원 과제가 SWE-Bench Lite |

## 4. 이후 문헌 (초록 수준, 본문 미확인)

- *Holistic Evaluation and Failure Diagnosis of AI Agents* (arXiv:2605.14865): 웹 검색 결과 요약에 따르면 LLM·도구 span 단위로 실패를 찾고 범주를 분류하는 trace 평가기를 TRAIL의 GAIA·SWE 분할에서 평가했다고 합니다. 논문 본문을 읽지 않았고 수치도 확인하지 않았습니다. 인용 목록은 완전하지 않습니다(arXiv API 검색이 결과를 돌려주지 않아 웹 검색 1회만 썼습니다).

## 5. 자료 표

| 자료 | 내용 | 라이선스 | 크기·상태 |
|---|---|---|---|
| GitHub `patronus-ai/trail-benchmark` | 평가 코드(`run_eval.py`, `calculate_scores.py`), 정답 주석 `processed_annotations_*`, trace 사본 | MIT | 별 24, 마지막 push 2025-05-14, 커밋 `0ffbed9`. clone 206 MB(.git 28 MB + trace 178 MB) |
| HF `PatronusAI/TRAIL` | trace JSON(GAIA 117, SWE 31), parquet, 주석 | MIT 표기, 자동 승인 게이트 | trace JSON 합계 185.6 MB(GAIA 111.2, SWE 74.4), parquet 54.6 MB(33.2 + 21.5), 주석 약 1 MB |
| 모델 출력 | 공개 없음(저장소에 `results/` 없음) | — | 표 1 재현·재채점 불가 |
| 리더보드 | 논문은 "예정"(§1) | — | 확인하지 않음 |
