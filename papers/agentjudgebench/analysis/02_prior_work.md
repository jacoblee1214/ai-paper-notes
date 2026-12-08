# 02. 선행 연구와 계보, 공개 자료

## 1. 계보

| 줄기 | 대표 작업 | 이 논문과의 관계 |
|---|---|---|
| 도구 호출 벤치마크 | BFCL(Patil 외 2025, AST 정답 비교), ToolBench·StableToolBench(Qin 외 2024, Guo 외 2024), MCP-AgentBench(Guo 외 2025), ToolSandbox(Lu 외 2024) | 데이터 형식은 BFCL의 JSON 스키마를 따르고(§2.1), 다단계 DAG로 확장 |
| DAG·도구 의존 데이터 | FuncBenchGen(Maekawa 외 2025), TaskBench(Shen 외 2024) | 합성 의존 그래프로 복잡도 조절. 가장 가까운 구조 선행. 목적이 생성기 평가냐 판정자 평가냐가 다름 |
| LLM-as-a-judge | MT-Bench·Chatbot Arena(Zheng 외 2023), JudgeBench(Tan 외 2025), Prometheus 2(Kim 외 2024), JudgeLM, 배심원(Verga 외 2024) | 판정 과제를 "구조적 정오"로 좁힘. Prometheus-2를 기준선으로 추가 |
| 도구 호출에서의 LLM 판정 | ToolLLM(ChatGPT 통과율, 사람 일치 87.1%), GeoBenchX(판정 3명 88–96%), Agent-as-a-Judge, Auto-Eval Judge | 모두 판정자를 구현 세부로 씀. 이 논문은 판정자를 대상으로 삼음(주장) |

**구성 요소별 출처**

| 구성 요소 | 출처 | 비고 |
|---|---|---|
| 레코드 생성 프레임워크 | SyGra(Pradhan 외 2025, ServiceNow) | 같은 회사 도구. 생성에 쓴 LLM은 논문에 없음 |
| 데이터 형식 | BFCL 스타일 | 토폴로지 6종 라벨은 이 논문의 것 |
| 규칙 채점기 | 이 논문(식 1–3) | AST 정답 비교(BFCL)보다 약함: 인자 값을 보지 않음(`04` D2) |
| 정렬도 = 1 − \|p − l\| | 이 논문(식 4a) | 이진 정확도가 아니라 연속 거리 점수 |
| 정답 노출 대조(with-GT/without-GT) | 이 논문(주장) | 판정자 평가에서 "참조 제공 여부" 대조는 참조 기반/무참조 메트릭 전통과 같은 축 |
| 과고정(anchoring) 대조 C3 | 이 논문(틀린 GT 삽입) | 해석은 `03` §8 |
| 난이도 | 질의 모호성 재작성 | 구조적 난이도(단계 수, 분기)와 별개 |

## 2. 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `safety_judge_invariance`(313) | 판정자에게 같은 궤적·다른 정책 문구를 주는 불변성 시험. 이 논문은 **판정 대상(생성기 출력)의 난이도와 참조 유무**를 바꿈. 두 논문 모두 판정자의 절대 정확도보다 조건 변화에 대한 반응을 잼. 이 논문의 "GT 노출 효과(−3.6 ~ +2.8 pp)"는 313의 문구 효과(1–9 pp)와 같은 크기 영역 |
| `rubric_judge_agentic`(314) | 사람 라벨 대비 항목 단위 정확도와 상수 바닥을 보고함. 이 논문은 사람 라벨이 아니라 규칙 채점기가 기준이고 상수 바닥을 안 보고함. 314의 BAcc는 상수를 50으로 가리는 문제가 있었고 이 논문은 **상수 판정자가 이미 65–96%**여서 같은 종류의 바닥 문제 |
| `simplex_judges`(366) | 판정자 불변성 가정. 이 논문에서 "참조를 보여 주면 판정자 순위가 바뀐다"(QwQ 1위→사람 기준 3위, `03` §6)는 판정자 서열이 조건에 따라 뒤집히는 사례 |
| `agentic_rubrics` | 루브릭 판정 불안정 2–9%. 이 논문은 판정자 온도(≤0.6 pp)와 CoT(≤0.3 pp)를 잼. 서로 다른 변동원 |
| `who_and_when`(9), `trail` | **오류 위치(단계) 귀속** 벤치마크. 이 논문은 단계 귀속이 없음(§3). who_and_when은 "마지막 단계 찍기" 상수가 모든 방법과 구분되지 않았고 이 논문의 상수 바닥 문제와 같은 종류 |
| `tau_bench`, `tau2_bench` | 상태 비교 채점. 이 논문의 규칙 채점기는 **trace 비교**(이름·키·위치)라 상태 비교와 다름. tau_bench에서 "아무것도 안 해도 통과" 과제가 있었던 것과 같은 방향의 타당도 이슈가 여기서는 "독립 가지 순서만 바꿔도 감점"으로 나타남 |
| `car_bench` | 사용자 시뮬레이터 = 판정자 문제. 이 논문에서 GPT-5.4가 생성기·판정자·재작성 메타판정자를 겸함(부록 O) |
| `paichecker`, `construct_validity` | 상수 바닥 대비 점검기, 구성 타당도. 이 논문의 "77–82% 천장"을 상수 바닥으로 다시 읽는 방법의 근거 |

## 3. 오류 위치 판정이 있는가

**없습니다.** 판정자는 호출 목록 전체에 네 지표를 {0, 0.5, 1}로 줄 뿐 "어느 단계가 틀렸는가"를 지목하지 않습니다. 순서 지표(seq)가 위치별 일치를 보지만 이는 판정자의 단계 지목이 아니라 생성기 출력의 속성입니다. 그래서 `who_and_when`의 단계 정확도나 첫·마지막 단계 찍기 바닥과 비교할 수 없습니다.

## 4. 공식 자료

| 자료 | 주소 | 라이선스 | 크기·기록 | 받음 |
|---|---|---|---|---|
| 논문(Anthology) | `https://aclanthology.org/2026.emnlp-main.659/` | 페이지에 CC BY 4.0 표기, PDF에는 "©2026 ACL" | 31쪽, 1.2 MB | 받음(분석 판) |
| 논문(arXiv v1) | `https://arxiv.org/abs/2608.26623` | CC BY 4.0 | 31쪽, 1.2 MB | `.scratch/`(비교용) |
| 코드 | `github.com/ServiceNow/SyGra`의 `scratch/agent_judge_bench` 브랜치 `tasks/agentic_bfcl_judge_eval/` | Apache-2.0 | 저장소 별 99, 브랜치 커밋 `97cca4f`(2026-05-06), 파일 11개 약 70 KB | 필요한 파일만 `gh api`로 받아 정적 대조(`repo/`) |
| 데이터 | `huggingface.co/datasets/ServiceNow-AI/AgentJudgeBench` | Apache-2.0 | 마지막 수정 2026-09-01. `main` 46.6 MB, 생성기 출력 5개 109–128 MB씩, 판정 결과 7개 92–231 MB씩, 합계 약 1.5 GB | **`main`(46.6 MB)과 README만 받음.** 나머지는 파일당 50 MB 초과라 받지 않음 |

판정 결과 파일은 레코드별 `with_gt`·`without_gt`의 네 지표 `llm_score`와 근거 문장을 담고 있어(README), 받으면 이진 민감도·FPR·Youden J, 짝지은 McNemar, 레코드 군집 부트스트랩을 직접 계산할 수 있습니다. 규칙상 받지 않았으므로 후속 재현 과제로 남깁니다(워크스테이션). 논문 §Supplementary의 "판정 결과가 공개됨" 주장은 HF 파일 목록으로 확인했습니다.

## 5. 학회와 판본

- EMNLP 2026 본회의(`2026.emnlp-main.659`, 쪽 15171–15201, Budapest, 2026-10-24–29). 편집자 Lee, Dev, Li, Elliott. Anthology 항목에 long/short 구분 표기는 없습니다.
- 확인: Anthology 페이지 제목·저자 4명(Verma, Saha, Subramanian, Aluru, ServiceNow AI Hyderabad)이 PDF와 일치(2026-12-08).
- 위 BibTeX는 `aclanthology.org/2026.emnlp-main.659.bib`에서 받았습니다.
