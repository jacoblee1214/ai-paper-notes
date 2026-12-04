# 02. 계보와 관련 작업: DoVer (arXiv:2512.06749)

## 1. 계보 (원문 §2에 근거, 직접 읽음)

| 줄기 | 작업 | DoVer와의 관계 |
|---|---|---|
| 실패 분류 | MAST(Cemri 2025, 이 저장소 8번), TRAIL(Deshpande 2025) | 실패 유형과 위치의 분류. DoVer는 "Inter-Agent Misalignment"(MAST)를 귀인 모호성의 한 원인으로 인용(§3) |
| 로그 기반 귀인 | Who&When(Zhang 2025c, 9번), AgenTracer(Zhang 2025a, 3번), 동시기 후속(Zhu, West, Ge, Banerjee 등) | DoVer가 비판하는 대상. 귀인 출력을 "시험되지 않은 가설"로 취급해 개입 파이프라인의 입력으로 씀. AgenTracer 같은 귀인 전용 모델은 "직교적이며 1단계에 넣을 수 있다"(§2.1) |
| 개입·재생 디버깅 | AGDebugger(Epperson 2025, CHI), LangGraph 시간 여행, AgentDebug(Zhu 2025b, 이 저장소 18번) | AGDebugger가 DoVer의 실행 기반(체크포인트, 메시지 편집, 재개). AgentDebug는 "개입 기반 방법론이 비슷하지만 다중 에이전트를 특별히 다루지 않는다"(§2.2) |
| 수리·자기 개선 | Self-Refine, CRITIC(§5.3 기준선), AgentIssue-Bench, Google 에이전트 프로그램 수리 | DoVer는 종단 수정 방식이 아니라 중간 지점 개입이라고 대비(§5.3) |
| 인프라 | Magentic-One(Fourney 2024), AutoGen/AG2, GAIA, AssistantBench, GSMPlus | 실험 환경. 트레이스는 Who&When 로그가 아니라 직접 재수집(§5.1) |

- DoVer가 새로 한 것으로 주장하는 것(§1 기여): (i) 귀인 가설을 개입으로 검증하는 자동 프레임워크, (ii) 정답 라벨 불확실성의 분석, (iii) 실험에서 회복률과 가설 검증·반박 비율 보고.
- 새롭지 않은 것: 체크포인트 편집 후 재생(AGDebugger), 첫 오류 단계부터 재실행(AgentDebug 계열), 반사실 재실행 기반 라벨(AgenTracer, 이 저장소 3번).

## 2. 가까운 대안과 비교

| 작업 | 질문 | DoVer와의 차이 |
|---|---|---|
| AgentDebug(18번) | 오류 위치를 찾아 교정 피드백을 주고 그 단계부터 재실행시키면 성공률이 오르는가 | 같은 구조(진단 → 재실행). 18번 분석은 "같은 시도 수 기준선과의 이득 분해"를 했음. DoVer에는 그에 해당하는 대조군이 없음 |
| Self-Repair(1번) | 피드백 품질이 수리 이득을 바꾸는가, 같은 예산의 i.i.d. 샘플링보다 나은가 | **같은 예산 재샘플링 기준선**의 선례. DoVer의 가장 큰 빈칸과 정확히 같은 통제 |
| Cannot Self-Correct(6번) | 외부 정답 라벨 없이 자기 수정이 되는가 | DoVer 파이프라인이 모든 단계에서 정답 답안을 받는 점과 같은 문제(라벨 접근이 이득을 만듦) |
| Error Location and Correction(2번) | 오류 위치를 알면 수정이 되는가 | "오라클 위치를 주면 수정이 좋아진다"의 선례. DoVer는 위치를 LLM이 추정하고 정답 답안은 LLM에게 줌 |
| Who&When Pro(252번) | 주입한 오류의 위치·모드를 맞히는 귀인 | 라벨을 주입으로 구성. DoVer는 라벨 없이 개입의 결과로 판정. 둘 다 "라벨이 인과를 담는가"를 다룸 |
| Precise but Uncoupled(250번) | 비판의 정밀도가 높아도 반영(업테이크)이 따로 놓일 수 있음 | DoVer의 Inconclusive(개입 이행 실패)가 같은 현상의 에이전트 시스템 판본 |

## 4. 자료

| 항목 | 값 | 확인 |
|---|---|---|
| 논문 | arXiv:2512.06749 v3, cs.AI·cs.SE, CC BY 4.0 | arXiv API와 abs 페이지, 2026-12-04 |
| 학회 | ICLR 2026 포스터(Accept (Poster)), OpenReview `mrEK16Jy6h`, `iclr.cc/virtual/2026/poster/10007537` | ICLR 2026 공식 목록 JSON, 2026-12-04 |
| OpenReview 심사 | 가져오지 못함 | API가 `ChallengeRequiredError`를 반환해 건너뜀 |
| 프로젝트 페이지 | `mbjinx.github.io/DoVer_Web/`(`aka.ms/DoVer`가 여기로 이동) | 2026-12-04 |
| 공식 코드 | `microsoft/ACV`의 `misc/DoVer/`(저장소 전체 약 57 MB, 별 45, MIT, 마지막 push 2026-04-20, 커밋 `994ac15`). 이 경로만 sparse clone(29 MB) | `gh api`, 2026-12-04 |
| 결과·데이터 | 실행 로그와 평가 결과 없음. Who&When 손수 만든 58건 JSON 사본만 있음 | `04` D5 |
| HF | `huggingface.co/papers/2512.06749`(논문 페이지만) | 프로젝트 페이지 링크 |
