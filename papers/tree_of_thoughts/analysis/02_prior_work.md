# 02. 선행 연구와 관계: Tree of Thoughts (arXiv:2305.10601)

이 문서의 "이후 문헌" 항목은 arXiv API로 확인한 제목·번호와 초록에서 읽은 문장까지만 근거로 씁니다(2026-12-26). 본문을 읽지 않은 것은 "초록 수준"이라고 적습니다.

## 1. 계보

1. **CoT와 자기 일관성**: CoT(Wei 외 2022, arXiv:2201.11903)가 "중간 생각을 쓰게 한다"를, 자기 일관성(Wang 외 2022, arXiv:2203.11171, `../self_consistency/`)이 "여러 사슬을 뽑아 답으로 다수결"을 만들었습니다. ToT는 둘을 깊이·너비가 제한된 트리의 특수한 경우로 놓습니다(§3 끝, 그림 1). 다수결은 "출력 공간이 제한될 때만" 쓸 수 있다고 직접 한계를 짚습니다(§2). 이 점이 Game of 24의 CoT-SC가 9%로 낮게 나오는 이유이고, 비교 기준으로서 한계가 있습니다(`03` §1.2).
2. **고전 탐색**: Newell·Shaw·Simon의 문제 풀이 탐색과 휴리스틱 탐색(A*, MCTS)을 직접 계승한다고 밝힙니다(§1, §3, §5). 평가 휴리스틱이 "프로그램(Deep Blue)이나 학습(AlphaGo)이 아니라 언어 모델의 숙고"라는 점이 새롭다고 주장합니다(§3).
3. **자기 평가·반성 계열**: Reflexion(Shinn 외, arXiv:2303.11366), Self-Refine(Madaan 외), Self-Debug 등이 "LM이 자기 출력을 평가해 되먹임"하는 앞선 흐름이고, ToT는 그 평가를 탐색의 가지치기·선택에 쓰는 쪽입니다(§5).
4. **동시대 작업**: RAP(Hao 외, arXiv:2305.14992, "Reasoning with Language Model is Planning with World Model")는 같은 시기에 LM을 세계 모델로 쓰는 MCTS를 제안하며 ToT가 스스로 "동시 작업"으로 인용합니다(§5). Long의 "Large Language Model Guided Tree-of-Thought"(arXiv:2305.08291, 2023-05-15)는 이름이 거의 같은 동시 작업으로 프롬프터·체커·메모리·컨트롤러 모듈을 붙인 다회 대화 방식입니다(초록 수준).
5. **구성 요소별 출처**: 생성기의 propose prompt는 한 맥락에서 후보를 열거하는 방식(Game of 24 한 번 예시), 평가기의 vote는 단계별 자기 일관성에 가깝다고 설명합니다(§3). 신경 논리 A*esque 디코딩(Lu 외 2021), 자기 평가 유도 디코딩(Xie 외 2023)이 가장 가까운 디코딩 쪽 선행으로 인용됩니다(§5).

## 2. 가까운 대안과 이후 문헌

| 문헌 | 관계 | 근거 수준 |
|---|---|---|
| Graph of Thoughts (arXiv:2308.09687) | 생각을 임의의 그래프로 확장해 합치기·되먹임을 허용. 초록에서 정렬 과제 품질을 ToT보다 62% 높이고 비용을 31% 넘게 줄였다고 주장 | 초록 수준 |
| Algorithm of Thoughts (arXiv:2308.10379) | 알고리즘 예시를 맥락에 넣어 한두 번의 질의로 탐색을 흉내 내 ToT류 다중 질의의 비용을 줄이려는 방식(초록이 질의 수·비용 증가를 ToT류의 문제로 짚음) | 초록 수준 |
| Language Agent Tree Search (arXiv:2310.04406) | MCTS, LM 가치 함수, 자기 반성에 환경의 외부 피드백을 더한 에이전트 틀. 프로그래밍·상호작용 QA 등에서 평가 | 초록 수준 |
| Everything of Thoughts (arXiv:2311.04254) | RL로 사전 학습한 정책과 MCTS로 외부 지식을 생각에 넣음. ToT의 "성능·효율·유연성 중 둘만" 한계를 지적 | 초록 수준 |
| Stream of Search (arXiv:2404.03683) | 탐색 과정을 문자열로 펴서 LM을 학습시켜 Countdown(Game of 24와 같은 계열의 숫자 게임)에서 탐색 정확도를 높임. ToT의 "프롬프트만으로" 방식과 달리 학습으로 탐색을 내재화 | 초록 수준 |
| LLMs Can't Plan, But Can Help Planning in LLM-Modulo Frameworks (arXiv:2402.01817, `../llm_modulo/`) | LM을 생성기로 두고 외부 검증기와 반복하는 틀. ToT의 "LM 자기 평가"와 대비되는 "독립 검증기" 쪽(주장 검증 분석 완료) | 이 저장소 분석 |
| Large Language Monkeys (arXiv:2407.21787) | 반복 표집의 coverage가 표본 수와 함께 오르고 검증기가 있어야 쓸 수 있다는 결과. ToT의 "정답 확인이 들어간 100개 중 최선" 비교의 이론적 위치를 정함(232번, 이 묶음에서 별도 분석) | 초록 수준(제목·번호 확인) |
| Scaling LLM Test-Time Compute Optimally... (arXiv:2408.03314, `../ttc_scaling/`) | 병렬(검증기 탐색)과 순차(수정)의 테스트 시 계산 배분을 같은 FLOPs로 비교한 틀. ToT와 달리 **같은 계산량 비교**를 방법론으로 삼음 | 이 저장소 분석 |
| 추론 모델(o1, R1) | 탐색을 프롬프트 바깥의 트리가 아니라 긴 사고 사슬 안에서 하도록 학습으로 내재화 | 이 저장소의 `../deepseek_r1/`, `../s1_budget_forcing/`(순차 연장)과 연결. 이 문서에서 별도 문헌을 읽지는 않음 |

## 3. 이 저장소 안의 이웃

- `../self_consistency/`: CoT-SC. ToT가 비교 기준으로 쓰는 병렬 표집이며, 그쪽 분석이 다항분포로 다수결 정확도를 구합니다. ToT의 CoT-SC(k=100) 9%는 자유 형식 식 문자열의 다수결이라 이 구조에서 이득이 작은 경우입니다(`03` §1.2).
- `../ttc_scaling/`: 같은 FLOPs로 병렬·순차 계산을 배분하는 틀. ToT의 "노드 수" 가로축(그림 3a)과 달리 비용을 맞춥니다.
- `../ttc_can_hurt/`: 잡음 있는 점수기로 후보 n개 중 상위 b개를 남기는 빔 탐색의 과대평가 편향. ToT의 BFS 단계 선택(상위 b=5)의 평가기 잡음과 같은 구조이고, ToT의 평가기가 Game of 24에서는 거의 잡음이 없다는 우리 점검(`03` §3)은 그 편향이 작은 조건입니다.
- `../llm_modulo/`: LM 자기 평가 대 외부 검증기.
- `../s1_budget_forcing/`: 순차 연장 곡선(5축). ToT는 "트리 탐색으로 계산을 쓰는" 쪽이고 s1은 "한 사슬을 길게 쓰는" 쪽입니다.
- 230번 CoT(`Chain-of-Thought Prompting Elicits Reasoning...`)와 232번 Large Language Monkeys는 같은 묶음에서 따로 분석합니다.

## 4. 자료 표

| 자료 | 주소 | 라이선스 | 별 | 마지막 push | 이 분석에서 |
|---|---|---|---|---|---|
| 공식 코드·프롬프트·로그 | github.com/princeton-nlp/tree-of-thought-llm (커밋 `8050e67`) | MIT(Shunyu Yao, 2023) | 6,104 | 2025-01-16 | `repo/` 얕은 clone(정적으로만 읽음, 22 MB), 로그 10개 14 MB를 `data/logs/`에 받음 |
| 논문 | arxiv.org/abs/2305.10601 | **CC BY 4.0**(abs 페이지 2026-12-26 확인) | | | `paper/paper.pdf` |
| NeurIPS 2023 proceedings | proceedings.neurips.cc/paper_files/paper/2023/hash/271db9922b8d1f4dd7aaef84ed5ac703-Abstract-Conference.html | | | | 본문 대조 |
| 공식 목록 | neurips.cc/virtual/2023/oral/73874 (세션 "Oral 4C COT/reasoning") | | | | 구두 확인 |

- 저장소는 논문 뒤인 2025-01에 gpt-4o 백엔드 병합(PR #70)이 있었고, 열린 이슈에는 `--method_select sample`의 NaN 충돌(#82), 재시도 무한 루프(#83) 등이 있습니다(`gh api`, 2026-12-26). 논문 로그와 직접 관련된 이슈는 #22(트라젝터리와 논문 수치 불일치)와 #53(Game of 24의 74% 대 69%)이며 둘 다 닫혔고 저자가 답했습니다(`04` D1).
