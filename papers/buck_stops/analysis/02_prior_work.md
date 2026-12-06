# 02. 계보와 관련 분석

## 1. 계보

1. **언어 피드백 반성(자기 수정):** Reflexion(Shinn 외 2023, `../reflexion/`)은 실패 신호를 언어 반성으로 바꿔 다음 시행의 문맥에 넣습니다. Retroformer(Yao 외 2024)는 반성기를 정책 경사로 학습하고, 반성의 보상을 "다음 에피소드 반환 − 현재 반환"으로 근사합니다. DoCtOR의 식 (8)과 PPO 반성기는 이 줄을 그대로 따릅니다(부록 A.2).
2. **다중 에이전트 반성:** COPPER(Bo 외 2024, NeurIPS)는 공유 반성기를 반사실 보상으로 학습합니다. DoCtOR가 비판하는 "모든 에이전트가 반성"이 이 줄입니다.
3. **자동 실패 귀인:** Who&When(Zhang 외 2025b, ICML 2025, `../who_and_when/`)이 "어느 에이전트가, 어느 단계에서"를 과제로 정식화했고, 이후 AgenTracer(`../agentracer/`), FAMAS(`../spectrum_fa/`), DoVer(`../dover/`), Who&When Pro(Liu 외, `../who_when_pro/`), TraceElephant(`../whole_elephant/`)가 이어집니다. DoCtOR의 ProFA는 이 줄에서 **귀인기를 과정 보상 모델(PRM) 분류기로 만들고**(Lightman 외 2023의 PRM 계열) 귀인 라벨을 이 논문이 새로 구축한 데이터로 학습한다는 점이 다릅니다.
4. **귀인 → 수리 결합:** AgentDebug(`../agentdebug/`), DoVer(`../dover/`), RESKILL(`../reskill/`), SHERLOC(`../sherloc/`), PROBE(`../debugging_debuggers/`), ParaRecover(`../pararecover/`). DoCtOR는 여기에 **귀인된 에이전트만 반성**하게 하는 구성을 더합니다.
5. **반사실 추론:** 식 (5)의 "반사실"은 Bottou 외 2013, Qin 외 2019를 인용하지만 실제로는 LLM이 대안 행동을 써내고 PRM이 통과시키는 절차입니다(환경 재실행 없음). AgentDebug도 §3.2에서 반사실 탐색이라 쓰지만 코드는 단일 호출이었습니다(`../agentdebug/` 단서). `../agentracer/`와 `../dover/`는 실제로 재실행해 라벨을 얻는 반사실입니다.

## 2. 가까운 대안과 구성 요소별 출처

| 구성 요소 | 출처 | DoCtOR의 변형 |
|---|---|---|
| 반성기 + PPO | Retroformer(Yao 외 2024) | 입력에 결정적 단계 a_t\*와 교정 단계 ã_t\*를 추가(식 7) |
| 반성의 점수 r = G_{e+1} − G_e | Retroformer, COPPER | COPPER의 반사실 보상 대신 단순 차이 |
| PRM 단계 점수 | Lightman 외 2023, Zhang 외 2025c | 다중 에이전트 로그에 적용, 이진 라벨 BCE로 학습 |
| 귀인 정의(결정적 에이전트·단계) | Zhang 외 2025b (Who&When) | 첫 오류 단계로 못 박음(식 3) |
| 같은 과제 재시도 + 반성 문맥 | Reflexion | 시행 5회(그림 3) |
| Magentic-One 팀 | Fourney 외 2024 | 데이터셋별 팀 구성(부록 C) |

## 3. 이 저장소의 관련 분석과의 관계

| 폴더 | 관계 |
|---|---|
| [`../who_and_when/`](../who_and_when/) | 표 1의 홀드아웃 열이 이 벤치마크 184건. 우리 재계산은 손수 만든 58건에서 "마지막 발화자" 60.3%, "항상 WebSurfer" 56.9%, 알고리즘 생성 126건에서 "첫 발화자" 49.2%라 ProFA의 .55, .53은 상수 규칙과 구분되지 않음(`03` §3) |
| [`../who_when_pro/`](../who_when_pro/) | **같은 이름, 다른 데이터셋**(Liu 외, 주입 기반 12,326개). 이 논문은 인용하지 않음. 두 논문을 섞어 인용하지 말 것 |
| [`../spectrum_fa/`](../spectrum_fa/) | 같은 상수 규칙 비교를 이미 했음. FAMAS 에이전트 수준도 단순 규칙과 구분되지 않았고 ProFA도 같은 처지 |
| [`../blind_following/`](../blind_following/) | 과제 **시작 전** 안내의 맞음/틀림/없음 세 팔. DoCtOR는 실패 **뒤** 진단과 교정 단계를 재시도 프롬프트에 넣지만 정오를 바꾼 팔이 없음 |
| [`../debugging_debuggers/`](../debugging_debuggers/) | 증거 → 진단 → 복구 지침. 진단-회복 격차를 정오 조작 없이 봄. 같은 약점(정오 팔 없음, 한 번 실행) |
| [`../dover/`](../dover/) | 개입 후 재실행. 개입 없는 기준선 부재. DoCtOR는 반대로 귀인은 학습, 개입 없는 재실행 기준선은 없음(온도 0이라 재실행은 같은 결과) |
| [`../agentdebug/`](../agentdebug/) | 교정 피드백 + 재실행, 이득의 75–77%가 같은 시도 수 Best-of-N으로 설명됨. DoCtOR는 같은 시도 수 기준선이 모든 방법에 5시행으로 같지만 Best-of-N 표집 기준선은 없음 |
| [`../reskill/`](../reskill/) | 귀인만 얹은 몫이 ALFWorld에서 음수, TextCraft에서 양수. 귀인 정확도·틀린 귀인 없음. 같은 구조적 공백 |
| [`../reflexion/`](../reflexion/) | 정답 신호로 루프를 멈추는 설정, 약한 기준선. DoCtOR도 정답 F1로 실패를 판정(`03` §4) |
| [`../agentracer/`](../agentracer/) | 귀인기를 학습하고 자기 개선 +4.8~14.2%(그림 값). DoCtOR와 같은 계열(귀인기 학습 → 수리) |
| [`../self_repair/`](../self_repair/) | 피드백 출처(자기 대 GPT-4 대 사람)별 같은 예산 비교. DoCtOR는 반대로 예산을 맞추지 않음 |
| [`../mast/`](../mast/), [`../agentdebug/`](../agentdebug/) | 실패 분류 체계. DoCtOR의 "결정적 오류 에이전트 하나"는 분류가 아니라 첫 오류 정의 |
| [`../precise_debugging/`](../precise_debugging/) | 통과율만으로는 과한 편집을 못 가림. DoCtOR는 회귀(새 실패)를 재지 않음 |
| [`../whole_elephant/`](../whole_elephant/) | 귀인 정확도가 상수 유형 규칙과 구분되지 않음. 관측을 줄이면 귀인이 떨어짐. DoCtOR의 그림 6(반성 입력 범위)은 귀인이 아니라 반성 입력의 관측 범위 절제 |

## 4. 자료 표

| 항목 | 값 (2026-12-06 확인) |
|---|---|
| 논문 | EMNLP 2026 본회의, `aclanthology.org/2026.emnlp-main.335` (pp. 7708–7728, DOI 10.18653/2026.emnlp-main.335, Budapest, 2026-10) |
| arXiv | 2608.28264 v1 (2026-08-28), cs.AI, 코멘트 "Accepted by EMNLP 2026 main", 라이선스 CC BY-NC-ND 4.0 |
| Anthology 라이선스 | CC BY 4.0 (페이지 표기). PDF에 ©2026 Association for Computational Linguistics 고지 |
| 공식 코드 | 없음 확인 못 함. 본문에 URL 없음, GitHub 검색 3회(DoCtOR, ProFA, 제목)에서 해당 저장소 없음 |
| 데이터 | "Who & When Pro"(667/379/711 실패 로그) 공개 서술 없음 |
| 인용 상태 | 저장소 안 분석 중 이 논문을 인용한 것은 없음(2026-12-06 `grep`) |
