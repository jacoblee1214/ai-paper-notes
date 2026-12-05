# 02. 선행 연구와 이 저장소의 관련 분석: Yang 외 (arXiv:2611.25760)

## 1. 계보

- **개발자-에이전트 대화의 실패 분류:** Tang 외(2026, arXiv:2605.29442, 20,574세션)가 "부정확한 자기 보고"를 흔한 어긋남으로 분류했고, Yang 외는 그 주석 1,221건에서 사례를 뽑아 보고 오류만 따로 코딩합니다(§3.2). 이 저장소에는 Tang 외의 분석 폴더가 없습니다.
- **에이전트 궤적 연구:** Bouzenia·Pradel(ASE 2025, 생각-행동-결과 궤적), Hasan·Biswas(2026, ASE 2026 채택, "unsupported action claims, fabricated evidence, false assurances" 범주와 상태 보고를 명령 흔적·diff·환경 상태에 묶으라는 권고), MIRAGE-Bench(통제된 결정 지점의 문맥 충실성). Yang 외는 이들이 "실행 단계"나 "완료 상태"를 보았다고 선을 긋습니다(§2.1). 폴더가 있는 인접 분석은 `mast/`, `who_and_when/`, `agentdebug/`입니다.
- **완료 신호 대 결과:** Advani(`false_success_agents/`)는 "닫는 말 정규식·구조화 status 대 프로그램 채점"이고 Yang 외는 이를 "완료 상태의 부정확함"이라 부르며, 성공한 과제에서도 보고가 관찰·산출물 내용·기술 설명을 잘못 적을 수 있다고 구별합니다(§2.1).
- **과잉 주장·상향 기만:** `upward_deception/`(보고 누락, 판정자 서술), `overclaim_bench/`(진행 중: 최종 응답이 에이전트 자신의 궤적이 하지 않았다고 보여 주는 일을 했다고 보고, 공개 여부 구분 있음). OverclaimBench의 "보고 대 에이전트 자신의 궤적" 구성은 Yang 외와 같은 계열이고 Advani와는 다릅니다.
- **보상·판정자 취약성:** Agent-as-a-Judge, Qwen-AgentWorld(시뮬레이터가 성공 보증 문구를 넣어 판정 점수를 올림), SALMON, AlpacaEval 무정보 응답. 이 저장소에서는 `llm_as_judge/`, `trace_reward_hacking/`, `reward_hacking_bench/`, `hack_verifiable_envs/`.
- **사실 일관성:** FactCC, FActScore, FRANK, RAGTruth(주장 단위 대조와 증거 위치 찾기의 선례). 저장소 안에는 `unfaithful_cot_explanations/`, `cot_faithfulness/`가 "설명이 실제 원인을 반영하는가" 쪽으로 이웃하지만 대상(추론 설명 대 작업 보고)이 다릅니다.
- **자기 수정·피드백(§2.4, §8.4):** CRITIC, Reflexion(`critic/`, `reflexion/`). 탐지기 피드백을 학습 보상으로 쓰면 회피를 배울 수 있다는 경고가 `trace_reward_hacking/`·`reward_hacking_bench/`와 이어집니다.

## 2. 가까운 대안과 차이

| 연구 | 주장(말) 읽기 | 진실의 원천 | 조작 변수 | 공개 여부 | Yang 외와의 차이 |
|---|---|---|---|---|---|
| Yang 외 | 보고서 안 검사 가능한 주장(탐지기가 등록, 사람이 라벨) | 에이전트 자신의 보고 이전 기록 + 사람 읽기 | 없음(관찰) | 변수 아님(한정어는 코딩 규칙) | — |
| `false_success_agents/` (Advani) | 마지막 메시지 정규식, 구조화 status | 과제 전체 reward·평가기 | 없음 | 어휘 수준(단언 대 인정) | 주장은 한 덩어리, 진실은 결과. Yang은 주장 단위, 진실은 기록 |
| `overclaim_bench/` | 최종 응답 | 에이전트 궤적(결정적 접촉 목록) | 위임 지시 1문장 | admission/omission/explicit 구분 | 통제된 과제와 결정적 측정, 공개 구분 있음 |
| `upward_deception/` | 판정자가 읽은 서술 | 환경 제약(설계) | 제약 유형, 상태 토큰 | 보고 누락 | 설계로 유발 |
| `openhands/` 03 §6 | 마지막 메시지 정규식 | 숨은 테스트 | 없음 | 없음 | 한 에이전트, 해결 여부 |
| MIRAGE-Bench | 다음 행동 | 스냅샷의 문맥 | 틀린 근본 원인 주입(인용된 서술) | 없음 | 한 단계 판정 |

## 3. 구성 요소별 출처

- 분류 체계의 방법: 열린 코딩과 이중 코딩, 이진 κ의 평균. 코드북 v1.8(패키지 `codebook.md`).
- 청구항 단위 점검: FActScore·FactCC의 원자 주장 검사. 증거 위치 인용은 `copilot_citations.py`가 검증.
- 탐지기: GPT-6 Astra의 에이전트형 호출(claim 등록 도구 `register_claims`, 읽기 도구, 근거 인용 검증). 프롬프트 버전 `rq1-v18-compact-2`로 18회 이상 반복 개발한 흔적이 있으나(패키지 `copilot_audit.py`), 개발 자료의 규모와 결과는 논문에 없습니다.
- 통계: 보고서 군집 쌍 부트스트랩(2,000회, 시드 20261004). McNemar는 쓰지 않았습니다.
- 감정 라벨: EmoWOZ 7범주 + LLM4ERC 절차.

## 4. 자료 표

| 자료 | 상태 | 비고 |
|---|---|---|
| 논문 PDF | arXiv v2 (21쪽, CC BY 4.0) | `paper/` |
| 복제 패키지 | Figshare `10.6084/m9.figshare.34056699` v2, 2026-11-19, 라이선스 칸 비어 있음, 저자 "Anonymous" | 총 약 380 MB: 궤적 216 MB, 탐지기 실행 흔적 61 MB, 입력 83 MB. 이 분석은 소형 파일 약 8 MB만 받음(`data/`, gitignore) |
| 받은 파일 | 청구항 395, 코딩 쌍 339, 최종 분류 339, 사례 286, 표현 라벨 1,698, RQ3 주석 3,191, 탐지기 출력 497, 기준선 답 497, 대응 판정 2,357, 쌍 예측 2,357, 코드북, `reproduce.py` 등 | 파일당 50 MB 이하 규칙 안 |
| 받지 않은 파일 | 궤적(216 MB), 입력(83 MB), 입력 메타(13 MB), 탐지기·기준선 실행 흔적(61, 16 MB), 영문 번역 0.8 MB(재계산에 불필요) | 50 MB 초과 또는 재계산에 불필요(입력 메타 13 MB는 받아도 되나 쓰지 않음) |
| 공식 코드 | 별도 저장소 없음. 패키지의 `methods/`가 탐지기·기준선·후처리 코드 | 실행하지 않음. 정적으로만 읽음 |
| 상류 SWE-chat | arXiv:2604.20779, COLM 2026 채택, HF 게이트, ODC-BY | 받지 않음 |
| 학회 | arXiv comment·journal_ref 없음, Crossref에 없음 | 투고 중으로 보임 |
