# 02. 계보와 관련 자료

## 1. 계보: 이 논문이 서 있는 자리

| 갈래 | 선행 | 이 논문이 가져온 것 | 이 논문이 바꾼 것 |
|---|---|---|---|
| 사고 사슬 | Wei 외 2022 (CoT, arXiv:2201.11903) | 퓨샷 프롬프트 형식, CoT 기준선 | 생각 사이에 행동과 관찰을 끼움(Sec 2) |
| 자기일관성 | Wang 외 2022 (arXiv:2203.11171), 이 저장소 103번 `../self_consistency/` | CoT-SC 기준선(21개, 온도 0.7)과 다수결 | ReAct와 결합하는 두 후퇴 규칙(Sec 3.2) |
| 도구·웹 사용 모델 | WebGPT (Nakano 외 2021, arXiv:2112.09332), Lazaridou 외 2022, Shuster 외 2022 | Wikipedia·웹을 환경으로 씀 | 모방·RL 학습 없이 프롬프트로, 생각을 추가(Sec 5) |
| 언어 모델 행동 계획 | SayCan (Ahn 외 2022), Huang 외 2022a | LLM이 행동을 직접 생성 | 상위 목표 추론과 작업 기억을 같은 스트림에 넣음 |
| 닫힌 루프의 언어 피드백 | Inner Monologue (Huang 외 2022b, arXiv:2207.05608) | 관찰을 문장으로 되먹임 | 논문의 구분: IM의 독백은 환경 상태 보고에 한정, ReAct의 생각은 자유형(Sec 4 "value of internal reasoning", 표 3 ReAct-IM) |
| 추론 중간 단계 | Scratchpad (Nye 외 2021), Selection-Inference, STaR (Zelikman 외 2022) | 정답 궤적으로 미세조정하는 부트스트랩(3,000 궤적, Sec 3.2) | 행동·관찰을 궤적에 포함 |
| 벤치마크 | HotpotQA (Yang 외 2018), FEVER (Thorne 외 2018), ALFWorld (Shridhar 외 2020b), WebShop (Yao 외 2022) | 환경, 기준선(BUTLER, IL, IL+RL) 수치 | 질문만 주는 설정, Wikipedia API로 제한 |

계보 해석(우리): 방법의 새로움은 "생각을 행동 공간의 원소로 취급한다"는 정식화와, 그 정식화를 프롬프트 한 장으로 구현해 네 과제에 걸쳐 시험한 점입니다. 요소 하나하나(퓨샷 CoT, 웹 API, 관찰 되먹임)는 선행이 있습니다. 논문 스스로도 IM을 가장 가까운 선행으로 인정하고(Sec 4) 차이를 생각의 종류로 둡니다. 이 차이는 표 3의 ReAct-IM 줄이 시험하지만 `03` §3에서 보듯 평균 줄에서는 유의하지 않습니다.

## 2. 이후 문헌: 이 논문의 주장을 확인하거나 바꾼 것

읽은 수준을 표시합니다. 초록은 arXiv API(2026-12-05)로 읽었고 본문은 읽지 않았습니다. 이 저장소의 다른 분석은 해당 분석 문서(README 인용 카드)를 읽었습니다.

| 연구 | 읽은 수준 | 이 논문과의 관계 | 위치 |
|---|---|---|---|
| On the Brittle Foundations of ReAct Prompting for Agentic LLMs (Verma 외, arXiv:2405.13966, 2024-05-22) | 초록 | 프롬프트 변형 민감도 분석에서 성능이 "생각과 행동의 교차"나 생각의 내용에는 거의 영향받지 않고 예시와 질의의 유사도에 좌우된다고 주장합니다. A9(해석 가능성)와 "생각이 행동을 이끈다"는 서술의 직접적 반론 후보입니다 | `04` C9 |
| FireAct: Toward Language Agent Fine-tuning (Chen 외, arXiv:2310.05915, 2023-10-09) | 초록 | Google 검색 API QA에서 에이전트 궤적으로 미세조정하면 일관되게 향상된다고 보고합니다(Llama2-7B에 GPT-4 궤적 500개 등). A5(3,000 궤적 미세조정)의 후속입니다 | `04` C6 |
| Reflexion (Shinn 외, arXiv:2303.11366, 2023-03-20) | 초록 | ReAct 형식의 에이전트에 언어적 자기 반성과 에피소드 기억을 더합니다. 같은 묶음 119번 `../reflexion/`이 분석 중입니다 | 참고만 |
| Measuring Faithfulness in CoT (Lanham 외, arXiv:2307.13702), 13번 `../cot_faithfulness/` | 이 저장소 분석 | CoT를 자르거나 실수를 넣어도 답이 안 바뀌는 과제가 있어 CoT가 늘 "이유"는 아님을 보입니다. ReAct의 "생각" 충실성을 직접 재지는 않았습니다 | `04` C9 |
| Language Models Don't Always Say What They Think (Turpin 외, arXiv:2305.04388), 33번 `../unfaithful_cot_explanations/` | 이 저장소 분석 | 편향 단서가 답을 바꾸는데 CoT는 단서를 언급하지 않습니다 | `04` C9 |
| Large Language Models Cannot Self-Correct Reasoning Yet (Huang 외 2023), 6번 `../cannot_self_correct/` | 이 저장소 분석 | 외부 피드백 없이는 자기 수정이 안 된다는 주장. ReAct의 관찰은 외부 피드백이라 그 조건을 충족합니다 | - |
| 3번 `../agentracer/`, 9번 `../who_and_when/`, 18번 `../agentdebug/` | 이 저장소 분석 | 에이전트 궤적의 실패 귀인. agentdebug는 ALFWorld·WebShop·GAIA 실패 궤적 200개에 근본 원인을 사람이 주석합니다 | - |
| 오류 분류 8번 `../mast/` | 이 저장소 분석 | 표 2의 "추론 오류, 검색 오류, 환각, 라벨 모호"는 이른 단일 에이전트 실패 분류입니다. 정의 겹침과 주석자 일치도 보고가 없다는 점이 MAST가 κ로 고정하려던 문제와 같습니다 | `04` C4 |
| 평가 방법 `../agentic_eval_randomness/`, `../agents_that_matter/` | 이 저장소 분석 | 에이전트 벤치마크의 단일 실행 변동과 단순 기준선·비용 보고 요구. ReAct의 best-of-6 보고에 그대로 적용됩니다 | `03` §3 |
| 103번 `../self_consistency/` | 이 저장소 분석 | CoT-SC의 표본 수 곡선과 동점·± 의미. ReAct가 섞어 쓰는 CoT-SC 수치(33.4, 60.4)는 그 논문의 PaLM 표가 아니라 이 논문이 새로 돌린 것입니다 | `03` §1 |

## 3. 같은 폴더 구조의 가까운 연구와 이 저장소의 관계

- 이 논문은 아래 분석들이 인용하거나 전제하는 에이전트 루프의 원전입니다: `../swe_agent/`(ACI), `../agentdebug/`, `../self_debug/`, `../mast/`. 그들의 성능 수치를 ReAct 기준선과 비교할 때 이 분석의 표본 오차 단서를 함께 가져가야 합니다.

## 4. 자료 표

| 자료 | 주소 | 라이선스 | 별 | 마지막 push | 비고 |
|---|---|---|---|---|---|
| 논문 | arXiv:2210.03629v3 | CC BY 4.0 (abs 페이지) | - | v3 2023-03-10 | ICLR 2023 구두(notable-top-5%) |
| 프로젝트 | react-lm.github.io | - | - | - | 논문 링크, 코드 링크 |
| 코드 | github.com/ysymyth/ReAct | MIT | 4,304 | 2024-02-06 | 포크 408, 열린 이슈 5. 커밋 6bdb3a1. GPT-3 프롬프트 코드만 있고 PaLM, CoT-SC, 미세조정, 결합 규칙 코드는 없음 |
| 데이터(repo 안) | `repo/data/` | HotpotQA 원본 라이선스 | - | - | HotpotQA dev 7,405, FEVER paper_dev 9,999. 38 MB, gitignore |
| ALFWorld | github.com/alfworld/alfworld | 읽지 않음 | - | - | 134 unseen valid 게임. 설치 필요(이 맥에서 하지 않음) |
| WebShop | 논문 arXiv:2207.01206 | 읽지 않음 | - | - | notebook이 외부 서버 주소(IP)를 하드코딩 |
