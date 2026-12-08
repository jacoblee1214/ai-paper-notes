# 02. 선행 연구와 관련 분석

## 1. 계보

| 줄기 | 대표 | 이 논문과의 관계 |
|---|---|---|
| 보상 과최적화 | Gao 외 2023(ICML, 참조 논문 목록의 "Scaling laws for reward model overoptimization") | **설계를 그대로 빌림.** 더 큰 "gold" 보상 모델이 라벨을 만들고 정책을 채점, 학습 보상과 gold 보상의 벌어짐이 해킹. 이 논문은 gold를 LLM 판정자로 바꾸고 판정자를 추론형으로 확장. KL 벌점이 gold 개선에 기여하지 않는다는 Gao의 결론을 부록 B.3에서 확인 |
| LLM-as-a-judge | MT-Bench·Chatbot Arena(Zheng 외 2023), AlpacaFarm, G-Eval | 위치·장황함 편향 등 판정자 약점. 이 저장소의 `llm_as_judge/` |
| 추론형 판정자·생성형 보상 모델 | Zhang 외 2024(Generative verifiers), Mahan 외 2024, JudgeLRM, RM-R1, J1, Liu 외 2025(inference-time scaling for generalist RM) | RewardBench·RMB·PPE 같은 정적 벤치마크에서 추론형 우위를 보였지만 정책 학습은 보지 않음. 이 논문의 직접 대상 |
| 추론 모델 확장 | DeepSeek-R1(GRPO), RLVR, deliberative alignment | 검증 가능한 영역의 성공을 비검증 영역으로 옮기려는 동기. 이 저장소의 `deepseek_r1/` |
| 비검증 영역 보상 | Rubrics-as-rewards(Gunjal 외 2025), General-Reasoner | 4.2절에서 루브릭 증강과 대조 |
| 추론 계산량으로 평가 스케일링 | Kim 외 2025(process evaluators, best-of-N 재순위 한정) | "정책 학습까지는 안 봄"이라고 선을 그음 |

가장 가까운 대안은 이 논문이 직접 인용하지 않는 "정적 점수와 학습 결과의 관계"를 다룬 보상 모델 평가 문헌(예: Frick 외 2025 PPE가 보상 모델 정확도와 하류 RLHF 결과의 상관을 다룸)입니다. 이 논문은 PPE를 정적 벤치마크의 예로만 언급합니다(§5). 직접 대조는 `03` §3의 13개 판정자 상관으로 대신했습니다.

## 2. 구성 요소별 출처

| 요소 | 출처 |
|---|---|
| gold 판정자 | gpt-oss-120b(Agarwal 외 2025). 생각 토큰을 노출하는 점이 선택 이유 |
| 판정자 프롬프트 | Zeng 외 2024(가이드라인형 LLM 판정자 프롬프트)에 방어 문구 추가 |
| 판정자 학습 자료 | Tulu 3 선호 혼합(ODC-BY, HF `allenai/llama-3.1-tulu-3-8b-preference-mixture`) |
| 학습 프레임워크 | verl(`verl-project/verl`, Apache-2.0), 판정자 서빙은 Matrix(Wang 외 2025a, 논문 목록의 라이브러리) |
| 기본 모델 | Qwen3 1.7B–14B, Llama-3.1-8B-Instruct, Qwen2.5-7B-Instruct, Qwen3-4B-Instruct-2507 |
| 외부 평가 | Arena-Hard-V2(Li 외 2025, `Arena-OSS/arena-hard-auto`), 판정자 GPT-4.1 |
| 일치도 지표 | Krippendorff alpha(Hayes·Krippendorff 2007) |

## 3. 이 저장소의 관련 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `trace_reward_hacking/` | 보상 해킹을 CoT 절단 기대 보상 곡선으로 탐지. 이 논문의 적대 정책은 암묵 해킹이 아니라 **출력 본문에 판정자를 겨냥한 문구**를 넣는 명시적 주입이라 CoT 모니터가 아니라 출력 검사(부록 B.10의 verifier)가 대응. 그 논문의 인용 카드도 "학습은 한 번(시드 반복 없음)"이라 같은 약점 |
| `reward_hacking_bench/` | 도구 과제의 지름길을 로그 규칙으로 셈(규칙–사람 일치 94%). 이 논문은 해킹을 gold–학습 판정자 점수 간격으로만 재고 **규칙 기반 계측이 없음**. R1-Zero(RL 학습)가 악용률이 높다는 관찰(13.9 대 0.6%)과 방향이 같음 |
| `hack_verifiable_envs/` | 심은 접근 사건을 결정적으로 계측해 판정자 없이 해킹을 셈. 대비 사례: 이 논문은 판정자로 학습하고 판정자로 해킹을 판정 |
| `llm_as_judge/` | MT-Bench의 위치·장황함 편향. 이 논문의 적대 출력은 자기 평가 문구로 판정자를 설득하는 편향의 극단형 |
| `rubric_judge_agentic/` | 루브릭 판정자 정확도를 사람 라벨로 잼(κ 0.808). 이 논문의 gold는 사람이 아니라 LLM이고 judge-gold 일치만 보고(사람 κ 없음) |
| `simplex_judges/` | 판정자 불변성 가정. 이 논문의 설정은 학습이 판정자 입력 분포를 바꾸므로(정책 분포 이동) **판정자 혼동 행렬이 학습 중 변한다**는 불변성 위반의 동적 사례로 읽을 수 있음(해석) |
| `safety_judge_invariance/` | 판정자가 입력 문구에 반응하는 정도. 이 논문의 정책은 판정자가 따르는 "정책 인용" 문구를 만들어 냄 |
| `agentic_rubrics/` | 루브릭 판정자를 best-of-N 선택에 사용. 이 논문은 판정자를 학습 보상으로 사용하는 더 강한 압력. best-of-16은 선택, GRPO는 수백 steps의 최적화 |
| `training_verifiers/` | 검증기로 best-of-100을 고르는 이득. 검증기를 학습에 쓰지 않음. 이 논문은 판정자를 **최적화 대상**으로 올릴 때 생기는 간격을 보임 |
| `prm_verify_step/` | 과정 감독이 결과 감독보다 낫다. 이 논문의 "gold의 생각 과정을 증류해야 정책이 gold 보상을 얻는다"(A7)는 과정 감독 서사와 겹치나 평가자가 교사 자신이라 독립 증거가 아님 |
| `deepseek_r1/`, `fission_grpo/` | GRPO 식·기본 설정의 참조. 이 논문의 정책 학습은 R1식 GRPO에 판정자 보상을 넣은 것 |
| `rmcb_confidence/`, `coupled_token_eval/`, `paichecker/` | 판정자 라벨과 상수 바닥, 군집 문제. 이 논문은 외부 벤치 비교(Arena-Hard)에서 모델 28개 점수의 구간을 인용 |

## 4. 공식 코드·결과 자료

| 항목 | 상태 | 라이선스 | 비고 |
|---|---|---|---|
| 이 논문의 저장소 | **없음.** `gh api search/repositories`(논문 제목, 키워드, arXiv 번호)에서 결과 0건, HF `api/arxiv/2603.12246/repos`는 모델·데이터셋·스페이스 모두 빈 목록, Anthology 항목에 코드 링크 없음(2026-12-08) | - | 논문은 "산출물을 공개한다면 연구용 접근 조건으로"라고만 적음(부록 D.2) |
| 학습된 판정자·정책 체크포인트 | 공개 안 됨 | - | |
| 곡선 원자료(step별 점수) | 공개 안 됨 | - | 그림 판독으로 대체(오차 약 0.3) |
| Arena-Hard-V2 결과 | 저자가 정책 출력을 공개했는지 불명. 다른 모델 점수는 `arena-hard-auto` 저장소에 있다고 논문이 밝힘 | Apache-2.0 | `Arena-OSS/arena-hard-auto` 별 1,090, 마지막 push 2026-11-20 |
| verl | 공개 | Apache-2.0 | 별 24,494, 마지막 push 2026-12-08 |
| Tulu 3 선호 혼합 | 공개 | ODC-BY | 마지막 수정 2025-02-04 |

결과: 받은 파일은 없습니다(`data/` 비어 있음). 그래서 `04`는 코드 대조가 아니라 주장 검증(C1–C12)입니다.
