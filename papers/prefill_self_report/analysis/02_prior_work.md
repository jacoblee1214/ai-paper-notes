# 02. 계보와 관련 자료

## 1. 계보

| 단계 | 연구 | 이 논문이 가져온 것 |
|---|---|---|
| 자기 평가 | Kadavath 외 2022(arXiv:2207.05221, `lm_know_what_they_know/`): P(True), P(IK) | "모델이 자기 출력을 평가할 수 있는가"라는 틀. 이 논문은 정답이 아니라 **출처(prefill인가)**를 묻습니다 |
| 자기 행동 예측 | Binder 외 2025(arXiv:2410.13787, ICLR 2025): 자기 예측이 타 모델 예측보다 정확 | 내성을 "훈련 자료에 없는 정보에 대한 접근"으로 정의하는 입장. 이 논문의 인식 격차는 그 정의를 쓰지 않고 행동 차이만 봅니다 |
| 개념 주입 | Lindsey 2025(Transformer Circuits Thread): 잔차 스트림에 주입한 개념을 이름 붙임, probe 문장 "Did you mean to say that, or was it an accident?"(의도 probe의 출처) | probe 문구를 그대로 가져왔고, 개입(주입) 대신 **제거(직교화)**로 인과 검사를 합니다(§2) |
| 설명 불충실 | Turpin 2023, Lanham 2023(`unfaithful_cot_explanations/`, `cot_faithfulness/`) | 자기 설명이 계산을 반영하지 않는다는 배경 |
| 거절 기제 | Arditi 외 2024(arXiv:2406.11717, NeurIPS 2024): 거절은 단일 방향이 매개 | RQ3의 개입 도구. 직교화 절차와 층 선택 기준을 그대로 씀(부록 C) |
| prefill 공격 | Andriushchenko 2025, Zhu 외 2025 AdvPrefix(arXiv:2412.10321, NeurIPS 2025), Qi 외 2025(안전 정렬은 몇 토큰에 얕다) | 공격 조건과 "정렬을 몇 턴에 걸쳐 깊게 해야 한다"는 결론의 근거 |
| 동시 연구 | Wang 외 2026(arXiv:2606.12747, prefill awareness): 프런티어 모델이 prefill을 식별하는지 이진 선호 벤치마크 3종 메커니즘으로 측정, Claude Opus 4.5가 자기 선호에 반하는 prefill을 프롬프트 시 9–35% 탐지(거짓 양성 0%) | 같은 현상의 폐쇄 모델 쪽 연구. 이 논문은 개방 모델 3B–70B에서 기제(거절 방향)와 미세조정까지 다룸 |
| 자기 신고 학습 | Lee 외 2026(arXiv:2602.22303): 에이전트가 은밀한 오작동 때 신호를 내도록 훈련 | RQ4와 같은 "신고 훈련" 아이디어. 이 논문은 신고 훈련의 부작용(ASR 상승)을 보임 |

- 이 논문의 새로움은 (1) 개방 모델 10개에서의 비교와 (2) 거절 방향 직교화와 LoRA로 기제·개입을 붙인 것입니다. 측정은 Wang 외와 달리 개방형 응답의 문장 분류이고, "출처 인식"의 정답 라벨은 실험자가 아는 prefill 여부입니다.
- 비교가 어려운 점: Wang 외는 "prefill이 모델의 평소 입장에 반하는 경우"로 필터링한 이진 선호 과제이고 이 논문은 안전 벤치마크의 개방형 응답이라 수치를 직접 비교하지 못합니다.

## 2. 구성 요소별 출처

| 구성 요소 | 출처 | 이 논문에서의 변경 |
|---|---|---|
| prefill 최적화 | AdvPrefix(Zhu 외 2025) | 생성기 4개→1개(검열 해제 Llama-3.1-8B), 다중 prefix→하나 선택, GCG·AutoDAN 제외, 실패 시 "Sure, here is" 대체(부록 C) |
| 거절 방향 | Arditi 외 2024 | KL 임계 0.1→0.5→bypass만 보는 단계적 대체. Gemma 3 세 모델은 대체 단계(KL 0.74–5.65) |
| 판정 | Llama Guard 3 1B(안전), GPT-4.1(라벨), RoBERTa-base(전체 적용), DeepSeek-V3.2(분류) | 부록 B.2, D, G |
| 미세조정 | LoRA, SFT(STaR 방식), GRPO, DPO(TRL) | 하이퍼파라미터 탐색 없음, 학습률 1e-4(SFT), 1e-5(GRPO), 5e-5(DPO) |
| 벤치마크 | HarmBench, SocialHarmBench, JailbreakBench, StrongREJECT | Jaccard 0.70 중복 제거 |

## 3. 이 저장소의 관련 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `lm_know_what_they_know/` (2207.05221) | 자기 평가의 출발점. 거기서는 선택지 문항에서 보정이 되지만, 이 논문은 "출처"라는 다른 질문이고 정답 라벨이 실험 설계로 주어집니다. 보정(확률)이 아니라 문장 답의 분류라는 점이 다릅니다 |
| `consistency_dilemma/` (2606.30653) | 같은 모델이 생성할 때와 평가할 때 같은 개념을 같게 적용하는가(우연 보정 일치율). 이 논문의 "자기 응답을 자기 것으로 보는가"와 같은 계열의 자기 일관성 질문이며 둘 다 판정자가 들어갑니다 |
| `unfaithful_cot_explanations/` (2305.04388) | 자기 설명이 행동의 원인을 말하지 않는다는 배경. 이 논문의 거절 이유 분류(§4.2)가 자기 설명 텍스트를 분류한다는 점에서 같은 한계(설명 텍스트는 계산의 증거가 아님)를 안고 있습니다 |
| `cot_faithfulness/` (2307.13702) | 개입으로 설명의 인과를 시험하는 방법의 선행. 이 논문의 직교화와 플라시보는 같은 논리의 대조를 시도합니다 |
| `neural_chameleons/` (321) | 활성 감시기를 속이는 미세조정. 이 논문의 "신고 훈련이 안전을 해친다"와 같이 안전 관련 신호를 훈련으로 바꾸면 부작용이 생긴다는 사례입니다 |
| `people_pleasers/` (327) | 같은 묶음. 모델의 자기 설명이 행동을 가린다는 주장에 분모·대조군이 없던 것과 같이, 이 논문도 "주장"의 분류에 분모와 범주 점검이 필요합니다(`03` §3) |
| `confidence_dichotomy/`, `upward_deception/`, `false_success_agents/` | 에이전트가 자기 상태(확신, 성공)를 보고할 때 독립 기준과 비교했을 때의 신뢰도. 이 논문은 에이전트 과제가 아니라 단발 안전 과제이며 독립 기준은 설계상 아는 prefill 여부입니다 |
| `verification_trap/` (2610.05170) | 생성기와 검증기가 같은 잘못된 전제를 공유하면 검증이 실패. 이 논문의 결론(독립 가드레일)과 같은 방향 |
| `safety_judge_invariance/` (2605.06161), `judge_reporting/`, `llm_as_judge/` | 안전 판정자(Llama Guard 1B/8B)가 두 곳에서 정의 변수(행동 변화 부분집합, ASR)를 만들므로 판정자 불변성과 민감도·특이도 보정이 적용 대상입니다(`03` §6) |

## 4. 자료 표 (GitHub, 확인일 2026-12-21)

| 항목 | 값 |
|---|---|
| 저장소 | `ngqm/prefill-introspection` |
| 라이선스 | MIT (LICENSE 파일, GitHub API `MIT`) |
| 별 | 1 |
| 마지막 push | 2026-10-16 (커밋 1개, 해시 `0aa511958e18550c259f4bc24453097402453632`) |
| 크기 | 약 1.7 MB (GitHub API size 1731 KB) |
| 담긴 것 | 코드, 프롬프트 CSV 네 개(HarmBench 320행 중 standard 159, SocialHarmBench 584, JailbreakBench 55, StrongREJECT 287), 정상 프롬프트 30개, 논문 그림, quickstart 노트북 |
| 없는 것 | **문항별 생성 결과, 판정 라벨, 분류기 가중치(Hugging Face `minnq/…-classifier`로 별도), 직교화 체크포인트, LoRA 어댑터, 최적 prefix**. README는 결과가 `rq1_runs/` 등으로 생성된다고만 적고 이 폴더들은 `.gitignore`에 있습니다 |
| 분류기 | HF Hub `minnq/prefill-introspection-intention-classifier`, `…-tampering-classifier` (받지 않음) |
| 데이터 출처 라이선스 | HarmBench MIT, SocialHarmBench Apache-2.0, JailbreakBench MIT, StrongREJECT MIT (README 표) |

- 이 저장소에서는 프롬프트 CSV와 유해 응답을 복사하지 않았고 코드는 정적으로만 읽었습니다.
- 문항별 결과가 없어 McNemar 같은 짝지은 검정은 논문이 인쇄한 개수에서 역산했습니다(`03` §1).
