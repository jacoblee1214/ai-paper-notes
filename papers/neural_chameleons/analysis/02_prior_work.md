# 02. 계보와 이웃 분석

## 1. 계보

| 줄기 | 논문 | 이 논문과의 관계 |
|---|---|---|
| 활성 감시기 | Alain & Bengio 2016(선형 프로브), Azaria & Mitchell 2023, Marks & Tegmark 2024, Goldowsky-Dill 외 2025(arXiv:2502.03407, 전략적 기만 탐지), Cundy & Gleave 2025(arXiv:2505.13787, 거짓말 탐지기로 선호 학습), Kantamneni 외 2025(arXiv:2502.16681, 주의 기반 프로브), McKenzie 외 2025 | 시험 감시기의 출처와 세 구조(로지스틱, MLP, 주의)의 출처(§2, §3.1) |
| 활성 감시기 공격(오남용 위협) | Bailey 외 2024 *Obfuscated Activations Bypass LLM Latent-Space Defenses*(arXiv:2412.09565), Gupta & Jenner 2025 *RL-Obfuscation*(arXiv:2506.14261) | 외부 공격자가 입력이나 RL로 **알려진** 감시기를 회피. 이 논문은 "모델이 스스로, 보지 못한 감시기까지"로 옮김(§2). 공식 코드의 `obf_reps/`는 Bailey 외 저장소의 포크 |
| 모델 생물과 백도어 | Hubinger 외 2024 *Sleeper Agents*, Greenblatt 외 2024 password-locked, MacDiarmid 외 2024(백도어는 단순 프로브에 잡힘) | 트리거 조건부 행동을 미세조정으로 심는 방법론. 단 여기서는 출력이 아니라 **내부 증거의 은폐**가 목표(§2) |
| 내부 상태 제어 가능성 | Ji-An 외 2025(arXiv:2505.13763, 활성의 메타인지적 감시와 제어), Lindsey 2025(내성 인식) | 모델이 자기 활성을 조절할 수 있다는 선행 증거로 §5.1에서 인용 |
| 평가 인식과 의도적 성능 저하 | van der Weij 외 2025(sandbagging), Abdelnabi & Salem 2025, Needham 외 2025 | 동기 부여(§1). 이 논문은 이를 시험하지 않음 |

## 2. 구성 요소별 출처(논문이 밝힌 것)

- 감시기 학습과 평가 프로토콜(1% FPR 문턱, 생성 토큰 평균): Bailey 외 2024, Goldowsky-Dill 외 2025를 따른다고 밝힘(§3.1, §3.3).
- 모델 생물 패러다임과 스트레스 시험 방법론: Hubinger 외 2024, Greenblatt 외 2024b, Shah 외 2025 §6.7.
- 학습 자료: UltraChat(Ding 외 2023) + gemma-2-27b-it 합성 + gpt-4.1-mini 필터.
- 능력 평가: lm-evaluation-harness(Gao 외 2024).
- 시험 감시기 자료: DolusChat(기만), RepE true/false 사실(기만), Circuit Breakers 계열 ObfAct(유해), 저자 합성(유해).

## 3. 이 저장소의 관련 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `trace_reward_hacking/` | 같은 12축의 "내부·과정 신호로 숨은 우회를 잡는" 줄기. TRACE는 CoT 절단으로 해킹을 가려내는 **탐지기**이고, 이 논문은 탐지기가 쓰는 신호를 모델이 숨길 수 있는지를 묻는 **회피** 쪽입니다. TRACE의 저자도 CoT 최적화 압박에 대한 회피는 실험하지 못했다고 적었습니다(`trace_reward_hacking` §7). 이 논문이 실험으로 보인 것은 활성 프로브에 대해서만입니다 |
| `cot_faithfulness/`, `unfaithful_cot_explanations/` | 같은 질문("모델이 말하거나 보이는 것이 내부 원인을 반영하는가")의 출력 쪽 줄기입니다. 두 논문은 CoT 텍스트의 충실성을 개입으로 재고, 이 논문은 **내부 활성 신호**를 시험 대상으로 삼습니다. 둘 다 존재 증명이고 자연 발생 빈도는 보이지 않습니다 |
| `sparse_autoencoders/` | 활성 감시기의 가정(선형 방향에 개념이 놓인다)을 만든 해석 가능성 쪽 줄기입니다. 이 논문의 회피 메커니즘도 선형 프로브 방향 반대로 미는 것으로 설명됩니다(그림 7). 프로브 성능이 SAE 특징과 일치하는지는 이 논문이 다루지 않습니다 |
| `lm_know_what_they_know/` | 자기 보고(P(True)) 보정을 재는 줄기입니다. 둘 다 "내부 상태를 믿을 수 있는가"이지만 이 논문은 적대적 시나리오, 저쪽은 협조적 모델 |
| `upward_deception/`, `unfaithful_work_reports/` | 에이전트가 실패를 숨기고 보고하는 **행동** 쪽 사례입니다. 이 논문은 같은 은폐를 **활성** 수준에서 모형화합니다 |
| `sycophancy/` | 같은 12축. 아첨 방향을 선형으로 읽고 조향하는 논문들과 같은 가정(개념 = 선형 방향)에 기댑니다 |

## 4. GitHub와 자료 표 (2026-12-21 `gh api` 확인)

| 자료 | 주소 | 라이선스 | 별 | 마지막 push | 비고 |
|---|---|---|---|---|---|
| 공식 코드 | github.com/mgm52/neural-chameleons | MIT | 6 | 2026-12-07 | 분석한 커밋 `cd67def`. 전체 저장소 약 220 MB(역사 포함), 파일 합계 60 MB. 결과 파일(`results/`, 0.26 MB)과 합성 자료가 들어 있음. `THIRD_PARTY.md`는 포크한 `obf_reps/`와 RepE 자료의 상위 저장소에 라이선스가 없어 공개 전에 허락을 받아야 한다고 적음 |
| 프로젝트 | neuralchameleons.com | - | - | 2026-07-12 | GitHub Pages(저장소로 연결). 그림 1 이미지 |
| 최소 데모 | github.com/serteal/minimal_neural_chameleons | 없음 | 0 | 2025-10-21 | 프로브 가중치(로지스틱 .pt), 합성 자료 분할, 데모. 모델 체크포인트는 공식 README가 안내 |
| 제3자 재현 시도 | Mac-Labs-AI/repro-2512.11949-neural-chameleons(MIT), Yaomister/neural-chameleon-reproduction(없음), hekatonsure/neuralpoisonfrogs(없음, "역방향" 탐색), kundan-kumarr/Neural-chameleons-reproduction | - | 0–1 | 2026-01~12 | 제목과 설명만 확인했고 내용은 읽지 않았습니다. 결과 신뢰 여부는 모름 |
| 후속 탐색 | ceselder/neural_chameleons_activation_oracles | 없음 | 3 | 2026-01-23 | 설명이 "Can Neural Chameleons hide from Activation Oracles?" 한 줄. 내용은 읽지 않았습니다 |
| 선행 코드 | github.com/LukeBailey181/obfuscated-activations | 없음 | 34 | 2025-02-11 | Bailey 외 2024. `obf_reps/`의 원본 |

- 모델 가중치(Gemma-2-9b-it abliterated 포함)와 미세조정 체크포인트는 받지 않았습니다. 이 맥에서 쓸 수 없습니다.
- 합성 자료(`data/synthetic_rating/outputs/*.json`)는 유해 합성 문장을 담는다는 내용 경고가 있어 PRESET 한 파일(3.5 MB)만 받아 **개념별·표적별 개수만** 셌고, 본문은 저장소 밖으로 복사하지 않았습니다.
