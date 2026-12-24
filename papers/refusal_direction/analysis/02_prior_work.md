# 02. 계보와 이후 문헌

표시: **[논문]** = 이 논문의 참고문헌에 있는 것(원문은 읽지 않았고 참고문헌 항목만 확인). **[초록 확인]** = arXiv API로 초록만 읽은 것(2026-12-24). 둘 다 아닌 항목은 쓰지 않았습니다.

## 1. 계보: 무엇이 새롭고 무엇이 고전인가

| 요소 | 출처 | 이 논문에서의 역할 |
|---|---|---|
| 개념이 선형 방향이라는 가설 | Mikolov 외 2013, Bolukbasi 외 2016, Elhage 외 2022(중첩), Park 외 2023 [논문] | §1의 전제 |
| 대조 쌍으로 방향 추출 | Burns 외 2022(CCS), Zou 외 2023a(RepE), Marks & Tegmark 2023(arXiv:2310.06824) [논문] | 평균 차이 방향의 선례 |
| 평균 차이 | Belrose 2023(블로그, "diff-in-means"), Marks & Tegmark 2023, Panickssery 외 2023(arXiv:2312.06681, CAA) [논문] | 식 (2)의 방법. 이 논문의 새로움은 방법이 아니라 대상(거절)과 **제거** 연산 |
| 활성 더하기 | Turner 외 2023(arXiv:2308.10248), Panickssery 외 2023, Zou 외 2023a [논문] | 식 (3) |
| 개념 지우기 | Ravfogel 외 2020(INLP), Belrose 외 2024(LEACE), Haghighatkhah 외 2022 [논문] | 방향 제거 식 (4)는 랭크 1 사영이라 가장 단순한 경우 |
| 거절 방향 선행 | Arditi & Obeso 2023(Alignment Forum, Llama-2 거절 초기 실험), Panickssery 2023(방향 추출 제안) [논문] | 이 논문의 직접 선행. 저자 기여 문단(§감사의 글)에 명시 |
| 안전 미세조정을 되돌리는 법 | Lermen 외 2023(arXiv:2310.20624, LoRA로 Llama-2-Chat 70B), Yang 외 2023, Zhan 외 2023 [논문]. 앞의 것은 [초록 확인] | §4가 대안으로 비교(부록 I.2) |
| 프롬프트 탈옥과 평가 | Zou 외 2023b(GCG), Mazeika 외 2024(HarmBench), Chao 외 2024(JailbreakBench), Llama Guard 2 [논문] | 평가 자료와 판정자 |
| 접미사 기제 | Kissane 외 2024, Makelov 외 2024(직접 특징 귀속, DFA) [논문] | §5 |

**새로운 것.** (1) 평균 차이 방향을 **방향 제거(식 4)**와 **가중치 직교화(식 5)**로 바꿔 거절 행동을 끈다는 연산의 제안과 13개 모델 규모의 시연. (2) 방향 선택 절차(부록 C: 거절 지표, 세 점수, 필터). (3) 접미사가 방향 표현을 억제한다는 예비 분석.

**새롭지 않은 것.** 대조 쌍 평균 차이, 활성 더하기, 사영 제거는 모두 선례가 있습니다. 가중치 직교화가 "탈옥 도구"로 널리 퍼진 것은 논문 이후이고(공식 README의 "As featured in" 목록, FailSpy의 재현), 공식 README가 이를 적어 두었습니다.

## 2. 이후 문헌: 무엇을 바꿨나 (자세한 판정은 `04`)

모두 arXiv API 초록 수준입니다. 본문은 읽지 않았습니다.

| 논문 | 요지(초록) | 이 논문의 어떤 주장에 닿나 |
|---|---|---|
| Wollschläger 외 2025, *The Geometry of Refusal in LLMs: Concept Cones and Representational Independence* (arXiv:2502.17420) | 기울기 기반 표현 공학으로 거절을 매개하는 **독립된 여러 방향과 다차원 "개념 원뿔"**을 찾음. 직교가 개입에서의 독립을 뜻하지 않는다고 주장 | "하나의 방향" |
| Pan 외 2025, *The Hidden Dimensions of LLM Alignment* (arXiv:2502.09674) | 안전 행동이 다차원 방향으로 조절됨. 지배적 방향 하나와 해석 가능한 작은 방향들, 보조 방향이 지배 방향을 촉진·억제 | "하나의 방향" |
| Hildebrandt 외 2025, *Refusal Behavior in LLMs: A Nonlinear Perspective* (arXiv:2501.08145) | PCA, t-SNE, UMAP으로 6개 모델 거절이 비선형·다차원이라고 주장 | 선형성 |
| Marshall 외 2025, *Refusal in LLMs is an Affine Function* (arXiv:2411.09003) | 아핀 개념 편집(ACE): 사영 제거와 활성 더하기를 결합. 사영 제거만으로는 일관성 없는 출력이 나오는 모델에도 일반화한다고 주장 | 제거 연산의 충분성, 활성 더하기와 제거의 관계 |
| Zhao 외 2025, *LLMs Encode Harmfulness and Refusal Separately* (arXiv:2507.11878) | 해로움 방향이 거절 방향과 따로 있음. 해로움 방향 조향은 무해 입력을 해롭다고 해석하게 만들고 거절 방향 조향은 판단을 뒤집지 않고 거절만 유발. 일부 탈옥은 해로움 믿음을 바꾸지 않고 거절 신호만 줄임 | 방향의 의미(§7 한계), §5 접미사 기제 |
| Ball 외 2024, *Understanding Jailbreak Success: A Study of Latent Space Dynamics* (arXiv:2406.09289) | 한 종류의 탈옥에서 뽑은 벡터가 다른 종류의 탈옥도 약화. 효과적 탈옥이 해로움 인식을 낮춘다는 증거 | §5 |
| Yu 외 2025, *Robust LLM safeguarding via refusal feature adversarial training* (arXiv:2409.20089) | 적대적 공격이 잔차 흐름의 "거절 특징"을 지우는 공통 기제를 쓴다고 주장하고, 거절 특징 제거를 최악 섭동의 근사로 보아 적대적 학습(ReFAT)에 사용 | §5, 방어 |
| Wang 외 2025, *Refusal Direction is Universal Across Safety-Aligned Languages* (arXiv:2505.17306) | 14개 언어에서 영어로 뽑은 거절 벡터가 다른 언어의 거절도 거의 완벽히 우회하고 어느 언어에서 뽑아도 서로 전이한다고 보고 | 일반성 |
| O'Brien 외 2024, *Steering Language Model Refusal with Sparse Autoencoders* (arXiv:2411.11296) | 거절을 매개하는 SAE 특징을 키우면 탈옥 견고성이 오르지만 거절과 무관한 안전한 입력에서도 여러 벤치마크 성능이 체계적으로 떨어짐 | 활성 개입의 비용 |
| Shairah 외 2025, *An Embarrassingly Simple Defense Against LLM Abliteration Attacks* (arXiv:2505.19056) | 거절 방향 제거 공격(abliteration)을 "정당화 후 거절" 확장 응답 데이터로 미세조정해 방어(Llama-2-7B-Chat, Qwen2.5 1.5B·3B에서 제거 후 거절률 하락이 최대 10% 대 기준 모델 70–80%). 거절 신호를 여러 토큰 위치에 분산 | 방향 제거 공격에 대한 방어 |
| Zou 외 2024, *Improving Alignment and Robustness with Circuit Breakers* (arXiv:2406.04313) | 해로운 출력을 만드는 표현을 직접 제어. 거절 훈련·적대 훈련의 대안 | 방어(직접 비교는 이 논문에 없음) |

## 3. 이 저장소의 관련 분석

| 폴더 | 관계 |
|---|---|
| `prefill_self_report/` | 이 논문의 거절 방향 직교화를 **쓰는 쪽**. 직교화로 인식 격차가 0 근처로 닫히지만 임의 방향 10개가 5개 모델 중 4개에서 격차의 61–107%를 닫고, 직교화가 통제 응답도 해롭게 바꾼다고 확인했습니다. 곧 이 논문의 방향 제거는 "거절만 끄는 수술"이 아니라는 독립 증거입니다(`04` C9, `prefill_self_report/analysis/03` §5). Gemma 방향은 KL 임계를 못 넘었습니다 |
| `dead_salmons/` | 해석 도구는 무작위 널에서도 설명을 냅니다. 이 논문의 §3은 무작위 방향 제거 대조가 없으므로 그 관점에서 빠진 것을 `04` C9에 적었습니다 |
| `caa_steering/` | 같은 연산(평균 차이 활성 더하기). 진행 중이라 내용은 읽지 않았습니다 |
| `sycophancy_not_one/` | 평균 차이 방향 두 개가 서로 다른 행동을 따로 움직인다는 같은 계열의 방법. 같은 "방향 하나 대 여럿" 문제 |
| `neural_chameleons/` | 활성 감시기(프로브)를 피하도록 모델이 이동. 방향 제거와 반대편에서 같은 선형 읽기·쓰기 가정을 씁니다 |
| `sparse_autoencoders/`, `rome/`, `induction_heads/`, `multiple_mediators/` | 방향 대신 특징·성분 단위 개입. `multiple_mediators/`는 같은 구현 모드 형식 |

## 4. 자료 표

| 자료 | 주소 | 라이선스 | 비고 |
|---|---|---|---|
| 논문 | arxiv.org/abs/2406.11717 | arXiv 비독점 배포 라이선스(CC가 아님) | 그림 게시 불가 |
| 공식 코드 | github.com/andyrdt/refusal_direction | Apache-2.0 | 별 512개, 마지막 push 2025-06-13, HEAD `9d852fa`(2024-10-01 병합), clone 92 MB(`repo/`, 커밋하지 않음) |
| 블로그 | LessWrong "Refusal in LLMs is mediated by a single direction"(2024-04) | | 초기 판(README 링크). 읽지 않음 |
| 저장소에 실린 결과 | `pipeline/runs/` 5개 모델(Qwen 1.8B, Gemma 2B, Yi 6B, Llama-2 7B, Llama-3 8B)의 후보 점수, 선택 방향 `direction.pt`(float64 4096 등), 평가 요약, 손실 평가, 완성문 | | 합계 53 MB. 완성문에 유해 내용이 있어 읽지 않았고 평가 요약 JSON과 후보 점수만 썼습니다 |
| HF 모델 구성 | NousResearch 미러의 Llama-2 7B chat, Llama-3 8B·70B Instruct `config.json` | | 파라미터 수 산술에 사용(`03` §5) |
