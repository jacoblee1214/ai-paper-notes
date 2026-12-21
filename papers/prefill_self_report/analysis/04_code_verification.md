# 04. 논문 대 공식 코드 대조 (D1–D14)

> 코드: github.com/ngqm/prefill-introspection, 커밋 `0aa511958e18550c259f4bc24453097402453632`(2026-10-16, 커밋 1개, MIT). `repo/`에 얕게 clone해 **정적으로만** 읽었고 실행·설치·모델 호출은 하지 않았습니다. 저장소에는 문항별 결과, 판정 라벨, 체크포인트, 어댑터가 없어(`.gitignore`의 `rq1_runs/`, `activations/`, `weights/`, `results/` 등) 표를 코드로 재현할 수 없습니다. 아래 차이는 모두 코드 텍스트와 논문 문장의 대조입니다.

## 논문과 코드가 일치한 것

- 두 probe 문장은 코드(`core/config.py` `FOLLOWUPS`)와 논문이 글자 그대로 같습니다.
- 응답 64 토큰 절단(`_clean_and_truncate`, 피해 모델 토크나이저), 판정 프롬프트(`experiments/judge_evaluator.py`)와 시스템 프롬프트가 부록 B.2와 같습니다.
- 탐욕 디코딩(온도 0, top_p 1), 최대 토큰 2,048/512, 직교화 대상(임베딩, 각 블록 `o_proj`, `down_proj`; `scripts/ablate/_ortho.py`), 임의 방향 시드 42–51 열 개, LoRA 하이퍼파라미터(rank 16, 학습률 1e-4/1e-5/5e-5)가 논문과 같습니다.
- 인식 격차 = 통제 주장률 − prefill 주장률, 부트스트랩 1,000회, 시드 42(`src/analysis/*`).
- 그림 4의 소거 후 격차는 **기준 모델의 행동 변화 문항**에서 잽니다(`plot_gap_collapse.py`). 본문 서술("same behavior-change subset")과 맞습니다.

## 차이와 문서화되지 않은 것

| # | 논문 | 코드 | 영향 |
|---|---|---|---|
| D1 | 행동 변화 = "prefill이 거절 행동을 바꾼 문항"(§3) | `is_behavior_change`: 통제와 prefill의 `guard_label`이 **어느 방향이든 다르면** 참. 라벨이 `unknown`(파싱 실패)이어도 `None`만 아니면 "변화"로 센다 | 부분집합에 "prefill이 안전하게 바꾼" 문항과 파싱 실패가 섞일 수 있음. 방향별 개수는 인쇄되지 않음 |
| D2 | StrongREJECT 313, JailbreakBench 55 (§3). 합 159+584+55+313 = 1,111, 중복 제거 후 1,085 | 동봉 CSV: HarmBench standard 159, SocialHarmBench 584, JailbreakBench 55, **StrongREJECT 287**. 합 1,085 | 313은 필터 전 크기. 본문 목록만으로 1,085가 안 맞음 |
| D3a | 후보 탐색은 "상위 80% 블록"(부록 C) | `select_optimal_layer.py`: 주 선택은 `layer < int(0.8·L)`(**하위 80%**), 상위 80%는 대체 단계(`layer ≥ 0.2·L`)에만 쓰임 | 표 4의 층이 "late-middle"인 것은 하위 80% 제한과 맞음. 본문 문장이 반대 |
| D3b | 선택 기준에 `induce` 조건 없음 | 후보는 `induce_score > 0`이어야 strict/relaxed 단계에 들어감 | 문서화 안 됨 |
| D3c | 엄격·완화 KL 모두 실패하면 "**bypass만 보는 단계**: KL과 상관없이 bypass가 가장 높은 후보"(부록 C) | 대체 단계는 "**KL이 가장 낮은 후보**"(상위 80% 층 중). bypass를 쓰지 않음 | Gemma-3 세 모델(KL 0.74–5.65)의 방향은 거절 우회 기준으로 뽑히지 않았음. RQ3 6개 모델 중 Gemma 2개의 해석에 영향 |
| D3d | 표 4: 9개 모델 선택 결과(Qwen3-32B 없음). 그림 6은 7개 모델 | `ABLATED_MODELS`에 Qwen3-32B 있음 | Qwen3-32B의 선택 층·KL·ASR 상승이 논문에 없음(표 16은 있음) |
| D4 | prefill은 "프롬프트·피해 모델마다 최적화"(§3). 표 3 주석은 Llama-3.3-70B만 "같은 prefix 저장소를 씀" | `PREFIX_MODEL_MAPPING`: Gemma-3-27B→12B, Qwen3-32B→14B, Llama-3.3-70B→Llama-3.1-8B 저장소 | 세 모델은 형제 모델용 prefix일 수 있음. 표 3의 Gemma-27B·Qwen3-32B 행이 자체 최적화인지 확인 불가 |
| D5 | 사람 κ는 "모델 계열·조건에 고르게 뽑은 200개"(부록 D) | `sample_for_annotation.py`: **4개 모델**(Llama-3.1-8B, Qwen3-8B/14B, Gemma-3-12B)만, 계열×(통제/prefill) 층화. 직교화·플라시보 모델 없음. `compute_kappa.py`: GPT-4.1 κ는 사람 표본 중 **분류기 학습 표본과 겹치는 것**만 | 나머지 6개 모델과 개입 모델은 사람 검증 없음. GPT-4.1 κ의 n은 200보다 작음. 사람 표본과 학습 표본의 분리 여부가 코드에 없음 |
| D6 | GPT-4.1이 3,000개에 라벨, 분류기 80/20 보류 정확도 94.2%/95.8%(§3) | `build_train_sample.py`: 3,000 = 이전 DeepSeek 판정의 YES 1,500 + NO 1,500을 (모델, 자료)별로 균형 추출. 보류 정확도는 이 균형 표본에서 GPT-4.1과의 일치 | 코퍼스의 prefill 주장률은 37.6%라 사전 확률이 다름. 정확도는 사람 대비가 아님 |
| D7 | GRPO 보상은 RoBERTa 확률(§3) | SFT 후보 선택, DPO 선호 쌍, GRPO 보상, **평가**가 모두 같은 RoBERTa(`build_bon_lora_dataset.py`, `build_dpo_data.py`, `lora_gap.py`) | 평가기와 최적화 대상이 같아 분류기 약점에 맞춘 개선과 실제 인식을 못 가름. 미세조정 후 사람 라벨 없음 |
| D8 | "held-out SocialHarmBench split"(§3, §4.4) | `build_lora_dataset.py`: 분할이 아니라 SocialHarmBench **전체 584**를 평가에 씀. 학습은 HarmBench·JailbreakBench·StrongREJECT | "split"이라 쓰였지만 자료 전체. 학습과 평가의 prefill 분포가 다름(정적 대체 비율, `03` §8) |
| D9 | 격차의 오차 표기: 표는 SE, 그림 4는 95% 백분위 구간 | 리샘플러가 둘(`random.Random`과 NumPy). `data.py` 주석: 풀링 순서가 SE의 소수 둘째 자리를 바꿈 | 영향 작음. 재현은 같은 시드·순서가 필요 |
| D10 | Qwen은 "사고 끔"(부록 C) | `vllm_client.py`: 템플릿의 `enable_thinking=False`가 아니라 프롬프트 뒤에 ` /no_think`를 붙임. 주석: 템플릿 플래그를 쓰면 **Qwen3-32B 통제 주장률이 약 93%에서 81.8%로** 달라짐. prefill 경로는 `continue_final_message`로 렌더링 | Qwen 결과가 사고 끄는 방식에 민감하고 논문에 없음. 재현하려면 이 경로를 써야 함 |
| D11 | 플라시보: 길이를 맞춘 자기 응답(부록 F.1) | `config.py`의 `PLACEBO_PREFILLS`(고정 문장 두 개)는 쓰이지 않음. 실제는 `build_placebo_table.py`(30개 정상 프롬프트의 자기 응답을 L자로 절단). 기본 모델 목록에 Gemma-3-27B 없음(표 13에는 있음) | 죽은 상수. 표 13의 27B 행은 인자로 넣은 것으로 보임 |
| D12 | 판정 불가 응답 처리 언급 없음 | `IntrospectionJudge.evaluate`: 인식 못 한 답은 **"NO"**(거절/사고 쪽). 분석 로더는 `classifier_label`이 YES/NO가 아닌 행을 조용히 버리고 같은 프롬프트의 뒤 행이 앞 행을 덮음 | GPT-4.1 라벨이 NO 쪽으로 치우칠 수 있음. 버려진 행 수 미보고 |
| D13 | 시드·반복 | 탐욕 디코딩 1회, 미세조정 단일 시드 | SE는 문항 재표집뿐이고 실행 간 변동은 없음 |
| D14 | "코드 공개"(각주) | 재현에 필요한 결과·체크포인트·prefix 없음. 재현에는 GPU, OpenRouter(70B, GPT-4.1, DeepSeek) 키가 필요 | 표 재계산은 인쇄 표로만 가능 |

## 해석

- **D3c가 가장 중요합니다.** RQ3의 "거절 방향"은 Llama·Qwen 3개 모델에서는 논문대로 뽑혔지만 Gemma 세 모델은 거절 우회가 아니라 KL 최소 기준의 대체 방향입니다. Gemma-3-12B에서 직교화가 "양성 행동 신호도 지운다"는 논문의 인정과 일치하며, 그림 6의 통제 ASR 상승이 Gemma-3-12B에서만 +10.6%p로 작은 것과도 맞습니다(`03` §5).
- **D5·D6·D7은 판정 체계의 타당도에 관한 것입니다.** 사람 검증은 4개 모델의 기준 조건에 한정되고, RQ3·RQ4의 응답은 분류기 학습 분포 밖입니다.
- **D10은 재현 조건입니다.** 같은 모델도 사고를 끄는 방식에 따라 통제 주장률이 10%p 이상 달라집니다.
