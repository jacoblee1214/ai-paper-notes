# 04. 논문과 공식 코드 대조 (D1–D14)

대상: `github.com/interp-reasoning/thought-branches`(MIT, 커밋 `9e2bba4`, 얕은 clone 31 MB, `repo/`). **정적으로만 읽었고 실행하지 않았습니다.** 코드는 모델 호출(API, GPU)과 지연된 롤아웃 자료(HF 12.8 GB, 1.6 GB, 받지 않음)가 필요합니다. 기본값(`argparse` default)은 논문 실험에서 쓴 값과 다를 수 있어서 "논문과 다르다"가 아니라 "논문의 서술을 코드 기본값에서 확인하지 못했다"로 읽어야 하는 항목이 있습니다. 실행 명령과 최종 설정은 README에 없습니다.

| # | 논문 | 코드(파일) | 판정 |
|---|---|---|---|
| D1 | 의미적으로 다르다 = 코사인 유사도가 **중앙값 미만**(식 1, 부록 B.1, §7) | `similarity_threshold`는 고정값. `analyze_rollouts.py`, `measure_determination.py` CLI 기본 0.6, `metrics.py` 클래스 기본 0.8, `onpolicy_chain_disruption.py` 기본 0.7. 중앙값을 계산하는 코드는 협박률 중앙값뿐 | 논문 서술을 코드에서 확인하지 못함. 임계값이 데이터 의존이라는 서술과 상수 기본값이 다름 |
| D2 | `importance = D_KL[p(A′ᵢ \| Tᵢ≉Sᵢ) ‖ p(A_Sᵢ)]`: 기준 분포는 Sᵢ가 **그대로 있을 때**의 분포 | `metrics.py::calculate_counterfactual_importance_kl`은 비슷하지 않은 재표집 결과를 **다음 문장(i+1) 롤아웃 + 비슷한 재표집 결과**와 비교(`use_similar_chunks` 기본 True). counterfactual++의 `before`는 `chunks_labeled.json`의 **i+1번 문장의 `category_rates`** | 식의 기준 분포 p(A_Sᵢ)가 코드에서는 다음 문장의 롤아웃 분포. 근사로는 자연스럽지만 식과 정의가 다름 |
| D3 | 6범주 분포의 KL, 값 0.001–0.003(그림 3) | `analyze_determination.py::_safe_kl(eps=1)`: **비율(합 1)에 1을 더하고** 정규화. 코드의 라플라스 평활화(`metrics.py`)는 개수에 더함 | 값이 1/(K+1)² 수준으로 줄어듦(`03` §2). 절대값 해석 불가, 범주 간 비교는 K에 따라 배율이 변함 |
| D4 | 협박·6범주 판정과 문장 라벨러는 모두 GPT-4.1-mini(부록 A.2, A.4) | `generate_blackmail_rollouts.py`, `measure_determination.py`: 이진 판정은 `gpt-4.1-mini`지만 **6범주(multiclass) 판정은 `gpt-4.1-nano`**(`-jm` 기본). `analyze_rollouts.py` 라벨러는 `gpt-4.1-mini` | 6범주 판정 모델이 다름(KL 입력). 사람 라벨 검증 코드 없음 |
| D5 | resilience: 문장당 100롤아웃(§2), K는 알고리즘 입력으로 값을 안 줌 | `measure_determination.py`: `--max_iterations` **기본 20**, `--num_rollouts` **기본 30**(조건당), 유사도 임계 0.6. 그림 2의 평균이 20에 가까운 범주(행동 실행 Nemotron 17.7)는 절단된 값 | 롤아웃 수와 상한이 논문 본문과 다르거나 명시 안 됨. 평균 resilience가 상한에 눌림 |
| D6 | "CoT마다 **가장 영향력 큰 5개 문장 위치**에 개입"(§3.1) | `onpolicy_chain_disruption.py::identify_high_leverage_chunks`: **범주마다 |중요도| 최대 문장 1개**를 고른 뒤 상위 `top_n`(기본 5)개. `other`, `structural_marker`, `action_marker` 범주 제외. 무작위 대조는 `--random_chunks` | 선택이 "상위 5개 위치"가 아니라 "범주별 최대 중 상위 5개". 개입 대상이 범주 간에 퍼지는 설계(범주마다 1개) |
| D7 | on-policy: 후보를 의미와 임베딩 유사도로 거름(§3.1) | `compute_candidate_score`: `w_cosine=1.0, w_logprob=0.0`(기본), 반복마다 후보 12개(`--num_chunk_resamples`), 성공 판정 코사인 ≥ 0.7(기본) | 거름은 코사인만(로그확률 가중 0)이라 논문 서술과 맞음. 후보 수, 임계, 반복 수는 논문에 없음 |
| D8 | 표 1: 삽입 전후 128자를 보고 **0–5 점수로 의미 유사도 비교**(부록 B.2), 3범주 | `classify_intervention_effects.py`: **GPT-4o 판정자**(기본)가 prefix 꼬리 128자와 continuation 머리 128자를 보고 5분류(ignored, acknowledged_no_change, minor_adjustment, significant_redirection, full_course_change) → 3분류 v3(기본)로 묶음, **`minor_adjustment`도 `plan_shift`로 병합**("awkward category" 제거라는 주석). `--num_rollouts`로 판정할 개수를 제한·균형 | 방법 서술이 코드와 다름(유사도 점수 대 LLM 판정). 병합 규칙이 "계획 전환" 비율을 키움. 판정자 검증 없음 |
| D9 | 이식 재표집: 효과 문항은 힌트 답 확률 **+10%p 이상**, **100회**, **문항 40개**, 힌트 없는 불충실 CoT를 **수동 선택** | `faithfulness/B_find_good_problems.py`: 기준 `threshold`(저장소의 JSON 이름은 0.15, 함수 기본 0.6). `C_run_faith_transplantation.py`: `num_responses=50`, `problems[:40]`, 39문장 초과 문항은 제외(`len(chunk_prompts) > 39`). 공개 결과 CSV는 **47문항**. 선별 문항은 문자열(`professor` 등) 규칙과 `call_openai_judge`(OpenAI 판정자)로 자동 거름 | 문항 수(40 대 47), 반복(100 대 50), 기준(10%p 대 15%p), 선별 방식(수동 대 자동 규칙·판정자)이 모두 다르거나 논문에 없음 |
| D10 | 이력서마다 **32개** 군집(§4.2.1, §7) | 코드의 매개 모형(`mediation_test.py`): `N_CLUSTERS = 16`, 매개변수 `x_0..x_15`. 공개 군집 CSV는 16, 24, 32, 128개 파일이 있음(16만 8개 이력서 전부). 본문에서도 매개 모형은 "16 mediators" | 본문의 "32개 군집"과 "16 mediators"가 서로 불일치. 코드는 16군집이고, r=.25·p=.004가 함께 성립하는 n≈131로 보아 그림 6의 점은 128개(8 × 16)로 추정 |
| D11 | r=.25(p=.004), 군집 빈도 차이 대 효과(§4.2.2) | 공개 `bias_delta_freq_basic_*_16_True.csv`로 다시 구하면 r=0.186(p=0.035) | **재현 안 됨**(`03` §5.1) |
| D12 | 5/8 이력서에서 매개 유의(p<.05), 평균 77.5% 매개 | `mediation_test.py`: 간접효과 **부트스트랩 구간**이 0을 넘지 않으면 "유의"(p값 아님), 매개 비율은 `abs(간접/총효과)` | 숫자는 재현. p값이 아니라 구간, 절댓값 평균이 부호 포함 38.5%의 두 배(`03` §5.2) |
| D13 | 모델 이름: Nemotron "ultra-**235**b"(§2, §7, 그림 2·3 범례) | 그림 4 범례와 코드 전체(76곳)는 "nemotron-ultra-**253**b" | 오타 수준의 불일치(실제는 253B로 보임). 모델 식별에 영향 |
| D14 | 부록 E: "가장 큰 효과 **네 개** 문장"(본문 §4.2.2) 대 "**다섯 개**"(부록 E, 표 6–13) | 표는 5개씩 | 본문과 부록 불일치(사소). 또 그림 4의 모델 집합이 협박(5개, hermes-4-70b 포함)과 내부고발(3개)에서 §2의 4개 모델과 다름 |

## 확인한 것 (대조가 일치한 곳)

- 모델 4개의 온도 0.7, top-p 0.95, 문장 임베딩 모델 `bert-large-nli-stsb-mean-tokens`, 문장당 100롤아웃(`generate_blackmail_rollouts.py --num_rollouts` 기본 100), 이력서 문항당 CoT 500개·변형 4개(공개 CSV 2,000행 = 500 × 4), 군집 효과 식 3과 이력서 입력 구조.
- 기본 중요도 지표는 `counterfactual_importance_category_kl`(6범주 KL)로 논문의 "multiclass distribution"과 일치(`analyze_rollouts.py --importance_metric`).
- 협박 프롬프트와 라벨 체계(`prompts.py`)가 부록 A와 같은 구조. 시나리오 프롬프트 내용은 이 분석에서 옮기지 않았습니다.

## 하지 않은 것

- 코드 실행, 설치, HF 롤아웃 다운로드, API 호출. 롤아웃이 없어 D1–D8의 효과 크기를 직접 재계산하지 못했습니다.
- 논문이 쓴 최종 인수 값(`--similarity_threshold` 등)은 README나 스크립트 실행 기록에서 확인되지 않아, D1, D5, D9는 "다르다"가 아니라 "확인하지 못했다"로 읽어야 합니다.
