# 04. 논문 대 공개 코드 정적 대조

대상: `github.com/zxzadm/Fission-GRPO`, 커밋 `ebcf553`(2026-10-19, 마지막 push), `repo/`에 얕게 clone(57 MB, 원격 크기 약 12 MB). **코드를 실행하지 않았고** 설치도 하지 않았습니다. 읽은 파일: `README.md`, `verl_fission_exp/scripts/train.sh`, `scripts/feedback.py`, `verl/trainer/ppo/ray_trainer.py`(교정 스트림), `verl/utils/reward_score/multi_turn_reward_v2_dynamic_v3.py`, `data/multi_turn_data_630_train.parquet`, `bfcl_v4_benchmark/`, `tau2-bench-main/`의 데이터 폴더. 저장소의 `verl_fission_exp`는 수정된 verl(Apache-2.0), `bfcl_v4_benchmark`는 BFCL 평가 코드, `tau2-bench-main`은 τ² 평가 코드(MIT)입니다. **오류 시뮬레이터 가중치, 체크포인트, 평가 로그·결과 파일, 기준선(DAPO, Dr.GRPO, AWPO) 학습 설정, TAU1 평가 코드는 없습니다**(README가 일부를 직접 밝힘).

README는 스스로 "reference workflow, not a one-command reproduction of every paper result"라고 쓰고 세 가지 불일치(기본 보상 파일 경로 부재, 임계값 0.6 대 논문 1, 시뮬레이터 모델)를 경고합니다. 아래는 그 밖의 것까지 포함한 차이입니다.

| # | 논문 | 코드 | 영향 |
|---|---|---|---|
| D1 | 식 3: R_corr = α·I(N = N*) + (1−α)·mean F1, α = 0.5, F1은 **토큰 겹침**(§3.2). 형식 R_fmt 가중 3→2, 정확성 가중 2→3, 길이 R_len, R ∈ [0, 2] | `multi_turn_reward_v2_dynamic_v3.py`: 호출 이름의 다중집합 일치 점수 + 정답 도구마다 (인자 키 집합 일치 점수 + 2×F1), F1은 **인자 값의 정확 일치**(`pd_params[k] == v`)로 계산, 합을 `1 + 3·|정답 도구|`로 나눔. α가 없음. 가중 일정은 100 스텝에 걸친 선형(`MAX_DYNAMIC_STEP = 100`, 코드 주석에는 "3 * 337"). 총 보상 = (형식 + 정확 + 길이)/3은 일치 | 부분 점수의 모양이 다름: 값이 정확히 같지 않으면 F1 항이 0이라 키 집합 일치 점수만 남고 토큰 겹침 부분 점수가 없음. 논문이 설명하는 보상이 아님 |
| D2 | 식 1·6: 목적에 β·D_KL 항 | `train.sh`: `use_kl_loss=False`, `kl_loss_coef=0.0`, `algorithm.kl_ctrl.kl_coef=0.0` | KL 없는 학습. 식과 다름 |
| D3 | 오류 임계값 δ_corr = 1(식 4, §4.1). R_corr ∈ [0, 1]이므로 "완벽하지 않으면 모두 오류" | 런처 기본 `corr_acc_threshold=0.6`이고 비교 대상은 `external_acc`, 없으면 `acc_score`(최대 2–3으로 스케일됨). 형식 오류는 무조건 수집 | 교정 대상이 훨씬 적음(최대 점수의 20–30% 미만만 오류). README가 경고. 논문 설정이 어느 쪽인지 코드로는 확정 불가 |
| D4 | 시뮬레이터 = SFT한 Qwen3-32B(약 2K 학습 표본, 교사 Claude Sonnet 4)(§3.3.2). 프롬프트는 부록 A(그림 6) | 가중치 미공개. 코드는 고정 문장(`error: you made a mistake. please try again.`) 또는 OpenAI 호환 API 모델(런처가 `XHS_MAAS_MODEL=gpt-4.1`로 고정). **`feedback.py`의 프롬프트는 BFCL 환경 8개 백엔드(파일 시스템, 거래, 차량, 여행, Twitter, 메시지, 티켓, 수학)의 실제 런타임 오류 문구를 나열하고 "EXACT PATTERN MATCHING: 아래 문서화된 문구만 쓰라"고 지시함**. 논문의 부록 A 프롬프트는 `<<ERROR_EXAMPLES_SNIPPET>>` 자리표시자로 예시를 생략 | 공개 코드의 피드백 어휘가 평가 벤치마크의 오류 문구 그 자체. 프롬프트가 나열한 문구 72개 중 55개(엄격한 정규식)–58개(느슨한 기준)가 BFCL 백엔드 소스의 오류 문자열과 일치(`prompt_audit.py`, 느슨한 기준 백엔드별 거래 9/9, 차량 10/10, 여행 11/11, 파일 시스템 10/11, 수학 6/8, 티켓 4/6, 메시지 6/12, Twitter 2/5. 일치하지 않는 문구는 BFCL 소스에 없는 것으로 보임). SFT 시뮬레이터의 교사 프롬프트가 같았는지는 알 수 없으나, 같다면 BFCL 오류 문구가 학습 신호에 들어가 BFCL 평가가 학습 분포에 가까워짐(`03` §7). 부록 A와 다름 |
| D5 | 오류를 "맥락에 붙임"(§3.3.2). 그림 1a는 도구 출력 `TOOL_OUTPUT` 모양 | 교정 표본은 `[..., {"role": "assistant", "content": wrong_answer}, {"role": "user", "content": simulated_error_msg}]`로 **사용자 역할**의 `ERROR: ...` 문장을 붙임. 시뮬레이터 프롬프트는 도구 응답 형식(`{"role": "tool", ...}`)을 설명하면서 실제 주입은 user 메시지 | 학습의 피드백 채널(user)과 BFCL·TAU의 평가 채널(tool 결과)이 다름 |
| D6 | §4.6: 총 표준 갱신 234 고정에서 N만 변화. 표 4: N = 3은 432 갱신, N = 6은 312 갱신(G′ = G) | 런처: 에폭 5, 배치 8, 630개(에폭당 약 79 스텝, 약 394 스텝), N 기본값 4(`corr_min_interval_steps`), 교정 배치 8개 × `rollout.n = 8`. 교정 갱신은 N 스텝에 최대 한 번이고 `clear_buffer_after_step=True`(트리거 후 남은 표본 삭제), `max_age_steps` 기본 0(신선도 필터 없음) | 표 4의 총 갱신 수 432·312를 N에서 유도할 수 없음(`03` §5). 표 1 Fission의 N이 3인지 4인지 알 수 없음. 트리거 뒤 삭제와 `max_age_steps`는 논문에 서술 없음 |
| D7 | 그림 2와 알고리즘 설명: "Recursive Fission Loop (Optional, if new errors)" | 알고리즘 1에도, 트레이너 코드에도 재귀 단계(교정 롤아웃의 실패를 다시 분열)가 없음(소스에서 "recurs" 검색 결과 없음) | 그림에만 있는 선택 단계. 실험에서 쓰였다면 코드가 다름 |
| D8 | 알고리즘 1: R_thresh = 1.0, 교정 맥락 구성 후 (x, τ_err) 해시로 중복 제거 | 중복 제거 키는 `(data_source, raw_prompt, tool_calls, gt_tools, error_type)`의 JSON 직렬화(기본 `dedup_enable=True`). 형식 오류와 의미 오류를 구분해 수집, 형식 오류는 조건 없이 수집하고 시뮬레이터를 호출하지 않음 | 논문의 "형식 오류는 결정적 메시지"와 일치(`format not right: ...`). 중복 키가 논문 서술보다 넓음 |
| D9 | §4.4: 통제는 Fission-Static(고정 일반 오류 문장, 실패 호출 포함 맥락에서 재표집)뿐 | `_collect_corrections_from_batch`에 주석: "교정 표본을 만들지 않고 오류 표본을 그대로 재학습하여 단지 훈련 스텝이 늘어서 성능이 올랐다는 의문을 상쇄한다"(`new_messages = base_msgs` 줄이 주석 처리) | 저자가 "실패한 질의를 그대로 다시 학습하는" 통제를 구상했지만 결과가 논문에 없음. 이 통제가 이득의 몫을 가를 핵심 기준선 |
| D10 | 학습 데이터 630개(§4.1) | `multi_turn_data_630_train.parquet` 630행이 일치. `data_source = "mts_data_sync_1127_10api"`("10api"), 시스템 프롬프트(도구 라이브러리)는 11종, 런처의 실험 이름은 `..._data_1325sample_...`. 별도 4,000개 파일(`single2000_multi_turn2000`)이 있고 논문에 없음 | 630개는 일치. 11개 도메인은 일치하나 8개가 BFCL 백엔드의 도구를 가짐(`03` §7). 이름의 "1325sample"과 4,000개 파일은 다른 학습 설정이 있었음을 시사하지만 확정 불가 |
| D11 | 평가: BFCL v4 Multi-Turn, TAU1, TAU2, 시뮬레이터 GLM-5 | BFCL·TAU2 평가 코드는 있음. TAU1 평가 코드 없음(README). 결과 JSON, 로그, 시드 설정 없음. `VAL_FILES_JSON`은 자리표시자라 검증 세트가 공개되지 않음 | 표 1을 코드로 재현하려면 학습(8×H800)과 평가를 모두 다시 해야 함 |
| D12 | 훈련 트레이너 | `verl/trainer/ppo/`에 `ray_trainer.py`, `ray_trainer_new.py`, `ray_trainer_0102.py`, `ray_trainer_0104.py`, `ray_trainer_1217.py`, `ray_trainer_simple_corr.py` 6개 변종이 공존. 보상 파일도 24개 변종(`multi_turn_reward_v2_dynamic_v2`–`v6_len_optimized_64_optimized_format` 등). 런처 기본 보상 경로는 저장소에 없는 `..._v3_no_0_strict.py` | 논문 결과가 어느 트레이너·보상 변종에서 나왔는지 코드만으로 확정할 수 없음. README는 v3를 예로 듦 |

## 일치하는 것

- 3단계 구조(표준 GRPO 갱신 → 오류 수집 → LIFO 버퍼 → 교정 배치 갱신), LIFO, 중복 제거, 형식 오류의 결정적 메시지, 그룹 내 정규화한 이점, G′ = G = 8(`rollout.n = 8`, 교정 배치 8), 학습률 1e-6, 배치 8, 프롬프트 12,800·응답 4,096 토큰, 온도 0.95, top-k 50, 8×GPU, 630개 학습 파일.
- 총 보상 = (형식 + 정확 + 길이)/3 형태와 R ∈ [0, 2] 범위(형식 3→2, 정확 2→3, 길이 1의 합이 6이고 3으로 나눔).
- 코드가 BFCL·τ² 평가 코드를 그대로 포함해 평가 설정(최대 재시도 등)은 BFCL 기본값을 따름(우리는 값을 확인하지 않음).

## 결과 파일

없음. 평가 결과 파일, 학습 로그, 체크포인트, 시뮬레이터 가중치가 공개되지 않아 이 저장소의 자료로는 표 1·2·4를 다시 계산할 수 없고, 논문 인쇄값의 재계산만 가능합니다(`03`).
