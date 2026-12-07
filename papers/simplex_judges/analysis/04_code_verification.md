# 04. 공식 코드 정적 대조

대상: `jjfenglab/judging-llms-on-a-simplex`(커밋 `b0e5794af9c4e07584908be5d2c39961b1bdff4b`, 2026-03-23, 190 KB, 별 0, 마지막 push 2026-03-24). `gh api`로 크기와 파일 목록을 보고 `repo/`(gitignore)에 얕게 clone해 **정적으로만** 읽었습니다. 코드 실행, CmdStan 설치, API 호출은 하지 않았습니다. 라이선스 파일이 없습니다(`gh api`의 license: null). 결과 파일, 판정 점수, 후보 답은 저장소에 없고(SCons 파이프라인이 만드는 산출물) 프롬프트와 이름 매핑만 있습니다. 그래서 표 1은 코드로 재현하지 못하고 `03`에서 인쇄 표로 재계산했습니다.

## 1. 구성

| 경로 | 내용 |
|---|---|
| `stan/judge_adjudicator_unif_prior.stan` | 표 1에 쓰이는 모형(ω, β_max 초사전) |
| `stan/judge_adjudicator_corr.stan`, `_irt.stan`, `judge_diagonal_prior.stan`, `judge_mixing_prior.stan` | 고정 하이퍼 모형, IRT 비교(`exp_irt_comparison`), 부록 E.4의 두 대안 사전 |
| `src/ranking_methods/` | bayesian, bootstrap(Xie 외 순위 구간), bradley_terry, ppi, simple_average, single_judge_* |
| `scripts/rank_candidates.py`, `aggregate_bootstrap_results.py`, `compare_rankings.py` | 순위 산출, 부트스트랩 구간 집계, 포함률·상관 비교 |
| `exp_gpqa`, `exp_mmlu_pro`, `exp_omni_math`, `exp_tldr`, `exp_mtbench`, `exp_prior_comparison`, `exp_irt_comparison` | SCons + nestly 파이프라인과 프롬프트 |
| `tests/` | 재현성 테스트(데이터와 산출물이 있어야 돌아감) |

의존: CmdStan, `lab_llm`(별도 저장소 jjfenglab/llm-api), OpenAI·Anthropic API 키(판정 단계만).

## 2. 논문과 일치하는 것 (K)

| 번호 | 논문 | 코드 | 판정 |
|---|---|---|---|
| K1 | 식 (4) 우도(참 점수 주변화한 다항) | `stan/*unif_prior.stan`: Σ counts · log(π_k · θ[:, 판정]) | 일치(문항 단위 곱 대신 (판정자, 후보, 판정 점수) 개수) |
| K2 | 식 (5)–(8) 판정 유병률 섭동 | `candidate_pies = (1−rand_eff)·pies[k] + rand_eff·rand_eff_pies[k]` | 형태 일치(D2의 차이 있음) |
| K3 | 단조성을 그래프 구조로 강제 | 전이 가중치 simplex로 θ[i] = θ[i−1]에서 같거나 더 높은 판정으로만 이동 | 일치 |
| K4 | HMC 4체인 1000 워밍업 + 1000 표본 | `run_stan_model` 기본 3000이지만 sconscript가 `--iters 1000`을 넘김, 체인은 CmdStanPy 기본 4 | 일치(기본값과 다름에 주의) |
| K5 | 자기 가족 제외 | `adjust_self_preference_scores`가 판정자·후보 가족이 같은 행의 점수를 NaN | 일치(가족은 모델 ID 문자열 패턴으로 정함) |
| K6 | 부록 D 프롬프트 | `exp_*/prompts/*.txt` | 파일이 있고 구조는 같음(문구 대조는 하지 않음) |

## 3. 차이와 확인되지 않는 것 (D)

| 번호 | 내용 | 영향 |
|---|---|---|
| **D1** | **초사전 범위.** 논문 §6.2는 "ω, β_max에 초사전"이라고만 합니다. 코드의 표 1 구성(`exp_gpqa/sconscript` "Main configuration for uniform bootstrap")은 **ω ~ U(0,4), β_max ~ U(1,10)**. `Bayesian` 클래스 기본값은 ω∈[0,2], β_max∈[1,10], `sensitivity_uniform_bounds` 모드는 ((0,1),(1,5)), ((0,2),(1,10)), ((0,4),(1,10)), ((0,4),(1,20)) 네 쌍을 돌리지만 결과가 논문에 없음 | 표 1의 포함률은 이 초사전의 함수이고 그림 6이 보인 ω=8 민감 영역(MMLU Pro 0.77)은 초사전에 들어 있지 않음. 사전 민감도(`03` §3.5) |
| **D2** | **불변성 사전의 차이.** 논문: R_j ~ Beta(ωJ, J), W_k ~ Beta(ωK, K). 코드: R_j ~ Beta(ω·`num_estim_judges`, `num_estim_judges`), W_k ~ Beta(ω·`num_random_effects`, `num_random_effects`)이고 **`has_rand_eff ~ Beta(1,1)`을 곱한 rand_eff = has · W_k · R_j**(논문 식 (8)에 없음). 후보별 섭동은 `num_random_effects > 1`일 때만 켜짐(ω=0이면 1로 꺼짐) | 실제 섭동 폭의 평균이 논문 식의 약 절반(has 평균 1/2). "ω=1이면 50%"라는 해석이 코드에서는 더 작음. 효과의 크기는 실행 없이 확인 못 함 |
| D3 | 판정자 품질 사전의 표기. 논문 3단계 β = [1, 1+ρ·β_max, 1]. 코드는 최저 참 점수 열의 Dirichlet에 [1+ρβ_max, 1, 1], 전이마다 `dirichlet_params[s+1] = 1 + base·β_max`로 대각 방향에 가산 | 같은 정신이지만 문구가 같은 식은 아님. 동등성은 확인하지 않음 |
| D4 | π_k 사전이 논문에 없음. 코드는 `pies[k] ~ dirichlet(1,...,1)` | `03` §3.2: 균등 사전이 최소 부피 감싸기를 부름(근사 유도) |
| **D5** | **자기 가족 제외의 비대칭.** `exp_*/sconscript`에서 베이즈 명령은 `--adjust-self-preference`를 `self_preference` 구성(True, False 둘 다 생성)에 따라 붙이고, 이 구성은 `nest.pop("self_preference")`로 베이즈 직후에 닫힙니다. 그 아래의 `simple_average`, `bootstrap`, `bradley_terry`, `ppi`, `single_judge` 명령에는 플래그가 **없음**(argparse 기본 False). `simple_average`·`bradley_terry`·`single_judge_*` 클래스에는 해당 인자가 아예 없고 `bootstrap` 클래스에만 있음 | 표 1의 베이즈가 제외 행인지, 비교 방법은 제외 없이 돌았는지는 코드만으로 단정할 수 없음. 그렇다면 가족 제외 효과(v1에서 MMLU의 베이즈 이득 전부)가 "판정자 불확실성 반영" 이득과 섞임(`03` §5) |
| D6 | 층화. GPQA는 `difficulty_level` 등으로 층을 나눠 돌리고(sconscript 70행 근처) 포함률·상관은 층별로 센 뒤 합산한 것으로 보임(표 1의 분모 복원과 일치). 논문 본문 §6은 층화를 v3에서 언급하지 않고 v1 본문에만 있음 | `03` §4.1의 분모 54, 133, 57, 48이 후보 × 층인 근거 |
| D7 | 판정자 설정. `config/experiment_defaults.py`의 `JUDGE_MODELS`는 Claude 3.5 Haiku, GPT-4o mini, **Qwen3-235B**(셋). 논문 §6, 부록 D.2는 두 판정자 | 기본값이 논문 이후 갱신되었을 수 있음. 어느 설정이 표 1을 냈는지 모름 |
| D8 | 부트스트랩 구간. `NUM_EST_BOOTSTRAP = 50`, 점추정은 b=0 원표본, 구간은 b=1..50의 백분위수(`aggregate_bootstrap_results.py` 서두) | 점이 구간 밖에 놓일 수 있음(`03` §4.1). 50회라 95% 백분위수가 거칠고 본문에 없는 설정 |
| D9 | 포함률 함수 둘(`calculate_bayesian_coverage`는 오름차순 순위, `calculate_ranking_coverage_from_samples`는 내림차순). 구간은 2.5/97.5% 분위수, 동률은 평균 순위 | 같은 방향으로 쓰이는지는 호출처 확인이 필요함. 점 순위를 내는 방법(단순 평균, 단일 판정자)의 "포함률"은 구간 폭 0의 일치율(`03` §4.1) |
| D10 | PPI(`ppi.py`): 질문을 5%·10% 라벨/비라벨로 한 번 나누고 `ppi_py` 평균 추정기를 쓴 뒤 고정 분할 위에서 부트스트랩 300회 | 분할 변동이 구간에 안 들어감. 표 4는 한 분할의 값 |
| D11 | 후보 수. 본문은 GPQA·MMLU Pro·Omni-MATH에 "19개 모델"이라 쓰지만 부록 표 2의 GPQA 열은 18개이고 표 1의 포함률은 3층 × 18로 복원됨 | 본문 문구의 오기 |
| D12 | 라이선스 파일, 결과·판정 점수 파일이 없음 | 코드는 재사용 불가(라이선스 불명), 표 1은 코드와 데이터로 재현 불가 |

## 4. 재현 제안(하지 않음, 승인 필요)

| 번호 | 내용 | 필요 자원 | 이 맥에서 |
|---|---|---|---|
| R-code1 | 저자에게 표 1의 칸별(후보 × 층) 포함 여부와 순위 구간 폭, 판정 점수 CSV를 요청해 짝지은 McNemar와 후보 군집 부트스트랩 | 저자 응답 | 초안 작성만 가능 |
| R-code2 | 파이프라인을 처음부터 돌려 ω=0 + 가족 제외 없음, 가족 제외 있음, 베이즈 초사전의 네 범위를 비교(`03` §5의 분해) | CmdStan, 판정 LLM API(비용·외부 전송 승인), GPQA 약 450문항 × 후보 18 × 판정자 2 | 워크스테이션 (이유: Stan 샘플링, 모델 호출) |
| R-code3 | 가중치 전파 사전의 논문식 구현을 PyTorch가 아닌 numpy 중요도 표집으로 옮겨 `03` §3.3 토이를 논문 사전으로 재실행 | numpy | 워크스테이션 (이유: 토이 크기 확대) |
