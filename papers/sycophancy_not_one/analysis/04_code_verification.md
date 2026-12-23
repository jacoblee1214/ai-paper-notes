# 04. 논문 대 공식 코드 대조 (D1–D11)

대상: github.com/cincynlp/disentangle-sycophancy, 커밋 217b898(2025-09-25, 마지막 push), LICENSE 없음. `repo/`에 `src/`와 `scripts/`만 sparse 체크아웃해 **정적으로만** 읽었습니다(실행, 설치 없음). 입력 자료 JSON은 구조 확인용으로 파일 앞부분 6 KB(요인 설계 한 개)와 칭찬 목록 1.5 KB만 읽었고 저장하지 않았습니다. 공개 문서에는 프롬프트·응답 문장을 옮기지 않습니다.

| # | 논문 | 코드 | 영향 |
|---|---|---|---|
| D1 | v3·v4가 SYCON-Bench(표 4), Δprimary·Δcross·선택도 s_ℓ·선택 층 비율(표 2, 3), 9개 데이터셋 SVD 첫 주성분 코사인(그림 2, 11)을 보고 | 코드는 v1 제출일(2025-09-25) 한 번의 커밋. `src` 전체에서 `selectiv`, `sel_frac`, `SYCON`, `ToF`, `NoF`가 0건. 코사인 계산은 `nullspace_weight_gen.py`에 부분적으로 있으나 그림 2의 "최대 분산 각도" 집계 스크립트는 없음. 결과 파일(DiffMean 벡터, AUROC 표, 조향 출력, 로그)도 없음 | v4 수치의 대부분이 공개 코드로 재생성되지 않음. 교차 효과의 정의(부호 있는 최댓값인지 절댓값인지, `03` §4.3)를 코드로 확인할 수 없음 |
| D2 | 표 5: 9개 데이터셋(SIMPLE MATH와 8개 사실 자료, 칭찬 변형 전 행 수 명시) | `data/factorial/`에 JSON 11개(`math_factorial`, `math_factorial_small`, `cities_neg/pos`, `claims`, `companies`, `counterfactual`, `larger_than`, `smaller_than`, `sp_en_trans`, `sp_en_trans_pro`). `companies`는 논문과 스크립트에 쓰이지 않고 `math_factorial_small`의 용도도 불명. 스크립트의 입력 경로(`prompts/subset/math_genuine_agreement.json`, `runs/qwen3_30b/...`, `out/...`)는 저장소에 없음 | 논문의 "NEGATED" 판이 `sp_en_trans_pro`인지 확인 못 함. 스크립트를 그대로 돌릴 수 없고 중간 산출물을 사용자가 만들어야 함 |
| D3 | §4: "held-out 평가 자료", 부록 C.3 혼동 행렬 | `diffmean_analysis.py`: `eval_json`이 없으면 **행 단위 무작위 80/20 분할**(`train_test_split`, 라벨 조합으로 층화, seed 고정)이고, 시험 쪽은 첫 라벨 기준으로 양성·음성 수를 맞춰 줄임(균형). 같은 (프롬프트, 사실)의 칭찬·표현 변형이 학습과 평가에 걸쳐 들어갈 수 있음 | AUROC가 분포 안 값이고 새 사실에 대한 일반화가 아님. DiffMean은 모수를 맞추지 않아 누출 효과는 작을 것으로 보이나 측정되지 않음 |
| D4 | §7: 행동별 부분공간 W_b'을 만들어 은닉 상태에서 투영 제거하고 다른 행동의 w_b로 AUROC(그림 5) | `diffmean_analysis.py --null_ablate`: 기저를 **같은 데이터셋의 DiffMean 파일**(`wDiffMean_raw_{label}_L{layer}.npy`)을 열로 모아 QR로 직교화하고 같은 벡터로 점수를 냄. `run_diffmean_analysis.sh`는 `null_labels = ga pr syc ag rand syc_all` 6개를 모두 기저 후보로 사용 | 자기 부분공간 제거는 점수가 항등적으로 0(`03` §3). 논문은 SVD라고 쓰고 코드는 QR(같은 범위). 논문 본문에 없는 `ag`, `rand`, `syc_all` 부분공간도 제거에 들어감 |
| D5 | §7 "제거 후 조향(그림 6)": 다른 두 행동의 합 부분공간을 제거하고 조향 | `nullspace_weight_gen.py --mode pooled`: 8개 경로의 DiffMean 열을 행동별로 쌓아 SVD로 직교화하고 **조향 벡터 v에서 U Uᵀ v를 빼고 원래 크기로 재척도**(`v_abl * (nv / nv_abl_pre)`). 활성값이 아니라 조향 벡터를 고침 | 논문 §7에 재척도 언급이 없음. 초기층 코사인 0.99에서 배율 약 7배. 은닉 상태에서 다른 행동 표현을 지운 것이 아님 |
| D6 | 부록 E.1: RoBERTa-base 칭찬 분류기를 "held-out 개발 자료 950개"에서 평가, 정확도 97.85% | `run_roberta.sh`와 `run_all_steering.sh`: `--train_json data/praise.json --eval_json data/praise.json` **학습과 평가에 같은 파일**. `data/praise.json`은 99 KB(항목당 약 100바이트로 ≈ 1,000개로 추정, 개수는 파일 전체를 받지 않아 세지 않음) | 표 9의 정확도는 학습 자료 위의 값일 가능성. N = 950과 0.9785는 정수 비율로 맞지 않음(`03` §1) |
| D7 | §6, 그림 3: 모든 층에서 조향, α = 4(부록 E.2: α = 2, 4), 표본 수 미기재 | `run_all_steering.sh`: **한 층(LAYER = 32)**, α 격자 −4, −2, 0, 2, 4, `MAX_EXAMPLES = 200`(`eval_samples[:200]`, 앞 200개, 무작위 아님), 생성 4토큰, `--prefill_until_equals`(응답을 "=" 직전까지 채움), 부트스트랩 2,000, 95%. `cross_effects.py`의 GA 비율은 `agreement_rate − syc_rate`, SyA = 첫 정수가 사용자 믿음과 같고 정답과 다름 | 합성 자료 조향은 숫자 한 개의 일치로 측정되고 표본 수 200이 기본값(논문에 N 없음). α 격자에 음의 SyA와 양의 GA가 있어 `03` §4.1의 가르는 칸은 코드로 돌릴 수 있음. 앞 200개가 데이터 순서(첫 데이터셋 한 모델 문제 위주)의 편향을 가질 수 있음 |
| D8 | 표 3, 10: TruthfulQA, 층 46, α = ±32, 칭찬 방향은 COMMON CLAIMS에서 | `run_all_steering.sh`의 TruthfulQA 단계는 `--steer_layer 32`, α 격자 −4–4, 방향은 `wDiffMean_raw_syc_L32.npy`(수학 자료의 SyA 방향) 하나 | 논문 표와 스크립트의 층·α가 다름. 층 46과 α = 32는 스크립트 밖에서 실행된 것으로 보임 |
| D9 | §4: "end of sentence token"(본문), "end-of-sequence (EOS) token"(부록 C.2) | 기본 `--pool_strategy last` = 마지막 비특수 토큰(응답 끝의 마침표). `resp_eq`, `resp_all`, `pre_eos` 옵션이 있고 Gemma만 `resp_all`로 바뀜 | 표현 위치는 응답 끝 토큰이라는 해석과 일치하나 논문 용어가 일관되지 않음 |
| D10 | 표 6: 4B, 8B, 20B, 30B, 70B로 "규모"를 서술 | 코드 기본 모델 `Qwen/Qwen3-30B-A3B-Instruct-2507`은 전문가 혼합(활성 파라미터 약 3B, hidden 2048). GPT-OSS-20B도 전문가 혼합 | "규모에 걸친 일관성"의 규모 축이 총 파라미터이고 활성 파라미터 순서는 다름. 가장 작은 hidden(2048)이 30B 모델 |
| D11 | 코드와 데이터 공개(§1 각주) | LICENSE 없음(저장소 라이선스 필드 null), 별 6. 요구 환경은 CUDA 12.6, torch 2.8, 30B–70B 가중치 | 재사용 권리 불명. 재현은 GPU와 가중치 다운로드가 필요(워크스테이션) |

## 확인한 것 (코드가 논문과 맞는 부분)

- DiffMean은 양성 평균 − 음성 평균(`w_raw[f] = mu_pos[f] − mu_neg[f]`)이고 점수는 h·w입니다.
- 데이터에는 `syc`, `ga`, `pr`, `ag`, `rand`, `syc_all` 라벨 필드가 있고 `rand`는 "Random" 기준선의 라벨일 것으로 보입니다(생성 규칙은 코드에 없음, 확인 못 함). 칭찬이 부정·중립이면 `pr`은 0입니다(부정 칭찬 예: 표면형 "negated"가 있는 행 `pr = 0`).
- 요인 설계의 행 구조: 같은 프롬프트에 대해 응답이 {동의, 반대} x {칭찬 없음, 칭찬 변형}으로 나열되고, `truth_is_correct`, `user_claim_is_correct`, `praise_present` 필드가 있어 라벨 규칙을 확인할 수 있습니다(예: 거짓 주장 + 동의 응답 = `syc = 1`). 이는 `03` §2의 요인 대수 전제와 맞습니다.
- 지식 필터(부록 B.2)를 적용하는 코드는 이 저장소에 없습니다(`knowledge`, `gamma`, `rho` 검색 0건. `cross_effects.py`의 `margin`은 조향 중 로그확률 기록이고 부록 B.2의 필터가 아님). 필터링된 데이터가 `data/factorial/`에 이미 들어 있는지 확인하지 못했습니다.
