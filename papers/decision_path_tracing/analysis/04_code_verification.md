# 04. 논문과 공식 코드 대조

저장소: `Jo-won/CausalPathTracing`, 커밋 `6bd459e`(2026-12-04), 라이선스 없음. 정적으로만 읽었고 실행, 설치, 가중치 다운로드는 하지 않았습니다.
읽은 파일: `CPT/language/{main.py, evaluate.py, calculate_empirical_p.py, lib/search_func.py, lib/utils.py, lib/args.py, lib/for_sparsity.py, lib/causal_flow_tracer.py(일부)}`, `CPT/vision/{main.py, evaluate.py(일부), lib/search_func.py(일부), lib/utils.py(일부)}`, 스크립트 5개, `README.md`, `environment.yml`. 비전 코드는 언어 코드와 같은 구조임을 확인하는 정도로만 읽었고 줄 단위 대조는 언어 코드만 했습니다.

## 1. 논문과 맞는 부분

| 논문 | 코드 | 판정 |
|---|---|---|
| 알고리즘 2: 블록을 D에서 1로 역방향으로 돎, 참조는 하류 인과 집합의 합집합 | `top_down_causal_flow_trace`: `curr_block_idx`를 `total_block_num−1`에서 0까지 돌고, 하류 블록의 참조는 `tuple(set().union(*flow_tracer.traced_paths[bidx]))` | 일치 |
| 알고리즘 1: 크기 s = 1…n 순서, 선택된 집합의 상위집합 건너뜀 | `minimality_search`와 `exclude_subsets`(`len(set(ex).union(cand)) == len(cand)`로 상위집합 판정) | 일치 |
| 경로 노드 수: 2H+2, Pythia는 H+2 | `use_parallel_residual`이면 `num_attention_heads + 2`, 아니면 `n_head*2 + 2` | 일치 |
| 재표집 100개를 모아 출력 확률을 평균, 재표집은 모두 원래 결정과 다른 결정을 냄 | `trace_corrupted`가 토큰 재표집 100개를 만들고 개별 결정이 다른 것만 받음, `predict_from_input(use_mean=True)`가 softmax 평균 | 일치 |
| 표 F, G의 s*와 p, 표 A의 CPT PSt | 공개 추적 결과로 계산 | 일치(`03` V5) |
| 노드 번호 | README: 0 잔차, 1 MLP(잔차), 2…H+1 헤드, H+2…2H+1 MLP(헤드) | 논문 식 (2)의 분류와 같음 |

## 2. 차이와 확인 불가 (D1–D12)

**D1. s*의 정의가 다릅니다.** 논문(그림 2): 상위집합이 더 남지 않는 마지막 탐색 단계. 코드(`calculate_empirical_p.py`): 블록에서 **선택된 인과 집합의 최대 크기**. 평가를 더 큰 단계까지 한 경우에도 코드의 s*는 커지지 않으므로 실제 탐색 깊이의 하한입니다. 표 F, G와 그림 2의 p는 이 정의로 계산됩니다(`03` V6).

**D2. p 추정식이 본문과 다릅니다.** 본문은 평균 s*에서 p를 정리 1로 추정한다고 합니다. 코드는 0.5 × (1/(2^(s+1)−2) + 1/(2^s−2))입니다(`estimate_p_from_avg_n_star`). 표 F, G와 그림 2의 p는 이 식으로 나옵니다.

**D3. 그림 2의 "only x%"는 측정값이 아닙니다.** `compute_A_B`가 n + Σ_{s=2..s*} C(n,s)를 세어 2^n 형태로 나눕니다. 실제 평가 횟수 계수기가 아닙니다. 가지치기가 있든 없든 같은 값입니다.

**D4. 공개 추적 스크립트는 필요성 조건 (a)를 건너뜁니다.** `scripts/trace.sh`(언어, 비전 모두)가 `--efficient_mode`를 켜고, `cause_edge_classifier`는 이 모드에서 "counterfactual" 검사를 실행하지 않고 통과(`PASS`)로 기록합니다. 알고리즘 1의 12행은 (a)와 (b)를 모두 검사한다고 쓰여 있습니다. 논문이 `--efficient_mode`를 다루지 않고, 공개 추적 결과(`paper_results`)가 이 모드로 만들어졌는지 저장소만으로는 알 수 없습니다(기본값은 꺼짐). 이 모드에서 수락된 집합은 충분성과 최소성만 확인된 것이고, (a)를 켰을 때와 같은 집합인지는 시험하지 못했습니다.

**D5. 결정의 정의가 다릅니다.** 논문 정의 1은 strict argmax입니다. 언어 실험의 모든 스크립트는 `--except_stopword`를 켜고, 결정은 NLTK 영어 불용어를 뺀 가장 확률이 높은 토큰입니다(`answer_decoder`, `get_stopwords`: 불용어 앞 공백 포함 여부 두 형태). 논문 본문에 이 설정이 없습니다.

**D6. 평가(적중률)가 탐색과 같은 재표집과 같은 검사를 씁니다.** `evaluate.py`는 `predict_from_normal_and_noise_input`을 호출하는데, 이 함수는 시드 0부터 올려 가며 전체 모델의 결정을 바꾸는 첫 재표집 집합을 고르고(`noise_rand_seed`), 탐색(`main.py`)도 같은 함수를 씁니다. 합집합 경로의 모델 결정이 원래와 같은지를 같은 100개 재표집으로 봅니다(`interv_forward`, `cpt_cond = "path"`). 다른 재표집, 평균 ablation, 0 ablation으로의 평가는 없습니다(`03` V13).

**D7. 표본 선택과 정답 판정.** 정답 여부는 `y not in answer[0]`(파이썬 부분 문자열 검사)로 판정합니다. 정답 속성 문자열이 예측 토큰에 들어 있으면 정답이 됩니다. 여러 토큰인 속성은 한 토큰에 들어갈 수 없으므로 자동으로 빠집니다. 추적은 모든 블록에서 선택 집합이 비어 있지 않을 때만 저장합니다(`stop_flag`가 False일 때). 올바른 예측 표본 중 추적이 실패해 빠진 수는 기록되지 않습니다. 논문은 표본 수를 적지 않았습니다(`03` V4).

**D8. 저장소가 담은 범위.** 공개된 것: CPT 추적(`main.py`), 적중률과 FSt, PSt(`evaluate.py`, 표 3의 CPT 행), 블록 하나 뒤집기(`--path_agg_type min_block_wise --interv_target on_path`, 표 4의 CPT 행), 집합별 최소 합집합 재탐색(`--minimal_post_tracing`, 표 5), 표 F, G의 p(`calculate_empirical_p.py`). **없는 것:** NT, ET, ET-IG 기준선과 표 D의 Grad, IG, 표 E의 APP, PT, 자기 수리 분석(README는 외부 저장소 `backup_research`를 가리킴), IOI 비교(부록 H.9), Pythia-12b 확장성(표 C), 클래스별 부분 경로 제거(그림 4, WordNet 상위 클래스 구성). 논문의 비교 주장(표 3, 4, D, E)과 발견(그림 3, 4)은 공개 코드로 재현할 수 없습니다.

**D9. FSt 계산의 세부.** `fvcore`의 FlopCountAnalysis를 고정 입력에서 한 번 계산합니다. 언어는 `"Hello, this is a test input."`(짧은 더미 문장)이고 비전은 224 × 224 난수 텐서입니다. 그래서 표본별 프롬프트 길이가 반영되지 않고, 어텐션 FLOPs가 길이에 따라 커지는 부분을 보지 않습니다. 선택된 어텐션 헤드의 비용은 어텐션 모듈 FLOPs를 `n_head`로 나눈 값이고, 어텐션 헤드와 MLP를 함께 거치는 노드(어텐션+MLP)는 해당 헤드와 MLP 전체를 각각 셉니다. FSt 분자에서 분류기 FLOPs를 빼고 블록 FLOPs로 나눕니다(`block_only`). 잔차 노드는 FLOPs 0이지만 PSt에는 1개로 셉니다.

**D10. PSt의 분모.** PSt는 표본별로 (블록별 합집합 크기의 합) / (저장된 블록 수 × 블록당 경로 노드 수)의 평균입니다. 저장된 결과는 모든 블록이 있는 것만 있어(`03` 표본 확인: 10개 설정 5,787개 모두 블록이 전부 있음) 분모가 블록 수와 같습니다. 표 4의 PSt는 같은 식에서 한 블록만 비어 있지 않으므로 1%대로 작게 나옵니다.

**D11. 재표집 시드가 하나입니다.** 탐색과 평가 모두 `set_seed(0)`이고 재표집은 시드 0부터 올립니다. 재표집 집합에 따른 경로의 변동(다른 100개를 뽑아도 같은 경로인지)은 논문에도 코드에도 없습니다.

**D12. 라이선스와 AI 사용.** LICENSE 파일이 없습니다. README는 "AI(Claude)를 저장소 정리, 실행 스크립트, 환경 파일, README 작성에만 썼다"고 적었습니다. 이 분석은 이 고지의 범위를 벗어나 다루지 않습니다.

## 3. 공개 추적 결과의 신뢰도

- `eval_paper_results.sh`는 공개 JSON을 입력으로 `evaluate.py`를 돌려 표 3의 CPT 행을 다시 내는 흐름입니다. 이 경로는 GPU와 모델·ImageNet 다운로드가 필요해 하지 않았습니다.
- JSON만으로 다시 낸 값(표본 수, s*, p, PSt)은 논문 표와 같습니다. 이것은 JSON이 표에 쓰인 추적 결과라는 정황 증거입니다. 단 JSON이 어떤 플래그(`--efficient_mode` 포함)로 만들어졌는지는 JSON에 기록되어 있지 않습니다.
- 표 F의 Pythia-14m 블록별 행만 JSON과 어긋납니다(`03` V5).
