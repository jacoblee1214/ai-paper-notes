# 02. 선행 연구, 관련 분석, 자료 표

## 1. 계보

- **데이터셋 묶음 평가**: GLUE·SuperGLUE(Wang 외 2019), GPT-3 평가 묶음(Brown 외 2020), EleutherAI LM Evaluation Harness(Gao 외 2021b), BIG-bench(Srivastava 외 2022). HELM은 이 흐름을 "분류로 빈 곳을 드러내고, 모든 시나리오에 여러 지표를 붙이고, 모든 모델에 같은 적응을 쓰는" 쪽으로 옮긴 것입니다(§1, §9, 표 12가 33개 평가를 비교). 이름과 인용 관행은 GLUE의 FAQ를 따른다고 명시합니다(§1.3 각주 29).
- **지표 확장**: 정확도 외 지표는 각각 선행이 있습니다. 보정(ECE, §4.4), 로버스트니스(NL-Augmenter와 Contrast Sets, §4.5), 공정성(방언·성별·이름 섭동, §4.6), 편향·독성(PerspectiveAPI, §4.7–4.8), 효율(§4.9).
- **프롬프트 민감도**: Zhao 외(2021)의 "few-shot 정확도가 30%에서 80%까지 흔들린다"를 본문이 인용합니다(§1.1). 같은 문제를 `lm_eval_lessons/`(134)가 3년 뒤 경험적 권고로 다시 정리합니다.
- **후속(이 저장소에서 읽은 것)**: HELM 이후의 문헌은 이 분석에서 직접 읽지 않았습니다. 아래 관련 분석은 HELM을 "다지표·표준화 평가의 기준"으로 두고 읽는 쪽입니다.

## 2. 가까운 대안과 구성 요소별 출처

| 요소 | HELM의 선택 | 출처·대안 |
|---|---|---|
| 시나리오 | 과제×도메인×언어를 독립적으로 덮음(곱집합은 피함, §3.2) | 대안: 곱집합 전체(너무 큼), BIG-bench의 크라우드 과제 모음 |
| 종합 순위 | 모델별 "일대일 승률"(그림 26) | 공개 사이트는 열별 평균 승률(Mean win rate)을 씀(우리가 `summarize.py`의 해당 함수로 확인, 03 §3) |
| 로버스트니스 | 원본과 섭동 중 **최악** | 공개 코드는 섭동 한 가지(`mild_mix`)로 구현(03 §5) |
| 보정 | ECE(10구간), 선택적 분류 곡선 | 로그 확률이 필요해 Anthropic-LM·AI21 모델은 제외(03 §1) |
| 비용 | API 목록가 환산, 공개 모델은 GPU 시간 | 03 §2 |

## 3. 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `evaluation_cards/` | HELM이 "모든 모델이 같은 조건에서 평가되는" 틀과 함께 요구한 투명성(원시 프롬프트·완성 공개)을 보고 틀로 일반화한 논문과 맞물림. HELM은 평가 설계, 그쪽은 평가 **보고** |
| `construct_validity/` | HELM 같은 다지표 묶음이 각 지표의 타당도를 주장하는 방식(PerspectiveAPI의 독성 타당도 한계를 HELM이 직접 인정, §4.8)을 점검표 관점에서 읽을 수 있음 |
| `benchhub/` | 벤치마크를 문항 속성 분포로 다시 표현해 모델 순위가 범주 선택에 따라 바뀜을 보인 논문. HELM의 "시나리오 선택이 곧 가치 선택"(§1)이라는 문제의식의 정량판 |
| `benchmark_health_index/` | 벤치마크의 변별력·포화를 모델 117개 점수 행렬로 잼. HELM의 28개 모델 점수 행렬에서 같은 지표를 계산해 볼 수 있음(미수행) |
| `quantifying_variance/`, `signal_and_noise/` | 시드 분산과 SNR. HELM 그림 31의 시드 범위(맥락 예시 3종)와 같은 질문. 03 §7에서 공개 표로 대조 |
| `eval_error_bars/`, `little_power/` | 문항 표본 오차와 검정력. HELM 표는 문항 수준 오차 막대가 없다(03 §6은 시나리오 표집만 반영) |
| `agents_that_matter/`, `hal_leaderboard/` | 에이전트 평가에서 비용·정확도 파레토와 표준화 하네스. HELM의 효율 지표와 표준화가 이 계열의 전신 |
| `lm_eval_lessons/` | 프롬프트 형식·채점 방식 민감도를 경험적으로 정리. HELM의 발견 22·23과 같은 현상 |
| `leaderboard_hacking/` | 순위 집계의 취약성. HELM의 일대일 승률 집계에는 같은 식의 조작 분석이 없음 |


## 4. 코드와 자료

| 항목 | 값 | 확인 |
|---|---|---|
| 저장소 | `github.com/stanford-crfm/helm` | `gh api` (2026-12-18) |
| 라이선스 | Apache-2.0 | `gh api repos/.../license` |
| 별, 포크 | 2,991, 446 | 같은 날 |
| 마지막 push | 2026-09-01, 기본 브랜치 HEAD 커밋 `63754d0`(2026-06-05), 최신 릴리스 v0.5.16(2026-04-30) | `gh api` |
| 논문 시점 태그 | `v0.1.0` = 커밋 `f094bea` | `gh api git/ref` |
| 크기 | 약 130 MB(저장소 size 130,251 KB) | 100 MB 초과라 clone하지 않고 `gh api contents`로 아래 4개 파일만 정적으로 읽음 |
| 읽은 파일 | `presentation/summarize.py`(HEAD), `metrics/metric.py`(HEAD와 `v0.1.0`), `run_expander.py`(HEAD와 `v0.1.0`), `augmentations/mild_mix_perturbation.py`(HEAD와 `v0.1.0`), `adapters/in_context_learning_adapter.py`(HEAD), `metrics/basic_metrics.py`(HEAD) | 실행하지 않음 |
| 결과 파일 | `storage.googleapis.com/crfm-helm-public/classic/benchmark_output/` 아래 `runs/v0.1.0/`(실행 디렉터리 4,948개, `runs.json` 57.8 MB), `releases/v0.3.0`, `releases/v0.4.0` | GCS 목록 API |
| 받은 것 | `data/v0.1.0/`(집계표 5개와 `costs.json`), `data/v0.3.0/`, `data/v0.4.0/`(집계표 7개와 `costs.json` 등) 합계 33 MB | 파일당 50 MB 이하, 합계 200 MB 이하 |
| 받지 않은 것 | `runs.json`(57.8 MB, 50 MB 초과), 실행별 `per_instance_stats.json` 등 문항 수준 결과 | 받지 않음(크기 한도) |
| 논문 PDF | v2 6.0 MB, v1 6.1 MB | 25 MB 미만이라 `paper/`에 둠 |

- 웹사이트 `crfm.stanford.edu/helm/classic/v0.1.0`은 JS 앱이고 같은 JSON을 읽습니다.
- 공개 `v0.1.0` 집계표는 모델 37개를 담고 있어(논문 30개 + 이후 추가) 논문 시점 표 그대로가 아닐 수 있습니다(03 §3). 이후 릴리스(v0.3.0·v0.4.0)에서는 논문 28개 텍스트 모델의 정확도 셀 425개가 하나도 바뀌지 않았습니다(03 §3).
