# 02. 계보와 관련 분석: The Importance of Being Statistically Earnest (arXiv:2605.28700)

## 1. 계보

| 줄기 | 선행 | 이 논문과의 관계 |
|---|---|---|
| 벤치마크 | GSM8K(Cobbe 외 2021, 테스트 1,319문항) -> GSM-Symbolic(Mirzadeh 외 2024/ICLR 2025, 템플릿 100개 x 변형 50개) | 재평가 대상. 이 논문은 GSM8K 100문항 대 변형 5,000문항 비교만 다룹니다 |
| 변형 벤치마크 | GSM-Plus, GSM-Identity, GSM-Ranges(큰 숫자 범위) | 숫자 크기 효과의 선행(Shrestha 외 2025) |
| 통계 | 언어를 고정 효과로 보는 오류(Clark 1973), 혼합 효과 모형(Baayen 외 2008), GLMM(Jaeger 2008), NLP의 가설 검정 요구(Dror 외 2018, Card 외 2020) | 문항 군집을 무작위 효과로 두는 근거 |
| 평가 통계 | 오차 막대, 검정력, 신뢰구간 논문들(아래 3절) | 같은 문제의식, 이 논문은 구체 사례 재분석 |
| 프롬프트 민감도 | Sclar 외 2024, Errica 외 2025 | 프롬프트 변형 실험의 근거 |

## 2. 구성 요소별 출처

- 템플릿 군집 부트스트랩 + GLMM: lme4(Bates 외 2015)를 pymer4(Jolly 2018)로 호출. 새 방법이 아니라 적용입니다.
- Holm 보정: Holm 1979.
- 숫자 부하 γ: 이 논문의 신규 지표(식 1). 정수 로그 합이라 숫자 개수와 크기를 함께 담습니다.
- K-S 검정: 표준 이표본 검정. 펼친 정수 출현을 독립으로 가정합니다(`03` §7).

## 3. 이 저장소의 관련 분석

| 폴더 | 관계 |
|---|---|
| `little_power/` | 검정력 틀. 기준 100문항의 이항 잡음이 검출 가능 최소 효과를 정함(`03` §4) |
| `eval_error_bars/` | 문항을 초모집단 표본으로 보고 군집 표준오차와 짝지은 차이를 쓰자는 권고. 이 논문의 GLMM은 그 군집 처방의 한 구현이고, 짝지은 차이(템플릿 안) 관점이 같은 결론을 줍니다 |
| `statistical_precipice/` | 점추정 대신 구간. 모델 20개를 Holm으로 묶는 대신 구간·성능 분포로 보는 대안 |
| `agentic_eval_randomness/` | 단일 실행 잡음 2.2-6.0 pp. 이 논문의 기준 100문항 잡음(SD 약 3 pp)과 같은 크기 |
| `coupled_token_eval/` | 모델 간 공통 난수로 분산을 줄임. 여기서는 모델 간 공통 기준 문항이 반대 방향(상관 잡음)으로 작용 |
| `training_verifiers/` | GSM8K 원 벤치마크(테스트 1,319문항) |


## 4. 공식 자료 표

| 자료 | 위치 | 라이선스 | 비고 |
|---|---|---|---|
| 재평가 코드 | github.com/the-mysh/gsm-symbolic-benchmarking | 라이선스 파일 없음 | 커밋 `1ac58f6`(2026-10-22 push), 12.9 MB, `repo/`에 얕게 clone, 실행 안 함 |
| GSM-Symbolic 데이터 | huggingface.co/datasets/apple/GSM-Symbolic | CC BY-NC-ND 4.0 | `main/test.jsonl` 6.2 MB를 `data/hf/`에 받음(커밋 안 함) |
| 원 논문 | arXiv:2410.05229v2 | | 표 1을 대조 |

공개 저장소에는 **모델 응답·정오 파일이 없습니다**. 노트북(`full_results.ipynb` 등)에 집계 출력만 있고 문항 수준 결과는 없습니다. 그래서 GLMM 재적합은 못 하고 인쇄 표와 문항 텍스트로 재계산했습니다.

## 5. 코드 대조 요점

- 수치: 저장소 `NUMBER_PATTERN`과 `extract_gamma`를 그대로 옮겨 K-S D=0.12013, p=1.28e-4를 재현했습니다(논문 0.1201).
- 부트스트랩: `glmm.py bootstrap_fit_df`는 템플릿 id를 복원추출해 다시 적합하고, 수렴 경고 적합은 버리며 특이 적합은 따로 모읍니다. 논문 서술과 같습니다.
- 코드 정적 대조 항목은 `04`에 적었습니다.
