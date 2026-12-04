# 04. 논문 대 공식 코드·데이터 대조와 주장 검증: TRAIL

대상: `patronus-ai/trail-benchmark` 커밋 `0ffbed9`(2025-05-14, "Update eval prompt and clean code"), MIT. `repo/`에 clone해 **정적으로만** 읽었고 실행하지 않았습니다. 코드는 평가 실행(`run_eval.py`)과 채점(`calculate_scores.py`) 두 파일뿐입니다. 근거 재계산은 `analysis/trail_stats.py`(`03`).

## 1. 논문 대 코드 (D1–D10)

| # | 논문 | 코드·데이터 | 영향 |
|---|---|---|---|
| D1 | 표 1의 Cat. F1, Loc. Acc., Joint, ρ를 정의하지 않음 | `calculate_scores.py`: Loc.와 Joint는 trace마다 \|정답 ∩ 예측\| / \|정답 집합\|(위치 또는 (위치, 범주) 쌍)을 평균. 정답이 없는 trace는 0. Cat. F1은 trace×21 범주의 **존재 벡터**를 쌓은 `f1_score(average='weighted')` | 재현율형이라 예측을 많이 낼수록 오름(`03` §4). 가중 F1이라 흔한 범주가 지배 |
| D2 | 모델이 오류 위치를 span ID로 냄(그림 2) | 프롬프트 끝에 "Resource Abuse는 **마지막** 사례, 나머지는 **첫** 사례의 span을 위치로" 규칙이 있음. 논문에는 없음 | 주석이 이 규칙을 따랐는지는 확인 못 함. 규칙을 모르는 모델이면 위치가 어긋날 수 있음 |
| D3 | 분류표 말단 20범주(그림 1, §3) | 채점 목록은 21개(Incorrect Memory Usage 추가). 프롬프트의 분류표에는 이 범주가 없는데 SWE 정답에 2건 있음 | 범주 정의가 코드·프롬프트·정답 사이에서 하나가 아님 |
| D4 | 컨텍스트가 모자라면 CLE로 표시(표 1) | `run_eval.py`: ContextWindowExceededError 등 모든 예외에서 "No output generated." 문자열 파일을 씀. `calculate_scores.py`: JSON을 못 찾으면 예외를 삼키고 `continue`. **그 trace는 평균에서 빠짐**(`files_processed`에 안 셈) | 모델마다 평가된 trace 집합이 다르고, 한도가 작은 모델은 짧은(쉬운) trace에서 평가됨(`03` §5.1). 논문은 처리 방식을 적지 않음 |
| D5 | 148 trace 평가 | 정답 파일 `processed_annotations_gaia/a96c6811…json`이 후행 쉼표로 `json.load` 실패. 채점이 같은 `continue`로 그 trace를 건너뜀 | 이 trace(오류 5건)는 어떤 모델도 채점되지 않음. GAIA 유효 trace는 116 |
| D6 | 비추론 모델은 temperature 0, top-p 1, 추론 모델은 "API 기본값"(부록 A.3). 표 1은 추론 high | 코드: o1·o3·o4·anthropic·gemini-2.5 문자열이 모델명에 있으면 `reasoning_effort="high"`, 아니면 temperature 0. **모두 `max_completion_tokens=8000`** | 추론 모델은 이 한도에 추론 토큰이 포함될 수 있어 출력이 잘릴 위험(표 2의 정답 출력 길이 최대 5.4K). 잘렸을 때의 처리 기록 없음. 추정이며 확인 불가 |
| D7 | 논문 v1은 2025-05-13 | 코드 마지막 커밋은 그 다음 날 "Update eval prompt" | 표 1이 공개된 프롬프트·채점기로 나왔는지 확인할 수 없음(이전 버전일 수 있음) |
| D8 | 부록 표 5: GAIA 118 trace, 579 오류 | 공개 주석 GAIA 117 trace(파일 117개), 585 오류. 정답 위치 2건("Span ID not found for this shard")은 trace에 없음 | `03` §1 |
| D9 | 점수 ρ는 사람과 모델 overall의 Pearson(표 1 각주) | `calculate_scores.py`: 모델이 점수를 안 내면 **-1을 채워** 상관에 넣음. reliability는 `int(gen)`으로 소수를 버림. 사람 보안 점수는 모두 5라 Pearson이 NaN | 표 6의 보안 1.00은 이 코드로 나오지 않음(`03` §8) |
| D10 | 표 2(토큰 길이), 표 4(추론 강도 절제), 표 3(상관)의 계산 | 해당 스크립트 없음. 모델 출력(`results/`)도 저장소에 없음. 데이터는 HF에도 게이트 | 표 1–4, 6 모두 재현·재채점 불가. 라이브러리 `tiktoken`은 요구 사항에 있으나 길이 계산 코드는 없음 |

저장소 크기: clone 206 MB(trace 178 MB 포함). 공개 코드로 재현하려면 모델 API 호출이 필요해 하지 않았습니다.

## 2. 주장 검증 (C1–C12)

| # | 주장(위치) | 우리 검증 |
|---|---|---|
| C1 | 148 trace, 841 오류(§4, 초록) | **일치.** 공개 주석 GAIA 117 + SWE 31 = 148, 585 + 256 = 841 (`03` §1) |
| C2 | 표 5: GAIA 118 trace, 977 span, 579 오류, 383 고유 오류 span | **불일치.** 117 trace, 585 오류, 387 고유 오류 span, span 수는 정의 불명(펴면 3,579). 표 5의 오류 합 835가 본문 841과도 다름 |
| C3 | trace당 평균 5.68, 중앙값 5(그림 3b) | 일치(841/148 = 5.68) |
| C4 | Formatting + Instruction Non-compliance가 353개, 42%(§4.3) | 일치(철자 오류 1건 포함 353). 정규화 규칙에 따라 352 |
| C5 | 오류의 대부분이 High·Medium 영향, Output Generation의 44%는 Low(§4.3) | 일치. 전체 High·Medium 80%(GAIA 79, SWE 80). Output Generation 353건 중 Low 156 = 44.2% |
| C6 | 시스템 실행 오류는 드물다(§4.3) | 일치(31건, 3.7%, GAIA에 30건) |
| C7 | 주석 일치도가 높다(§4.2, A.7) | **지지되지 않음.** 수정률 5.3–5.6%만 있고 κ·독립 라벨 없음, 단위 불명(`03` §3) |
| C8 | 최고 모델 Gemini-2.5-Pro joint 18%(GAIA), 5%(SWE), 초록 11% | 표 1 값과는 일치. 11%는 두 분할 단순 평균 내림. 지표가 재현율형이라 모든 span 나열 예측기는 0.97(`03` §4) |
| C9 | 입력 길이는 한도에 근접하거나 초과(표 2) | 환산(추정)으로 GAIA 33%, SWE 81%가 200K 초과, 5–10개가 1M 초과로 방향 일치. 정확한 토큰 수는 재계산 못 함(토크나이저 필요) |
| C10 | 모든 성능 지표가 길이와 역상관(표 3) | 방향은 그럴듯하나 무작위 기준선이 비슷한 크기의 상관을 만들고 분할 교란이 있음(`03` §6) |
| C11 | 추론 강도를 낮추면 세 지표가 모두 감소(§5.1.5) | **표 4와 어긋남.** Joint는 0.092, 0.104, 0.071로 비단조. 유의한 것은 Loc. high 대 low뿐(`03` §7) |
| C12 | 모델 순위가 장문 맥락 벤치마크와 거의 일치(§5.1.2) | 근거가 약함. 순위 검정이 없고 모델 간 차이가 대부분 표본 오차 안 |

## 3. 학회·라이선스

- **학회:** NeurIPS 2025, ICLR 2026, ICML 2026 공식 목록(`orals-posters.json`)에서 제목 "TRAIL"과 "Trace Reasoning and Agentic Issue Localization"을 검색했고 해당 항목이 **없습니다**(유사 제목 VeriTrail은 다른 논문). 투고 중이거나 목록 밖이므로 "학회 표기 없음 (arXiv)"을 유지합니다(2026-12-05).
- **라이선스:** arXiv abs 페이지에서 CC BY 4.0 확인. PDF에서 copyright, ©, license 검색 결과는 본문 "MIT License"(데이터·코드) 한 줄뿐이고 회사 저작권 고지는 없음. 코드와 데이터는 MIT.
