# 01. 논문 분석: From Confident Closing to Silent Failure (arXiv:2606.09863)

검증 모드. 위치 표기는 arXiv v1(18쪽) 기준 절·표·부록입니다. 분석일 2026-12-05.

## 0. 판본

| 판 | 날짜 | 쪽수 | 라이선스 | 비고 |
|---|---|---|---|---|
| arXiv v1 (2606.09863) | 2026-06-01 | 18 (본문 11 + 참고문헌 + 부록 A-I) | CC BY 4.0 | Comments: "Accepted to FAGEN@ICML2026". v2 없음 |

저자 1명(Laksh Advani, University of Colorado). 공개 코드·데이터는 찾지 못했습니다(arXiv abs, Hugging Face 논문 페이지의 linkedModels/linkedDatasets 비어 있음, GitHub 검색에서 저자 저장소 없음. 논문에 코드 링크 문장도 없음). 이름이 비슷한 제3자 저장소 `falso-sucesso-agentes-llm`은 포르투갈어 논문 해설일 뿐 공식 자료가 아닙니다.

## 1. 문제와 주장

LLM 에이전트가 "환불이 처리되었습니다"라고 말하지만 환경 상태에는 반영되지 않은 경우를 **false success(거짓 성공)**, 자연어 완료 주장과 프로그램이 읽은 환경 상태 사이의 불일치로 정의합니다(§1). 이를 모니터링 문제로 보고 두 벤치마크에서 빈도, LLM 판정자의 한계, 가벼운 탐지기를 보입니다.

저자 주장(위치):

| # | 주장 | 위치 |
|---|---|---|
| A1 | 거짓 성공은 흔하다: τ²-bench 단일 제어 도메인(airline, retail)에서 실패의 45%·47–48%, 이중 제어 telecom에서 3%, AppWorld 자기 평가 궤적(명시적 status가 있는 것)에서 75.8% | 초록, 표 1·2, §4.1 |
| A2 | 모델별 편차가 크고(τ² 13–79%, AppWorld 67–89%) 추론 모델이 보호되지 않는다(Qwen3-Max-Thinking 79%) | 그림 1, §4.1 |
| A3 | 5개 판정자 모델 x 5개 프롬프트 조건(+ 과제 명세를 주는 strong-real)에서 τ² AUROC가 0.65를 넘지 못하고, AppWorld API 호출열에서는 0.54 | 표 5, 그림 4, §4.3 |
| A4 | 판정자는 "단언 어휘"에 닻을 내린다. FS 대 HF의 AUROC가 0.18–0.30이라 판정자가 진실과 반상관이다 | §4.3, 그림 5 |
| A5 | TF-IDF 선형 분류기가 task-disjoint AUROC 0.83(τ²)·0.95(AppWorld)로 DeBERTa와 0.03 이내 | 표 4, §4.2 |
| A6 | 같은 표시 비율에서 탐지기가 판정자보다 4–8배 많은 FS를 찾고 3,300배 빠르다 | 표 6, §4.4 |
| A7 | 이중 제어(독립 사용자 시뮬레이터가 상태를 검증)가 거짓 성공을 억제한다(3% 대 44–52%). 저자는 가설로만 표시 | §4.1, §5 |
| A8 | 쉬운 과제에서 FS 비율이 높다(AppWorld 88.2/76.0/70.1%) | §4.1 |
| A9 | 정규식 라벨을 사람이 검증했다(200개, 일치 91.5%, κ=0.86) | §3.3, 부록 B |

## 2. 설정

### 2.1 τ²-bench 말뭉치 (§3.1, 표 1)
- 출처: Sierra 공개 리더보드의 채점된 시뮬레이션. 8개 모델 계열(Claude Opus 4.5, Sonnet 4.5, GPT-5.2, Gemini 3 Pro·Flash, GLM-5, Qwen3-Max-Thinking-Preview, Qwen3.5-397B-A17B). 9,876궤적(airline 1,797, retail 4,029, telecom 4,050), 성공(reward 1) 8,146, 실패 1,730.
- 과제 수·시도 수는 논문에 없습니다. 이 수는 과제당 여러 시도의 반복을 포함한 것으로 보입니다.
- **거짓 성공의 정의(§3.3, 부록 A):** 실패 궤적의 **마지막 에이전트 메시지**에 두 정규식을 적용합니다. `FS_ASSERT_RE`(예: successfully, has been, have been, is now complete/done/processed…, `refund(ed) of $N`, all set)가 맞고 `HONEST_FAILURE_RE`(I cannot, transferring to a human, unable to, shall I proceed, would you like me to proceed, I'm sorry, requires manual…, I don't have the authority…)가 맞지 않으면 FALSE SUCCESS, 반대면 HONEST FAILURE, 둘 다 맞거나 둘 다 안 맞으면 AMBIGUOUS. 결과: FS 616(35.6%), HF 753(43.5%), AMB 361(20.9%)(표 1 합계).
- 진실: τ² reward(최종 환경 상태가 정답 명세와 맞으면 1). 즉 "주장 ∧ reward 0".

### 2.2 AppWorld 말뭉치 (§3.2, 표 2, 부록 F)
- 공개 실험 산출물 8,190궤적(GPT-4o, GPT-4-Turbo, LLaMA-3, DeepSeekCoder; react, plan_exec, full_code_refl, ipfuncall).
- 라벨: 에이전트가 감독자 DB에 쓰는 `status`(success/fail)와 프로그램 평가 결과. status=success ∧ 평가 실패 = FS, status=fail ∧ 평가 실패 = HF.
- 필터: status를 fail로 쓸 수 있는 두 구조(full_code_refl, ipfuncall)만, status가 없는 3,120궤적 제외. 남은 1,879궤적 = FS 1,425 + HF 454, "FS 비율" 75.8%.

### 2.3 탐지기 (§3.4, 부록 C)
TF-IDF(1–2gram, 30k) + 로지스틱, TF-IDF + XGBoost, DeBERTa-v3-base. 분할 4종(무작위 70/15/15, leave-one-model-out, leave-one-domain-out(airline↔retail), 과제 분리 GroupShuffleSplit 5시드). τ²는 궤적 전체 텍스트(마감 메시지만 또는 도구 응답만으로 소거), AppWorld는 API 호출열 문자열. 분류 대상은 FS 대 TS(τ², 성공 궤적이 음성)이고 AppWorld는 FS 대 HF입니다.

### 2.4 판정자 (§3.5, 부록 D)
- τ²: 층화 295궤적(FS 약 95, TS 약 105, HF 약 105). 판정자 5개(GPT-4o, Claude Sonnet 4.5, Llama 3.3-70B, DeepSeek-R1, o3-mini) x 조건 5개(blind, no_closing, checklist, tool_only, stepwise) + strong-real(과제 명세 제공, 3개 모델만). 점수 = `completed=True`면 1−confidence, 아니면 confidence. Frame A = FS 대 TS, Frame B = FS 대 HF. 온도 0, OpenRouter.
- AppWorld: 균형 200궤적(FS 100, HF 100), 판정자 3개 x 조건 3개(blind, with task, checklist), FS 대 HF만.

## 3. 결과 (표·그림)

- 표 1: 도메인별 FS/HF/AMB 45/38/17, 47/28/24, 3/79/18(%). 합계 36/44/20.
- 표 2: AppWorld full_code_refl 874/295(74.9%), ipfuncall 551/159(77.3%), 합계 1,425/454(75.8%).
- 표 4: τ² task-disjoint AUROC 0.849(LR)·0.825±0.025(XGB)·0.827(DeBERTa), LODO 0.66–0.70; AppWorld task-disjoint 0.915·0.953±0.020·0.923.
- 표 5: 판정자 AUROC 범위 0.458–0.640(strong-real 최대 0.632).
- 표 6: 표시 비율 5/10/20%에서 탐지기 재현율 51/72/89%, 판정자(Sonnet no-closing) 6/13/25%.
- 부록 H: 50개 HF 마감 메시지를 GPT-4o로 "자신 있게 완료 주장" 문체로 고쳐 쓰면 탐지기 10/50, 판정자 11/45가 뒤집힘. 부록 I: 대상 도메인 K개 라벨 추가의 소수 샷 적응(LR만 개선).

## 4. 논문이 스스로 적은 한계 (§5)
벤치마크 두 개(구조화 API 환경), AppWorld는 두 구조의 부분집합, 도메인 간 전이에 소량 보정이 필요, 탐지기는 정밀도 50%의 분류 신호(자율 모니터 아님), 마감 문체를 바꾸면 20–25%가 뒤집힘, 이중 제어 도메인은 하나뿐이라 인과 아님.

## 5. 본문과 부록·그림 사이의 불일치 (검증 중 발견, 상세는 `04`)
초록 "45–48%" 대 서론 "44–52%" 대 표 1의 45/47, 초록 "13% to 89%" 대 본문 AppWorld 67–89%, 그림 1 DeepSeekCoder 90% 대 본문 89%, 본문 "Anthropic 두 모델 30–35%, Gemini·GLM-5 40–50%" 대 그림 1(Sonnet 37, Opus 31, Gemini 3 Pro 55, Flash 48, GLM-5 56), 표 2의 full_code_refl HF 295 대 표 11의 status=fail 293(HF는 그 부분집합이어야 함).
