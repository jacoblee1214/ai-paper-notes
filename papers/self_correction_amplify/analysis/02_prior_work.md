# 02. 계보, 가까운 대안, 이 저장소의 다른 분석과의 관계

## 1. 계보

| 흐름 | 대표 | 이 논문과의 관계 |
|---|---|---|
| 멀티모달 환각의 측정 | CHAIR(Rohrbach 외 2018), AMBER(Wang 외 2023), MMHal-Bench(Sun 외 2024), VideoHallucer(Wang 외 2024), 오디오 환각 AEHR(PANNs 이벤트 대조) | 지표는 전부 기존 것(부록 E, 표 12). 그러나 구현은 변형이 있다(`04` D1–D3) |
| 공기(co-occurrence) 환각의 원인 | Rohrbach 외 2018, Li 외 2023(POPE), Zhou 외 2024(객체 환각 분석), Datta·Sundararaman 2025 | 2절 동기 관찰이 인용한다. 같은 방향의 선행 관찰이 있고 새 메커니즘 증거는 아니다 |
| 추론 시점 수리·복호 | Volcano(자기 피드백 수정), Woodpecker(검출기 기반 5단계), DeGF(확산 생성 이미지로 대비 복호), VCD, AAD, TCD, BoN 재순위(CLIP, VisualPRM, CycleReward) | 이 논문의 비교 대상 전부(표 10). 공통점은 응답 조건 신호(Volcano·Woodpecker·DeGF)라는 점 |
| 구조화 사실 표현 | SPICE의 장면 그래프 삼중항(Anderson 외 2016) | 삼중항과 필드별 유사도(식 12)의 출처. 지지·충돌·위험은 이 논문이 정의 |
| 사실 단위 수리 | 논문 A절: 구조화 검증, 반증 예시 기반 수정 | 환각 판정을 사실 단위로 외부 검증하는 FActScore 계열이나 NLI 기반 판정자는 인용·비교되지 않았다 |
| 텍스트 자기 수정 문헌 | Self-Refine, Reflexion, CRITIC, "LLMs cannot self-correct", SCoRe | **논문은 인용하지 않는다.** 참고문헌에 이 계열이 없고 "self-correction"은 Volcano·DeGF 이름에만 쓰인다 |

## 2. 가까운 대안(구성 요소별)

| 구성 요소 | 논문 | 가까운 선행·대안 | 차이 |
|---|---|---|---|
| 입력과 출력의 독립 추출 | 식 4 | Woodpecker의 "핵심 개념 추출 → 검증 질문 → 검출" | Woodpecker는 외부 검출기로 입력을 읽고 TIGER는 같은 MLLM으로 읽는다. 부록 F.5(표 21)의 결정적 추출기 비교가 이 차이를 일부 다룬다(Grounding DINO 추출 CHAIRs .055 대 .050) |
| 위험 순위와 예산 선택 | 식 8, 9 | 오류 위치를 오라클이 주는 설정(`error_location_correction`) | 오라클 대 무작위 위치를 비교했지만 이 논문엔 무작위 선택 팔이 보고되지 않았다. 코드에는 `tiger_random_batch` 모드가 있으나 논문에 결과가 없다(`04` D5의 부수 관찰) |
| 결합 피드백이 피드백을 오염시킨다는 가설 | 식 3, 4.5절 | `self_repair`(피드백 출처가 수리 이득을 바꿈), `cannot_self_correct`(자기 평가가 정답을 오답으로 뒤집음) | 이 논문의 증폭 근거는 한 칸의 집계 비교다(`03` §2). 선행은 뒤집힌 문항 개수를 센다 |
| 수렴 정리 | 정리 3.1 | 반복 수정의 수렴·단조성 분석 일반 | 상수 ε, β, ξ를 가정하고 추정하지 않는다(`03` §10) |

## 3. 이 저장소의 다른 분석과의 관계

| 분석 | 무엇이 닿는가 | 이 논문과의 대조 |
|---|---|---|
| `cannot_self_correct/` | 라벨 없는 자기 수정은 향상이 없거나 하락(GPT-3.5 CSQA에서 정답 → 오답 486 대 오답 → 정답 71 등). 뒤집힌 문항의 개수가 핵심 측정 | TIGER 논문에는 **수정 전 맞던 것이 수정 후 틀려진** 개수가 없다. "증폭"을 평균 CHAIRs 차이로만 보고 |
| `critic/` | 도구 없는 자기 비판은 이득이 없거나 해롭고(21칸 중 12칸 구별 불가, 5칸 음), GSM8k ChatGPT에서 망침 41/956(4.3%)을 표에서 복원 | 그 문서의 w/o Tool 팔이 이 논문의 L1(도구 없는 결합 피드백)과 구조가 같다. 이 논문은 망침 비율을 복원할 표 자체가 없다 |
| `score_self_correct/` | 같은 모델 t1 대 t2를 짝지어 센 Δ c→i. 기본 모델 30.0%(79/263)가 정답 → 오답, SCoRe 2.3%(7/300) | 같은 문항의 수정 전후 짝 비교의 모범. 이 논문은 하지 않음 |
| `mr_dre/` | 개정 후 이전 내용 파손(Break), 같은 1회차 보고서에서 피드백 종류별 팔 | 보고서 단위. 피드백 종류별 파손 차이를 같은 출발점에서 비교한 점이 이 논문의 L1/L2/L3 구조와 닮았으나 LLM 판정자 사용 |
| `self_repair/` | 피드백 출처(GPT-4 대 자기)가 수리 이득을 바꾼다. 같은 예산에서 자기 수리 이득은 작다 | 이 논문은 "같은 호출 수 예산" 비교가 없다(`03` §7) |
| `error_location_correction/` | 오류 위치를 오라클이 주면 수정 정답률이 오르고 오라클 위치 > 무작위 위치 | 위험 순위로 사실을 고른다는 TIGER의 주장과 같은 계열이지만 무작위 선택 팔이 없다 |
| `self_correction_survey/` | 프롬프트 피드백만으로 성공한 연구가 드물다는 부재 진술과 그 반박 | TIGER의 피드백은 같은 모델이 만든 그래프를 외부 스코어러가 점수화하는 구조라 "프롬프트 피드백만"과 다른 범주다. 증거는 같은 모델의 추출이므로 독립 검증기는 아니다 |
| `validation_evidence/` | 검증 정보를 돌려주면 과정은 좋아지나 해결은 그대로 | 이 논문은 반대로 "과정(위험 점수)과 결과(CHAIR)"가 L1에서 어긋난 사례를 담는다(`04` D5의 선택 규칙) |
| `verify_before_commit/` | 같은 모델의 자기 감사가 무엇을 근거로 판정하는가 | TIGER의 G_X 추출도 같은 모델의 자기 읽기이므로 같은 질문이 걸린다 |
| `agentic_eval_randomness/`, `eval_error_bars/`, `statistical_precipice/` | 반복 실행과 표본 오차 | 이 논문은 3시드를 주장하지만 표본 수·시드 구조가 불명확(`03` §6) |

멀티모달 환각을 직접 다루는 분석 폴더는 이 저장소에 아직 없다(`prismatic_vlms/`는 VLM 설계 공간 논문이라 평가 대상이 다르다).

## 4. 자료 표

| 항목 | 값 |
|---|---|
| 논문 | arXiv:2606.00232, v1 2026-05-29 / v2 2026-08-30 / EMNLP 2026 Main(`2026.emnlp-main.641`, pp. 14747–14775, 부다페스트) |
| 논문 라이선스 | arXiv abs: CC BY 4.0. Anthology 항목: CC BY 4.0. Anthology PDF 첫 쪽에 "©2026 Association for Computational Linguistics" 판권 줄 |
| 공식 코드 | https://github.com/kzhao5/tiger, MIT, 별 2, 이슈 0, 마지막 push 2026-08-30, 크기 2.9 MB, 분석한 커밋 `ab70765`("fix acceptance date") |
| 결과 파일 | **없음**(요청 시 별도 배포, `04` D11) |
| 데이터 | COCO val2014(캡션·인스턴스), AMBER, MMHal-Bench(HF), Clotho(HF), VideoHallucer(HF), CrisisFACTS(NIST/TREC 약정, 재배포 불가). 저장소에는 COCO 1,000장·100장 목록과 VideoHallucer 쌍 jsonl만 있다 |
| 모델 | Qwen2.5-Omni-7B, LLaVA-1.5-7B(주), GPT-5.5(Azure), Gemini 3.5 Flash, Claude Haiku 4.5(부록 F.1) |
| 계산 | 단일 GPU(A100/H100/B200). 표본당 TIGER T=5는 약 199 s |
