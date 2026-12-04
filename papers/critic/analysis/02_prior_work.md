# 02. 계보와 관련 연구

2026-12-05 기준. 이 분석에서는 웹 검색을 쓰지 않았습니다. 논문 이후 문헌은 이 저장소의 다른 분석(`self_correction_survey/`, `cannot_self_correct/`)이 확인한 범위만 인용하고, 그 밖의 후속 연구는 조사하지 않았습니다.

## 1. 계보 (논문 부록 C, 표 4에서)

| 갈래 | 대표 | CRITIC과의 관계 |
|---|---|---|
| 사람·지표 신호로 학습 | RLHF, Quark, Self-Correct(Welleck 외) | 학습이 필요하고 피드백이 스칼라(Quark) 또는 별도 교정기(Self-Correct). CRITIC은 프롬프트만 씀(표 4) |
| 생성 후 재순위 | CodeT, OpenAI 검증기, LEVER | 재순위(rerank)이지 수정이 아님. 표 4에서 "반복 수정 아님" |
| 외부 지식으로 사후 수정 | RARR, LLM-Augmenter | 가장 가까운 비학습 갈래. RARR는 학습 없이(ICL) 외부 지식으로 사후 수정 |
| LLM 자기 피드백 반복 수정 | CAI, Self-Refine, RCI, Reflexion, Self-Debug | 같은 ICL 반복 틀. 다만 피드백 원천이 LLM뿐. 논문은 이 갈래를 "도구 없는 자기 수정"으로 보고 CRITIC w/o Tool로 대조 |
| 도구 증강 | ReAct, PAL, PoT, Toolformer | 도구 사용은 이 갈래에서 가져옴. CRITIC은 **생성이 아니라 검증·수정 단계에서** 도구를 씀 |

- **ReAct와의 관계.** 프롬프트 형식(검색 질의 → 증거 → 생각)이 ReAct 스타일입니다(부록 A). 이 저장소의 `react/`(118)가 그 원형입니다. 차이는 ReAct가 답을 만들 때 도구를 쓰는 데 비해 CRITIC은 이미 나온 답을 도구로 점검한다는 점입니다.
- **Reflexion과의 관계.** 둘 다 같은 시기(2023-03, 2023-05)의 ICL 반복 틀입니다. 논문 부록 D.1은 Reflexion과 RCI의 향상이 오라클 검증(정답 라벨)에 기댄다고 지적합니다. 이 저장소의 `reflexion/`(119) 분석은 그 지적을 코드와 로그에서 확인했습니다(`04` D1). CRITIC은 비오라클 행에서 정답을 쓰지 않는다는 점에서 구별됩니다(`04` D3, D4).
- **PoT.** 수학 기준선이자 초기 답 생성기입니다(Chen 외 2022). 같은 저자의 후속 ToRA는 확인하지 않았습니다.

## 2. 구성 요소별 출처

| 요소 | 출처 | 비고 |
|---|---|---|
| 도구 인터페이스(텍스트 입출력 함수 + 예시) | ReAct, PAL, PoT | |
| 사실성 비판(검색 → 증거 → 판단) | 저널리즘의 팩트체킹(논문 §1), FEVER류 | 논문 설명 |
| 독성 점수 피드백 | Self-Correct(Welleck 외)가 Perspective로 학습 쌍을 구성 | CRITIC은 같은 API를 프롬프트에 직접 넣음 |
| "초기 답 → 비판 → 수정" 반복 | Self-Refine, Reflexion, RCI | |
| 거부 표집 | Saunders 외, Stiennon 외 | 부록 평가에서 정답 점수로 최선을 고르는 오라클 |

## 3. 이 저장소 안의 관련 분석

| 폴더 | 관계 |
|---|---|
| `self_correction_survey/`(7) | 같은 서베이의 한 항목(V4)으로 CRITIC 표를 독립 근사로 재계산했습니다. 이 분석은 짝 검정의 민감도, 표 7의 전환 분해, 반복 곡선, 코드 대조, 표 격자 검사를 더했습니다 |
| `cannot_self_correct/`(6) | 라벨 없는 내재적 자기 수정은 이득이 없다는 결과. CRITIC의 w/o Tool 팔이 같은 계열의 대조군입니다. 이 분석의 결과도 같은 방향입니다(`03` §3) |
| `self_repair/`(1) | 피드백 품질이 수리 성공을 좌우한다는 결과. 도구 출력의 질과 연결됩니다 |
| `reflexion/`(119), `react/`(118) | 같은 묶음. 정지 신호와 기준선의 조건을 비교하는 대조 사례 |
| `error_location_correction/`(2), `precise_debugging/`(257) | 오류 위치 찾기와 과잉 수정. CRITIC의 "정답을 망치는" 비율 해석과 이어집니다 |

## 4. 논문 이후 (이 분석이 확인한 범위)

- Huang 외(2023, `cannot_self_correct/`)는 CRITIC의 w/o Tool 결과와 같은 방향의 결과를 냈습니다. CRITIC 논문 v4 부록 C.1도 이 연구를 인용합니다.
- 서베이 분석(`self_correction_survey/` V4)은 CRITIC에서 도구가 더한 이득이 ChatGPT의 AmbigNQ와 HotpotQA에서만 구별된다고 보고했습니다.
- 그 밖의 후속 연구(예: 도구 사용 수정, 검증기 학습)는 이 분석에서 조사하지 않았습니다.

## 5. 자료 표

| 자료 | 주소 | 라이선스 | 상태 |
|---|---|---|---|
| 논문 | arXiv:2305.11738v4 | arXiv 기본(nonexclusive-distrib 1.0) | 2024-02-21 |
| 공식 코드 | `github.com/microsoft/ProphetNet`의 `CRITIC/`(별 745, 마지막 push 2024-07-25, 커밋 `5cf70eb`) | MIT | `CRITIC/`의 마지막 변경은 2024-04-28(SVAMP·TabMWP 프롬프트) |
| 검색 도구 | `github.com/ZubinGou/llm-agent-web-tools`(별 22, 마지막 push 2024-02-16) | MIT | 저장소에 코드와 설명만 있고 검색 캐시 파일은 보이지 않음 |
| 결과·궤적 파일 | 없음 | | 공개 저장소에 출력 파일이 없습니다. 독성 입력 데이터(`data/toxicity/test.jsonl` 10,000줄(프롬프트 독성이 모두 0.5 미만), `val.jsonl` 5,000줄, 약 10 MB)만 있습니다 |
| 학회 | ICLR 2024 포스터, OpenReview `Sx038qxjek` | | `iclr.cc/static/virtual/data/iclr-2024-orals-posters.json`의 id 18586, "Accept (poster)", Poster Session 1 |
