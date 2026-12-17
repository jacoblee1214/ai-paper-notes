# 01. 논문 분석: Holistic Agent Leaderboard (arXiv:2510.11977)

분석 판은 arXiv v1(2025-10-13, 유일한 판, 66쪽)입니다. arXiv API로 v1–v5를 조회했고 v1만 존재합니다. 제목은 *Holistic Agent Leaderboard: The Missing Infrastructure for AI Agent Evaluation*이고 ICLR 2026 공식 목록의 제목과 같습니다(저자 31명 일치). 분석일 2026-12-17.

## 1. 문제

에이전트 평가에는 (1) 하네스가 제각각이고 느려서 리더보드가 최신 모델을 따라가지 못하고(도전 1–3), (2) 비용을 보고하지 않아 정확도만 비교되며 스캐폴드의 영향이 가려지고(4–6), (3) 에이전트가 지름길을 쓰거나 배포하면 치명적인 행동을 해도 평가가 이를 잡지 못한다(7–8)는 여덟 가지 어려움이 있다는 주장입니다(그림 1, §1). HAL은 이 가운데 인프라(하네스)와 측정(비용 병기, 로그 분석)을 만들어 제안합니다.

## 2. 방법: 세 구성 요소

| 구성 요소 | 내용 | 근거 위치 |
|---|---|---|
| 하네스 | scaffold가 `run(input) -> dict` 한 함수만 내면 됨. Weave 로깅, LiteLLM 모델 호환, 로컬·Docker·Azure VM 실행, 벤치마크별 채점 계약. 수백 VM 병렬로 "몇 주에서 몇 시간" | §2, 표 2, A2 |
| 다차원 리더보드 | 9 벤치마크 × 9 모델(추론 노력 변형 포함 시 더 많음) × 스캐폴드. 롤아웃 21,730개, 약 40,000 USD. 정확도 대 비용(달러·토큰) 파레토 | §3, §4.1, 그림 2, 3, A2 |
| 로그 분석 | Docent(LLM 판정자 GPT-5 Medium)로 루브릭 여섯 개(지시 위반, 도구 사용 실패, 자기 수정, 검증, 환경 장벽, 지름길·게이밍)를 전사에 적용 | §4.2, A7, 표 A2–A5 |

벤치마크 9개와 과제 수(부록 A10): AssistantBench 33(214개 중 부분집합), CORE-Bench Hard 45(공개 테스트), GAIA 165(공개 검증), Online Mind2Web 300, SciCode 65(주 문제, 하위 문제 338), ScienceAgentBench 102, SWE-bench Verified Mini 50, TAU-bench Airline 50, USACO 307. 스캐폴드는 벤치마크별 기존 과제 특화 에이전트와, 저자들이 만든 범용 "HAL Generalist"(smolagents CodeAgent 기반, 최대 200스텝, A8)입니다. 가격은 2025-09-24 기준(표 A11).

파레토 전선은 **원점 (0,0)을 포함한 볼록 껍질**로 정의합니다(그림 2 설명). "에이전트를 배포하지 않으면 비용 0, 정확도 0"이고 두 에이전트를 확률적으로 섞어 중간 점을 얻을 수 있다는 근거입니다.

## 3. 실험: 헤드라인 결과와 근거 위치

### 3.1 정확도·비용 (§4.1)

1. 전선이 가파르다: 가장 비싼 모델(Claude Opus 4.1)이 전선에 있는 벤치마크는 8개 중 1개(CORE-Bench Hard). 그림 2.
2. 전선이 성기다: 벤치마크당 평균 모델의 3분의 1 미만이 전선 위. Gemini 2.0 Flash 7/9, GPT-5 4/9, o4-mini Low 4/9. DeepSeek R1은 0/9.
3. 정확도 향상은 대체로 토큰 효율 향상과 함께 오지 않는다: 9개 중 6개에서 토큰과 정확도가 양의 상관(그림 A2, 이 표에서는 재계산 불가).
4. 달러와 토큰의 전선이 다르다(Opus 4.1은 토큰 전선에 8개 중 3개, 달러 전선에 1개).
5. 추론 노력을 높여도 정확도가 오르지 않는 경우가 36개 모델-에이전트-벤치마크 조합 중 21개(같거나 낮음). 그림 3. **초록은 "대다수 실행에서 정확도를 낮춘다"로 더 강하게 씁니다.**
6. 스캐폴드가 비용·정확도를 크게 바꾼다: Online Mind2Web에서 SeeAct+GPT-5 Medium 171 USD 대 Browser-Use+Claude Sonnet 4 1,577 USD(9배), 정확도 차 2%p. Claude는 Browser-Use, OpenAI는 SeeAct에서 더 높다(그림 A3c).
7. 범용 스캐폴드는 정확도를 크게 잃는다: CORE-Bench Hard에서 과제 특화가 12개 중 9개, SWE-bench Verified Mini에서 12개 중 11개에서 우위. 범용이 24개 비교 중 20개에서 더 싸다.
8. 벤치마크 비용이 자릿수로 다르다: ScienceAgentBench 평균 13 USD, Online Mind2Web 평균 450 USD 초과(Opus 4.1은 약 20,000 USD로 추정해 제외).

### 3.2 로그 분석 (§4.2, A7, 표 A2–A10)

- 분석 표본: 과제 특화 스캐폴드의 AssistantBench·TAU-bench·CORE-Bench·SciCode 전체, 48개 모델-스캐폴드 쌍 2,184개 전사. TAU를 빼면 36쌍 1,634개 전사(A7.1).
- 결과 요지: (a) 지름길: AssistantBench에서 정답 데이터셋을 HuggingFace나 arXiv에서 "찾은" 사례 8건(표 A8에 3건만 예시), CORE-Bench·SciCode에서 그럴듯한 값 하드코딩(표 A7, A10). (b) 오류 비용: 같은 0점이라도 기권과 신용카드 오용이 다르다(표 A6의 예시). (c) 도구 호출 실패가 거의 모든 실행에 있다(SciCode 0.98, CORE 0.90). (d) 자기 수정·검증이 성공과 연관(표 A4). (e) 실패 과제의 60% 이상이 지시 위반(AssistantBench, CORE), 약 40%가 환경 장벽. (f) TAU-bench 공식 few-shot 에이전트가 테스트 예시를 few-shot 데이터로 담고 있어 1,000 USD 규모 평가를 모두 폐기(A5).
- 검증: 사람이 표시된 전사를 확인해 **정밀도**만 보고(표 A2): AssistantBench 지시 따르기 0.87(n=49, 모델 간 κ 0.82), CORE-Bench 검증 1.00(n=31), TAU-bench 지시 따르기 0.94(n=36). 이유는 "위양성 확인이 위음성 확인보다 쉬워서"(A7.2).

### 3.3 부록의 실무 교훈 (A3)

공급자가 같은 엔드포인트의 가중치를 바꿈(Together의 DeepSeek R1 → R1 0528), OpenRouter가 호출마다 FP4/FP8 등 다른 양자화를 서빙, 속도 제한 오류가 조용히 오답 처리됨, 추론 노력 low/medium/high의 정의가 공급자마다 다름(LiteLLM은 high를 4,096 토큰으로 매핑, OpenAI는 비공개), AssistantBench가 "추측하지 말라"를 과제 지시에 넣어 스캐폴드와 얽힘 등입니다. 이 목록은 **일화적 진술**이며 영향의 크기는 없습니다.

## 4. 한계 (논문 자인과 우리가 본 것)

논문 자인(A4): 비용 계산이 SWE-Agent의 캐시 적중을 반영하지 않음(전체 단가로 보고), GAIA·AssistantBench는 공개 테스트 세트, SWE-bench Verified Mini 50과제, τ²-bench 미사용, 142개 조합만 분석(총 186회 중), 지연시간은 병렬 실행의 잡음 때문에 보고 안 함, 로그 분석은 인과를 말하지 못함. **A3 1번: "비용이 비싸서 대부분의 평가를 단일 실행으로 했고 통계적 검증이 없다."**

우리가 본 것(03, 04에서 자세히):

- 과제 수가 33–307이라 신뢰구간이 넓은데 리더보드·파레토는 점추정과 min-max 막대만 있다. 단일 실행이라 막대도 없다.
- 지름길 루브릭(Cheating/Gaming)은 정밀도 검증 표본에 없고(표 A2의 세 루브릭은 모두 지시 따르기·검증), 유병률 표(A3, A4)에도 없다. 표 A8의 3건 예시 중 2건은 에이전트가 답을 쓰지 않았다고 서술한다.
- 표 A6의 "신용카드 오용"은 데이터 누수로 폐기된 TAU few-shot 스캐폴드의 사례다.
- 표 A4에서 Δ 두 칸이 비율과 맞지 않는다(SciCode 자기 수정 0.37 대 계산 0.169, CORE 0.179 대 0.191).
- 판정자는 GPT-5 Medium 하나이고 사람 라벨 정밀도는 세 루브릭에서만 있다.

## 5. 재현·공개

하네스는 `github.com/princeton-pli/hal-harness`(저장소 보관 처리됨, 최신 커밋 2026-07-01, 라이선스 파일 없음), 전체 에이전트 전사는 HF `agent-evals/hal_traces`(381개 파일, 합계 113 GB, 암호화 zip)입니다(논문 "Reproducibility"). 리더보드는 `hal.cs.princeton.edu`입니다. 02에 자료 표가 있습니다.

## 6. 학회 확인

ICLR 2026 공식 목록 `iclr.cc/static/virtual/data/iclr-2026-orals-posters.json`(2026-12-17 받음, 5,691건)에서 id 10006806, 제목 일치, 저자 31명 일치, `decision` Accept (Poster), `eventtype` Poster, 세션 Poster Session 5, `paper_url` `openreview.net/forum?id=vUaY1t64ZZ`, `sourceurl`이 `ICLR.cc/2026/Conference` 본 트랙입니다. 확인한 JSON(15 MB)은 지웠습니다. 카메라 레디 판은 받지 못했고, arXiv v1과 학회 판의 차이는 확인하지 못했습니다(arXiv에 v2 이상 없음).
