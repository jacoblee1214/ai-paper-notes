# 04. 코드 대조와 주장 검증

공식 저장소 `ysymyth/ReAct`(MIT, 커밋 6bdb3a1, 마지막 push 2024-02-06)를 `repo/`에 얕게 clone해 정적으로만 읽었습니다. 실행, 설치, API 호출은 하지 않았습니다. 저장소는 README의 설명대로 **GPT-3 프롬프트 코드**이고, 논문의 주 결과(PaLM-540B)와 CoT-SC, 결합 규칙, 미세조정 코드는 없습니다.

## 1. 코드 대조 (D1–D10)

| # | 논문 | 코드 | 판정과 영향 |
|---|---|---|---|
| D1 | 표 1 ReAct HotpotQA 27.4, FEVER 60.9. 표 5 PaLM HotpotQA 29.4 | README "PaLM-540B (paper)" 행: HotpotQA 29.4, FEVER 62.2, ALFWorld 70.9, WebShop 40. GPT-3 행: 30.4, 54, 78.4, 35.8 | **불일치.** README의 29.4와 62.2가 표 1의 ReAct(27.4, 60.9)와 다르고 GPT-3 HotpotQA가 30.4(논문 표 5는 30.8). 어느 쪽이 맞는지 정할 근거가 저장소에 없음(`03` §1.1) |
| D2 | HotpotQA 하위 표본(부록 A.1: 500개), 질문만 입력 | `idxs = list(range(7405)); random.Random(233).shuffle(idxs); for i in idxs[:500]`. 모델 `text-davinci-002`, 온도 0, `max_tokens=100`, 최대 7 사고-행동 단계(`range(1, 8)`) | **일치(GPT-3 판).** 무작위 시드 233, 7,405 = HotpotQA dev 전체. 하위 표본은 전체와 유형 분포가 같음(`03` §7). 표 1의 문항 수는 알 수 없음 |
| D3 | FEVER 500개 하위 표본(README) | 같은 `idxs = list(range(7405))`를 그대로 씀. FEVER paper_dev는 9,999개 | **복사 오류.** 500개가 파일 앞 7,405개(74.1%)에서만 뽑힘. 레이블 분포는 균형이라 편향 증거는 없음(`03` §7) |
| D4 | FEVER ReAct는 5단계 후 CoT-SC로 후퇴(Sec 3.2, "7과 5단계") | FEVER notebook의 ReAct 루프도 `range(1, 8)` = 7단계 | 코드에 후퇴 규칙 자체가 없으므로 5단계 설정을 코드로 확인할 수 없음 |
| D5 | ALFWorld: 6개 프롬프트 순열, best of 6, Act, ReAct-IM(Sec 4, 표 3) | notebook은 ReAct 한 개 프롬프트 쌍(`react_{v}_1 + react_{v}_0`, 6개 순열 중 하나)만 134게임에 돌리고 최대 49 단계(`range(1, 50)`). `think:` 행동도 단계로 셈 | **부분.** 프롬프트 파일에는 유형마다 `react_*_0..2`와 `act_*_0..2`가 있어 6개 순열을 만들 수 있고, 18개 Act 프롬프트가 모두 대응하는 ReAct 프롬프트의 행동 열에서 생각만 뺀 것임을 확인했음(`prompt_check`). 그러나 6개 순열 반복, best of 6, ReAct-IM 프롬프트(`im` 키 없음)는 저장소에 없음. 단계 한도 49는 논문에 없고, 생각이 한도를 소비해 ReAct에 불리 |
| D6 | WebShop: 한 샷 프롬프트, 500 테스트 지시(Sec 4) | `run_episodes(prompt1, 500)`, `fixed_0..499`, 단일 프롬프트·단일 실행. 단계 15(생각 포함), 맥락을 마지막 6,400자로 절단, 서버가 외부 IP(`http://3.83.245.205:3000`)로 하드코딩, AssertionError는 0점 | **일치하지만 논문에 없는 설정이 있음**: 맥락 절단, 15단계, 오류 0점, 외부 서버 의존. 저장된 출력은 점수 63.8, 성공률 35.8%, 오류율 0.0(GPT-3) |
| D7 | 환경: Wikipedia API(search는 첫 5문장 또는 유사 항목 5개, lookup은 다음 문장, finish) | `wikienv.py`가 `en.wikipedia.org`를 **실시간 스크레이핑**(`requests` + BeautifulSoup). `search`는 첫 5문장, 실패 시 `Similar: [상위 5개]`, `lookup`은 키워드를 포함한 문장을 순서대로 | **동작 일치.** 고정 스냅샷이 아니라 시점에 따라 결과가 달라져 재현성이 낮음. 논문이 직접 "라벨이 낡았다"고 쓴 것(부록 A.2)과 같은 원인 |
| D8 | HotpotQA 평가는 EM | `normalize_answer`(소문자, 구두점·관사 제거, 공백 정리) 후 완전 일치. 단계 한도 안에 `finish`하지 않으면 `finish[]`(빈 답)로 처리해 오답 | 일치. 한도 초과는 ReAct 단독 줄에서 틀린 것으로 셈(ReAct→CoT-SC는 이 경우에 후퇴) |
| D9 | 퓨샷 예시: HotpotQA 6개, FEVER 3개, ALFWorld 유형마다 3개(그중 2개 사용), WebShop 한 샷 | `webthink_simple6`(6개), `webact_simple6`(6), `cotqa_simple6`, `webqa_simple6`, FEVER 각 3개, ALFWorld 유형마다 3개, WebShop 1개 | **일치.** 모든 방법 프롬프트가 같은 예시에서 만들어졌음(Act는 ALFWorld에서 18/18 확인) |
| D10 | CoT-SC 21 표본(온도 0.7), 결합 규칙 두 개, PaLM, 미세조정 3,000 궤적 | 없음 | **재현 불가.** PaLM은 비공개이고 결합 규칙·CoT-SC·미세조정 코드가 없음. GPT-3 `text-davinci-002`는 구형 완성 모델이라 현재 사용 가능 여부를 확인하지 않았음 |

FEVER notebook에 GPT-3 실행 출력이 있습니다(500개 모두, 정확도 54.0%, NEI 재현율 29.6%, `03` §5). HotpotQA·ALFWorld notebook의 셀에는 출력이 남아 있지 않습니다.

## 2. 주장 검증 (C1–C13)

판정: 재현됨 / 부분 / 약함 / 반박 후보 / 검증 불가. 이후 문헌은 별도 표시가 없으면 arXiv 초록 수준으로만 읽었습니다(`02` §2).

| # | 주장 (위치) | 판정 | 근거와 단서 |
|---|---|---|---|
| C1 | ReAct가 Act보다 두 지식 과제에서 낫다 (Sec 3.3, 표 1) | **약함(문항 수 의존)** | 차는 HotpotQA +1.7, FEVER +2.0%p. n=500이면 구분 불가(z 0.6), 전체 dev면 유의(z 2.3, 2.9). 논문이 문항 수를 적지 않음(`03` §1) |
| C2 | HotpotQA에서 ReAct가 CoT보다 약간 못하다 (27.4 대 29.4) | **약함** | n=500이면 차이 없음(z −0.7), 전체면 유의(z −2.7). 라벨 모호성 보정 불확실성이 이보다 큼(`03` §2) |
| C3 | FEVER에서 ReAct가 CoT보다 낫다 (60.9 대 56.3) | **약함, 그림 2와 불일치** | 그림 2의 CoT 선은 59.3(차 1.6%p). 표 1의 값이 맞다면 n=500에서 z 1.5 |
| C4 | 최선은 ReAct와 CoT-SC의 결합이고 CoT-SC를 "유의하게, 일관되게" 앞서며 3–5개로 21개에 도달 (Sec 3.3, 그림 2) | **부분** | 결합이 ReAct 단독과 CoT보다 낫다는 방향은 안정적(HotpotQA 짝 z 2.3 이상). CoT-SC 대비 이득은 HotpotQA +0.8(CoT-SC→ReAct)과 +1.7(ReAct→CoT-SC)로 n=500에서 구분 불가이고 논문에 검정이 없음. "3–5개"는 HotpotQA에서 맞고 FEVER에서 경계. 비용(호출 수·토큰)은 비교되지 않음(`03` §1.4) |
| C5 | 환각이 CoT의 주된 실패(56%)이고 ReAct는 더 근거가 있다 (표 2, Sec 3.3 A) | **재현됨(대비), 정의 단서** | 50개 환산 28 대 0, Fisher p ≈ 4×10⁻¹¹. 단 범주가 비대칭이고 ReAct 실패 줄이 50개로 환산되지 않음(합 99%). 주석자 수·일치도 없음. "거짓양성 14% 대 6%"는 p = 0.32로 구분 불가 |
| C6 | 미세조정하면 ReAct가 네 방법 중 최선이고 작은 모델이 큰 모델의 프롬프트를 이긴다 (그림 3, Sec 3.3) | **부분** | ReAct 대 Standard·CoT는 유의(z 2.5 이상). ReAct 대 Act는 구분 불가(+1.1, +1.3%p). 8B 미세조정 대 62B 프롬프트 +1.6%p는 n=500에서 표본 오차 안. 후속 FireAct(2310.05915, 초록)가 비슷한 방향(에이전트 궤적 미세조정의 이득)을 보임 |
| C7 | ALFWorld에서 ReAct가 Act와 BUTLER를 크게 앞선다 (표 3, 절대 34%) | **재현됨(방향), 크기 단서** | 71 대 45(z 4.5), 57 대 37(평균 대 최선, z 3.35)으로 표본 오차 위. 그러나 34%p는 best-of-6 대 best-of-8이고 평균 기준은 약 20%p. 프롬프트 퍼짐이 23%p(`03` §3). Act 평균 미보고 |
| C8 | ReAct가 ReAct-IM보다 낫다 (71 대 53, 6유형 중 5유형) | **부분** | best 줄만 유의(z 3.1). 평균 줄은 57 대 48, p = 0.18이고 유형별은 6유형 중 2유형만 p < 0.05. ReAct-IM 프롬프트가 저장소에 없음(D5) |
| C9 | 생각이 행동을 이끌고 사람이 읽고 고쳐서 제어할 수 있다 (A9, 그림 5, 부록 A.3) | **검증 불가 / 반박 후보** | 근거는 일화 하나(생각 두 개 편집)입니다. 후속 "Brittle Foundations"(2405.13966, 초록)는 성능이 생각의 내용과 교차 구조에 거의 영향받지 않고 예시-질의 유사도에 좌우된다고 보고합니다. 충실성 문헌(13번 `../cot_faithfulness/`, 33번 `../unfaithful_cot_explanations/`)은 CoT가 사후 합리화일 수 있음을 보입니다. ReAct의 생각이 행동의 원인인지는 이 논문이 재지 않았습니다 |
| C10 | WebShop에서 한 샷 ReAct가 IL·IL+RL보다 절대 10% 높다 (표 4) | **재현됨(방향), 단서** | 40.0 대 29.1·28.7(z 3.7–3.8). 단일 프롬프트·단일 실행, 기준선 값 일부가 500문항 정수 개수가 아님. 코드는 맥락 절단과 15단계 한도 사용(D6) |
| C11 | ReAct 프롬프팅은 다른 대형 모델(GPT-3)에서도 효과적이다 (부록 A.1, 표 5) | **부분(선택 보고)** | 보고된 두 과제(HotpotQA, ALFWorld)에서는 GPT-3가 높음. README의 FEVER 54, WebShop 35.8은 PaLM보다 낮고 논문에 없음. 표 5의 PaLM 29.4는 표 1과 불일치 |
| C12 | ReAct는 닫힌 루프에서 추론과 행동을 합친 첫 LLM 시연이다 (Sec 4) | **새로움 주장, 한정** | Inner Monologue가 선행이고 논문도 인정(차이는 생각의 종류). WebGPT·SayCan과도 겹치므로 "생각을 행동 공간의 원소로 일반화해 여러 과제에 보였다"로 인용하는 편이 안전(`02` §1) |
| C13 | 외부 정보를 쓰는 ReAct는 환각이 적어 신뢰할 수 있다 (Sec 3.3) | **부분** | 환각 감소(C5)는 지지됨. 그러나 거짓양성 6%(정답이 환각된 추론에서 나옴)가 남고, 검색 결과 오류가 실패의 약 23%를 만든다는 보고(ReAct 실패 줄의 문제 단서 포함). FEVER GPT-3 실행에서 NEI 재현율 29.6%는 "증거가 없다"를 선언하지 못하는 방향의 오류 |

## 3. 이후 문헌이 확인·수정한 것

| 연구 | 확인 | 수정 |
|---|---|---|
| Brittle Foundations of ReAct (2405.13966, 초록) | 예시 의존성(유사 예시가 있으면 성능이 오름) | 생각의 내용과 교차 구조가 성능을 이끈다는 해석을 반박. 본문 미확인이라 크기와 조건은 모름 |
| FireAct (2310.05915, 초록) | 에이전트 궤적 미세조정의 이득 | 검색 API가 Google이고 GPT-4가 궤적을 만든 점이 다름 |
| 13번 `../cot_faithfulness/`, 33번 `../unfaithful_cot_explanations/` | CoT 설명이 모델 결정의 실제 이유가 아닐 수 있음 | ReAct의 생각에 직접 적용한 연구는 이 분석에서 확인하지 못함 |
| `../agentic_eval_randomness/`, `../agents_that_matter/` | 에이전트 벤치마크의 단일 실행·선택 보고 문제 | ReAct의 best-of-6 보고와 문항 수 미기재에 해당 |

## 4. 라이선스, 학회, 재현

- **라이선스:** arXiv abs 페이지에서 CC BY 4.0 확인(2026-12-05). PDF에서 `©`·copyright·license 검색 결과 없음(저자 소속 Google Research 표기만). 코드는 MIT.
- **학회:** ICLR 2023 구두. 공식 목록 `iclr.cc/static/virtual/data/iclr-2023-orals-posters.json`에서 제목과 저자 7명을 확인했고 decision "Accept: notable-top-5%", eventtype Oral입니다(id 12647, iclr.cc/virtual/2023/oral/12647, OpenReview WE_vluYUL-X). 같은 제목의 포스터 항목(id 11003)도 같은 decision으로 있습니다(2026-12-05). reading_list의 "ICLR 2023 △"를 ✓로 올립니다.
- **재현:** 모델 추론, 환경 실행, API 호출은 하지 않았습니다. PaLM-540B는 비공개이고 공개 코드는 GPT-3 판이며 환경이 실시간 Wikipedia와 외부 WebShop 서버라서, 같은 조건의 재현은 어렵습니다. 
