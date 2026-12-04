# 02. 계보와 관련 연구: DataComp-LM (arXiv:2406.11794)

## 1. 계보: 구성 요소별 출처

논문이 직접 인용한 출처입니다(§2, §4, 부록 B, J, L).

| 구성 요소 | 출처 | 이 논문에서 바뀐 점 |
|---|---|---|
| "데이터만 바꿔 겨루는 벤치마크" 틀 | DataComp(Gadre 외 2023, 이미지-텍스트), DataPerf | 언어 모델용으로 가져옴. 풀 240T 토큰, 400M–7B(§2) |
| 모델 기반 품질 필터 | GPT-3의 분류기 필터(Brown 외 2020), CCNet의 perplexity 필터, DFN(Fang 외 2023, 데이터 필터링 네트워크) | fastText 이진 분류기에 **지시형 데이터를 양성 예시**로 쓰는 새 선택(§4.4) |
| 휴리스틱 필터 | RefinedWeb(Penedo 외 2023) | 그대로 채택하고 재현(§4.1) |
| 텍스트 추출 | resiliparse, trafilatura(RefinedWeb), Common Crawl WET | 추출기 비교로 resiliparse 선택(§4.2) |
| 중복 제거 | MinHash(Broder), 접미사 배열(Lee 외 2022), Dolma의 Bloom 필터 | "BFF"로 수정한 Bloom 필터, 10샤드, 10TB 이상으로 확장(§4.3, 부록 L) |
| 학습 레시피 | Wortsman 외(2023, 작은 규모 대리 실험), Gadre 외(2024, 과학습), OpenLM | 규모별 HP 고정(표 10)(부록 F) |
| 평가 도구 | LLM-Foundry(MosaicML) 평가 모음 | CORE 22개를 "저분산"으로 선정(§3.5) |
| 규모 설계 | Chinchilla(Hoffmann 외 2022) | 토큰 = 20 × 파라미터 × 배수(§3.2) |
| 분류기 필터의 대안 | PageRank, SemDedup(Abbas 외), AskLLM(Sachdeva 외), BGE 임베딩 분류기, top-k logits | 표 4로 직접 비교(§4.4) |

**가까운 대안(데이터 쪽)**: C4, The Pile, RefinedWeb, Dolma, RedPajama(-V2), FineWeb(·FineWeb-Edu), SlimPajama. 비교 대상 중 FineWeb·FineWeb-Edu는 부록 G.2·표 8에서 직접 나옵니다.

## 2. 이 저장소의 다른 분석과의 관계

- `fineweb/`(91번, arXiv:2406.17557)가 같은 질문의 형제 논문입니다(§3).
- `small_scale_proxies/`(arXiv:2309.14322, Wortsman 외): DCLM의 학습 레시피(qk-LayerNorm, z-loss, 학습률 민감도 관점)의 출처. `03` §5.2의 "HP가 데이터 순위에 영향"을 읽는 틀입니다.
- `eval_error_bars/`(arXiv:2411.00640), `little_power/`(arXiv:2010.06595): 평가에 오차 막대를 붙이는 틀. `03` §4의 문항 SE 계산이 그 관점입니다.
- `test_set_contamination/`(arXiv:2310.17623): DCLM은 오염을 "MMLU·HellaSwag 문장을 포함한 문서를 제거하고 재학습해 점수가 안 내려가는지"로만 점검합니다(§4.6, 표 7). 이 방식의 검출력은 부록 O의 플래그 비율(DCLM-Baseline 0.007%)을 보면 낮고, 그 폴더의 증명 방식과 다른 접근입니다.
- `data_constrained/`(90번, 같은 묶음, 진행 중)와는 데이터를 반복할 때의 스케일링 법칙이라는 다른 질문입니다. 비교는 90번이 끝난 뒤.

## 3. FineWeb(91번)와의 비교

두 논문은 같은 달(2024-06)에 독립적으로 나왔고 둘 다 "웹 데이터를 어떻게 걸러 사전학습 데이터를 만드는가"를 다룹니다. 정리는 `fineweb/README.md`와 `fineweb/analysis/03_analysis.md`를 기준으로 했습니다.

| 항목 | FineWeb(91번) | DCLM(92번) |
|---|---|---|
| 목표 | 최고의 공개 데이터셋과 만든 과정 공개 | 데이터 선별용 **벤치마크**와 그 위의 기준선 |
| 절제 모델 | 1.71B 하나, 28B 토큰(단계 절제), 350B(최종 확인) | 412M–6.9B 다섯 규모, 8B–276B 토큰(`03` §1) |
| 평가 | 8개 벤치마크의 `acc_norm` 평균(1000문항으로 자름, 집계 점수) | CORE 22개 + EXTENDED 53개의 **중심화 정확도**(무작위 기준선 보정)와 MMLU 5-shot |
| MMLU 방식 | LightEval, 정답 문장 로그우도(cloze) | LLM-Foundry, 선택지 글자 로그우도(부록 G.2) |
| 시드·오차 | 모델 2개 평균이라고만 서술, 오차 막대 없음 | **시드 반복 없음**(§6이 인정), 오차 막대 없음 |
| 공개 평가 자료 | `eval_results.csv`(350B, 실행 7개) | `exp_data`(평가 JSON 156개, 과제별 점수)와 416행 DB. 3B 규모는 없음 |
| 중복 제거 | **덤프별** MinHash(전역보다 낫다고 결론) | Bloom 필터(BFF), 샤드 수가 많을수록 토큰 수율이 늘고 샤딩이 성능을 돕는다는 보고를 FineWeb로 인용(부록 L.2.2 [129]) |
| 품질 분류기 | Llama-3-70B가 매긴 교육성 0–5 주석 46만 개로 학습한 임베딩 위 선형 회귀, 임계값 3 | fastText 이진 분류기, 양성 = **OpenHermes-2.5(합성 지시 데이터) 10만 + ELI5(Reddit, 사람이 쓴 글) 10만**, 음성 = RefinedWeb 재현판 무작위 20만, 상위 10% |
| 정답의 성격 | LLM 주석 그 자체(사람 판단과의 일치는 아님) | 라벨이 아니라 "출처"(지시형·설명형 글 대 일반 웹). 사람 품질 판단은 부록 N에서 따로 시험해 상관이 약하다고 보고 |
| 필터 후 잔량 | FineWeb-Edu 1.3T / 15T = 8.7% | DCLM-Baseline 3.8T / 240T = 1.6%, 필터만으로 상위 10% |
| 이득의 위치 | 집계 이득이 MMLU·ARC·OBQA 세 과제의 몫(`fineweb` `03` V15) | 이득 과제 17–20개에 퍼짐, 상위 5개가 약 70%, 7B-1x에서 BoolQ 하나가 26%(`03` §5.5) |
| 단계별 이득의 잡음 | 마지막 두 단계는 잡음 폭(`fineweb` `03` V12) | 필터 사이 비교는 일부가 잡음 폭(`03` §5.1) |
| 오염 점검 | 없음 | 문서 제거 후 재학습(표 7), 플래그 비율 비교(표 25) |

**분류기 양성 데이터의 성격.** 흔히 "사람 지시 데이터"처럼 요약되지만, 논문 참고문헌 [165]는 OpenHermes-2.5를 "An open dataset of synthetic data for generalist LLM assistants"라고 부릅니다. 양성 20만 중 절반이 합성(LLM 생성) 데이터이고(논문 본문은 "synthetic"이라고만 적고 생성 모델은 적지 않음, 공개 설명으로는 GPT-4 출력이 대부분이지만 이 분석에서 확인하지 않았습니다) 절반(ELI5)만 사람이 쓴 글입니다. 따라서 DCLM의 fastText 필터도 "LLM이 만든 글과 닮은 문서를 고르는" 성격이 있어 FineWeb-Edu의 Llama-3 주석과 거리가 멀지 않을 수 있습니다(추정, 두 분류기가 같은 문서를 얼마나 고르는지는 확인하지 못했습니다). 단 DCLM은 라벨을 문서에 달지 않고 출처의 분포를 학습한다는 점, 음성이 "RefinedWeb 무작위"라는 점이 다릅니다.

**결론의 일치.**
- 둘 다 휴리스틱 필터와 중복 제거를 한 뒤 **분류기 필터가 한 단계 더 큰 이득**을 준다고 봅니다. DCLM 표 8: 7B 0.28T에서 FineWeb-Edu(CORE 41.9, MMLU 37.3) 대 DCLM-Baseline(CORE 48.9, MMLU 50.8). 같은 도구로 같은 규모에서 측정한 직접 비교이지만 학습률이 달랐고(FineWeb-Edu 2e-3, DCLM 1e-3) 한 번씩입니다(`03` §8.2).
- 둘 다 필터가 데이터를 크게 줄입니다(8.7%, 1.6%). FineWeb 쪽은 이 비율이 큰 학습에서 문제가 될 수 있다는 Nemotron-CC의 지적(`fineweb` `04` C3)에 해당합니다.

**결론의 불일치 또는 긴장.**
1. **평가 도구가 순위를 가릅니다.** DCLM 부록 G.2는 LightEval(FineWeb의 도구)로 재면 FineWeb-Edu 7B-2x와 DCLM 7B-2x가 비슷하게 나오고 LLM-Foundry로 재면 약 10점 벌어진다고 보고합니다. 큰 모델들의 MMLU가 LightEval에서는 0.43–0.44로 "눌려" 구별이 안 된다는 설명입니다(Gemma-7B, Llama3-8B, Mistral-7B가 LLM-Foundry에서는 0.56–0.62). 같은 데이터 쌍이 도구에 따라 "같다"와 "10점 차이"로 갈립니다. FineWeb 분석의 "MMLU는 cloze 방식"이라는 단서와 직접 연결됩니다.
2. **잡음에 대한 태도.** FineWeb은 모델 2개 평균과 1000문항 절단을 알리고 CSV로 단계별 이득을 검증할 수 있게 했습니다. DCLM은 시드 반복이 없고 공개 평가 DB에 "순수 시드 반복"이 없습니다(`03` §4). 두 논문 모두 "한 번의 실행" 위에서 순위를 말합니다.
3. **중복 제거의 척도.** FineWeb은 전역 중복 제거가 오히려 해롭다고 보고했고, DCLM은 샤드를 늘릴수록(덜 전역적일수록) 토큰 수율이 늘고 성능이 같거나 약간 낫다고 보고했습니다. 방향이 일치합니다(DCLM이 FineWeb을 인용).
4. **평가 묶음의 성격.** FineWeb의 8개는 상식·지식 객관식 위주라 필터 이득이 시험형 과제 세 개로 모입니다. DCLM의 CORE에는 언어 모델링·생성 형식 과제(Jeopardy, QA Wikidata, LAMBADA, Dyck, CS Algorithms, Operators, Repeat Copy Logic, SQuAD, CoQA)가 9개 들어 있어 이득이 더 넓게 퍼지지만 BoolQ처럼 기준선 보정이 큰 과제의 영향이 큽니다(`03` §5.5).

## 4. 이후·동시기 연구와의 관계 (초록 수준)

아래는 논문 본문과 arXiv 초록(2026-12-04 API)만 근거로 합니다. 이 논문들의 본문은 읽지 않았습니다.

| 논문 | 관계 | DCLM 결론과 닿는 지점 |
|---|---|---|
| **A Bitter Lesson for Data Filtering**(arXiv:2605.19407, 271번, NeurIPS 2026 스포트라이트) | 초록: "고계산·데이터 희소 영역의 새 스케일링 연구에서 충분한 계산이 있으면 **최고의 필터는 필터 없음**이고, 충분히 학습된 큰 모델은 저품질·방해 데이터를 견디고 오히려 '나쁜' 데이터에서 이득을 본다" | **DCLM의 핵심 결론(모델 기반 필터링이 열쇠)에 대한 가장 직접적인 후속 긴장.** DCLM의 이득은 7B-1x(0.14T)·7B-2x(0.28T)와 1B-1x에서 측정한 것이고, 최종 모델도 2.6T 토큰입니다. 파라미터당 377토큰으로 과학습이지만 "데이터가 부족해질 만큼의 반복"은 아닙니다(풀 240T, 사용 3.8T). 두 결과가 직접 반박인지는 271번 본문의 실험 영역(데이터 희소) 대비 DCLM이 데이터 풍부 영역에 있다는 점에서 **적용 범위가 다르다**고 보는 것이 안전합니다. 판단은 초록 수준이므로 본문 확인 전에는 인용 시 "초록이 …라고 주장"으로만 쓰십시오 |
| **Nemotron-CC**(arXiv:2412.02595, 226번) | 이 논문의 related work가 DCLM의 후속이라고 직접 언급. 초록은 FineWeb-Edu·DCLM이 "공격적 모델 기반 필터링으로 벤치마크 이득을 얻었으나 데이터의 약 90%를 버려 장기 학습에 부적합"하다고 평가(`fineweb` `02` §4 인용) | DCLM-Baseline의 3.8T는 풀의 1.6%. 15T급 장기 학습에서 토큰이 모자란다는 지적과 닿음. 대안은 분류기 앙상블, 합성 재작성 |
| **WebOrganizer**(논문 [180], §2) | DCLM 벤치마크나 선별 전략 위에서 구축했다고 논문이 언급 | 본문 미확인 |
| **OLMo-2**(논문 [121], §2) | 같은 문장에서 DCLM 선별 전략을 이어 쓴 후속으로 언급, 95번 `olmo/`가 이 저장소에서 다룰 예정 | 본문 미확인 |
| **Data Mixing Laws**, **Scaling Laws for Mixture Pretraining Under Data Constraints** | reading_list 3축 ★★. DCLM의 "섞으면 해롭다"(표 6, 24)와 직접 비교할 후보 | 본문 미확인 |

## 5. GitHub·자료 표

| 자료 | 주소 | 라이선스 | 별 | 마지막 push | 메모 |
|---|---|---|---|---|---|
| DCLM(벤치마크, 처리·학습·평가 코드와 실험 결과) | github.com/mlfoundations/dclm | MIT | 1,486 | 2025-09-09 | HEAD `361714bdd60b`를 `repo/`에 얕게 clone(294 MB, 정적으로만 읽음). `exp_data/`(평가 JSON), `assets/DCLM_model_database.csv`(416행)를 `data/`로 복사해 `03`에서 재계산 |
| OpenLM(학습 프레임워크) | github.com/mlfoundations/open_lm | MIT | 538 | 2025-06-06 | 읽지 않음 |
| LLM-Foundry(평가 모음) | github.com/mosaicml/llm-foundry | Apache-2.0 | 4,465 | 2026-03-25 | 읽지 않음 |
| DCLM-Baseline 1.0(HF 데이터셋) | huggingface.co/datasets/mlfoundations/dclm-baseline-1.0 | CC-BY-4.0 | - | - | 3.8T 토큰, 받지 않음. 다운로드 175,153(2026-12-04) |
| DCLM-Pool 1B-1x(HF) | huggingface.co/datasets/mlfoundations/dclm-pool-1b-1x | CC-BY-4.0 | - | - | 받지 않음 |

별과 마지막 push는 `gh api`, 라이선스·다운로드는 HF API 결과(2026-12-04)입니다. 사전학습 데이터셋 자체는 받지 않았습니다.
