# 01. 논문 분석: Speculative Decoding: Performance or Illusion?

Xiaoxuan Liu*, Jiaxiang Yu*, Jongseok Park, Ion Stoica, Alvin Cheung (UC Berkeley). arXiv:2601.11580. **MLSys 2026 구두 발표**(Proceedings of Machine Learning and Systems 8, 1719–1741쪽). 분석일 2026-12-07.

## 0. 판본과 학회

| 판 | 날짜 | 쪽수 | 비고 |
|---|---|---|---|
| arXiv v1 | 2025-12-31 | 20 | 제목 같음. 초록 끝: "Our simulator is available at …/SpecDecode-Bench/simulator" |
| arXiv v2 | 2026-03-18 | 22 | 초록에 "code for profiling and simulator". SGLang 트리 검증(§3.2의 Fig. 2), 부록 B 아티팩트 설명 추가 |
| **MLSys 2026 proceedings (분석 판)** | PDF 생성 2026-04-20 | 23 | `proceedings.mlsys.org/paper_files/paper/2026/hash/554e056f…`. "Copyright 2026 by the author(s)" |

세 판 모두 제목이 같습니다(`Speculative Decoding: Performance or Illusion?`). **더 늦은 판인 proceedings를 분석하고 커밋합니다**(`paper/paper.pdf`, 15.7 MB). arXiv v2는 대조용으로만 `.scratch/`에 둡니다.

**v2 → proceedings 변경(우리가 본문을 단어 단위로 대조한 결과, 의미가 있는 것만)**

1. **§3.1에 실험 설계 문장이 생겼습니다.** "각 요청을 여러 번 복제해 목표 배치 크기를 맞춘다. 이는 배치 안 요청 길이를 같게 해 요청이 비슷한 때에 끝나고 유효 배치 크기가 안정되는 steady-load 설정을 만든다. 프롬프트 이질성은 요청 500개의 평균으로 반영한다." (공개 코드의 `prompts = [prompt] * batch_size`와 일치, `04` D2)
2. **각주 3(새로 생김): ShareGPT는 held-out 벤치마크가 아닙니다.** EAGLE/EAGLE-3 가중치가 ShareGPT를 포함한 혼합 데이터로 학습되어 ShareGPT 결과는 낙관적일 수 있다고 인정합니다.
3. **트리 검증(SGLang)과 GLM-4.5-Air MTP 결과가 본문에서 부록(A.2.2, A.2.1)으로 갔습니다.** MTP는 "현재 측정은 MTP의 잠재력을 덜 대표한다"며 본문 주장에서 뺐고, 위치별 수락률이 0.92 → 0.68 → 0.38에서 0.91 → 0.67 → 0.38로 바뀌었습니다.
4. **§8.1에 "적응(adaptive) 제안 길이" 휴리스틱이 추가**되었습니다(Fig. 8, 17): 길이 5에서 시작해 모두 수락되면 +2, 아니면 −1(최소 1). 출처는 Hugging Face assisted generation 블로그(Gante 2023).
5. **§8.2의 결합 오라클이 바뀌었습니다.** 소제목이 "An Adaptive Approach to Achieve Optimal Speedup"에서 "Potential of Combining Complementary SD Methods"로, 결과 문장이 "최선의 고정 전략 대비 up to a 2.2× further speedup"에서 "**1.6× further speedup**"으로 바뀌었습니다. Fig. 10은 두 패널(InstructCoder, GSM8K)이 되고 **방법 전환 오버헤드 추정치를 반영한 음영 구간**이 생겼습니다. **그러나 §1의 "4.9×"는 그대로 남았고**, Fig. 10의 InstructCoder bs=1 별 마커는 약 4.34입니다(`03` §6).
6. 지연시간 기준 속도 향상(부록 Fig. 20, 21)이 추가되었습니다. Table 1에서 bs=8 행이 빠졌고, EAGLE를 EAGLE3로 고쳐 쓴 곳이 많습니다(Fig. 9, 10, 18, 19).
7. 사소한 것: GSM8K 수락률 "75%" → "around 76%", 감사의 글에 NSF·DOE·DARPA 과제 번호.

**학회 확인(2026-12-07).** `mlsys.org/static/virtual/data/mlsys-2026-orals-posters.json`에서 같은 제목의 두 항목이 있습니다.

| id | eventtype | decision | 세션 | 비고 |
|---|---|---|---|---|
| 3782 | Oral | (비어 있음) | Research Track Oral Presentation: LLM Serving 5, 2026-05-21 09:00–09:15 PT | `/virtual/2026/oral/3782`, 슬라이드 PDF 있음, related_events에 3559 |
| 3559 | Poster | Conditional Accept | Poster Session 3 (포스터 6번) | OpenReview `fzkqtezFEi` |

구두 발표가 확인되고(reading_list 14절의 2026-12-05 기록과 같음), 포스터 항목의 decision이 "Conditional Accept"로 남아 있어 공식 목록 자체는 최종 채택 표기를 따로 두지 않습니다. proceedings 쪽 존재(권 8, 1719–1741쪽)가 최종 게재의 근거입니다. 인용은 MLSys 2026 proceedings 기준으로 합니다.

## 1. 문제와 주장 요약

- **문제.** 기존 speculative decoding(SD) 평가는 (i) 연구 시제품 구현, (ii) 배치 크기 1, (iii) 평균 지연 같은 상위 지표 위주라 실제 서빙 성능을 예측하기 어렵다(§2 "Problems of Existing Benchmarks").
- **방법.** vLLM(v0.10.1.1, 일부 v0.11.1rc1)에서 n-gram, EAGLE, EAGLE-3, 초안 모델, MTP를 H100(80 GB)에서 6개 데이터셋과 4개 모델로 잰다. SGLang v0.5.9로 트리 검증을 따로 잰다. 시간·메모리 분해(§5), 위치·요청·데이터셋별 수락 길이(§6), n-gram 사례 연구(§7), 시뮬레이터 기반 이론 상한(§8).
- **기여로 내세운 것**(§1): 프로덕션급 평가, 속도 향상과 병목의 분해, 이론 상한.

## 2. 측정 설정(분석 대상 숫자)

| 항목 | 값 | 위치 |
|---|---|---|
| 엔진 | vLLM v0.10.1.1(Qwen3-8B 초안 모델, GLM MTP는 v0.11.1rc1), 트리는 SGLang v0.5.9 | §3.1, Table 5 |
| GPU | H100 80 GB. 8B는 1장, 70B·106B는 4장(TP=4). SXM/PCIe 미기재(감사의 글에 NVIDIA DGX 기증) | §3.1, 감사의 글 |
| 모델 | Llama3.1-8B-Instruct, Llama3-70B-Instruct, Qwen3-8B(비추론·추론), GLM-4.5-Air-106B | §3.1 |
| 기법 | n-gram(3·5, lookup 3–7), EAGLE(3), EAGLE-3(3), 초안 모델(Llama3.2-1B, Qwen3-0.6B; 3), MTP(3). 체인 검증, 트리는 SGLang에서 k=6·21 | §3.1, Table 6 |
| 데이터셋 | CNN/DailyMail, ShareGPT, InstructCoder, GSM8K(최대 출력 8K), AIME22–24, GPQA-Main(32K) | §3.1, Table 5 |
| 배치 크기 | 비추론 1–128(그림은 1, 16, 64, 128), 추론 1–16, GLM 1–4, 분해는 최대 512 | Table 5 |
| 디코딩 | temperature 0, top-p 1 | §3.1 |
| 지표 | 토큰 처리량(생성 토큰/초)의 비. 부록에 요청 지연 기준도 있음 | §3.1, Fig. 20–21 |
| 반복·분산 | **그림에 오차 막대 없음.** 요청 500개 평균. 같은 구성의 반복 실행 없음(공개 코드로 확인, `04` D8) | Table 5, §3.1 |
| 코드 | `SpecDecode-Bench/{vllm, simulator, specdecode-bench.github.io}` | 초록, 부록 B |

## 3. 방법과 식

- **식 (1)(§4.1)**: E[speedup] = (1 − α^{k+1}) / ((1 − α)(kc + 1)). Leviathan 외(2023)의 식이고, 각주 4가 "k+1개 동시 평가가 토큰 하나 생성과 시간이 같다는 가정은 메모리 한계에서 성립하고 연산 한계로 넘어가면 깨진다"고 적습니다. c는 초안 방법 한 번의 순전파 시간 대 목표 모델 순전파 시간입니다.
- **시간 분해(§5.1)**: 초안, 검증, 거절 샘플링, 기타 오버헤드. 검증 비중 42–95%, 초안(EAGLE) bs=1에서 12–20%, bs=512에서 3–7%, 샘플링 < 1.7%, vLLM 오버헤드 3–12%.
- **메모리(§5.2, Table 2, 부록 A.3)**: 정적과 토큰당 KV를 모델 사양으로 계산. 우리가 식을 다시 계산했습니다(`03` §8).
- **수락 길이 측정(§6)**: 데이터셋마다 요청 최대 200개, 단계마다 최대 20개를 제안시키고 "한 단계에서 목표가 생성할 토큰 수"(수락 + 보너스 1개)를 기록한 뒤 **하나만 전진**해 위치별 값을 얻습니다. 즉 위치별 g는 "그 위치에서 시작했다면 최대 몇 토큰을 받았나"입니다.
- **이론 상한(§8)**: 위치별 g를 알면 단계마다 정확히 g−1개를 제안하는 **오라클**을 둡니다. 시간은 공개 시뮬레이터가 적합한 계수(`04` D9)로 계산하고, 두 방법(EAGLE3, n-gram)의 위치별 max를 고르는 Oracle Combine을 추가로 둡니다.

## 4. 실험과 결과(논문의 서술)

| 결과 | 위치 | 우리 판정 |
|---|---|---|
| 모든 SD 변형이 모든 워크로드에서 기준선보다 빠르다 | §1 "Across all workloads", §3.2는 "most configurations" | 39개 계열 중 3개가 bs=128에서 1× 미만(`03` §1) |
| 배치가 커지면 상대 속도 향상이 줄고 큰 모델일수록 더 줄어든다 | §3.2, Fig. 1 | 확인(39/39 단조 감소). 큰 모델이 더 줄어드는 방향도 확인 |
| EAGLE-3이 대체로 최선, 초안 모델은 70B에서 최선, n-gram은 코드 편집에서 최선 | §3.2 | Fig. 1 점으로 확인(`03` §1). 단 차이가 작은 칸은 분산 정보가 없음 |
| 트리 검증은 bs=1에서만 이득, bs=64에서 k=21 트리는 1× 미만 | §3.2 → 부록 A.2.2, Fig. 13 | 확인(`03` §4.3). roofline 모형과 교차점이 같은 크기 |
| 검증이 시간의 42–95% | §5.1, Fig. 3 | 그림 수치는 읽지 않음. 모형과 방향 일치 |
| 수락 길이는 위치·요청·데이터셋에서 크게 다르다 | §6, Fig. 4–6, Table 4 | 우리가 공개 트레이스로 다시 봄(`03` §3) |
| BLEU > 0.6이면 n-gram이 모든 배치에서 EAGLE을 이긴다(최대 +53%, n=5에서 +100%) | §7, Fig. 7, 16 | Llama-8B·Qwen에서 성립, **70B에서는 성립하지 않고**, 최대값은 **요청 4개**(`03` §5) |
| 오라클 상한과 고정 길이 사이에 큰 격차(n-gram, InstructCoder, bs=1에서 2.75× 대 2.1×) | §8.1, Fig. 8 | 시뮬레이터 재현 120점이 그림과 0.2%(중앙값) 일치. 격차 확대는 상대 8/8, 절대 6/8 |
| Oracle Combine 최대 4.9× | §1 | 공개 코드의 비용 모형에서는 재현되지만 proceedings Fig. 10(EAGLE 초안 비용 반영)은 약 4.34(`03` §6) |

## 5. 한계(논문이 인정한 것과 우리가 본 것)

**논문이 인정한 것**
- ShareGPT 낙관 가능성(각주 3, 새로 추가).
- 출력 길이가 배치·SD에 따라 달라지는 비결정성(§3.1, Table 1) → 처리량으로 정규화.
- 오라클 가정 세 가지(§8.2): 완벽한 방법 선택, 완벽한 수락 길이 예측, EAGLE의 KV 유지 비용 무시.
- MTP는 첫 모듈 재사용으로 대표성이 낮다(부록 A.2.1).
- BLEU 분석은 프롬프트 전체와 출력 전체의 겹침만 본다(§7 끝).

**우리가 본 것(요약, 근거는 03·04)**
1. **"배치"가 같은 프롬프트 B개의 복제**이고 오프라인 일괄 호출입니다. 이질적인 요청, 도착 과정, 꼬리 지연, 동시 요청 사이의 수락 길이 차이가 없습니다. "프로덕션급 엔진" 위의 **합성 부하**입니다.
2. **단일 실행**(요청마다 1회, 오차 막대 없음)이고 속도 향상은 "요청별 처리량의 평균 대 평균"입니다. 데이터셋 하나(InstructCoder, bs=1)에서 집계 방식만으로 9% 달라집니다.
3. **70B가 더 빨리 무너지는 이유 설명("4 GPU라서 이미 연산 한계")이 roofline 산술과 맞지 않습니다.** 연산 한계 진입 지점(토큰 수)은 TP와 무관합니다.
4. **헤드라인 수치 일부가 작은 표본에 기댑니다**(BLEU 상위 구간 n=4).
5. 같은 논문 안에서 **4.9×(§1) 대 약 4.34(Fig. 10)**, **"75%" 대 "around 76%"** 같은 판 간 불일치가 남았습니다.
