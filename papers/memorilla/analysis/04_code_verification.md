# 04. 논문 ↔ 코드 대조

대상: `snap-stanford/memorilla` 커밋 `084bd1a`(2026-11-25 push), Apache-2.0. 정적으로만 읽었고 설치·실행·가중치·데이터 다운로드는 하지 않았습니다. 읽은 파일: `memorilla/memory.py`, `llm.py`, `benchmarks.py`, `metrics.py`, `evaluate_baselines.py`, `configs/*.yaml`, `docs/*.md`, `rl/README.md`, `rl/aggregate.py`, 루트 README.

## 일치 (K)

| # | 논문 | 코드 |
|---|---|---|
| K1 | 식 3: 슬롯이 질문에 교차 어텐션, 잔차 + LayerNorm | `query_cond_attn`, `query_cond_norm` |
| K2 | 식 4: 사전 정규화 교차 어텐션과 FFN 블록 2개, 문서에 LayerNorm | `cross_attn_layers`, `ffn_layers`, `doc_norm`, FFN 확장 4배 |
| K3 | 식 5: LayerNorm 후 선형 투영(편향 있음) | `memory_projection` |
| K4 | 식 6: 메모리 토큰이 입력 임베딩 자리를 대체, 디코더 불변 | `llm.py` `inject_memory`(`<|memory|>` 위치 치환), 디코더는 bf16 고정 |
| K5 | 슬롯 16, 헤드 8, Xavier, 드롭아웃 0.1 | `memory.py` 기본값 |
| K6 | 파라미터 수 190,190,080 / 194,123,776 | 코드의 층 구성에서 손으로 센 값과 정확히 일치(`03` §1) |
| K7 | 3단계 학습, 학습률 3e-4, 3e-4, 1e-4, 5에폭, 유효 배치 | `configs/stage*.yaml`(Stage 3의 batch 2 x 누적 8 x GPU 4 = 64) |
| K8 | 평가 분할 크기(PMv2 5,000, PV4 4,237, FactKG 9,041, TriviaQA 500, NQA 10,557, PubMedQA 100, LaMP-4 1,925, LaMP-7 1,500) | `docs/evaluation.md` 표 |
| K9 | 정답 토큰에만 손실 | `llm.py` 레이블 -100 규약 |
| K10 | TextWorld: K=8, 학습은 모듈만, GRPO G=16, clip 0.2, 학습률 5e-4, 평가 3롤아웃 온도 0.6, avg@k·pass@k | `rl/README.md`, `rl/aggregate.py` |

## 차이와 의문 (D)

| # | 논문 | 코드·문서 | 영향 |
|---|---|---|---|
| D1 | 전체 문맥은 32,768 한도에서 YaRN 4배를 쓰며 PMv2 일부, TriviaQA·NQA 일부, **PV4 전부**에 적용(부록 C) | PMv2는 40,960 문맥 YaRN 없음, **PV4는 65,536과 YaRN 2배**, TriviaQA·NQA 131,072 YaRN 4배(`benchmarks.py`, `docs/evaluation.md`) | 전체 문맥 기준선의 설정이 논문 서술과 다름. YaRN 확장은 짧은 입력 성능을 낮출 수 있어 전체 문맥 수치(PV4 59.12 등)가 약해졌을 가능성(미측정) |
| D2 | NQA의 10.8%만 "가장 이른 청크를 버린다" | 긴 프롬프트는 **채팅 프롬프트 전체의 앞쪽부터** 자른다(시스템 프롬프트와 채팅 머리글이 먼저 사라짐)(`evaluate_baselines.py`, 문서). FactKG·PubMedQA·LaMP-7은 8,192, LaMP-4는 32,768 한도 | 잘린 입력에서 템플릿이 깨진 기준선이 섞였을 수 있음. `context.json`의 적합률로 확인 가능 |
| D3 | "텍스트를 넣는 기준선은 벤치마크마다 한 프롬프트 템플릿을 공유" | 기준선 프롬프트(시스템 프롬프트, 형식 접미, 예시)는 Memorilla 평가 프롬프트와 다름. 예: FactKG는 기준선만 few-shot "True/False" 접미를 쓰고 Memorilla는 PERSONA 프롬프트(`docs/evaluation.md`, `benchmarks.py`) | 방법 간 프롬프트 차이가 점수에 섞임(같은 프롬프트로의 민감도 없음) |
| D4 | §3.3은 임베딩 최근접 보기 채점을 PMv2와 PV4에만 설명 | 코드는 **FactKG에도** `choice` 채점(생성문을 임베딩해 보기와 코사인 최근접)을 씀 | FactKG 84.33의 채점 방식이 본문 서술과 다름. 정확 일치 채점과의 차이는 미측정 |
| D5 | 기준선 9종 | 공개 코드의 기준선은 닫힌 책, RAG-k, 전체 문맥뿐. **Mem0, MemoRAG, xRAG, LLMLingua-2, ComMer 코드는 없음**(저장소 전체 grep) | 표 11의 가장 강한 기준선(MemoRAG, xRAG)이 이 코드로 재현 불가 |
| D6 | PV4, PMv2는 다중 과제 체크포인트(Stage 3)에서 5에폭 더(표 5) | `personalization_pmv2.yaml`은 `runs/stage3/epoch-04`에서 이어감. 그러나 README 체크포인트 표는 pv4, pmv2를 "Stage 1에서 시작, `single_task.yaml`"이라 적고(그 설정의 기본 시작은 Stage 2), 공개 Stage 3은 `epoch-00` | 어느 체크포인트가 표 11의 44.60, 66.65를 낸 것인지 문서만으로 불명. 선택 기준은 "검증 손실"(표 4)뿐 |
| D7 | TriviaQA 검증 분할(17,944)에서 시드 23으로 500개를 테스트로 사용 | Stage 3 학습의 검증 집합에 TriviaQA 검증 분할이 포함되고(`train.py`는 설정된 모든 데이터의 validation을 합침), 데이터 문서는 TriviaQA를 train/validation/test로 나열하고 평가는 `test`(500)를 읽음(500이 검증 17,944의 부분집합인지는 데이터를 받지 않아 확인 못 함) | 논문 서술대로면 500개가 검증 손실(체크포인트 선택)에도 쓰였을 가능성. 데이터를 받아 겹침을 세어야 확인 가능 |
| D8 | "시드 23, 탐욕 디코딩으로 재현 가능"(재현성 문장) | `docs/evaluation.md`는 bf16과 vLLM 배치 때문에 실행마다 몇 십분의 1점, 긴 생성은 1점 가까이 달라진다고 명시 | 단일 실행의 1점 안쪽 차이(TriviaQA +0.4, LaMP-7 +1.5, PV4 -1.2, NQA -1.2)는 잡음 크기 |
| D9 | PubMedQA, LaMP는 다중 과제 체크포인트를 그대로 씀 | 데이터 설정에 PubMedQA, LaMP-4, LaMP-7은 train/test만 있고 검증 분할이 없음. 평가 분할이 LaMP는 개발 분할 | 이 셋은 선택 기준 없이 공통 체크포인트라 선택 편향은 작음. 반대로 검증 부재로 과적합 감시가 안 됨 |
| D10 | RL: 메모리 모듈에 자기 어텐션 1층 추가(부록 G.1) | `rl/README.md`도 같음(문서 자기 어텐션 1층). 그러나 **RL 학습·롤아웃 코드는 외부 포크(SkyRL-Memorilla)**에 있고 이 저장소에는 데이터 생성·집계·내보내기만 있음 | RL 결과는 이 저장소만으로 재현 불가. 체크포인트 선택(3스텝마다 탐욕 검증, 40 프롬프트) 규칙이 본문에 없음 |
| D11 | 그림 8 평가: 기준선과 Memorilla 모두 "프롬프트당 3샘플" | `rl/README.md`의 평가 예는 기준선을 시드 0,1,2로 세 번씩 돌림. 논문 수치의 입도(k/360)와 합치 | 기준선만 평균하고 Memorilla는 한 번일 가능성(`03` §7) |
| D12 | 식 3 | `query_cond_attn(slots, question, question)`은 키 길이 1 | `W_q`, `W_k` 기울기 0, 13.1M 파라미터가 죽은 가중치(`03` §6). 논문은 이를 "공유 갱신"이라고만 서술 |

## 주장 검증 (C)

| # | 주장 | 코드·자료로 가능한 확인 |
|---|---|---|
| C1 | 평균 최고 | `03` §2. 재계산 일치, PMv2 의존 |
| C2 | 전체 문맥이 상한이 아님 | D1, D2, D3 때문에 설정 의존. 같은 프롬프트·YaRN 없는 문맥 내 부분 집합으로 재평가해야 확정 |
| C3 | 이득은 문서 사용에서 온다 | 잡음 문서 대조는 FactKG와 PMv2의 4B 절제에만 있고 8B 표 11에 없음. 질문만 주고 문서를 비운(빈 문서 또는 무작위 문서) 8개 벤치마크 전체 평가가 필요(워크스테이션) |
| C4 | 에이전트의 배회 감소 | 배회율(같은 방을 다시 방문한 횟수)은 롤아웃 JSONL에서 계산 가능하지만 파일이 없음 |

## 실행 가능성

- 이 맥에서 실행 불가: 평가는 vLLM과 CUDA, 80GB GPU, 데이터 11 GiB(전체 약 320 GiB)가 필요합니다. 학습은 H100 4장 19시간입니다. 실행하지 않았습니다.
- 워크스테이션에서 가능: 체크포인트 5종이 공개되어 있어 평가 15분 규모의 재평가(문항별 예측 저장)가 가능합니다. 논문의 모든 통계 검정이 문항별 예측이 있으면 쌍체로 정확해집니다.
