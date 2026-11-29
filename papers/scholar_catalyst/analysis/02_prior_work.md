# ScholarCatalyst (arXiv:2610.02202) 02. 선행 연구와 관계

## 1. 계보

논문이 스스로 놓은 위치(§2, 표 1)와, 우리가 보태는 가까운 대안입니다.

| 갈래 | 대표 | ScholarCatalyst와의 차이 |
|---|---|---|
| 주장 근거 검색 | SciFact (Wadden 2020) | 질의에 찾을 대상이 명시. 정답은 근거 문장 |
| 다면(facet) 관련성 | DORIS-MAE, CSFCube | 관련성이 질의의 측면으로 정의 |
| 인용 관계를 정답으로 | LitSearch (Ajith 2024, 질의 597, 코퍼스 64K) | 질의의 246개를 저자가 직접 씀. 정답은 인용. 방법 누설 없음 |
| 방법 영감 | **MIR** (Garikaparthi 2025, 질의 139, 코퍼스 4.7K) | 질의가 해법을 감추는 점은 같다. 정답은 인용 의도 주석(Lauscher 2022)에서 도출. ScholarCatalyst는 저자에게 직접 묻고 비인용 정답을 포함 |
| 에이전트 논문 검색 | PaSa (He 2025), PaperScout (Pan 2026), OpenScholar (Asai 2024) | ScholarCatalyst는 이들의 구조(검색 후 선택)를 재구현해 쓴다. 원본은 웹 검색이라 실행하지 않았다(§C.3) |
| 직접 코퍼스 접근 | DCI-Agent-Lite (Li 2026, grep) | 같은 구조의 grep 에이전트가 R@20 0.09로 가장 낮다 |
| 연구 아이디어 생성 | ResearchBench (Liu 2026), GIANTS (He-Yueya 2026) | "어떤 선행 연구를 쓸지"를 따로 평가하는 쪽. 여기서는 검색이 평가 대상 |
| 추론 집약 검색 | BRIGHT류 (Su 2025), ReasonEmbed, DIVER | 이 계열 임베딩이 일반 임베딩보다 낮다(표 3, 19). 추론으로 관련성을 푸는 문제가 아님을 시사 |

핵심 개념 두 가지는 오래된 것의 재포장입니다. "발견되지 않은 공공 지식"(Swanson 1986, §5에서 인용)과 "후보 풀에서 라벨을 모으는" 풀링 평가(TREC 전통)입니다. 풀링의 편향은 이 논문에도 그대로 적용됩니다(`03` §5).

## 2. 구성 요소별 출처

| 요소 | 출처 |
|---|---|
| 지표 | Recall@k, nDCG (Järvelin & Kekäläinen 2002), BEIR 보고 관행(Thakur 2021) |
| 시간 필터 | 예측 연구의 누설 방지(Halawi 2024) |
| 질의 재작성 | HyDE (Gao 2023) |
| 에이전트 구조 | ReAct (Yao 2022), PaSa, PaperScout, DeepResearch 계열 |
| 정답 사전 분류 | MultiCite 인용 의도(Lauscher 2022) |
| 상한 논의 | ImageNet 재주석(Beyer 2020, Shankar 2020) |

## 3. 이 저장소의 다른 분석과의 관계

- `../eval_error_bars/`, `../little_power/`: 표본 수와 쌍체 비교의 통계. 이 분석의 `03` §3(쌍체 SE)이 직접 쓰는 틀이다.
- `../construct_validity/`: 이 벤치마크가 "연구 취향(research taste)"을 재는지의 타당도 질문과 연결된다(P3, `03` §7).
- `../agentic_eval_randomness/`, `../agentic_benchmark_checklist/`: 에이전트 벤치마크의 분산·누설 점검 틀. 이 논문은 시드·반복 분산을 보고하지 않는다.
- 로봇 학습 쪽 저장소에는 같은 arXiv 번호의 분석이 없다(2026-11-29 대조).

## 4. 이후 문헌

논문이 2026-10-01에 나왔고 분석일이 2026-11-29라 인용 문헌이 아직 거의 없습니다. GitHub 이슈 1개는 "AI Auto-Research survey collection" 초대(수록 요청)뿐입니다. 이후 문헌이 쌓이면 `04` 아래 C 항목들을 갱신합니다.

## 5. 자료 표 (2026-11-29 확인)

| 자료 | 주소 | 라이선스 | 규모 | 비고 |
|---|---|---|---|---|
| 논문 | arxiv.org/abs/2610.02202 | CC BY 4.0 | 57쪽, PDF 6.3 MB | v1만 있음 |
| 코드 | github.com/stanford-iris-lab/ScholarCatalyst | CC BY-NC 4.0 (LICENSE 파일. GitHub API는 NOASSERTION) | 별 46, fork 5, 이슈 4 | 마지막 push 2026-10-02, HEAD `56eafcf`, 1.3 MB, Python 5,116줄 |
| 데이터 | huggingface.co/datasets/ScholarCatalyst/ScholarCatalyst | CC BY-NC 4.0 | corpus.jsonl 277.6 MB(191K편), queries.jsonl 0.6 MB, rels 0.9 MB | 다운로드 579, 좋아요 6 |
| 프로젝트 | ohmyksh.github.io/project/ScholarCatalyst | - | - | 로컬로 301 리다이렉트만 확인 |

- 데이터와 코드가 NC(비상업) 라이선스라 공개본에 데이터를 넣지 않고(`data/`는 gitignore), 코드도 넣지 않는다.
- 쿼리별 시스템 결과(runs)와 에이전트 궤적은 공개되지 않았다. 코드는 `results/*.json`에 `per_query` 값을 쓰도록 되어 있어(`evaluate.py`) 돌리면 쌍체 검정이 가능하다(`04` D5).

## 6. 학회

arXiv에 학회 표기가 없다. OpenReview 검색에서 ICLR 2027 투고 기록이 하나 나오지만 채택 목록에는 없고, Crossref에도 같은 제목이 없다. 따라서 채택된 학회는 없고 "학회 표기 없음 (arXiv)"으로 쓴다(2026-11-29 확인).
