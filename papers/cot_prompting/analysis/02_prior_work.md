# 02. 선행 연구와 계보

이 문서의 "읽음"은 이 저장소의 완성된 분석(README 인용 카드와 본문)을 읽었다는 뜻이고, "기억"은 이 분석이 원문을 열지 않은 것이라 인용 전에 확인해야 합니다. 웹 검색은 0회입니다.

## 1. 계보

1. **근거(rationale)를 쓰는 학습.** Ling 외(2017)가 대수 문장제를 자연어 풀이를 생성하며 풀게 학습했고(AQuA 데이터의 출처), Cobbe 외(2021)가 GSM8K와 미세조정 + 검증기로 이를 확장했습니다. CoT 논문이 비교 기준으로 삼은 GSM8K 선행 최고 55%가 이 검증기 방식입니다(표 1의 a, §1). 논문은 이 흐름의 비용(근거 주석)을 프롬프트 한 줄로 피합니다.
2. **중간 계산을 쓰게 하는 것.** Nye 외(2021) 스크래치패드(프로그램 실행의 단계별 예측, 미세조정), Recchia(2021)의 긴 계산 미세조정. CoT 논문은 이를 "자연어, 프롬프팅, 학습 없음"으로 일반화한다고 자리매김합니다(부록 C.3–C.5).
3. **퓨샷 프롬프팅과 창발.** Brown 외(2020, 읽음: `../gpt3/`)의 입출력 쌍 프롬프트가 기반이고, 규모에서 능력이 나타난다는 서술은 Wei 외(2022b, 기억: TMLR 창발 능력)에 기댑니다(§3.2). 논문은 표준 프롬프팅이 "하한"일 뿐이라는 주장으로 읽힙니다(§6).
4. **동시기 같은 틀.** Wang 외(2022a, `../self_consistency/`): 같은 저자 다수, 사고 사슬 + 다수결. 이 논문이 §3.1에서 "후속 연구"로 인용합니다.

## 2. 이후 문헌이 바꾼 것 (CoT가 놓은 틀의 후속)

| 방향 | 이후 연구 | 읽음 여부 |
|---|---|---|
| 표본 여러 개 + 다수결 | Self-Consistency(Wang 외, ICLR 2023). PaLM GSM8K 사슬 56.5 → 40경로 74.4 | 읽음: `../self_consistency/` |
| 창발의 측정 문제 | Schaeffer 외(NeurIPS 2023): 정확 일치·다지선다 같은 지표가 급한 곡선을 만들 수 있음, 산술 L자리 덧셈 사례 | 읽음: `../emergence_mirage/` |
| 사슬의 충실성 | Turpin 외(NeurIPS 2023): 편향 단서가 답을 바꿔도 사슬이 언급하지 않음. Lanham 외(2023): 사슬을 자르거나 틀린 단계를 넣어 답이 바뀌는지 봄, 13B가 175B보다 사슬을 더 씀 | 읽음: `../unfaithful_cot_explanations/`, `../cot_faithfulness/` |
| 사슬 감시 | CoT Monitorability(Korbak 외 2025, 입장문) | 읽음: `../cot_monitorability/` |
| 추론 계산을 모델 크기 대신 | Snell 외(2024)의 검증기 탐색·순차 수정, DeepSeek-R1(RL로 긴 사슬 유도), 예산 강제(s1) | 읽음: `../ttc_scaling/`, `../deepseek_r1/`. s1은 같은 묶음의 별도 분석(`../s1_budget_forcing/`) |
| 사슬 + 행동 | ReAct(Yao 외, 사슬에 도구 행동을 섞음) | 읽음: `../react/` |
| 제로샷·자동 사슬(Kojima 외 2022 "Let's think step by step", Zhang 외 2022 Auto-CoT), 최소→최대(Zhou 외 2022), 프로그램 사슬(PAL, PoT, Program of Thoughts), 탐색(Tree of Thoughts) | 이 논문이 부록 A.2 끝에서 "LLM으로 사슬 자동 생성"을 미래 과제로 적었고 이후 나옴 | 기억(Tree of Thoughts는 같은 묶음 231번에서 분석 예정) |
| 사슬이 실제로 도움이 되는 과제 | "To CoT or not to CoT"(Sprague 외 2024, 기억): 수학·기호 추론에서 주로 이득이라는 메타 분석 | 기억, 확인 전 |
| GSM8K 자체의 신뢰 | 문항 변형 GSM-Symbolic과 재평가(Mirzadeh 외 2024와 그 재평가) | 읽음: `../gsm_symbolic_reeval/` |

## 3. 이 논문과 이 저장소 분석의 수치 대조

- **GSM8K, PaLM 540B 사슬.** 이 논문 v6 56.9(표 2), v2 56.5(계산기 없음)와 58.1(계산기 있음, 초록의 헤드라인). Self-Consistency 논문 쪽 탐욕 사슬은 56.5로 인쇄되어 있습니다(`../self_consistency/` README 인용 카드). 세 값 모두 같은 모델의 같은 방법이므로, 비교 표에서 이 숫자를 옮길 때는 어느 판의 어느 줄인지 적어야 합니다(`03` §1.5).
- **GSM8K "SOTA".** 비교 대상 55%는 Cobbe 외의 미세조정 + 검증기이고 평가 설정이 같은지는 이 논문이 적지 않습니다(`03` §6).
- **사슬 충실성.** 이 논문은 "모델이 어떻게 답에 이르렀는지 해석 가능한 창"을 속성으로 들었습니다(§2, 속성 2). 이후 `../unfaithful_cot_explanations/`와 `../cot_faithfulness/`가 이 속성을 직접 시험했고, 이 논문의 오류 분석(50+50개 수동 검사)은 선택형 과제에서 틀린 경로로 맞힐 수 있음을 인정합니다(부록 D.1).


## 5. 자료 표

| 항목 | 내용 |
|---|---|
| 공식 코드 | 없음(논문에 링크 없음). 보충 자료 zip(LaMDA·GPT-3 입출력)은 논문이 언급하나 proceedings의 Supplemental은 부록 PDF(29쪽)이고 OpenReview는 열지 못함 |
| 학회 | NeurIPS 2022 포스터. 공식 목록 JSON(neurips.cc/static/virtual/data/neurips-2022-orals-posters.json, 2026-12-26)의 id 54087, decision Accept, 형식 Poster, Poster Session 3, 페이지 neurips.cc/virtual/2022/poster/54087, 저자 9명 일치. proceedings: proceedings.neurips.cc/paper_files/paper/2022/hash/9d5609613524ecf4f15af0f7b31abca4-Abstract-Conference.html(제목·저자 9명 일치) |
| OpenReview | openreview.net/forum?id=_VjQlMeSB_J(NeurIPS 목록 JSON이 가리킴, 이 환경에서 API는 열리지 않아 읽지 않음) |
| 라이선스 | arXiv abs 페이지 CC BY 4.0(2026-12-26) |
| 데이터셋 | GSM8K(MIT), SVAMP(MIT), ASDiv, AQuA, MAWPS(MultiArith CC BY 4.0), CSQA, StrategyQA(MIT), BIG-bench Date·Sports(Apache 2.0), SayCan(CC BY 4.0)(부록 E.3). 받지 않음 |
