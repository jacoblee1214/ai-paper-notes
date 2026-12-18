# 02. 계보와 이후 문헌, 이 저장소의 관련 분석

## 1. 계보 (논문 2절, 3절이 인용한 것 중심)

| 줄기 | 핵심 | 이 논문이 가져온 것 |
|---|---|---|
| 고전 검사 이론과 IRT | Lord 1952, Embretson & Reise 2013 (IRT), Nunnally 1975 (신뢰도 0.7 관행), 주변 신뢰도(marginal reliability) | 판정자를 "검사 도구", 평가 대상을 "피험자"로 보는 틀. ρ > 0.7 문턱 |
| 등급 반응 모형 | Samejima 1969 (GRM). 대안 NRM(Bock 1972, 명목), PCM(Masters 1982, 변별도 동일 가정) | 순서형 점수에 GRM, 변형마다 α를 허용해야 해서 PCM 배제(3.1절) |
| 판정자 일관성 | 평정자 일치도(Kollitsch 2024; Wang 2024a), 내적 일관성 McDonald's ω(Schroeder & Wood-Doughty 2025), 불확실성(Wagner 2024; Xiong 2024), 구조적 불안정(Xu 2025a), 평정 비결정성(Guerdan 2025) | 모두 "관측 점수 수준"이어서 판정자의 측정 특성과 표본 효과를 못 가른다는 것이 논문의 동기 |
| 사람 정렬 | Pearson·Spearman·Kendall, Cohen's κ, Krippendorff's α, 쌍대 정확도, 분포 정렬(Chen 2025; Polo 2025), 선택적 평가(Jung 2025), 사람 대체 검정(Calderon 2025) | 정렬을 θ 분포의 Wasserstein 거리와 θ_range 비로 재정의 |
| 프롬프트 민감도 | Sclar 2024, Mizrahi 2024, Cox 2025 (프롬프트 형식에 따른 성능 변동) | 세 가지 최소 교란(typo, newline, paraphrase)을 "측정 도구의 변형"으로 취급 |
| 판정자 방법 | G-Eval(Liu 2023), HelpSteer-2(Wang 2024c), VIEScore(Ku 2024a) | 실험 대상 판정자 방법 세 가지 |
| 심리측정에서 LLM 평정자 | 다국면 Rasch(Eckes 2015), 자동 채점의 평정자 효과(Jiao 2025 등) | 논문 본문은 인용하지 않았고 이후 문헌(§3)이 이어받음 |

**구성 요소별 출처 요약.** GRM 가능도(Samejima)와 로지스틱 잡음 유도(표준 IRT 교재의 잠재 변수 유도), 주변 신뢰도(심리측정 표준 정의), 변동계수 문턱(분석화학 관행), Wasserstein 거리(최적 수송) 모두 기존 도구입니다. **새 것은 조합입니다.** 프롬프트 변형을 IRT의 "문항"으로 보는 대응, 그리고 그 위의 네 지표 구성입니다. 이 대응이 성립하려면 변형들이 θ가 주어졌을 때 조건부 독립인 "서로 다른 측정"이어야 하는데, 같은 판정자·같은 문항에 대한 거의 동일한 프롬프트라서 이 가정이 의심스럽습니다(03 §3).

## 2. 가까운 대안

- **McDonald's ω 등 내적 일관성(Schroeder & Wood-Doughty 2025).** 한 판정자의 반복·변형 점수의 일관성 하나로 요약. 논문은 표 7로 ω가 거의 모든 칸에서 높아(0.79–0.99) 변별력이 없다고 주장합니다(04 C12).
- **일반화 가능도 이론(G-study).** 문항 × 프롬프트 표현 설계에서 분산 성분을 추정(Zhu 2026, §3 아래). IRT 없이도 "표현이 만드는 분산"을 따로 잴 수 있고, 이 논문의 GRM은 그 성분을 비선형 순서형 모형으로 추정하는 한 방법입니다.
- **혼동 행렬 기반 판정자 모형(Dawid–Skene 계열, `simplex_judges/`).** 정답 없이 판정자 품질을 문항 점수로 식별. 이 논문과 달리 점수 범주 사이의 순서 구조를 쓰지 않고, 식별 한계(M ≥ 3이면 순위 식별 불가)를 증명합니다.
- **보정 추정량(Rogan–Gladen형, 140번 `judge_reporting/`).** 사람 라벨 일부로 판정자의 민감도·특이도를 재어 통과율을 보정. 이 논문은 사람 라벨로 판정자를 "교정"하지 않고 분포를 비교합니다.
- **PPI(`ppi_evaluation/`).** 소수 사람 라벨과 판정자 점수를 합쳐 불편 추정. 판정자 품질은 상관으로만 들어갑니다.

## 3. 이후 문헌 (arXiv API 검색 + 본문 대조, 2026-12-18)

arXiv API로 "item response theory" × judge, "graded response model" × LLM, "LLM-as-a-judge" × reliability·measurement를 검색(웹 검색 아님)하고, 이 논문을 인용하는지 본문 PDF를 받아 확인했습니다.

| 논문 | 이 논문과의 관계 | 읽은 범위 |
|---|---|---|
| **Zhu, *Three Ways Classical Test Theory Can Mislead About LLM Judges*** (arXiv:2609.29709) | **직접 비판.** "Choi et al.은 척도 측면(scorer facet)을 재는 데 가장 가깝지만(변형마다 문항 모수를 줌), 주변 신뢰도 0.7 미만을 '판정자가 근본 능력이 없다'는 신호로 읽는다. 그 신뢰도는 점수를 매긴 표본의 잠재 품질 분산을 분자로 하므로 표본 퍼짐(범위 제한)에 따라 움직인다." 판정자의 기여를 분리하려면 표본 효과를 함께 보고해야 한다고 결론 | 해당 문단 3곳과 초록 읽음 |
| Cong et al., *Evaluating LLM-as-a-Judge Beyond Score Alignment: A Psychometric Analysis of Residual Judging Difficulty* (arXiv:2610.02877) | 이 논문을 "GRM으로 프롬프트 수준 일관성과 사람 정렬을 정식화"한 것으로 소개하고, 다국면 Rasch(MFRM)로 사람과 LLM의 **잔차 어려움** 구조를 비교하는 다른 길을 택함. SummEval, 17개 오픈 판정자, "잠재 품질에서의 중간 정도 정렬이 잔차 난이도 정렬을 뜻하지 않는다" | 인용 문단과 초록 읽음 |
| Ahn, *AGORA: Sample-Efficient Aggregation of LLM Judges with Heterogeneous Reliability* (arXiv:2611.05556) | "Choi et al.은 한 판정자의 프롬프트 변형에 걸친 신뢰도를 평가하는 데 GRM을 쓰고, AGORA는 여러 판정자를 한 점수로 합치는 데 쓴다." 판정자별 신뢰도를 비지도로 추정해 가중 집계 | 인용 문단과 초록 읽음 |
| Ba et al., *Can We Trust This Evaluation? Instance-Level Reliability of LLM-as-a-Judge* (arXiv:2610.14029, ICLR 2027 양식) | 관련 연구에서 "판정자 행동의 IRT 모델링(Choi et al., 2026)"을 한 줄 인용. 패널 결정이 이미 있을 때 개별 결정의 신뢰도를 라벨 없이 추정하는 다른 문제 | 인용 문단만 |

이 논문을 인용하지 않는 인접 연구(참고): *Rubric-Calibrated Preferences: Cross-Query Calibration of LLM Judgments via IRT*(arXiv:2609.35739, 초록과 본문 인용 검색에서 이 논문 없음), *Identity-Link IRT for Label-Free LLM Evaluation*(arXiv:2510.14966, 이 논문보다 앞섬). 본 분석은 이 논문의 "방법을 재검증한 후속 연구"를 찾지 못했습니다. 공식 코드에 판정 결과와 θ 파일이 없어서 직접 재현도 어렵습니다(04 D8). 위 표는 확인·수정·반박의 근거로 04의 C에서 씁니다.

## 4. 공식 코드·자료 표 (`gh api`, 2026-12-18)

| 항목 | 값 |
|---|---|
| 저장소 | `elu-lab/ICML2026-Diagnosing-the-Reliability-of-LLM-as-a-Judge-via-Item-Response-Theory` (논문 초록의 `elu-lab/IRT-Judge`는 404) |
| 라이선스 | 없음(LICENSE 파일, `license` 필드 모두 null) |
| 별·포크 | 별 0 |
| 커밋 / 마지막 push | 1개(`9d57037`, "Initial Commit") / 2026-05-28 |
| 크기 | 약 13 KB. `main.py`, `config.py`, `utils/analyze.py`(IRT 적합과 지표), `utils/prompt_perturbation.py`, `utils/parser.py`, `utils/data_loader.py`, `data/prompts/*.json`(세 벤치마크의 프롬프트), `requirements.txt` |
| 없는 것 | 벤치마크 원자료(`data/raw/`, README가 사용자가 넣으라고 안내), 판정 결과(`judge_results/`), θ·지표 CSV, VIEScore 처리, 부트스트랩·ω·Pearson·κ 코드, 프롬프트 변형 결과 |
| 실행 | 하지 않았습니다(OpenRouter API 키와 PyMC 필요, 승인 없음). `repo/`에 얕게 clone(`.gitignore`) |
| 논문 | arXiv v2 PDF 0.7 MB, PMLR PDF와 소수 수치 동일 |

## 5. 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `simplex_judges/` | 같은 질문(정답 없이 판정자를 어떻게 믿나)의 다른 답. 점수 범주 M ≥ 3에서 순위 식별 불가라는 결과와, 이 논문이 GRM의 α와 β를 사전분포로 고정해 얻는 식별이 같은 종류의 한계(사전이 결과를 정함)를 공유한다는 점(03 §6) |
| `ppi_evaluation/` | 판정자를 믿지 않고도 쓰는 추정(PPI). 이 논문은 판정자의 "측정 품질"을 진단만 하고 그 결과를 추정에 되먹이지 않습니다 |
| `quantifying_variance/` | 벤치마크 점수의 분산 분해. IRT 100문항 부분집합이 시드 분산을 키운다는 결과로 IRT를 "문항 선택"에 쓴 사례. 이 논문은 문항이 아니라 판정자 프롬프트에 IRT를 씁니다 |
| `llm_as_judge/`, `llm_not_fair_evaluators/` | 위치·장황함·자기 선호 편향 측정. 이 논문의 GRM은 이런 편향을 모형 밖에 둡니다(8절 한계, DIF 제안) |
| `rubric_artifacts/`, `safety_judge_invariance/`, `rubric_judge_agentic/` | 판정자가 루브릭·정책 문구에 얼마나 민감한가를 측정하는 같은 계열(프롬프트 교란 견고성). 이 논문의 Phase 1이 교란을 typo·newline·paraphrase로 한정한 것과 대비 |
| `construct_validity/` | 6.3절의 "타당도 격차(validity gap)"는 구성 타당도 용어를 빌려 쓴 것(Cronbach & Meehl 1955)이고 검증은 사람 상관 하나입니다 |
| `agent_as_judge/`, `agentjudgebench/` | 판정자 정렬을 재는 다른 방식(정렬률, 규칙 채점기와 비교) |
| `judge_reporting/` (140번) | 같은 묶음의 구현 모드. 민감도·특이도로 보정하는 이진 판정 쪽 |
