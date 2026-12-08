# 02. 선행 연구와 이 저장소의 관련 분석

## 1. 계보

- **벤치마크를 대상으로 보는 틀:** HELM(Liang 외, 2023)과 BIG-bench(Srivastava 외, 2023)가 다차원 평가를, Benchmark Lottery(Dehghani 외, 2021)가 "벤치마크 선택이 결과를 바꾼다"를 보였습니다. BHI는 이 흐름의 **거시 계량화**입니다.
- **변별력·잡음:** 심리측정(IRT)의 문항 난이도·변별도(Lalor 외, 2016), "Lost in Benchmarks"(Zhou 외, AAAI 2026, IRT로 벤치마크 재검토), Signal and Noise(Heineman 외, NeurIPS 2025, 신호 대 잡음), Quantifying variance(Madaan 외, 2024). BHI의 EDR·RCV는 이들과 달리 **문항 수준 정보 없이 모델 점수의 퍼짐만** 씁니다.
- **포화:** Ott 외(Nature Comms 2022)의 벤치마크 생성·포화 지도, Etzine 외(TrustNLP 2025)의 포화 벤치마크 가중 지표. BHI의 S_AS는 이를 "능력 가중 평균 점수의 여유 + 선형 투영"으로 단순화합니다.
- **오염·동적 평가:** LatestEval(Li 외, AAAI 2024), 오염 보고서(Li 외, 2024), Dynabench. BHI는 오염을 직접 재지 않고 포화로 대신 봅니다.
- **가장 가까운 대안:** Benchmark²(Qian 외, arXiv:2601.03986, 논문이 [38]로 인용, 이 저장소에서 읽지 않음)와 Lunardi 외(arXiv:2509.04013, 벤치마크 간 일관성). 구성 요소별로는 CRITIC(Diakoulaki 1995, 다기준 의사결정)과 SDM(표준편차 가중)을 가져왔습니다. 이 둘의 출처 문헌은 논문 부록 D·F에서 인용 없이 서술됩니다.
- 논문의 "first framework to quantify benchmark health at a macro level" 주장은 위 선행과의 비교 실험이 없고, 지수 정의 자체가 새로운 조합이라는 뜻으로만 읽어야 합니다.

## 2. 구성 요소별 출처

| 구성 요소 | 출처 | 이 논문의 몫 |
|---|---|---|
| EDR(쌍별 변별 비율) | 쌍별 승패·변별 표본 접근 일반 | 점수 차 임계를 범위 비율로 둔다고 서술(코드는 고정 점수) |
| RCV(P90 − P10) | 강건 변동계수 | 구간만 선택 |
| LOBO 승률 + 참여 보정 | 아레나식 승률, 참여 수 보정 | 4제곱근 로그 균형은 새 선택 |
| S_Sta, S_Dyn | 능력 가중 난이도, 선형 포화 외삽 | 30일 투영, 0.8/0.2 |
| S_Imp | 채택 폭 | 능력 가중 보고 비율의 제곱근. 인용·별·다운로드 제거 |
| CRITIC / SDM | 다기준 객관 가중 | 3개 축에 적용 |

## 3. 이 저장소와 이웃 저장소의 관련 분석

| 폴더 | 관계 |
|---|---|
| `construct_validity/` | 벤치마크가 "측정하려는 구성 개념을 재는가"를 점검하는 8개 권고·28항목 점검표. BHI는 **구성 타당도를 전혀 재지 않습니다.** 둘은 직교하는 축입니다(`03` §7) |
| `agentic_benchmark_checklist/` | 에이전트 벤치마크의 과제 타당성·결과 타당성(채점기가 아무것도 안 한 에이전트를 통과시키는 사례). BHI는 τ-bench, SWE-Lancer, OSWorld를 상위·중위로 평가하지만 ABC가 찾은 채점 결함을 볼 수 없습니다 |
| `paichecker/` | SWE-bench Verified 500문항 중 13.6%(Wilson 10.9–16.9%)에서 PR과 이슈 불일치. BHI의 SWE-Bench 순위는 9위(S_Imp 0.734로 상위), 이 결함은 점수만으로는 보이지 않습니다 |
| `swebench_illusion/` | Verified의 사전 노출·기억 의심. 단, 이 폴더 분석에서 Verified와 저장소 밖 집합의 정확도 차이가 "Verified 특이적 기억"으로는 지지되지 않았음(우리 재계산). BHI의 S_AS는 "점수가 높아 여유가 없다"만 보고 **원인**(기억, 쉬움, 진짜 능력)을 구분하지 못합니다 |
| `test_set_contamination/` | 로그우도 순열 검정으로 오염을 직접 검정(모델·가중치 필요). BHI는 점수의 퍼짐으로 포화만 봄 |
| `eval_error_bars/` | 문항 표본 오차(CLT, 군집 SE, 짝 비교). BHI가 쓰지 않는 바로 그 양입니다(`03` §7) |
| `little_power/`, `statistical_precipice/` | 평가 통계: 검정력·구간 없는 점추정 비교의 문제. 이 논문의 "건강 순위"도 점추정입니다 |
| `coupled_token_eval/`, `leaderboard_hacking/` | 선호 기반 순위의 설계 민감도·조작. BHI의 입력도 "공급자가 보고한 점수"라 제출 측 선택에 열려 있습니다 |
| `agents_that_matter/` | 에이전트 평가에서 비용 무시·과적합 점검. BHI에는 비용 축이 없음 |

## 4. 자료 표

| 자료 | 위치 | 라이선스·상태 |
|---|---|---|
| 논문 PDF | arxiv.org/abs/2602.11674 (v3) | arXiv 비독점 배포 라이선스(nonexclusive-distrib 1.0) |
| 공식 코드·결과표 | github.com/SKYLENAGE-AI/Benchmark_Health_Index | MIT, 별 0, 마지막 push 2026-11-06, 커밋 `567f9ae5`, clone 2.9 MB |
| 원 점수 행렬 | `data/input/` | **비어 있음**(`.gitkeep`뿐). 논문은 "complete metadata publicly available at our anonymous repository"라고 쓰지만 공개 저장소에는 없음 |
| 4월 결과표(117모델, 158개) | `data/output/april_baseline/*.csv` | 벤치마크별 S_Disc, S_Sat, S_Imp, BHI, N, EDR, RCV, 정적·동적 값 |
| 6월 결과표(133모델, 185개) | `data/output/june_historical/` | 시간 안정성 비교용 |
| 실험 결과 | `data/output/experiments/` | 민감도·잡음·콜드스타트 표(요약은 `docs/PAPER_RESULTS_SUMMARY.md`) |
| 논문 학회 | NeurIPS 2026 E&D 구두 | OpenReview `tsoDWPkJOz`, `neurips.cc/virtual/2026/oral/138961` |
