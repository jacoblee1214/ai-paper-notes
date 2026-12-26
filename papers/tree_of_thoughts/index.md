---
title: "Tree of Thoughts를 다시 검증했습니다: 74%는 공개 로그에서 69%와 62%로 나오고, 같은 비용 비교는 아직 열려 있습니다"
date: 2026-12-26
venue: "NeurIPS 2023 구두"
venue_note: "neurips.cc 2023 공식 목록(neurips.cc/virtual/2023/oral/73874, 'Accept (oral)', 세션 Oral 4C COT/reasoning)과 proceedings(NeurIPS 36, 쪽 11809-11822)에서 제목·저자 7명을 확인했습니다(2026-12-26). 분석은 arXiv v2(2023-12-03)이며 proceedings 본문과 단어 단위로 대조해 같음을 확인했습니다."
tags: [테스트 시 계산, 트리 탐색, 자기 평가, 검증 모드, 소규모 벤치마크]
paper: "Tree of Thoughts: Deliberate Problem Solving with Large Language Models (arXiv:2305.10601)"
code: "https://github.com/princeton-nlp/tree-of-thought-llm"
summary: "생각 단위 트리와 LM 자기 평가로 Game of 24를 CoT 4%에서 74%로 올렸다는 ToT를, 저자가 공개한 실행 로그 10개로 다시 계산했습니다. IO·CoT·CoT-SC·best-of-100 열과 크로스워드 표 3은 정확히 재현되지만 ToT 74%는 69%(정답 확인형)와 62%(LM 선택)로 나옵니다. 표 2에는 정답 확인이 든 열과 아닌 열이 섞여 있고, 같은 노드 수 비교는 같은 비용 비교가 아니며, 비용 표의 프롬프트 토큰은 10배 오타로 보입니다."
---

# Tree of Thoughts를 다시 검증했습니다

*Tree of Thoughts: Deliberate Problem Solving with Large Language Models*(Yao 외, Princeton·Google DeepMind, NeurIPS 2023 구두)는 생각(thought) 단위의 트리에서 언어 모델이 후보를 내고, 스스로 평가하고, BFS/DFS로 고르게 해 Game of 24를 CoT 4%에서 74%로 올렸다고 보고합니다. 이 글은 저자가 공개한 **문항별 실행 로그 10개**와 논문 표를 다시 계산한 기록입니다. **모델 추론, API 호출, 코드 실행, 시뮬레이션은 하지 않았습니다.** 논문 그림 세 장은 arXiv 라이선스(CC BY 4.0)에 따라 도식과 차트만, 가공 없이 잘라서 출처를 달아 실었습니다.

![논문 그림 1: IO, CoT, CoT-SC, ToT의 구조 비교(Yao 외 2023, CC BY 4.0)](images/paper_fig1.png)

## 표 2의 IO·CoT 열은 정확히 재현됩니다

저장소 로그로 다시 세면 IO 7.34(논문 7.3), CoT 4.03(4.0), CoT-SC k=100 9(9.0), IO 100개 중 최선 33, CoT 100개 중 최선 49가 나옵니다. 모두 인쇄값과 같습니다. 같은 로그로 "CoT 표본의 약 60%가 첫 단계 뒤 이미 실패한다"(그림 3b)도 확인했습니다. 정확한 24 풀이기로 CoT 표본 10,000개를 검사하면 첫 단계 뒤 24에 닿을 수 없는 비율이 63.0%입니다.

![논문 그림 3: Game of 24의 방문 노드 대 성공률(a)과 단계별 실패(b)(Yao 외 2023, CC BY 4.0)](images/paper_fig3.png)

## ToT 74%는 재현되지 않습니다

![Game of 24 재계산](images/own_game24_table2.png)

공개된 ToT 로그의 5개 최종 후보 중 **정답이 하나라도 있는 게임이 69개**이고, **LM 값 1순위가 정답인 게임은 62개**입니다. 평균 정답률은 23.8%입니다. 저장소 README가 직접 밝힙니다. 이 로그는 논문 뒤에 다시 돌린 것이고(원 실험은 공개하지 않은 노트북), 74% 대신 69%가 나왔다는 설명입니다. 이슈 #53에서 한 사용자가 같은 계산을 해 물었을 때 저자는 "마지막에 간단한 휴리스틱(유효한 식, 네 숫자 사용, 우변 24)으로 5개 중 하나를 고르므로 69"라고 답했습니다. 그런데 이 휴리스틱은 Game of 24의 성공 정의와 같습니다. 즉 69(와 논문의 74)는 **정답 확인으로 고른 값**이고, LM의 자기 평가만으로 고르면 62입니다. 최종 단계의 최고 값이 동률인 게임이 47개라, 1순위는 생성 순서로 정해집니다.

69와 74의 차이는 100게임으로 구분되지 않습니다(95% 구간 [59.4, 77.2] 대 [64.6, 81.6]). 문제는 원 실험이 공개되지 않아 다시 계산할 수 없다는 점입니다.

## 정답 확인이 든 열과 아닌 열이 섞여 있습니다

IO·CoT "100개 중 최선"과 IO+Refine, 그리고 ToT의 최종 선택은 정답 확인이 들어가고, IO·CoT 평균과 CoT-SC는 들어가지 않습니다. 같은 100게임을 짝지은 정확 McNemar 검정으로 보면, ToT 69 대 CoT 100개 중 최선 49는 ToT만 푼 게임 31, CoT만 푼 게임 11로 p = 0.003입니다(같은 정답 확인 조건에서 ToT가 앞섭니다). LM 선택 62 대 49는 27 대 14로 p = 0.060이라 경계에서 기각되지 않습니다.

## "같은 노드 수"는 같은 비용이 아닙니다

![같은 비용 비교](images/own_cost_curve.png)

그림 3(a)는 가로축이 방문 노드 수이고 CoT 표본 하나를 노드 하나로 칩니다. 그러나 ToT 노드 하나는 제안 1회와 가치 평가 3회입니다. 로그 합계로 ToT는 게임당 **0.745달러**(생성 5,479 + 프롬프트 13,879 토큰)이고 CoT 100표본은 0.470달러(표본당 0.0047달러)라서, ToT 하나가 CoT 약 158표본과 같은 비용입니다. 그 비용에서 CoT의 정답 확인형 coverage는 100표본에서 편향 없는 추정량으로 49.0이고, 158표본으로 외삽하면 모형에 따라 49에서 64 사이입니다(적합이 100표본에서 실측 49.0을 58.1로 넘어서 보정하면 약 55). 그래서 "같은 비용에서도 ToT가 앞선다"는 직접 측정하지 않고서는 단정하지 못합니다.

![표 7 점검](images/own_cost_table7.png)

비용 표의 산술도 점검했습니다. GPT-4 가격식(생성 0.06, 프롬프트 0.03달러/1k)을 표 7의 IO·CoT에 적용하면 0.138, 0.468로 표와 맞지만 ToT(5.5k / 1.4k)는 0.372로 표의 0.74와 맞지 않습니다. 로그는 프롬프트가 **13.9k**이고 비용이 0.745달러입니다. 표의 1.4k는 오타로 보입니다. 또 값 캐시가 게임 사이에 공유되어 평균 비용이 첫 게임 1.40달러에서 51–100번째 게임 0.59달러로 내려갑니다.

## 평가기는 쉬운 상태에서 정확하고 최종 판정에서는 틀립니다

![실패 단계와 평가기](images/own_failstep_eval.png)

ToT의 상태 평가기를 정확한 풀이기와 비교하면, 숫자가 3개·2개 남은 상태에서 AUC가 0.994(후보 3,141개, 도달 가능 6.1%)와 1.000(2,029개, 8.6%)입니다. 생성이 병목이라는 부록 B.2의 주장(생성 GPT-4 + 평가 GPT-3.5 64% 대 반대 31%)과 맞습니다. 그러나 마지막 단계에서 LM이 "sure"를 3번 낸 최종 후보 111개 중 25개(22.5%)가 오답이었습니다.

## 크로스워드와 Creative Writing

![크로스워드](images/own_crosswords.png)

크로스워드 표 3은 **모든 행이 로그와 정확히 일치합니다**(IO 38.7/14/0, CoT 40.6/15.6/1, ToT 78/60/20, +best state 82.4/67.5/35, -prune 65.4/41.5/5). 다만 게임이 20개라 ToT의 4/20 해결은 95% 구간이 [8.1, 41.6]입니다. -backtrack 행은 로그가 없습니다.

Creative Writing의 GPT-4 점수는 IO 6.19, CoT 6.93이 로그로 일치하지만 **ToT 7.56은 로그에 점수가 없어** 검증되지 않습니다. 생성, 투표, 점수가 모두 GPT-4이고, 사람 비교(ToT 41, CoT 21, 비슷함 38)는 저자 일부가 판정했으며 가른 62쌍에서 부호검정 p = 0.015입니다. 저장소 스크립트는 이 과제를 온도 1.0으로 돌리는데 본문은 "별도 언급이 없으면 0.7"이라고만 씁니다.

![논문 그림 5: Creative Writing의 GPT-4 점수(a)와 사람 비교(b)(Yao 외 2023, CC BY 4.0)](images/paper_fig5.png)

쉬운 과제의 이득(GSM8K 90 대 86, StrategyQA 83 대 82)은 100문항에서 구분되지 않습니다(Fisher p = 0.51, 1.0).

## 한계와 재실행

로그는 저자가 재실행한 것이고 원 실험이 아니며, 평가 모델은 2023-05의 GPT-4라 더는 접근할 수 없습니다. CoT의 같은 비용 외삽은 모형에 따라 범위가 넓습니다. 크로스워드는 20게임입니다. 최종 결론은 "표 2의 74%를 인용하면 69와 62를 함께 적고 정답 확인형인지 밝힐 것"입니다.

```bash
bash analysis/fetch_logs.sh                       # 공개 로그 14 MB를 data/logs/ 에 받음
OMP_NUM_THREADS=1 python3 -I analysis/recompute.py    # numpy, scipy
python3 -I analysis/plot_figures.py               # matplotlib
```

## 자료

- [통합 리포트(HTML)](report/report_public.html)
- [01. 논문 분석: Tree of Thoughts: Deliberate Problem Solving with Large Language Models (arXiv:2305.10601)](analysis/01_paper_analysis.md)
- [02. 선행 연구와 관계: Tree of Thoughts (arXiv:2305.10601)](analysis/02_prior_work.md)
- [03. 분석: 표 재계산, 비교 기준, 비용, 표본 오차 (Tree of Thoughts)](analysis/03_analysis.md)
- [04. 논문 대 공식 코드·로그 검증 (D1–D13)과 주장 검증 (C1–C12)](analysis/04_code_verification.md)
