---
title: "ReAct의 표를 다시 계산했습니다: 방향은 맞고, 문항 수와 best-of-6가 크기를 가립니다"
date: 2026-12-05
venue: "ICLR 2023 구두"
venue_note: "ICLR 2023 공식 목록(iclr.cc/static/virtual/data/iclr-2023-orals-posters.json)에서 제목과 저자 7명을 확인했고 decision Accept: notable-top-5%, eventtype Oral입니다(id 12647, OpenReview WE_vluYUL-X, 2026-12-05). 분석 판은 arXiv v3(2023-03-10, 카메라 레디)입니다."
tags: [도구 사용 에이전트, ReAct, 추론과 행동, 표본 오차, 평가 보고, 검증 모드]
paper: "ReAct: Synergizing Reasoning and Acting in Language Models (arXiv:2210.03629)"
code: "https://github.com/ysymyth/ReAct"
summary: "ReAct의 표를 다시 계산하고 공식 코드를 정적으로 읽었습니다. 표 1의 평가 문항 수가 본문에 없고 소수점 값이 500문항과 맞지 않아서, 문항 수에 따라 ReAct 대 CoT·Act 차(2%p 안팎)가 구분되기도 안 되기도 합니다. 표 5의 PaLM ReAct 29.4와 표 1의 27.4, 그림 2의 FEVER CoT 59.3과 표 1의 56.3이 서로 다릅니다. 표 2의 환각 대비(CoT 28/50 대 ReAct 0/50)는 단단하지만 ReAct 실패 칸은 50개로 환산되지 않습니다. ALFWorld의 71%와 절대 34%는 6개 프롬프트 중 최고이고 평균은 57%, 평균 기준 이득은 약 20%p입니다. 공개 코드는 GPT-3 판이며 환경이 실시간 Wikipedia입니다."
---

# ReAct의 표를 다시 계산했습니다: 방향은 맞고, 문항 수와 best-of-6가 크기를 가립니다

*ReAct*(Yao 외, ICLR 2023 구두, arXiv:2210.03629)는 언어 모델이 "생각"(환경에 영향이 없는 언어 행동)과 환경 행동, 관찰을 번갈아 만드는 프롬프트 방식입니다. 논문은 PaLM-540B에 퓨샷 궤적을 주어 HotpotQA, FEVER, ALFWorld, WebShop을 풉니다. 이 글은 표를 다시 계산하고 공식 코드를 정적으로 읽은 기록입니다. 모델 추론, 환경 실행, API 호출은 하지 않았습니다. 방법은 식이 아니라 프롬프트 형식이라서 검증 대상은 수치입니다.

## 표 1: 문항 수가 없고, 500문항과 맞지 않습니다

논문 본문은 HotpotQA와 FEVER의 평가 문항 수를 적지 않습니다. 부록 표 5는 HotpotQA를 500개 하위 표본이라고 하고 공식 README도 "무작위 500개"라고 합니다. 그런데 표 1의 값을 정수 개수로 되돌려 보면(비율 k/n이 소수 한 자리 반올림으로 표 값이 되는 k가 있는가) 탐욕 디코딩 한 번의 단일 결과인 네 줄(Standard, CoT, Act, ReAct) 중 HotpotQA 2칸, FEVER 4칸이 500문항에서는 나올 수 없습니다. 소수점 해상도가 충분한 전체 dev(HotpotQA 7,405, FEVER 9,999)는 통과합니다. 이 검사는 n=500이 아니라는 것만 말하며, 가능한 설명은 전체 dev, 여러 실행의 평균, 칸마다 다른 하위 표본입니다.

![표 1 값과 문항 수 가정별 95% Wilson 구간](images/own_table1_intervals.png)

문항 수가 중요한 이유는 비교의 크기입니다. 차가 2%p 안팎인 비교(HotpotQA의 ReAct 대 CoT −2.0, ReAct 대 Act +1.7, 결합 대 CoT-SC +0.8–1.7)는 n=500이면, 문항별 결과가 없어 불일치 비율을 가정해 계산해도, 짝지은 검정으로 유의하려면 두 방법이 서로 다르게 맞히는 문항이 5% 이하여야 합니다. 정오 상관 0.7을 가정해도 12% 이상이라 구분되지 않습니다. n이 전체 dev면 거의 모두 유의합니다(HotpotQA ReAct 대 CoT z −2.7 이상).

![짝지은 McNemar 근사 z와 불일치 비율](images/own_paired_z.png)

두 경우 모두 변하지 않는 것은 결합(ReAct와 CoT-SC를 섞는 방식)이 ReAct 단독보다 낫다는 방향입니다(HotpotQA ReAct→CoT-SC 대 ReAct +7.7, n=500에서도 짝 z 3.1 이상). 반면 결합이 CoT-SC를 "유의하게" 앞선다는 서술에는 검정이 없고, 차(HotpotQA +0.8, +1.7)는 문항 수에 의존합니다.

## 같은 이름의 값이 서로 다릅니다

- 표 5의 PaLM-540B ReAct HotpotQA는 29.4이고 표 1의 ReAct는 27.4입니다. 29.4는 표 1의 CoT 값입니다. 공식 README의 "PaLM-540B (paper)" 행도 29.4와 FEVER 62.2를 적어 표 1(60.9)과 다릅니다.
- 그림 2의 FEVER 패널에서 CoT 선은 59.3인데 표 1은 56.3입니다(CoT-SC(21)도 그림 60.97 대 표 60.4). 본문의 "ReAct가 FEVER에서 CoT보다 낫다(60.9 대 56.3)"의 4.6%p가 그림 기준으로는 1.6%p입니다. 그림 값은 PDF 벡터에서 읽었습니다.

![논문 그림 2: CoT-SC 표본 수별 곡선](images/paper_fig2.png)

"CoT-SC 21개에 3–5개로 도달한다"는 HotpotQA에서 맞고(두 결합 모두 n=5) FEVER에서는 경계입니다(n=5–7). 이 비교는 모델 호출 수나 토큰 수를 보고하지 않아 비용 비교는 아닙니다.

## 표 2: 환각 대비는 단단하고, 일부 칸은 50개로 환산되지 않습니다

사람이 ReAct와 CoT의 정답·오답을 각 50개씩 분류했습니다. 환각은 CoT 실패의 56%(28/50)이고 ReAct 0/50이며 Fisher 검정 p ≈ 4×10⁻¹¹로 표본 오차를 한참 넘습니다. 반면 거짓양성 14% 대 6%(7/50 대 3/50)는 p = 0.32이고, ReAct 실패 칸 47%, 23%, 0%, 29%(합 99)는 50개 기준으로 2%의 배수가 아니라서(23.5개, 11.5개, 14.5개) 50개 표본의 값이 아닙니다. 주석자 수와 일치도가 없고 "환각"과 "추론 오류"의 정의가 겹칩니다. 라벨 모호(정답이 라벨과 정확히 안 맞음)가 실패의 28–29%여서, 이를 정답으로 보면 EM 기준 2%p 차이(27.4 대 29.4)가 보정 불확실성(범위 폭 약 17%p) 안에 들어갑니다.

![표 2의 50개 단위 칸과 95% 구간](images/own_table2_intervals.png)

## ALFWorld: 71%는 best-of-6입니다

표 3은 프롬프트 6개 중 최고(71%)와 평균(57%)을 함께 싣습니다. 평균 줄은 유형 열의 가중 평균이 All 열과 0.3%p 안에서 맞지만, "best of 6" 줄의 유형 열은 칸마다 최댓값이라 All 열보다 높습니다(Act 63.6 대 45). 6개 프롬프트의 퍼짐(최악 48, 최고 71, 23%p)은 134개 과제의 표본 오차(4.3%p)보다 크고 프롬프트 선택에서 옵니다. 초록의 "절대 34%"는 71 − 37(best-of-6 대 best-of-8)이고, 평균으로는 약 20%p입니다(대 BUTLER z 3.35). ReAct가 Act와 BUTLER보다 낫다는 결론은 유지되지만, ReAct 대 ReAct-IM(밀집 외부 피드백 생각)은 평균 줄에서 57 대 48(p = 0.18)로 구분되지 않습니다. Act의 평균은 보고되지 않았습니다.

![ALFWorld 표 3의 All 열과 유형 열 가중값](images/own_alfworld_all_vs_types.png)

## 미세조정과 WebShop

3,000개 정답 궤적으로 미세조정한 ReAct는 Standard·CoT보다 낫지만(62B에서 +7.3%p, n=500에서도 z 2.55) Act와는 구분되지 않습니다(+1.1, +1.3%p). WebShop의 +10%p(40.0 대 29.1)는 z 3.7이지만 프롬프트 하나, 단일 실행이고 기준선 성공률 일부(30.1, 29.1, 28.7)는 500문항의 정수 개수가 아닙니다.

![논문 그림 3: 프롬프트 대 미세조정](images/paper_fig3.png)

## 공식 코드가 말해 주는 것

공개 저장소는 GPT-3(text-davinci-002) 프롬프트 코드이고 PaLM, CoT-SC, 결합 규칙, 미세조정 코드는 없습니다. HotpotQA는 `random.Random(233)`으로 dev 7,405개를 섞어 앞 500개를 씁니다(재현하면 유형 분포가 전체와 같음). FEVER notebook은 이 색인 범위 `range(7405)`를 그대로 복사해 paper_dev 9,999개 중 74%에서만 뽑습니다. ALFWorld notebook은 6개 순열 중 한 쌍만 돌리고(18개 Act 프롬프트는 모두 ReAct에서 생각만 뺀 것으로 확인), WebShop은 15단계, 맥락 6,400자 절단, 외부 서버 주소 하드코딩입니다. 환경(Wikipedia)은 실시간 스크레이핑이라 시점에 따라 결과가 바뀝니다. FEVER notebook에 저장된 GPT-3 실행은 54.0%이고 NOT ENOUGH INFO 재현율이 29.6%(무작위 33.3%보다 낮음)입니다.

## 정리

- **인용해도 되는 것:** 방법의 정식화(행동 공간에 언어를 넣음), 환각 대비(표 2), ALFWorld에서 Act·BUTLER 대비 우위(평균 기준 약 20%p), 결합이 단독 방식보다 낫다는 방향.
- **조건을 붙일 것:** 표 1의 ReAct 대 CoT·Act 크기, 결합 대 CoT-SC 이득, ALFWorld 71과 34%p(best-of-6), 미세조정의 ReAct 대 Act, 표 2의 ReAct 실패 칸.
- **인용하지 말 것:** 표 5의 PaLM 29.4와 표 1의 FEVER CoT 56.3(그림 2와 불일치), "생각이 행동을 이끈다"는 서술(일화 하나와 후속 반론이 있음).

전체 계산은 이 저장소의 `analysis/`에 있습니다.

## 자료

- [통합 리포트(HTML)](report/report_public.html)
- [01. 논문 분석: ReAct (arXiv:2210.03629)](analysis/01_paper_analysis.md)
- [02. 계보와 관련 자료](analysis/02_prior_work.md)
- [03. 분석: 표 재계산, 표본 오차, 그림 읽기](analysis/03_analysis.md)
- [04. 코드 대조와 주장 검증](analysis/04_code_verification.md)
