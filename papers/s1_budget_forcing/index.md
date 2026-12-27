---
title: "s1(Simple test-time scaling)을 다시 검증했습니다: 곡선의 기울기는 일찍 끊는 쪽이 만들고, Wait 외삽은 30문항 중 2문항입니다"
date: 2026-12-26
venue: "EMNLP 2025 본회의"
venue_note: "ACL Anthology 2025.emnlp-main.1025(EMNLP 2025 본회의, 쪽 20275-20321)를 열어 제목과 저자 10명이 일치함을 확인했습니다(2026-12-26). 분석은 arXiv v3(2025-03-01) 기준이며 표 1-3의 수치가 학회 판과 같음을 확인했습니다."
tags: [테스트 시 계산, budget forcing, 추론 모델, 소규모 벤치마크, 검증 모드]
paper: "s1: Simple test-time scaling (arXiv:2501.19393)"
code: "https://github.com/simplescaling/s1"
summary: "1,000문항 SFT와 budget forcing(끝 구분자 억제 + Wait)으로 테스트 시 확장 곡선을 보였다는 s1을, 저자가 공개한 문항별 결과 75개 실행으로 다시 계산했습니다. 곡선의 기울기는 사고 상한을 걸어 일찍 끊는 쪽(0 → 50%)이 만들고, 상한 없음을 넘는 Wait 연장의 50 → 57%는 AIME24 30문항 중 2문항입니다. 표 1의 s1-32B 행은 Wait 1x, 2x, 4x의 열별 최댓값이고, 데이터 절제의 유의성은 12개 비교 보정 뒤 남지 않으며, 초록의 약 -30%는 표와 맞지 않습니다."
---

# s1(Simple test-time scaling)을 다시 검증했습니다

*s1: Simple test-time scaling*(Muennighoff 외, Stanford·UW·AI2, EMNLP 2025)은 1,000문항 SFT(s1K)와 **budget forcing**(사고 토큰 상한으로 끊거나, 생각 끝 구분자를 억제하고 "Wait"를 덧붙여 더 생각하게 함)으로 Qwen2.5-32B-Instruct를 o1-preview급으로 만들고, 사고를 늘리면 AIME24가 50%에서 57%로 오른다고 보고합니다. 이 글은 저자가 공개한 **문항별 평가 결과**(75개 AIME24 실행, 표 2의 MATH500·GPQA 파일)와 논문 표를 다시 계산한 기록입니다. **모델 추론, 학습, API 호출, 가중치 다운로드는 하지 않았습니다.** 논문 그림 1, 4, 6은 ACL Anthology 판(CC BY 4.0)에서 가져와 출처를 적었고, 나머지 그림은 직접 그렸습니다.

## 곡선의 기울기는 일찍 끊는 쪽이 만듭니다

![세 벤치마크의 테스트 시 확장](images/paper_fig1.png)

*출처: ACL Anthology 2025.emnlp-main.1025 그림 1, CC BY 4.0.*

![순차 확장과 병렬 다수결](images/paper_fig4.png)

*출처: ACL Anthology 2025.emnlp-main.1025 그림 4, CC BY 4.0. (a) AIME24의 상한 강제와 Wait, (b) GPQA의 순차 확장 대 다수결.*

![AIME24 곡선과 Wait 횟수별 변화](images/own_curves.png)

사고 상한을 500, 1k, 2k, 4k, 8k로 걸면 AIME24(30문항) 정답이 0, 4, 9, 13, 15개이고, 상한 없음과 문항 수준에서 비교하면 상한은 정답을 **잃기만** 합니다(고친 문항 0). 이 구간이 논문 그림 1·4의 우상향입니다. 상한 없음의 평균 사고 길이는 약 6,100 토큰이고 상한 8k 이상에서는 결과가 상한 없음과 문항별로 같습니다. "제어 100%"는 하드 잘라내기라서 구성상 보장입니다.

## Wait 외삽(50 → 57%)은 30문항 중 2문항입니다

![문항별 정오 히트맵](images/own_wait_heatmap.png)

상한 없음 위에 Wait를 0–8번 덧붙인 9개 실행에서 문항 28개는 한 번도 바뀌지 않습니다(15문항 항상 정답, 13문항 항상 오답). 바뀌는 문항은 두 개이고 "50 → 57%"는 17/30 대 15/30입니다. 평균 사고 길이는 4x에서도 +20%(약 6.1k → 7.3k 토큰)만 늘어납니다.

![최댓값 선택의 순열 귀무](images/own_max_null.png)

같은 문항의 9개 실행이 교환 가능하다는 귀무에서 "Wait 8개 설정 중 최고 − 기준"이 관측값(+6.7%p) 이상일 확률은 20,000회 순열로 0.25입니다. Wait는 최종 답을 설정마다 7–10문항에서 바꾸지만 **오답에서 다른 오답**이 6–9개이고 오답에서 정답은 0–2개, 정답에서 오답은 120쌍 중 0건입니다. 같은 s1의 MATH500은 Wait 횟수가 늘수록 떨어지고(93.0 → 91.8, 스피어만 −0.82), GPQA는 +5문항 오른 뒤 내려갑니다. s1.1(r1 흔적)은 AIME24가 Wait 0–6x에서 문항별로도 같습니다. 문자열 비교(표 4)의 "Wait가 최고"는 AIME24에서 1문항 차이(16 대 15)입니다.

## 표 1의 s1-32B 행은 열별 최댓값입니다

표 1의 s1-32B(56.7 / 93.0 / 59.6)는 표 5의 Wait 1x, 2x, 4x에서 AIME24는 4x, MATH500은 2x, GPQA는 1x·2x의 값을 한 줄로 모은 것입니다. 단일 설정(4x)은 56.7 / 92.2 / 58.6입니다. "o1-preview를 최대 27% 앞선다"의 27%는 AIME24의 상대 증가율(56.7 / 44.6 − 1)이고, 기준선은 여러 표본의 평균 보고값이며 17/30 대 13/30의 정확 검정은 p = 0.44입니다. MATH500(n = 500)의 +7.5%p는 성립하고, GPQA에서는 o1-preview보다 13.7%p 낮습니다. 같은 논문 표 1과 표 5에서 같은 모델의 AIME24가 다르기도 합니다(r1-distill-32B 72.6 대 58.3).

## 데이터 절제의 "유의"는 약한 방법에 기댑니다

![데이터 절제 재검정](images/own_table2_tests.png)

논문의 95% 구간은 공개 문항별 파일로 거의 재현됩니다. 그러나 AIME24 1K-random은 4문항이 나빠지고 개선이 0인 경우라 정확 McNemar p는 0.125인데 백분위 부트스트랩 구간은 0을 뺍니다. 12개 비교의 Holm 보정 뒤에는 유의한 것이 없고(최소 0.19), 초록의 "단독 기준은 AIME24에서 약 −30%"는 표와 맞지 않습니다(절대 평균 −17.8%p, 상대 평균 −35.5%). 59K 전체는 MATH500에서 s1K와 구분되지 않지만(−0.2, [−2.6, 2.2]) AIME24 구간은 [−13.3, +20.0]이라 이 벤치마크로는 어느 쪽도 배제하지 못합니다.

## 거부 표집, 제어 지표, 순차 대 병렬

![거부 표집 (논문)](images/paper_fig6.png)

*출처: ACL Anthology 2025.emnlp-main.1025 그림 6, CC BY 4.0.*

![거부 표집](images/own_rejection.png)

거부 표집의 "역스케일링"은 nofigures 판에서 12 → 7/30으로 정확히 단조 하강이지만 figures 판은 단조가 아니고 3.5k 대 16k의 p는 0.27입니다(실행이 같은 시드로 중첩되어 독립도 아닙니다). 표 12–14의 AIME24 값 23개는 공개 파일과 모두 일치하지만, 표 3의 Scaling 값(−24, 13, 3, 6)은 같은 표 12·13의 점으로 재현되지 않습니다(비가 5.1, 1.9, 4.7, 2.4). 그림 4(b)의 병렬 다수결은 기본 모델이고 순차 확장은 SFT된 s1-32B라 "순차가 병렬보다 낫다"의 직접 근거가 아닙니다.

## 코드를 읽고 알게 된 것

- AIME24는 정수 일치로 채점하지만 MATH500·GPQA는 gpt-4o-mini(온도 0.5)가 판정합니다. 논문 본문에 언급이 없습니다.
- 결과 파일에는 `aime24_figures`와 `aime24_nofigures`가 있고 논문은 후자를 씁니다(같은 실행에서 평균 +3.3%p).
- s1K 선택 코드는 시드가 없고, 마지막 300문항은 AIME·GPQA 문항의 도메인 분포로 뽑습니다(논문 알고리즘 1은 균등 무작위).
- 표 5의 AIME 2025 열(30.0, 36.7 같은 값)은 공개 15문항 파일로는 만들 수 없는 값입니다.
- 일치: 학습 설정과 손실 마스킹, 평가 정밀도(float32), 8-그램 제염(대상은 논문보다 넓음).

## 한계와 재실행

표본은 AIME24 30문항, 단일 실행이고 길이는 문자 수를 토큰으로 환산한 대리량입니다(토크나이저를 받지 않음). MATH500·GPQA의 Wait 횟수별 값은 결과 json의 집계만 썼고 문항별 검정은 하지 않았습니다. 온도 1 다수결 파일(58.5 MB)은 받지 않았습니다.

```bash
python3 -I analysis/fetch_perq.py                       # 표 2의 MATH500·GPQA 문항별 0/1 (공개 결과 파일을 받아 요약만 남김)
OMP_NUM_THREADS=1 python3 -I analysis/recompute.py      # numpy
python3 -I analysis/plot_figures.py                     # matplotlib
```

AIME24·AIME25 문항별 결과는 `huggingface.co/datasets/simplescaling/results`의 `*/samples_aime24_nofigures_*.jsonl`을 `data/results/`에 같은 경로로 받아 둡니다.

## 자료

- [통합 리포트(HTML)](report/report_public.html)
- [01. 논문 분석: s1: Simple test-time scaling (arXiv:2501.19393)](analysis/01_paper_analysis.md)
- [02. 선행 연구와 관계: s1 (arXiv:2501.19393)](analysis/02_prior_work.md)
- [03. 재계산과 검정: s1 (arXiv:2501.19393 v3)](analysis/03_analysis.md)
- [04. 논문 대 공식 코드, 주장 검증: s1 (arXiv:2501.19393 v3)](analysis/04_code_verification.md)
