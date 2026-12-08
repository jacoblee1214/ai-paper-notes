---
title: "GSM-Symbolic 재평가 논문을 다시 계산해 봤습니다: '8/20만 유의'는 균일한 5 pp 하락과 양립하고, 숫자 이동은 실제이지만 하락의 약 20%만 설명합니다"
date: 2026-12-08
venue: "EMNLP 2026 본회의"
venue_note: "aclanthology.org/2026.emnlp-main.1487/ 에서 제목과 저자 3명(Długosz, Oliveira, Díaz-Rodríguez)을 PDF와 대조했습니다(2026-12-08). Anthology 권은 emnlp-main(쪽 33984-34024, Budapest)이고 항목에 long/short 구분은 없습니다. 분석 판은 Anthology PDF이며 arXiv v3(2026-09-01)와 초록·표 수치가 같습니다. v1·v2는 Wald 단일 적합 판입니다."
tags: [평가 통계, 혼합 효과 모형, 벤치마크 타당도, GSM-Symbolic, 검정력, 검증 모드]
paper: "The Importance of Being Statistically Earnest: A Critical Re-evaluation of GSM-Symbolic (arXiv:2605.28700)"
code: "https://github.com/the-mysh/gsm-symbolic-benchmarking"
summary: "이 논문은 GSM-Symbolic(원문항 100개 대 템플릿 변형 5,000개)의 '변형에서 정확도가 떨어진다'는 결론을 템플릿 군집 부트스트랩 GLMM으로 다시 검정해, 20개 오픈 모델 중 8개만 유의하다고 보고합니다. 두 논문의 인쇄 표와 공개 문항으로 다시 계산하니, 8개는 미보정 수이고 Holm 뒤에는 1개이지만, 모델별 표준오차 약 3 pp에서 80% 검정력 최소 효과가 8.5 pp라 균일한 5.3 pp 하락이 있어도 유의 모델 8.9개가 기대됩니다. 기준 100문항이 모든 모델에 공통인 잡음, 원 논문 표 1의 복사로 보이는 행 10개, 정수 크기 이동(군집 순열 p<=0.001이나 하락의 중앙값 약 20%만 설명)을 정리했습니다. 모델 응답은 비공개라 문항 수준 재적합은 하지 못했고 모델 호출과 코드 실행은 하지 않았습니다."
---

# GSM-Symbolic 재평가 논문을 다시 계산해 봤습니다

원 논문(Mirzadeh 외, ICLR 2025)은 GSM8K 100문항을 템플릿으로 바꿔 변형 5,000문항을 만들고, 모델 정확도가 변형에서 떨어진다는 이유로 "진짜 추론이 없다"고 결론 냈습니다. *The Importance of Being Statistically Earnest*(Długosz 외, EMNLP 2026 본회의)는 그 비교를 템플릿별 무작위 절편 GLMM과 템플릿 복원 부트스트랩으로 다시 검정합니다. 이 글은 두 논문의 인쇄 표와 공개 문항 5,000개로 주장을 검산한 노트입니다. 모델 응답이 공개되지 않아 문항 수준 재적합은 하지 못했습니다.

## "8/20만 유의"의 크기

![모델별 하락과 구간](images/own_forest_reeval.png)

표 2의 미보정 p<0.05는 8개이고 Holm 보정 뒤에는 phi-2 하나입니다. 하지만 기준 100문항의 정확도 잡음은 변형 50세트의 SD와 같은 크기이고(원문항이 템플릿의 교환 가능한 한 표본이라는 귀무), 모델 평균 약 3 pp입니다. 그러면 80% 검정력 최소 효과는 8.5 pp(미보정), 11.7 pp(Bonferroni 20 대응)입니다. 20개 모델 모두에 평균 5.3 pp의 균일한 진짜 하락이 있다고 가정하면 유의 모델 수 기대값은 8.9이고 관측은 8입니다. 비유의는 "하락이 없다"가 아니라 "모델별로는 검출력이 약하다"입니다. 같은 세트-SD z 검정은 GLMM p와 순위상관 0.94로 맞지만 GLMM의 p가 중간 영역에서 더 큽니다.

## 모델 간 공통 기준 잡음

재현 20개 중 19개가 하락 방향이어서 부호 검정 p는 4e-5이지만, 기준 100문항은 모든 모델에 같으므로 기준 쪽 잡음이 모델 사이에서 상관됩니다. 평균 하락 5.3 pp를 평균 SD 3.0 pp로 나누면 완전 상관일 때 z 1.76, 독립일 때 7.8입니다. 원 논문 25개의 "일관된 하락"(평균 5.1 / 2.9 = 1.77)도 같은 구도입니다. 문항 수준 응답이 있어야 좁힐 수 있습니다.

## 원 논문 표 1의 이상 행

![원 논문 Table 1의 z](images/own_original_z.png)

원 논문 표 1에서 Gemma2b·-it, Gemma-7b·-it, Gemma2-2b·-it, Gemma2-9b·-it, Llama3-8b·-instruct 열 쌍의 Symbolic 평균과 SD가 소수점까지 같습니다. 서로 다른 모델이 이럴 수는 없으니 복사 오류로 보입니다(우리 판단, 저자 확인 전). Gemma-7b의 24.4 pp 하락(z 7.5)과 Llama3-8b의 13.6 pp 상승이 여기서 나옵니다. 재평가 논문은 같은 모델에서 gemma-7b 0.3 pp를 얻고 "모델 버전 변동"으로 설명했습니다. 이 10개 행을 빼면 원 논문과 재현의 하락 폭 상관이 0.81입니다(전체 20개는 -0.02).

## 정수 크기 이동은 실제입니다

![숫자 이동](images/own_gamma_shift.png)

공개 문항에서 재평가 논문의 K-S D 0.1201, p 1.3e-4를 그대로 재현했습니다. 펼친 정수가 독립이 아니라는 점을 고려해 템플릿마다 51개(원 1 + 변형 50) 중 하나를 무작위 기준으로 뽑는 순열 검정을 해도 관측 D 0.120이 귀무 최대 0.059를 크게 넘습니다(p<=0.001). 템플릿별 γ(정수 로그 합)는 88/100개에서 변형이 더 크고 평균 +1.15(군집 부트스트랩 95% 0.88-1.46)입니다. 원 논문 A.6의 "숫자 범위는 크게 늘지 않는다"는 100개 원문항과 비교하면 맞지 않습니다. 다만 모델 효과의 크기는 약합니다. 표 3과 표 15의 OR로 로그 오즈 하락 중 γ 보정이 줄인 몫을 계산하면 중앙값 19%, 데이터의 γ 이동에 표 14의 기울기를 곱해도 21%입니다. "유의성의 절반이 사라진다"는 p 문턱 효과입니다.

## 모형은 변형 분산을 잘 설명합니다

![GLMM 함의 SD](images/own_implied_sd.png)

세트 정확도의 SD는 이항 기대치의 0.74배입니다(템플릿이 고정이라 과소분산). 표 3의 무작위 절편 분산으로 예측한 세트 SD는 관측의 0.99배(0.84-1.15)이고, 잠재 ICC 중앙값 0.68, 설계효과 약 35라 변형 5,000문항의 유효 표본은 약 145입니다.

## 이 재분석의 약점

문항 수준 응답이 비공개이고, 모델 간 공통 기준 문항을 모델별 GLMM과 Holm이 다루지 못하며, 30B 미만 2024년 세대 모델 20개로 범위가 좁고, 재현이 원 수치를 못 재현합니다(기준 정확도 최대 22 pp 차). NoOp·P1·P2는 이 논문이 다루지 않는데, 원 논문 표 1로 계산하면 NoOp 하락이 25개 중 23개에서 z>3으로 표본 잡음보다 훨씬 큽니다.

## 재실행

```bash
# 이 폴더에서. numpy, scipy, matplotlib 필요
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/recompute.py
python3 -I analysis/plot_figures.py
```

## 출처와 라이선스

논문은 arXiv CC BY 4.0이지만 분석한 Anthology PDF에 ACL 저작권 고지가 있어 논문 그림은 넣지 않았고 그래프는 모두 직접 그렸습니다. 데이터(CC BY-NC-ND 4.0)와 재평가 저장소(라이선스 파일 없음)는 재배포하지 않습니다.

## 자료

- [통합 리포트(HTML)](report/report_public.html)
- [01. 논문 분석: The Importance of Being Statistically Earnest (arXiv:2605.28700)](analysis/01_paper_analysis.md)
- [02. 계보와 관련 분석: The Importance of Being Statistically Earnest (arXiv:2605.28700)](analysis/02_prior_work.md)
- [03. 재계산과 판정: GSM-Symbolic 재평가 (arXiv:2605.28700)](analysis/03_analysis.md)
- [04. 주장 검증 (C1-C8)](analysis/04_claim_verification.md)
