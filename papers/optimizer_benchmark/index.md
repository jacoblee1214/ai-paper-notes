---
title: "옵티마이저 벤치마크의 순위는 AdEMAMix 하나만 단일 실행 잡음 위에 있습니다"
date: 2026-12-28
venue: "NeurIPS 2026 E&D 트랙 포스터"
venue_note: "NeurIPS 2026 공식 목록(neurips.cc/static/virtual/data/neurips-2026-orals-posters.json, 2026-12-28 확인)에서 제목이 일치하고 decision이 Accept (poster), eventtype이 Poster이며 출처가 OpenReview의 NeurIPS 2026 Evaluations_and_Datasets_Track 그룹입니다(id 139793, neurips.cc/virtual/2026/poster/139793, openreview.net/forum?id=4UJ2czKgS4)."
tags: [옵티마이저, 벤치마크, AdamW, AdEMAMix, 사전학습, 검증 모드]
paper: "Benchmarking Optimizers for Large Language Model Pretraining (arXiv:2509.01440)"
code: "https://github.com/epfml/llm-optimizer-benchmark"
summary: "11개 옵티마이저를 FineWeb 124M-720M과 520M MoE에서 다시 조정해 비교한 논문은 최종 손실의 수치 표가 없어, 벡터 그림에서 읽은 값으로 다시 계산했습니다. AdEMAMix만 일곱 설정 모두에서 AdamW와 구별되고(+0.012-+0.026, 토큰 환산 1.14-1.5배), SOAP, D-Muon, ADOPT는 대부분 구별되지 않으며 MARS의 부호는 설정마다 뒤집힙니다. 시드 반복이 없고 AdamW에 학습한 모델이 750개, 나머지 20-354개입니다. 순위는 하이퍼파라미터를 복사한 설정에서만 이어지고 배치를 두 배로 하면 Kendall tau가 0.35로 떨어집니다. 코드 대조에서 AdEMAMix beta3, 워밍업 모양, Muon 대 D-Muon 구현 차이, Sophia의 고정 bs를 찾았습니다."
---

# 옵티마이저 벤치마크의 순위는 AdEMAMix 하나만 단일 실행 잡음 위에 있습니다

*Benchmarking Optimizers for Large Language Model Pretraining*(Semenov, Pagliardini, Jaggi, EPFL, NeurIPS 2026 E&D 트랙)은 AdamW, ADOPT, AdEMAMix, Lion, Signum, Muon(D-Muon), SOAP, Sophia, Schedule-Free AdamW, Prodigy, MARS 11종을 FineWeb에서 124M, 210M, 720M 밀집 모델과 520M MoE로 비교하고 AdEMAMix와 MARS가 앞선다고 보고합니다. 논문에는 **최종 손실의 수치 표가 없고** 공개 코드에도 결과 파일이 없어서, 벡터 그림 6개에서 읽은 값(맞춤 잔차 0.0002 이하)으로 다시 계산했습니다. 학습, 추론, 다운로드, 설치는 하지 않았고 공식 코드는 정적으로만 읽었습니다. 논문이 CC BY-SA 4.0이라 차트인 그림 1, 5, 6, 19를 출처와 함께 넣었습니다.

## 논문이 주장하는 것

1. 11종을 같은 규약으로 다시 조정했고 컴퓨팅 비용을 정확히 계산했으므로 비교가 공정합니다.
2. AdEMAMix가 124M 두 배치에서 최고이고, 720M(배치 1M 토큰)에서는 AdEMAMix와 MARS가 "큰 격차"로 앞섭니다.
3. 큰 배치에서 부호 기반·MARS·Prodigy가 AdamW를 앞서거나 따라가고, 길이를 두 배로 늘려도 순위가 같으며 MoE로도 이어집니다.
4. weight decay, 0.01× 최종 학습률, 코드베이스 기본값이 순위를 좌우합니다.

![720M 최종 손실](images/paper_fig1.png)

*논문 그림 1(720M, 배치 1M 토큰). 출처 Semenov 외, arXiv:2509.01440, CC BY-SA 4.0.*

## 검증 결과

**1. 단일 실행에서 AdamW와 구별되는 것은 AdEMAMix뿐입니다.** 시드 반복이 없어 시드 분산의 대리값 σ = 0.002(같은 시드 ablation의 표준편차 0.001-0.0045에서 가져옴)를 쓰면 두 실행이 구별되려면 0.0055 이상의 손실 차이가 필요합니다. 일곱 설정(124M 세 배치와 두 길이, 210M, 720M, MoE)의 마지막 열에서 AdEMAMix는 +0.012-+0.026으로 모두 σ = 0.004(문턱 0.011)에서도 구별됩니다. SOAP, D-Muon, ADOPT는 일곱 설정 대부분에서 문턱 안이고, MARS는 -0.141(작은 배치)에서 +0.017(720M)과 -0.036(MoE)까지 부호가 뒤집힙니다. Sophia와 SF-AdamW는 모든 설정에서, Signum은 262k 배치(+0.001)를 뺀 모든 설정에서 AdamW보다 나쁩니다.

![격차 지도](images/own_gap_heatmap.png)

*논문 그림 1, 5, 6, 13, 19에서 읽은 값으로 직접 그린 그림(그림에서 읽은 값). 빗금은 AdamW와 구별되지 않는 칸입니다.*

**2. "큰 격차"는 AdamW 토큰의 약 1.2-1.3배입니다.** AdamW 곡선에서 같은 손실에 이르는 토큰 수로 환산하면 720M에서 AdEMAMix 1.19-1.33배, MARS 1.18-1.30배이고 D-Muon은 1.02-1.08배, SOAP은 0.96-1.07배입니다. 이웃 논문(Fantastic Pretraining Optimizers)이 행렬 기반에서 보고한 1.1-1.4배와 같은 자릿수이지만, 그 논문에서 Muon·SOAP은 130M 8배 길이에서 +0.023인 반면 이 논문의 124M에서 D-Muon은 +0.006입니다. 배치 토큰 수가 후보 원인이고 분해되지 않았습니다.

**3. 조정 예산이 AdamW에 치우쳐 있습니다.** 부록 B가 적은 학습 모델 수는 AdamW 750, SOAP 354, AdEMAMix 238, D-Muon 135, SF-AdamW 133입니다. AdamW는 나머지 중앙값의 4.5배로 새 방법에 불리한 방향이라 AdEMAMix의 이득은 보수적으로 읽히고, D-Muon·ADOPT는 조정이 적어 결론이 약합니다.

![조정 모델 수](images/own_budget.png)

*부록 B 본문의 학습 모델 수. 합은 2,966이고 본문은 약 2,900입니다.*

**4. 순위는 하이퍼파라미터를 복사한 설정에서만 이어집니다.** 124M 순위와 210M은 Kendall τ 0.93, 33.6B 토큰은 1.00, MoE 44B는 0.86입니다. 배치를 두 배로 하면(262k) τ 0.35, 크기 6배와 배치 8배(720M)에서 0.53입니다. 앞의 세 설정은 하이퍼파라미터를 그대로 썼으므로 독립 확인이 아니라 전이 확인입니다. MoE에서 MARS는 밀집 8위에서 11위로 떨어집니다.

![배치 512와 33.6B](images/paper_fig6.png)

*논문 그림 6. 출처 Semenov 외, arXiv:2509.01440, CC BY-SA 4.0. 262k 배치에서 AdEMAMix 뒤의 8개 방법이 0.007 폭에 몰려 있습니다.*

**5. 큰 배치에서 AdamW를 "앞선다"는 문턱을 간신히 넘는 값입니다.** 124M 16.8B에서 부호 기반·MARS·Prodigy의 AdamW 대비 격차는 배치 16k, 131k, 262k에서 단조롭게 줄어 262k에서 +0.001-+0.007입니다. σ = 0.004에서는 구별되지 않으므로 "AdamW만큼 좋아진다"가 정확한 서술입니다.

![배치 의존성](images/own_batch_dependence.png)

*그림 5, 6에서 읽은 값으로 직접 그린 그림(그림에서 읽은 값).*

**6. 하이퍼파라미터 효과는 옵티마이저 격차보다 큽니다.** 210M AdamW에서 최종 학습률 0.1×max는 0.01×보다 코사인 +0.035, WSD +0.016 나쁘지만 0.01× 이하 값 사이는 ≤ 0.0015라 "일정마다 최적 최종 학습률이 다르다"는 잡음 안입니다. 583M에서 코드베이스 기본값(z-loss, weight decay 1e-4, 최종 0.1×)은 AdamW 손실을 0.026, SOAP을 0.017 바꾸어 옵티마이저 사이 격차(0.003, 0.006)의 3-9배입니다. "순위가 뒤집힌다"는 한쪽(0.003)이 잡음 안입니다.

## 코드와의 대조

- AdEMAMix β3는 본문이 16.8B 이상에서 0.9999라고 하는데 128k 스텝(16.8B) 스크립트는 0.999입니다. AdamW β1도 본문 0.9, 124M 스크립트 0.8입니다.
- 기본 코사인 일정은 `OneCycleLR`이라 워밍업도 코사인 모양입니다(2000스텝 중 500스텝에서 배율 0.155, 선형이면 0.258). 최종 학습률 0.01×는 일치합니다.
- Muon과 D-Muon은 weight decay뿐 아니라 갱신 크기 규칙과 학습률 모수화가 달라서 "주원인은 weight decay"가 분리되지 않습니다.
- Sophia의 `bs`가 245,760 토큰으로 고정되어 실제 배치(16k-1M)와 맞지 않습니다. 발산과 열세에 기여했을 수 있으나 검증하지 못했습니다.
- AdEMAMix는 옵티마이저 상태 버퍼가 3개(AdamW는 2개)이고, AdEMAMix의 1저자가 이 논문의 공저자입니다. 메모리·벽시계 비교는 없습니다.

## 인용할 때

"AdEMAMix가 일곱 설정에서 AdamW보다 낫다(+0.012-+0.026, 단일 실행)", "최종 학습률 0.1×는 0.01×보다 훨씬 나쁘다"는 인용할 수 있습니다. "큰 배치에서 AdamW를 앞선다", "Muon의 열세는 weight decay 때문이다", "순위가 MoE로 그대로 이어진다", "일정마다 최적 최종 학습률이 다르다"는 이 검증으로 뒷받침되지 않습니다.

## 자료

- [통합 리포트(HTML)](report/report_public.html)
- [01. 논문 분석: Benchmarking Optimizers for Large Language Model Pretraining](analysis/01_paper_analysis.md)
- [02. 계보와 관련 연구](analysis/02_prior_work.md)
- [03. 분석: 수치 재계산, 조정 예산, 잡음 아래의 순위](analysis/03_analysis.md)
- [04. 코드 대조와 주장 검증](analysis/04_code_verification.md)
