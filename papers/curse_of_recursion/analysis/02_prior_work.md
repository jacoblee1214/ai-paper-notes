# 02 계보, 이후 문헌, 자료 표

표기: "초록 수준"은 arXiv API로 받은 초록(2026-12-04)만 읽고 쓴 것입니다. 본문을 확인하지 않았습니다.

## 1. 구성 요소별 출처

| 구성 요소 | 출처 | 논문 안의 위치 |
|---|---|---|
| 모드 붕괴(GAN) 비유 | GAN 문헌(각주 1) | §1 각주 1 |
| 파국적 망각, 과제 없는 연속 학습 | Kirkpatrick 외 2017, Aljundi 외 2019 | §2.1 |
| 데이터 중독 | Biggio 외 2012, Carlini 외 2023 | §2.2 |
| 분산 감마 분포, 분산 추정의 카이제곱 분해 | Cochran 1934, Fischer 외 2023 | 식 3 |
| 가우시안이 W2의 보편 하한 | Gelbrich 1990 | §4.3 |
| 흡수 마르코프 연쇄 | 교과서(Yashinski 강의 노트 따름) | 부록 A.1 |
| 정리 3.1의 Σ_n → 0 a.s. 증명 | Alemohammad 외, "Self-Consuming Generative Models Go MAD"(arXiv:2307.01850, ICLR 2024) | 자기소비(autophagous) 루프 세 계열을 최신 이미지 생성 모델로 분석(초록 앞부분만 확인). 보충 §3.1.3의 "Σ_n → 0 a.s." 증명이 이 문헌을 따른다고 적혀 있음 | 이미지 생성 모델 |
| 합성 데이터 재학습의 반복 퍼플렉시티 평가 | OPT-125m(Zhang 외 2022), wikitext2(Merity 외 2017) | §5.2 |

이산 분포의 재표본-재적합 사슬은 **집단유전학의 Wright-Fisher 부동(drift) 모형과 같은 사슬**입니다(크기 M인 집단이 매 세대 자기 빈도로 복원추출). 흡수 확률 = 초기 빈도와 흡수까지 O(M) 세대는 그 모형의 고전 결과이고, 03 §1.5에서 정확히 계산해 확인했습니다. 논문은 이 연결을 언급하지 않습니다.

## 2. 판 사이의 차이 (v1 → v3 → Nature)

| 항목 | v1 (2023-05) | v3 (2024-04) | Nature (2024-07, 2025-03 정정) |
|---|---|---|---|
| 제목·이름 | Model Dementia | The Curse of Recursion / Model Collapse | AI models collapse when trained on recursively generated data |
| 식 4 | σ²(1/M_0 + … + 3/(2M_n)) | (3/2)σ²(1/M_0 + … + 1/M_n) ("Fixed typos in eqn 4,5") | 본문에서 빠지고 보충 §3.1.1 |
| 오류원 | 2 | 2 | 3 (expressivity, approximation 분리) |
| 이론의 대표 서술 | 식 4–15 | 식 4–15 | **정리 3.1**(Σ_n → 0 a.s., E W2² → ∞), 다차원 가우시안, 증명은 보충 |
| GMM, VAE | 본문 | 본문(그림 7–9) | 보충으로 이동, 본문은 LLM 중심 |
| RKHS 밀도 추정 | 없음 | 없음 | 보충 §3.2 |
| LLM 실험 | 같음(OPT-125m, wikitext2, 그림 10, 11) | 같음 | 같음(그림 1b, c), "다른 무작위 시드 5실행"을 명시 |
| 코드 | 없음 | 없음 | Zenodo 10.5281/zenodo.10866595 |
| 라이선스 | arXiv | arXiv CC BY-NC-SA 4.0 | CC BY 4.0 |

v1 대 v3 비교는 `pdftotext`로 식 4, 5와 제목·명칭만 대조했습니다. v2는 따로 받지 않았습니다. Nature 판 정정(Author Correction, DOI 10.1038/s41586-025-08905-3, 2025-03-21)의 내용은 확인하지 못했습니다(Crossref에 초록 없음).

## 3. 이후 문헌 (모두 초록 수준)

| 논문 | 관계 | 이 논문 설정과의 차이 |
|---|---|---|
| Gerstgrasser 외, "Is Model Collapse Inevitable? Breaking the Curse of Recursion by Accumulating Real and Synthetic Data"(arXiv:2404.01413) | **반론에 가까움.** 교체하면 붕괴 쪽으로 가지만 원본과 앞 세대 합성 데이터를 누적하면 붕괴를 피한다고 보고. 사전학습, 확산 모델(분자), VAE | 이 논문의 §4는 교체 설정. 누적은 1D 가우시안 그림 5·6 수치 실험뿐 |
| Dohmatob, Feng, Kempe 외, "A Tale of Tails: Model Collapse as a Change of Scaling Laws"(arXiv:2402.07043, ICML 2024) | 붕괴를 스케일링 법칙의 변화(스케일링 손실, 세대에 따라 이동하는 스케일링, 기술의 un-learning, 인간+합성 혼합의 grokking)로 이론화, 산술·Llama2 텍스트 실험 | 꼬리 소실을 법칙의 형태로 정량화 |
| Dohmatob 외, "Strong Model Collapse"(arXiv:2410.04840, ICLR 2025) | 합성 데이터가 1%만 섞여도 붕괴가 생길 수 있고 데이터를 늘려도 못 고친다는 이론. 모델이 크면 악화시킬 수도 완화할 수도 | 이 논문의 "원본 10% 보존이면 경미" 서술과 긴장 관계. 회귀 설정이라 직접 비교는 불가 |
| Alemohammad 외, "Self-Consuming Generative Models Go MAD"(arXiv:2307.01850, ICLR 2024) | 고정 데이터, 신선한 실데이터, 신선한 합성 데이터를 섞는 세 가지 자기소비 루프를 분석. 신선한 실데이터가 없으면 품질·다양성이 깎인다. 이 논문의 정리 3.1 증명이 이 논문에서 가져옴 | 이미지 생성 모델 |
| Bertrand 외, "On the Stability of Iterative Retraining of Generative Models on their own Data"(arXiv:2310.00429, ICLR 2024) | 초기 모델이 충분히 좋고 깨끗한 데이터 비율이 충분히 크면 반복 학습이 안정하다는 증명 | 이 논문은 비율 γ 아래 안정성을 이론화하지 않음 |
| Seddik 외, "How Bad is Training on Synthetic Data?"(arXiv:2404.05090) | 이 논문의 붕괴 정의를 받아 통계 분석 | (초록 첫 부분만 확인) |
| Feng 외, "Beyond Model Collapse: Scaling Up with Synthesized Data Requires Verification"(arXiv:2406.07515) | 검증을 거친 합성 데이터는 붕괴를 막는다는 쪽 | 검증기라는 개입 |
| **274번** Escaping Model Collapse via Synthetic Data Verification(arXiv:2510.16657, ICLR 2026 포스터) | 합성 데이터 재학습에 검증기로 정보를 넣으면 붕괴를 피하고 개선으로 돌릴 수 있다는 이론과 실험(초록). 기본 개입이 "검증기" | 이 논문의 γ(원본 비율)를 "정보를 넣는 검증"으로 대체 |

**이 논문의 설정이 결론을 얼마나 좌우하나.** 정리하면 붕괴의 속도와 존재가 (1) 교체 대 누적, (2) 원본 비율 γ, (3) 세대당 표본 크기 M, (4) 분산 추정량(비편향 대 MLE)에 의해 갈립니다. 이 논문은 (1)을 교체로, (2)를 0%와 10%로, (3)을 고정으로 두고 (4)는 본문 식과 코드가 다릅니다(04 D3). 03 §6에서 이 네 가지를 정확식으로 정리했습니다. 이후 문헌이 "붕괴는 불가피하지 않다"고 하는 것은 이 논문이 틀렸다는 뜻이 아니라 (1)(2)를 바꾼 조건의 결과이고, "합성 데이터 1%도 위험하다"(Strong Model Collapse)는 (2)의 효과를 회귀 설정에서 더 세게 말하는 것입니다. 두 입장 모두 초록만 확인했으므로 인용 전에 본문 정리 조건을 읽어야 합니다.

## 4. 자료 표

| 자료 | 위치 | 라이선스 | 크기, 날짜 | 비고 |
|---|---|---|---|---|
| arXiv v3 PDF | arxiv.org/abs/2305.17493 | CC BY-NC-SA 4.0 | 2.3 MB, 2024-04-14 | `paper/paper.pdf` |
| Nature 판 PDF | doi.org/10.1038/s41586-024-07566-y | CC BY 4.0 (Crossref, PDF 쪽 759) | 1.1 MB, 2024-07-24 | `paper/nature.pdf` |
| Nature 보충 PDF | static-content.springer.com … MOESM1 | 논문과 같은 CC BY 4.0으로 보임 | 1.9 MB | `paper/nature_supp.pdf` |
| 코드(Zenodo 10.5281/zenodo.10866595) | zenodo.org/records/10866595 | CC BY 4.0 (Zenodo 메타데이터) | zip 1.3 MB | `repo/`에 풂, 실행 안 함 |
| 코드(GitHub) | github.com/Zakahler/curse_recurse | GitHub에 라이선스 표시 없음 | 별 0, 마지막 push 2024-03-24 | Zenodo와 같은 내용으로 보임 |
