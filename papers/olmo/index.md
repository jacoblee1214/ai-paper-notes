---
title: "OLMo 논문의 숫자를 다시 계산했다: 산술은 맞고, 비교 점수는 판마다 바뀌었다"
date: 2026-12-04
venue: "ACL 2024"
venue_note: "ACL 2024 Long Papers, Best Theme Paper Award. ACL Anthology 2024.acl-long.841(aclanthology.org, 2026-12-04)에서 제목, 쪽 15789-15809, DOI 10.18653/v1/2024.acl-long.841과 'Award: Best Theme Paper Award' 표기를 확인했고 Crossref에서도 같은 DOI를 확인했습니다. 분석한 본문은 arXiv v4(2024-06-07)이며 게재본과의 본문 차이는 비교하지 않았습니다."
tags: [사전학습, 공개 모델, 평가 설계, 통계 검정, 재현성, 검증 모드]
paper: "OLMo: Accelerating the Science of Language Models (arXiv:2402.00838)"
project: "https://arxiv.org/abs/2402.00838"
code: "https://github.com/allenai/OLMo"
summary: "OLMo의 파라미터 수, 6ND, 에너지·탄소, 표 3 평균은 모두 재계산과 일치합니다. 그러나 평균 점수는 Pythia·RPJ-INCITE보다 높을 뿐 LLaMA·MPT와 구별되지 않고 Falcon·Llama 2에는 1.1-1.2점 낮습니다. 비교 모델의 점수가 arXiv 판마다 바뀌어 OLMo-7B의 평균 순위가 2위에서 5위가 되었고, 보조 6과제로 한 '합산 기준 앞선다'는 근거가 없으며, 표 1의 1B 학습 토큰 등 일부 표가 공개 설정과 다릅니다."
---

# OLMo 논문의 숫자를 다시 계산했다

OLMo(Groeneveld 외, ACL 2024 Best Theme Paper)는 7B·1B 언어 모델을 데이터(Dolma), 학습 코드, 500개 이상의 중간 체크포인트, 로그와 함께 공개했습니다. 이 글은 논문의 표와 그림을 문항 수로 다시 검정하고 공개 설정과 대조한 결과입니다. 학습·추론·다운로드는 하지 않았습니다.

## 산술은 맞습니다

구성(폭, 층, MLP 크기, 어휘)에서 다시 센 파라미터는 7B 6,888,095,744, 1B 1,176,764,416으로 Hugging Face 메타데이터와 같습니다("1B"는 실제 1.18B). 표 6의 탄소 8행과 표 3의 평균 11행도 재계산과 일치합니다. 다만 부록 B의 총 69.78 tCO2eq은 A100 실행 한 줄(104 MWh x PUE 1.1 x 0.610)이고, LUMI 실행(135 MWh)은 탄소 강도 0을 가정한 것입니다. 239 MWh는 PUE를 곱하기 전의 합입니다.

## "비슷하거나 낫다"는 구별 가능한 범위로 줄여야 합니다

![과제별 차이와 95% 구간](images/own_task_diffs.png)

문항 표본 오차(논문이 분할을 밝히지 않아 테스트·검증 두 시나리오로 계산)로 보면 8과제 평균은 Pythia 6.9B(+6.3)와 RPJ-INCITE(+2.6)보다 확실히 높고, LLaMA 7B(-0.3), MPT(-0.5)와는 구별되지 않으며, Falcon(-1.1)과 Llama 2(-1.2)에는 경계 수준으로 낮습니다. arc_e(Falcon, MPT, Llama 2에 -4~-5)와 boolq(Llama 2에 -6.8)는 유의하게 낮습니다. 7B급 7개 중 평균 5위입니다. 1B는 TinyLlama와 평균이 구별되지 않고, boolq는 다수 클래스 기준선(62.2%)보다 낮습니다.

## 비교 모델 점수가 판마다 바뀌었습니다

![판 간 변화](images/own_version_changes.png)

arXiv v1에서 v2(5일 뒤)로 가면서 Llama 2 7B의 arc_e가 57.7에서 69.5로, boolq가 73.5에서 80.2로 바뀌었고 LLaMA 7B도 갱신됐습니다. OLMo-7B 행(평균 69.3)은 모든 판에서 같습니다. 그래서 OLMo-7B의 평균 순위가 2위(v1)에서 5위(v4)로 내려갔고, 바뀐 이유와 평가 프로토콜은 논문에 없습니다. v1 본문의 "9개 중 8개에서 3위 안"은 v1 표로 세면 6개였습니다. 학습 토큰이 가장 많은(2.5T) 모델이라는 점도 보정되지 않았습니다.

![학습 토큰 수와 점수](images/own_tokens_score.png)

## 보조 과제와 어닐링

부록의 보조 6과제에서 "합산 기준 다른 모델을 앞선다"는 평균 차의 |z|가 최대 1.3이라 근거가 없습니다. mrpc(68.4)와 wnli(56.3)의 OLMo 값은 검증 세트의 다수 클래스 비율(68.38, 56.34)과 소수점까지 같습니다. 그림 1에서 읽은 점으로는 마지막 1000 스텝 학습률 0 감쇠의 이득이 8과제 평균 +0.28이고, 6개 과제는 오르지만 arc_e는 2.5점 떨어집니다.

## Paloma와 공개 설정

![Paloma 출처별 위치](images/own_paloma_gap.png)

그림 2의 마커를 PDF 벡터에서 읽으면 OLMo-7B는 합산에서 MPT와 동순위이고 Dolma, Reddit, C4, PTB에서 1위, Wikipedia 계열과 RedPajama에서 5위입니다. 오염 제거는 OLMo만 했습니다. 공개 설정과 대조하면 표 1의 1B "2T 토큰"은 설정, HF 카드, Dolma 논문 모두 3.1T이고, 1B는 코사인 스케줄(본문은 선형), 7B 설정에는 논문에 없는 초기 1000 스텝 클리핑 10배와 임베딩 감쇠 제외가 있습니다. 2.46T 실행과 표 5의 배치 2160 설정은 저장소에 없습니다. 표 2의 "Common Crawl 88.8%"는 표 2가 아니라 학습 표본(v1.5 sample)의 구성에 가깝습니다.

## 인용할 때

판 번호와 평가 프로토콜을 함께 적고, 경쟁력은 "LLaMA·MPT와 구별 불가한 수준"으로, 표 7은 인용하지 않는 것이 안전합니다. 자세한 근거와 재실행 방법은 함께 올린 분석 노트에 있습니다.

## 자료

- [통합 리포트(HTML)](report/report_public.html)
- [01. 논문 분석: OLMo (arXiv:2402.00838)](analysis/01_paper_analysis.md)
- [02. 계보와 관계: OLMo (arXiv:2402.00838)](analysis/02_prior_work.md)
- [03. 검증: OLMo (arXiv:2402.00838)](analysis/03_analysis.md)
- [04. 코드·자료 대조와 주장 판정: OLMo (arXiv:2402.00838)](analysis/04_code_verification.md)
