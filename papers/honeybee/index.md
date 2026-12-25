---
title: "연결기 순위는 단단했지만 \"더 적은 토큰으로 선형보다 낫다\"는 소표본 한 줄이었습니다: Honeybee 검증"
date: 2026-12-25
venue: "CVPR 2024 포스터(Highlight)"
venue_note: "CVPR 공식 목록(cvpr.thecvf.com/static/virtual/data/cvpr-2024-orals-posters.json, 2026-12-25)에서 제목, 저자 4명, id 29641, decision Accept: Poster (Highlight), Poster Session 3(2024-06-20)과 CVF Open Access 주소를 확인했고 CVF 페이지(pp. 13817-13827)도 열었습니다. 분석한 판은 arXiv v2(2024-04-01, camera-ready)입니다."
tags: [멀티모달 LLM, 연결기, 시각 토큰 압축, 표본 오차, 코드 대조, 검증 모드]
paper: "Honeybee: Locality-enhanced Projector for Multimodal LLM (arXiv:2312.06742)"
code: "https://github.com/kakaobrain/honeybee"
summary: "Honeybee는 리샘플러가 잃는 국소성을 합성곱 풀링(C-Abstractor)과 deformable attention(D-Abstractor)으로 되살린 연결기를 제안합니다. 인쇄된 표로 다시 계산하니 C-Abstractor가 리샘플러보다 AvgN 4-6점 높다는 순위는 토큰 64-400 네 곳에서 z 4 이상으로 단단합니다. 반면 144토큰 C-Abstractor가 256토큰 선형보다 낫다(+0.9)는 표 3의 한 칸이 문항 24-81개 또는 이미지 30장이라 짝지음 최선으로도 z 0.83입니다. 국소성이 원인이라는 해석은 지표 없이 가설로 남고, 표 1의 SoTA 격차는 LLaVA-1.5보다 사전학습 약 92배의 자료량과 섞여 있으며, 공개 코드 기본값은 논문과 몇 곳 다릅니다. 모델 추론, 학습, API 호출, 설치는 하지 않았습니다."
---

# 연결기 순위는 단단했지만 "더 적은 토큰으로 선형보다 낫다"는 소표본 한 줄이었습니다: Honeybee 검증

*Honeybee: Locality-enhanced Projector for Multimodal LLM*(Cha, Kang, Mun, Roh; Kakao Brain, CVPR 2024 Highlight, arXiv:2312.06742)는 시각 인코더와 LLM 사이의 연결기가 시각 토큰 수를 자유롭게 정하는 유연성과 이웃 정보를 보존하는 국소성을 함께 가져야 한다고 주장합니다. 질의 기반 압축(리샘플러)은 앞의 것만 갖고 선형 투영은 뒤의 것만 가지므로, 합성곱 풀링(C-Abstractor)과 deformable attention(D-Abstractor)으로 둘 다 얻는다는 설계입니다. 논문에 인쇄된 표와 공식 코드(`kakaobrain/honeybee`)로 주장을 다시 확인했고, 모델 추론, 학습, API 호출, 설치, 체크포인트·데이터 다운로드는 하지 않았습니다.

## 단단한 것: C-Abstractor가 리샘플러보다 낫다

같은 짧은 일정(사전학습 50k·지시 4k 스텝)에서 토큰 수 64, 144, 256, 400마다 C-Abstractor가 리샘플러보다 AvgN(MMB, SEED-I, MME 지각의 정규화 평균)이 +4.7, +6.4, +4.5, +4.2점 높습니다(표 8, 그림 1). 문항 수에서 오는 표준오차를 독립 이항으로 보수적으로 잡아도 z가 4.3–6.3이고 방향이 네 곳 모두 같습니다. 이 비교는 MMB 약 1.2천 문항과 SEED-Bench 이미지 14,233문항에서 오므로 아래 소표본 칸보다 믿을 만합니다. 단 모든 칸이 단일 학습 실행입니다.

## 약한 것: "토큰 144로 선형 256보다 낫다"

§5.2는 C-Abstractor 144가 선형 256보다 공간 과제 AvgN이 +0.9점 높다고 씁니다(표 3). 그런데 표 3의 한 칸은 MMBench 하위 과제 24, 45, 81문항이거나 MME 위치 이미지 30장입니다(MMB 하위 과제의 문항 수는 인쇄값의 이산 간격에서 복원했습니다). 여섯 과제 평균의 95% 구간은 ±5점 안팎입니다.

![표 3 AvgN과 95% 구간](images/own_table3_error.png)

두 모델이 같은 문항을 푼다고 보고 갈리는 문항이 순증가분뿐인 가장 유리한 경우로 계산해도 +0.9는 z 0.83입니다. 하위 과제로는 객체 위치(OL) +11문항, 물리 관계(PR) −1문항, SEED 인스턴스 위치 −21문항이라 이득이 한 과제에 몰려 있습니다. 표 8의 넓은 벤치마크에서도 +0.6(z 0.6)이라, 확인되는 것은 "토큰 56%, 단계 시간 27% 단축에 성능 동등"입니다.

## 효율 주장은 산술로 맞습니다

단계 시간은 시각 토큰 수의 직선입니다. 표 8의 C-Abstractor 네 점은 s/step = 1.17 + 0.00745·M(R² 0.99996)이고, 선형 256과 C-Abstractor 256의 차이는 0.03 s(1%)입니다. 시각 토큰 하나를 더하는 비용을 7B LLM(동결, 활성값 역전파와 재계산)의 FLOPs로 환산하면 A100 피크의 37–56%에 해당해 표가 산술상 일관됩니다.

![표 8 단계 시간과 AvgN](images/own_steptime_avgn.png)

## "국소성이 원인"은 가설입니다

국소성을 재는 지표는 없고 근거는 어텐션 맵 한 예(그림 3)와 부록의 질적 그림입니다. 공개 코드의 C-Abstractor는 합성곱 블록 외에 읽기 MLP(21 M)와 위치 임베딩을 가져 총 약 37 M 파라미터(선형 4.2 M, 리샘플러 106 M)이고, 이 구성은 논문 본문에 설명이 없습니다. 일대일로 국소성을 완전히 보존하는 선형이 같은 토큰 수(256)에서 C-Abstractor보다 낮아(AvgN +1.6) "보존"만으로는 설명되지 않습니다. 모든 연결기를 사전학습 50k 스텝으로 고정해 리샘플러가 덜 수렴했을 가능성도 시험하지 않았습니다.

## 표 1의 SoTA는 연결기 효과가 아닙니다

표 1의 Honeybee는 최종 설정(7B M=144, 13B M=256)이 아니라 표 7의 13B, 336px, M=576 행이고, 긴 일정은 LLaVA-1.5보다 사전학습 표본이 약 92배(51.2 M 대 0.558 M), 지시 표본이 약 1.9배입니다. 같은 레시피에서 연결기만 바꾼 효과(같은 M=256)는 MMB +3.1, SEED-I +0.2라 표 1의 MMB +5.9를 다 설명하지 못합니다. 격차의 독립 z는 MMB 3.1, MME 지각 3.1인 반면 SEED-I +0.5는 0.9, LLaVA-Bench +6.8은 1.65(60문항)라 "significant gaps" 캡션은 일부 칸에만 맞습니다.

## 코드 기본값은 논문과 다릅니다

공개 코드를 정적으로 대조한 결과, 기본 config의 시각 특징 층은 마지막 층(`-1`)인데 논문은 끝에서 두 번째이고, 사전학습 학습률은 1e-4(논문 3e-4)이며, 멀티턴 중복 제거는 GQA만 활성입니다. README 모델 표의 7B M256 행에는 논문이 13B로 적은 MM-Vet·MMMU·POPE 값이 들어가 있습니다. 체크포인트의 실제 config는 받지 않아 확인하지 못했습니다.

## 인용할 때

- 인용 가능: "같은 일정·토큰 수에서 C-Abstractor가 리샘플러보다 AvgN이 4–6점 높다(단일 시드)", "144토큰 C-Abstractor는 256토큰 선형과 성능이 같고 27% 빠르다", "단계 시간은 시각 토큰 수에 선형이다".
- 피할 것: "더 적은 토큰으로 선형보다 낫다", "국소성 보존이 원인", "표 1 격차는 연결기 효과", "코드 기본값이 논문 설정".

전체 계산과 코드 대조는 `analysis/03_analysis.md`, `analysis/04_code_verification.md`에 있습니다.

## 자료

- [통합 리포트(HTML)](report/report_public.html)
- [01. 논문 분석: Honeybee (arXiv:2312.06742)](analysis/01_paper_analysis.md)
- [02. 계보와 관련 연구](analysis/02_prior_work.md)
- [03. 분석: 표 재계산, 표본 오차, 연결기 비교의 공정성](analysis/03_analysis.md)
- [04. 논문 ↔ 공식 코드 대조](analysis/04_code_verification.md)
