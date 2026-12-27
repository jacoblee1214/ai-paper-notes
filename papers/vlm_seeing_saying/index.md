---
title: "VLM은 다시 보는가, 말하기만 하는가: VisualSwap의 큰 하락은 견고하지만 해석에는 대조가 빠져 있습니다"
date: 2026-12-28
venue: "ICML 2026 구두 (스포트라이트 채택)"
venue_note: "ICML 2026 공식 목록(icml.cc/static/virtual/data/icml-2026-orals-posters.json, 2026-12-27 확인)에서 제목 일치, 구두 항목(id 71047, /virtual/2026/oral/71047)과 포스터 항목(id 65441) 모두 decision Accept (spotlight), OpenReview DdU1o2ZvWi."
tags: [VLM, 자기 성찰, 시각 근거, 평가, 검증 모드]
paper: "Are VLMs Seeing or Just Saying? Uncovering the Illusion of Visual Re-examination (arXiv:2605.15864)"
code: "https://github.com/visualswap/visualswap"
summary: "VisualSwap은 VLM이 추론 중 그림을 다시 확인하겠다고 말한 뒤 이미지를 닮았지만 답이 다른 것으로 바꿔 이어 쓰게 합니다. 15개 모델 모두 정확도가 17.9-60.3%p 떨어지고(800문항, 표본 오차 ±3.4%p) 사용자 턴으로 재확인을 지시하면 회복됩니다. 이 주된 결과는 표 재계산에서 견고합니다. 그러나 Thinking이 3배 취약하다는 서술은 Qwen3-VL 일부에만 맞고 추론 길이 교란이 있으며, 규모에 따라 더 나빠진다는 것은 Δ 지표의 인공물이고, 표 3과 11의 열 라벨이 본문과 뒤바뀌어 있습니다. 성찰 문장이 재확인을 일으키지 않는다는 인과 해석에는 성찰 문장 없는 이어 쓰기와 같은 대조가 없습니다. 공식 코드는 Base와 Probe만 담고 있습니다."
---

# VLM은 다시 보는가, 말하기만 하는가

*Are VLMs Seeing or Just Saying?*(Shi, Yang 외, ICML 2026 구두)는 추론형 VLM이 쓰는 "그림을 다시 확인해 보겠다"는 문장이 실제 재확인을 일으키는지 묻습니다. 저자가 공개한 코드는 Base와 Probe 두 설정과 판정뿐이고 문항별 출력 파일이 없어, **논문 표에 인쇄된 값을 다시 계산**하고 공식 코드를 정적으로 읽어 대조했습니다. 모델 추론, 학습, 데이터·가중치 다운로드, 설치는 하지 않았습니다. 논문이 CC BY 4.0이라 선 차트인 그림 2, 3, 4를 출처와 함께 넣었고 이미지 예시와 모델 출력이 든 그림은 넣지 않았습니다.

## 프로토콜

한 문항은 이미지 두 장 I_a, I_b와 질문 Q입니다. 두 이미지는 닮았지만 답이 다릅니다. I_b는 원본 벤치마크 이미지이고 I_a는 사람이 단서를 정해 이미지 생성 모델로 만든 수정본입니다. VisualSwap은 R_a = M(I_a, Q)를 만든 뒤, 이미지를 I_b로 바꾸고 R_a와 성찰 문장 P를 이어 생성합니다(Probe). 정확도 Acc_probe를 I_b에 대한 일반 추론 Acc_base와 비교한 Δ가 지표입니다. 이미지 교체는 KV 캐시 조작이 아니라 **전체 문맥의 재프리필**이라, probe 시점의 모델은 I_a를 본 적이 없고 R_a의 텍스트만 받습니다. VS-Bench는 MathVista, MathVerse, MathVision, MMMU-Pro에서 각 200쌍, 총 800쌍입니다.

## 큰 하락은 견고합니다

15개 모델의 평균 정확도 Base 대 Probe를 표 2에서 다시 계산하니 45칸이 모두 일치했고, 800문항의 Wilson 95% 구간은 폭이 약 ±3.4%p입니다. 가장 작은 Δ가 17.9%p라 15개 모두가 표본 오차를 크게 넘습니다.

![Base 대 Probe](images/own_probe_pairs.png)

*표 2의 15개 모델 평균 Probe(점, Wilson 95% 구간)와 Base(회색 막대). 우리가 다시 그린 그래프.*

사용자 턴으로 재확인을 지시하는 Multi-turn은 회복률(Multi − Probe)/(Base − Probe)이 8B-Instruct 0.52, 8B-Thinking 0.78, 235B-Instruct 0.84, 235B-Thinking 0.94입니다. "거의 완전한 회복"은 235B에서만 맞습니다.

## Thinking은 3배 취약한가

Δ의 Thinking/Instruct 비는 Qwen3-VL 32B, 30B-A3B, 235B에서 2.6–2.7배이고 8B는 1.75배, ERNIE 1.76배, Kimi-VL 1.57배입니다. Δ는 Base가 높은 쪽에서 크게 나오므로 probe 정확도로 보면, Qwen3-VL 4쌍과 ERNIE에서 Thinking이 9.4–27.2%p 낮지만(z −4.1 ~ −11.3, 짝짓지 않은 보수적 검정) **Kimi-VL은 Thinking이 오히려 6.0%p 높고** Qwen2.5-VL 기반 3개는 구별되지 않습니다. 또 표 10은 ERNIE "Instruct"의 저장소로 사전학습 Base 모델(모델 카드가 "Base model", Training Stage "Pretraining"이라고 적음)을 가리킵니다.

규모에 대해서도 같습니다. Thinking의 probe 정확도는 8B 36.6, 235B 34.1로 구별되지 않고(z −1.05) Δ가 커진 것은 Base가 오른 탓입니다. Instruct는 규모에 따라 probe 정확도가 오릅니다(+14.7%p, z 6.0).

## 추론 길이가 교란일 수 있습니다

그림 4는 "유지한 추론 비율"로 길이를 조절합니다. Thinking과 Instruct를 같은 비율에서 비교하면 토큰 수가 크게 다릅니다. 그림 2, 3의 사례 한 건에서 읽은 R_a 길이(8B Instruct 약 2,750 대 Thinking 약 4,800, 235B Instruct 약 720 대 Thinking 약 2,100토큰)에 맞춰 Thinking의 곡선을 보간하면 Instruct와 같은 값이 나옵니다(8B 45.2 대 46.6, 235B 61.9 대 61.3). 사례 한 건과 선형 보간이라 증명이 아니라 가설이고, 같은 길이의 R_a로 직접 확인해야 합니다.

![추론 길이](images/own_length.png)

*표 13의 평균 곡선과 길이를 맞춘 지점(별표, 읽기 오차 약 ±150토큰). 우리가 다시 그린 그래프.*

![논문 그림 4](images/paper_fig4.png)

*논문 그림 4(출처 arXiv:2605.15864, CC BY 4.0).*

## 시각 주의 분석

논문은 probe에서 시각 주의가 "거의 오르지 않는다"고 쓰지만 표 5에서 개입 뒤 100토큰의 이미지 주의는 앞 100토큰의 1.48–2.17배(probe 16칸 전부 1 초과)이고 Multi-turn은 1.95–4.98배입니다. 순위(Multi-turn이 큼)는 16칸 모두 맞습니다. 100사례의 평균이고 구간이 없으며, 앞뒤 창의 위치 차이(턴 경계 효과)와 주의 질량이 정보 사용이 아니라는 점이 교란입니다. 주의 2배 증폭(표 9)은 8B-Instruct +7.9, 8B-Thinking +18.2%p이지만 격차의 35%, 46%를 메우는 데 그치고(Multi-turn은 52%, 78%) 무관 토큰을 증폭한 대조가 없어 "인과 증거"로 쓰기에는 약합니다.

![시각 주의 비](images/own_attention.png)

*표 5에서 개입 뒤 100토큰 / 앞 100토큰 시각 주의 비(층 4개 평균). 우리가 다시 그린 그래프.*

![논문 그림 2](images/paper_fig2.png)

*논문 그림 2(Qwen3-VL-8B, 사례 한 건. 출처 arXiv:2605.15864, CC BY 4.0).*

![논문 그림 3](images/paper_fig3.png)

*논문 그림 3(Qwen3-VL-235B-A22B, 사례 한 건. 출처 arXiv:2605.15864, CC BY 4.0).*

## 표와 서술이 어긋나는 곳

- **표 3, 11의 열 라벨이 본문과 뒤바뀌어 있습니다.** 표 11의 "Ia" 열이 표 2의 Base(= 원본 I_b)와 60칸 모두 같고 공식 코드 README도 Base = M(I_b, Q), I_b = 원본이라고 적습니다. 바로잡으면 수정 이미지가 평균 2.1%p 어렵고 세 모델은 구간이 0을 제외합니다.
- **표 6의 표준편차**는 3.1–4.9인데 본문은 "σ ≤ 1.1"이라 씁니다. 한 문구당 이항 표준오차의 1.8–2.9배입니다.
- **표 13의 단조성**은 평균 곡선에서 성립하고 과제별로는 16곡선 중 14개입니다.

## 인과 해석에 빠진 대조

결론 "VLM은 보는 대신 말하기만 한다"를 뒷받침하려면 (a) 성찰 문장 없이 이어 쓰기, (b) I_a를 그대로 둔 채 성찰 문장만 붙인 probe(성찰 문장 자체의 비용), (c) 같은 R_a 길이의 Instruct 대조가 필요합니다. 셋 다 없습니다. 그리고 재프리필이라 이 실험은 "R_a의 텍스트와 이미지가 충돌할 때 텍스트를 따르는가"를 재며, 문맥 속 텍스트를 모델이 자기 것으로 받아들이는 성질(프리필 연구와 같은 현상)이 한 원인일 수 있습니다. 표 16에서 초기에 틀린 문항의 같은 오류 반복(235B-Thinking 72/80, 90%)은 사람이 수동 판정했고 I_b에 대한 독립 풀이 오류와 비교가 없어 R_a 때문인지 문항 난이도 때문인지 나뉘지 않습니다.

## 공식 코드의 범위

코드는 Base(exp1), 수정 이미지 단독(exp2), Probe(exp3)와 판정(`run_evaluation.py`)만 담습니다. Multi-turn, 주의 점수, 증폭, 길이 절제, 문구·자연 트리거 실험, 층화 분석은 없고 문항별 출력 파일도 없습니다. 코드와 HuggingFace 데이터 모두 라이선스 표기가 없습니다. 또 Probe 맥락은 Thinking에서는 사고 부분만(최종 답은 잘림), Instruct에서는 최종 답이 포함된 전체 응답으로 만들어집니다(`run_inference.py`의 `build_stage2_prefill_requests`). 논문은 R_a를 한 가지로 서술합니다.

## 인용할 때

큰 probe 하락과 Multi-turn 회복(특히 235B)은 인용해도 됩니다. Thinking 3배, "큰 모델이 더 나쁨", 표 3·11의 열, "σ ≤ 1.1", "시각 주의가 거의 오르지 않는다", 주의 증폭의 인과 증거는 그대로 인용하지 않습니다.

## 자료

- [통합 리포트(HTML)](report/report_public.html)
- [01. 논문 분석: Are VLMs Seeing or Just Saying? (arXiv:2605.15864)](analysis/01_paper_analysis.md)
- [02. 계보와 관련 분석](analysis/02_prior_work.md)
- [03. 검산과 재계산](analysis/03_analysis.md)
- [04. 코드 대조와 주장 검증](analysis/04_code_verification.md)
