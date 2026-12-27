---
title: "Gate 하나로 attention sink가 사라진다는 최우수 논문, 표를 다시 계산해 보니"
date: 2026-11-30
venue: "NeurIPS 2025"
venue_note: "NeurIPS 2025 구두 발표(neurips.cc/virtual/2025/oral/120217, proceedings.neurips.cc 초록 페이지 확인). blog.neurips.cc의 2025-11-26 발표문이 최우수 논문 4편 중 하나로 나열 (2026-11-30 확인)"
tags: [attention sink, gated attention, massive activation, 통계 검정, 검증]
paper: "Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free (arXiv:2505.06708)"
code: "https://github.com/qiuzh20/gated_attention"
summary: "SDPA 출력 뒤 head별 sigmoid gate가 성능을 올리고 attention sink를 없앤다는 논문을 표 재계산, 구조 역산, 문항 수 기반 검정, 공식 코드 정적 대조로 살폈습니다. 방향은 일관되지만 크기는 시드 1개이고, 변형 간 순위는 잡음과 구분되지 않으며, sink 소멸이 성능 향상의 원인이라는 증거는 논문 자신의 표에 없습니다. 학습과 모델 추론은 하지 않았습니다."
---

# Gate 하나로 attention sink가 사라진다는 최우수 논문, 표를 다시 계산해 보니

Qiu et al.(NeurIPS 2025, 최우수 논문상)은 softmax attention의 SDPA 출력에 head별 sigmoid gate 하나(`Y ⊙ σ(XW_θ)`)를 곱하면 성능이 오르고, 첫 토큰으로 쏠리는 attention sink와 massive activation이 줄어든다고 보고합니다. 이후 Qwen3-Next가 같은 gate를 채택했습니다(transformers 코드에서 SDPA 뒤 `attn_output * torch.sigmoid(gate)`를 확인). 이 글은 논문 표에 인쇄된 숫자를 다시 계산하고 공식 코드를 읽어, 무엇을 어디까지 믿을 수 있는지 정리한 기록입니다. 학습과 모델 추론, 가중치 다운로드는 하지 않았습니다.

## 논문이 한 것

15B MoE(활성 2.54B, 400B 토큰)와 밀집 1.7B(400B–3.5T 토큰)에서 gate의 위치(G1 SDPA 뒤, G2 value, G3 key, G4 query, G5 출력 사영 뒤), 단위(headwise, elementwise), head 공유 여부, 곱셈과 덧셈, sigmoid와 SiLU를 바꿔 가며 비교합니다. 이득의 원인은 W_V W_O 사이의 비선형성과 입력 의존 희소성이라고 설명합니다.

## 방향은 일관되지만 크기는 시드 하나

표 1에서 G1 elementwise gate는 PPL을 6.026에서 5.761로 낮추고 Hellaswag, MMLU, GSM8k, C-eval을 각각 +1.6, +2.0, +2.4, +1.9점 올립니다. 밀집 1.7B 표 2에서도 gate 행이 baseline보다 높은 비교가 24개 중 23개입니다.

다만 논문에는 시드 수도 문항 수도 없고 모든 행이 한 번 학습한 결과입니다. 공개 표준 분할의 문항 수를 가정해 변형 14개 × 벤치 4개 = 56개 비교를 Holm으로 보정하면 유의한 것은 **MMLU +2.03점 하나**였습니다. 가장 강한 증거는 같은 +201M 파라미터를 query 헤드 48개에 쓴 baseline과의 비교로, MMLU +2.37점(z 4.05)이 보정 후에도 남습니다.

![표 1 변형별 baseline 대비 차이와 95% 구간](images/own_table1_forest.png)

*그림: 우리가 그린 표 1의 변형별 차이와 95% 구간(문항 수 기반, 시드 잡음은 포함되지 않음). 파란색은 G1, 주황색은 파라미터를 늘린 baseline.*

논문이 해석하는 변형 간 차이(headwise 대 elementwise, sigmoid 대 SiLU, 곱셈 대 덧셈, head 전용 대 공유)는 MMLU 기준 p 0.19–0.57로 잡음과 구분되지 않습니다. PPL은 표준오차를 계산할 수 없지만, 상위 gate 변형들의 PPL 폭(0.061)이 파라미터를 단순히 늘린 baseline의 이득(0.047–0.073)과 같은 크기입니다. 상위 변형의 순위는 읽을 수 없습니다.

## sink 소멸은 이득의 원인이 아니라 동반 현상

표 4에서 첫 토큰 attention 비율은 baseline 0.467, G1 elementwise 0.048이고 최대 활성은 1053에서 94로 줄어듭니다. 그런데 baseline 대비 PPL 이득을 보면 sink가 거의 그대로인 NS-sigmoid(0.451)가 0.126, value gate(0.297)가 0.206, G1(0.048)이 0.265입니다. sink가 남아 있어도 G1 이득의 절반 안팎이 나옵니다. 그러므로 "sink를 없앴기 때문에 좋아졌다"는 이 표가 지지하지 않고, sink 소멸은 같은 gate의 동반 효과로 읽는 편이 맞습니다.

![첫 토큰 attention 비율 대 PPL](images/own_sink_vs_ppl.png)

*그림: 우리가 그린 표 4의 sink 비율 대 PPL(원 크기는 최대 활성). 값은 논문 표에서 옮겼고 모두 한 번 학습한 결과입니다.*

또 서론은 "3.5T 토큰 모델에서 sink 없음"이라고 하지만 sink 수치(그림 2, 표 4, 그림 6)는 모두 400B 토큰 MoE의 것입니다. 같은 방향의 독립 결과로 7B 100B 토큰 학습의 gate 실험(Sun et al., ICML 2026)이 sink를 46.0%에서 4.5–31.2%로 줄였지만 완전 제거는 아니었고 그쪽도 시드 하나입니다.

## 비용과 긴 문맥

논문은 "gate의 지연 증가는 2% 미만"이라고 한 문장만 씁니다. 표 1의 추가 파라미터 열을 맞추는 구조를 역산하면 d_model 2048, 24층 하나만 나오고, 이 구조에서 elementwise gate는 +201M 파라미터(활성의 7.9%)이고 토큰당 순전파 FLOPs가 약 6.8% 늘어납니다. FLOPs가 곧 지연은 아니지만 2% 근거는 제시되지 않았습니다. headwise는 +0.05%, 밀집 1.7B는 FFN 폭을 줄여 FLOPs가 +0.5%입니다.

긴 문맥은 표 5의 RULER입니다. 괄호 안 하락폭 산술은 모두 맞습니다. 학습 길이 안(4k–32k)에서 gate 모델의 이득은 0.3–1.7점이고, YaRN으로 확장한 뒤에야 +5점(4k)에서 +35점(32k)으로 벌어집니다. "10점 이상"은 16k 이상에서만 맞습니다. sink를 없앤 비 gate 대조가 없어서 "sink가 없어서"인지 "gate가 달려서"인지는 분리되지 않습니다.

![RULER 점수](images/own_ruler.png)

*그림: 우리가 그린 표 5의 RULER 점수. 학습 길이 안과 YaRN 확장 뒤의 차이가 다릅니다.*

## 공식 코드

공개 코드는 Qwen3를 고쳐 headwise와 elementwise gate를 넣은 모델링 파일과 7토큰 문장 하나의 attention map을 그리는 demo뿐입니다. gate는 q_proj 출력 열을 늘려 함께 계산하고 sigmoid를 softmax·V 뒤, 출력 사영 앞에서 곱하며 논문 식 (5)와 일치합니다. 반면 G2–G5, 공유, 덧셈, SiLU, NS-sigmoid 구현과 학습·평가 코드는 없어 표 1·3·4의 대부분과 sink 측정은 공개 코드로 재현할 수 없습니다. 공개 가중치는 학습 토큰 수가 적혀 있지 않고, 코드는 논문 본문에 없는 QK norm을 씁니다.

## 인용할 때

- gate의 이득은 방향이 일관된 시드 1개의 결과로 쓰고, 변형 간 순위는 인용하지 않는 편이 안전합니다.
- sink는 "크게 줄었다"가 맞고(400B MoE 측정), 성능 향상의 원인이라고 쓰지 않습니다.
- "지연 2% 미만"은 인용하지 않습니다.
- RULER 이득은 YaRN 확장 뒤 16k 이상에서만 10점을 넘습니다.

## 한계

이 분석은 논문 표의 인쇄값과 가정한 문항 수에 기반하며 학습 시드 잡음은 알 수 없습니다. 후속 문헌 중 일부는 제목과 요약만 확인했습니다. 공개 체크포인트로 첫 토큰 attention 비율을 직접 재는 일은 하지 않았습니다.

## 자료

- [통합 리포트(HTML)](report/report_public.html)
- [01. 논문 분석: Gated Attention for Large Language Models (arXiv:2505.06708)](analysis/01_paper_analysis.md)
- [02. 계보, 대안, 이후 연구](analysis/02_prior_work.md)
- [03. 검산과 통계 (표 재계산)](analysis/03_analysis.md)
- [04. 논문과 공식 코드 대조 (정적 읽기, 실행 없음)](analysis/04_code_verification.md)
