---
title: "스펙트럼 전처리가 이득의 원인인가: FuRA의 식을 검산하고 표를 다시 계산했습니다"
date: 2026-12-10
venue: "NeurIPS 2026 포스터"
venue_note: "NeurIPS 2026 공식 목록(neurips.cc/static/virtual/data/neurips-2026-orals-posters.json, 2026-12-10 확인)에서 id 148186, 제목 일치, decision Accept (poster), eventtype Poster, topic Deep Learning->Algorithms입니다. 발표 페이지는 neurips.cc/virtual/2026/poster/148186입니다."
tags: [PEFT, LoRA, SVD, 미세조정, 표본 오차, 검증 모드]
paper: "FuRA: Full-Rank Parameter-Efficient Fine-Tuning with Spectral Preconditioning (arXiv:2605.22869)"
code: "https://github.com/yequanzhao/FuRA"
project: "https://yequanzhao.github.io/FuRA/"
summary: "사전학습 가중치를 블록 SVD로 다시 매개화하고 한쪽 기저를 고정하는 FuRA의 식 5와 표 2를 중심 차분으로 검산하면 맞습니다. 그러나 정방 층에서는 사영이 항등이고 AdamW에서는 S 가중이 S²가 아니라 S¹입니다. 학습 파라미터 1.46%는 공식 코드 기본 형상으로 재현되고, 상식 추론 +1.37은 시험 표본 오차 기준으로 유의하나 LIFT와 구분되지 않으며, 수학 RL은 8칸 중 7칸에서 구간이 0을 포함합니다."
---

# 스펙트럼 전처리가 이득의 원인인가

*FuRA*(Zhao, Zhang, Tan, Moran, Qin, Zhang, NeurIPS 2026 포스터)는 사전학습 가중치 W를 블록마다 SVD해 W = L S R로 다시 쓰고, 큰 코어 L(출력 쪽 기저)을 얼린 채 작은 코어 R과 특이값 S만 학습합니다. 학습 파라미터는 LoRA와 같은 수준(LLaMA-3-8B에서 1.46%)이고, 갱신이 "사전학습 열 공간으로의 사영과 특이값 제곱 가중"이 되어 전체 미세조정보다 낫다고 주장합니다. 이 글은 식을 검산하고 인쇄된 표를 다시 계산한 기록입니다. **학습, 추론, 시뮬레이션, 설치, 공식 코드 실행은 하지 않았습니다.** 분석 판은 arXiv v2(2026-10-31)입니다.

## 유도는 맞고, 범위가 좁습니다

식 5와 표 2의 다섯 모서리, 식 2를 작은 고정 행렬에서 중심 차분 기울기로 검산하면 상대 오차 1.2e-9 이하로 모두 맞습니다. 다만 세 가지를 같이 읽어야 합니다.

1. **정방 가중치에서는 사영이 항등입니다.** SVD FT(식 2)에서 U가 정방 직교행렬이면 U U^T = I이고 ΔW = -η W W^T G, 곧 전처리만 남습니다. "한 기저를 얼리면 갱신이 열 공간에 갇힌다"는 U가 직사각일 때, 즉 FuRA의 d_out × b 블록이나 d_out > d_in 층에서만 실질 제약입니다.
2. **실험은 AdamW인데 식은 SGD 한 걸음입니다.** 원소별 부호 극한에서 S의 크기가 정규화로 사라져 유효 갱신이 -η U S sign(U^T G)가 되고 S 가중은 S²가 아니라 S¹입니다. 논문은 1 < p < 2라고 쓰는데, "S² 전처리가 이득의 원인"이라는 설명은 SGD 식에서만 정확합니다.
3. **전체 랭크 용량은 표현력이 아닙니다.** ΔW는 랭크 상한이 없지만 블록 하나가 닿는 출력 방향은 b/d_out(LLaMA-3-8B에서 1.6–6.3%, gate·up은 0.45%)이고, LoRA의 전역 랭크 갱신과 표현 가능한 집합이 서로를 포함하지 않습니다.

## 파라미터 수: 표는 코드로 재현되고 글은 아닙니다

![학습 파라미터 비율](images/own_param_budget.png)

식 d_in·(b + 1)에 공식 코드 기본 형상(q, k, v는 (64, 64), o는 (32, 128), gate·up은 (64, 64), down은 (112, 128))을 넣으면 118.69M, 어댑터 포함 분모로 1.456%가 되어 표 1·3의 1.46%가 재현됩니다. 부록 D.6 글의 형상(Q/K/V/O 모두 (32, 128))이면 1.76%입니다. 표 20의 두 칸(b = 8에 0.03%, b = 1에 0.14%)은 식으로는 반대(0.14%, 0.03%)이고, 표 3의 LoRA·PiSSA 행은 r 표기와 % 열이 어긋납니다(LLaMA-2의 3.33%는 r = 128의 값).

## 효율 주장은 구현 경로에 달려 있습니다

![토큰당 FLOPs](images/own_flops.png)

LLaMA-3-8B 선형층의 순전파와 역전파 FLOPs를 세면 S를 작은 활성값에 곱하는 경로는 LoRA와 같고(0.68), 공식 상식 SFT 스크립트의 기본 torch 경로(스케일된 L을 밀집으로 만든 뒤 곱함)는 Full FT와 같습니다(1.02). 표 1이 어느 경로의 측정인지 논문에 없습니다. 메모리 4.1 GB 차이(LoRA 26.8, FuRA 22.7)는 학습 상태 크기(0.09 GB 차이)로 설명되지 않고, 부록의 설명("LoRA가 입력을 추가 저장")은 활성값 계수와 맞지 않습니다. 계수는 산술이고 측정하지 않았습니다.

## 성능 표를 표본 오차로 읽기

![상식 추론 평균](images/own_commonsense.png)

LLaMA-3-8B 상식 추론 8과제 평균에서 FuRA 88.01은 Full FT 86.64보다 +1.37입니다. 공개 test 크기를 가정한 시험 표본 오차는 평균 0.30pp라 z = 3.1이지만, Full FT, LoRA, DoRA는 단일 실행(타 논문 인용)이고 LIFT 87.88과는 +0.13pp로 구분되지 않습니다(z = 0.3). FuRA의 3시드 표준편차는 0.087(모집단)이라 시험 표본 오차가 더 큰 잡음원입니다.

![수학 RL 차이](images/own_rl_welch.png)

수학 GRPO(표 4, 15)는 8칸 중 6칸에서 점추정이 Full FT보다 높지만 시드 3개 Welch 95% 구간이 0을 벗어난 칸은 하나(Qwen3-1.7B AMC23)이고 Holm 보정 후에는 없습니다. 같은 표에서 RandLoRA가 AIME-25에서 FuRA보다 4.55pp 높습니다. 표 15의 네 칸(Qwen2.5-7B의 DoRA AMC23·MATH-500과 FuRA AMC23, Qwen3-1.7B RandLoRA의 MATH-500)은 3시드 정수 격자에서 불가능하고, 7B DoRA는 시드 2개로 설명됩니다.

## 표 안의 작은 불일치

- 본문 "+2.87 over DoRA"는 표 3에서 +2.97입니다(v1은 +4.45, +1.27도 오기였고 v2에서 고쳐졌으나 이것만 남음).
- LLaMA-3 PiSSA 행의 과제 평균은 86.15인데 인쇄는 85.90입니다.
- LLaVA 표 17의 FuRA 평균은 재계산 67.47(인쇄 67.6)이라 DoRA(67.70)에 -0.23입니다.
- 표 14의 "Std"는 모집단 표준편차이고 표 15는 표본 표준편차입니다.
- v1 표 1의 RandLoRA 평균 54.96은 v2에서 83.28로 고쳐졌습니다.

## 공식 코드와 다른 점

상식 스크립트의 기본 시드는 43 하나라 그대로 돌리면 87.91이 나오고 표 3의 88.01은 시드 42–44 평균입니다. RL 학습률은 표 10(1e-4), 그림 5b(3e-5), `reproduce.sh`(9e-5)가 서로 다릅니다. RL 기준선의 설정이 논문에 없고 코드의 LoRA는 r = 32입니다. README가 가리키는 `docs/kernel.md`와 `fura_kernels`가 저장소에 없고, 루트에 LICENSE 파일이 없습니다.

## 결론

식과 코드의 파라미터 수는 믿을 만합니다. 상식 추론의 우위도 시험 표본 오차보다는 큽니다. 그러나 "S² 전처리가 원인", "스텝 시간·메모리가 LoRA와 같다", "수학 RL에서 Full FT를 이긴다"는 문장은 이 검증으로 지지되지 않거나 확인할 수 없습니다. 효율 수치의 확인에는 GPU 프로파일링이 필요합니다.

## 자료

- [통합 리포트(HTML)](report/report_public.html)
- [FuRA 01. 논문 분석](analysis/01_paper_analysis.md)
- [FuRA 02. 계보, 가까운 대안, 자료](analysis/02_prior_work.md)
- [FuRA 03. 식 검산, 비용 재계산, 표 재계산과 통계 점검](analysis/03_analysis.md)
- [FuRA 04. 논문 대 공식 코드 대조 (정적)](analysis/04_code_verification.md)
