# 02. 계보, 가까운 대안, 자료 (DirMoE)

선행 연구 서술은 DirMoE 본문(§1, §2)과 참고문헌에서 읽은 것이고, ReMoE(arXiv:2412.14711)는 PDF를 받아 표 2와 부록 표를 대조했습니다(2026-12-27). 이후 문헌(DirMoE를 인용한 연구)은 찾아보지 못했습니다. 이 저장소의 분석은 README 인용 카드로 확인했습니다.

## 1. 이 저장소에 MoE 원전 분석이 없다는 사실

`ls`로 확인한 결과(2026-12-27) 이 저장소에는 Switch Transformer, GShard, GLaM, Mixtral, DeepSeekMoE, ST-MoE, Expert Choice, ReMoE, Soft-MoE 폴더가 **아직 없습니다**. 다만 이 중 Switch Transformers(진행 순서 75번)와 DeepSeekMoE(76번)는 `reading_list.md`의 진행 순서에 있고 워크스테이션 몫으로 남아 있으며(ROADMAP 승인 2026-12-27), Mixtral은 목록의 ★(훑어볼 것, 번호 없음) 항목입니다. GShard, GLaM, ST-MoE, Expert Choice, ReMoE, Soft-MoE는 이 확인 범위에서 목록 확인을 하지 않았습니다. 따라서 이 문서의 라우터 계보는 DirMoE 본문과 ReMoE 논문에서 읽은 것이고 이 저장소의 근거가 아닙니다. 가장 가까운 비교는 같은 묶음의 `jamba/`(격층 MoE, 16 전문가 top-2, HF 라우터 대조)이고, 이 저장소 안에서 라우터를 정적으로 읽은 유일한 분석입니다. `mixture_of_transformers/`(198)는 전문가 라우팅이 아니라 모달리티별 고정 분리라서 라우터가 없는 쪽의 대조입니다. 이 사실은 리뷰 원고의 MoE 절을 쓸 때 원전(Switch, GShard, Mixtral, DeepSeekMoE) 분석이 먼저 필요하다는 뜻입니다.

## 2. 계보

```
GShard(2006.16668)·Switch(JMLR 2022): Top-k + softmax + 보조 균형 손실 + 용량 한도
   ├ Hash(2106.04426): 고정 해시 라우팅, 학습 없음
   ├ BASE(2103.16716)·Expert Choice(NeurIPS 2022): 할당 문제 / 전문가가 토큰을 고름 → 균형 보장
   ├ SparseMixer(2310.00811): Top-k의 그래디언트 추정 개선
   ├ Soft-MoE(ICLR 2024)·Lory(2405.03133): 완전 미분 가능, 소프트 병합·세그먼트 라우팅
   ├ ReMoE(ICLR 2025, 2412.14711): ReLU 게이트 + 적응형 L1 → 완전 미분 가능, 희소성 제어
   ├ 보조 손실 없는 균형(2408.15664), RMoE(ICLR 2025, 층 간 GRU 라우터)
   └ DynMoE, DA-MoE: 토큰별 k 가변
DirMoE(이 논문): 스파이크-슬랩(베르누이 선택 + Dirichlet 기여) + Gumbel-sigmoid + 암시적 재매개변수화 + VAE형 목적
```

## 3. 구성 요소별 출처

| 구성 요소 | 출처 | DirMoE의 사용 |
|---|---|---|
| 스파이크와 슬랩 사전분포 | Mitchell & Beauchamp 1988, Ishwaran & Rao 2005 | 선택과 기여의 분해(식 1) |
| Gumbel-sigmoid(Binary Concrete) | Maddison 외 2017, Jang 외 2017 | 선택 완화(식 3) |
| 암시적 재매개변수화 | Figurnov 외 2018 | Dirichlet 표본의 그래디언트 |
| β-VAE, 변분 정보 병목 | Higgins 외 2017, Alemi 외 2017 | 가중 목적 식 8 |
| Dirichlet의 부분합은 Beta | 표준 성질(합 성질) | 식 11, 부록 A.5. 우리 구적으로 확인(`03` §2) |
| Dirichlet 2차 적률 | 표준 성질 | 보조정리 1. 우리 구적으로 확인(`03` §1) |
| Simpson 지수 | 생태학 집중도 지표 | 희소성 지표 H(p) |
| Top-1 Switch 라우터 | Fedus 외 2022 | 기준선 "Vanilla MoE (Switch)" |
| 학습 설정(The Pile 30B, LLaMA 182M 계열, 60k 스텝, 배치 512×1024 토큰) | ReMoE(Wang 외 2025) | 표 2의 기준선 값을 ReMoE 표 2에서 가져온 것으로 보임(`03` §5) |

## 4. 가장 가까운 대안: ReMoE

ReMoE는 DirMoE와 같은 구조적 문제(Top-k의 비미분성과 희소성 제어)를 푸는 직접 경쟁자이고 DirMoE 표 2의 기준 점수 출처입니다.

| | ReMoE | DirMoE |
|---|---|---|
| 게이트 | ReLU(logit)로 스스로 희소, 가변 k | Gumbel-sigmoid 선택 × Dirichlet 기여를 정규화한 r |
| 희소성 제어 | 적응형 L1 정규화(λ 자동 조절), 3단계 학습 | (Σz̃ − k)² 이차 대리항, 스케줄 τ_z·α_lo·λ^(p) |
| 부하 균형 | 적응형 L1 + 균형 손실 절제(표 11) 보고 | 명시 손실 없음, 지표 없음 |
| 확장 실험 | N=182M, 469M, 978M, E=4–128, G=1–64, 120B 토큰(표 5, 8–10) | 185M, E=8–48(손실 곡선만), k=1–3 |
| 시드 | 하나로 보임(시드 언급 없음, 확인 못함) | 하나(1234) |
| 학습 설정 | LR 5e-4, β2 0.999 | LR 1e-4, β2 0.995(표 3) |
| 코드 | `thu-ml/ReMoE`(별 125, 마지막 push 2024-12-20, 라이선스 NOASSERTION) | 찾지 못함 |

DirMoE는 ReMoE의 182M 소형 구성을 그대로 쓰되(층 12, GQA 4그룹, Pile 30B 토큰) 학습률과 Adam 계수가 다릅니다. 같은 모델의 기준선을 다른 학습 레시피로 다시 돌린 것이 아니라 표 값을 옮긴 점이 비교의 약점입니다.

## 5. 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `jamba/` | 격층 MoE(16 전문가 top-2, 총 52B 활성 12B). HF 구현의 라우터는 전체 softmax 뒤 top-2를 **재정규화하지 않아** 선택 가중치 합이 1보다 작습니다(`jamba/analysis/04` D5). DirMoE는 반대로 r = normalize(z̃ ⊙ θ)로 합 1이고, k=1에서 z̃가 한 전문가에 이진이면 r이 one-hot이 됩니다(`03` §3). 같은 "top-k 라우터"라도 출력 크기를 정하는 방식이 갈립니다 |
| `mixture_of_transformers/` (198) | 모달리티별 파라미터 분리(라우터 없음, 모달리티 라벨로 결정). 학습된 라우팅 MoE와 "고정 분리"의 양 끝. 두 논문 모두 "같은 활성 FLOPs의 비교인가"가 핵심 점검이고, 이 논문은 활성 전문가 수가 1.08(그림 7a)이라 FLOPs 동일이 입증되지 않습니다 |
| `gqa/`, `roformer/` | 백본(GQA 4그룹, RoPE)의 출처 |
| `quantifying_variance/`, `eval_error_bars/` | 시드 분산·표본 오차 참고. 7B 시드 표준편차 0.21–2.15%p(`quantifying_variance` C1)가 이 논문의 칸별 차이(0.2–3.7%p)와 같은 크기입니다(`03` §5) |
| `chameleon/` | MoT의 설정. 여기서는 직접 관련 없음 |


## 6. 자료 표

| 자료 | 내용 | 라이선스 | 비고 |
|---|---|---|---|
| arXiv:2602.09001 v1 | 논문 | CC BY 4.0 | 받음(`paper/`, 2.3 MB) |
| ICLR 2026 공식 목록 | Accept (Poster), id 10008755, OpenReview `a15cDnzr6r` | - | 2026-12-27 확인, JSON 삭제 |
| arXiv:2412.14711 | ReMoE 논문. 표 2, 부록 표 8·11 대조용 | CC BY 4.0 | `.scratch/`에만 둠 |
| `thu-ml/ReMoE` | ReMoE 코드(Megatron-LM) | NOASSERTION | 열지 않음, 메타데이터만 |
| DirMoE 코드 | 없음 | - | 논문에 주소 없음, GitHub 검색 결과 0건 |
