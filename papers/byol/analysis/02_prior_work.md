# 02. 계보와 관련 연구

## 1. 구성 요소별 출처 (논문의 참고문헌 번호는 논문 기준)

| 구성 요소 | 출처 | 이 논문에서 하는 일 |
|---|---|---|
| 뷰 사이 예측(cross-view prediction) | Becker & Hinton 1992 [63] | 3절의 틀: 한 뷰의 표현으로 다른 뷰의 표현을 예측 |
| 증강 집합 | SimCLR [8](Chen 외, arXiv:2002.05709, `../simclr/`) | 3.3절·부록 B: 자르기, 뒤집기, 색 왜곡, 회색조, 블러, 솔라리제이션(SimCLR의 부분집합, 블러·솔라리제이션 확률만 두 뷰에서 비대칭) |
| 사영 MLP, 마지막 BN 없음 | SimCLR(사영 헤드), 사영 후 손실 [8] | 3.3절 Linear(4096) – BN – ReLU – Linear(256). SimCLR는 마지막에 BN을 함 |
| 이동 평균 타깃 네트워크 | 강화학습의 target network [50–53], 가중 이동 평균은 DDPG [54] | 식 (1). 고정 타깃 대신 가중 평균으로 변화를 부드럽게 |
| 이동 평균 교사 | Mean Teacher [20] | 5절: 예측기를 빼면 라벨 없는 Mean Teacher이고 붕괴(표 5b 7행, 0.2) |
| 모멘텀 인코더 | MoCo [9] | MoCo는 타깃 네트워크를 음성 큐를 일관되게 만드는 데 씀. BYOL은 부트스트랩 안정화에 씀(5절: SimCLR에 타깃만 더해도 +1.6) |
| 부트스트랩 표적 | DeepCluster [17](군집 색인), PBL [49](강화학습의 미래 관측 인코딩) | 2절. 군집 단계 없이 표현 자체를 표적으로 |
| InfoNCE 형식 | CPC [10], [84] Poole 외 | 5절·부록 F.4: BYOL을 InfoNCE^{α,β}의 β = 0, 예측기·타깃 변형으로 재서술 |
| LARS, 코사인 일정 | You 외 2017, Loshchilov & Hutter | 3.3절 |
| 감독 기준선 | SimCLR 논문의 기준선 [8], 저자 재현(RandAugment) | 그림 1, 표 9 |

## 2. 이 논문이 바꾼 것

- 자기지도 시각 표현 학습에서 **음성 쌍을 없앴습니다.** 대신 두 장치(예측기, EMA 타깃 + stop-gradient)를 도입하고, 둘이 모두 필요하다는 절제(표 5b, 19)를 보였습니다.
- 손실은 정규화된 MSE(2 − 2cos)입니다. 대조 손실의 분모(음성 합)가 사라져 배치 크기에 대한 직접 의존이 없어졌고, 남은 배치 의존은 BN에 있다고 논문이 말합니다(5절 각주 7).
- "붕괴를 무엇이 막는가"라는 질문을 열었습니다. 논문은 3.2절에서 가설만 제시했고 이후 SimSiam, DirectPred, Barlow Twins 등이 이 질문을 직접 겨냥했습니다(`04`).

## 3. 이후 계보 (arXiv API로 제목·초록 확인, 2026-12-27; 2010.10241, 2011.10566, 2102.06810, 2103.03230, 2110.09348, 2206.02574는 같은 날 본문까지 읽음)

| arXiv | 제목 | 이 논문과의 관계 |
|---|---|---|
| 2010.10241 | BYOL works even without batch statistics (Richemond 외) | "BN이 암묵적 음성 역할을 한다"는 가설을 BN 대신 GroupNorm + Weight Standardization으로 반박(73.9 대 74.3, 초록). 본문: 표 1(BN 제거 시 0.1), §3.2 정규화 없이 65.7, 표 2의 GN+WS 실행은 weight decay·학습률·타깃 갱신률을 다시 맞춤 |
| 2011.10566 | Exploring Simple Siamese Representation Learning (SimSiam, Chen & He) | 음성·큰 배치·모멘텀 인코더 없이 학습, stop-gradient가 붕괴 방지에 핵심이라고 보고(초록). 본문: 그림 2(stop-gradient 없으면 0.1%), 표 1(예측기 필요), 각주 2(BYOL v3의 예측기 학습률 10배 결과) |
| 2102.06810 | Understanding self-supervised Learning Dynamics without Contrastive Pairs (Tian 외, DirectPred) | 선형 네트워크 이론으로 예측기·stop-gradient·EMA·weight decay의 역할을 분석하고 선형 예측기를 입력 통계로 직접 정하는 DirectPred 제안(초록). 본문: 정리 1–3과 가정 3개, 표 2·5·9 |
| 2103.03230 | Barlow Twins | 교차 상관을 항등행렬로 만드는 목적. 예측기·stop-gradient·이동 평균 없이 붕괴를 피한다고 보고(초록). 본문: 표 1, 5, 6 |
| 2104.14294 | DINO (Caron 외) | EMA 교사 + 중심화·날카롭게 하기로 예측기 없이 학습. 모멘텀 인코더의 중요성을 강조(초록). 이 저장소에서 따로 분석 |
| 2110.09348 | Understanding Dimensional Collapse in Contrastive SSL (Jing 외) | 완전 붕괴 아닌 "차원 붕괴"가 대조·비대조에서 모두 일어난다고 정리(초록). 본문: 이 논문의 이론·실험은 대조 학습 대상이고 비대조 쪽은 선행 연구 인용 |
| 2206.02574 | On the duality between contrastive and non-contrastive SSL (Garrido 외) | 대조·비대조 기준이 제한된 가정에서 대수적으로 동치이고 SimCLR가 적절한 튜닝으로 VICReg 수준에 도달한다고 보고(초록). 본문: 100에폭 64.7 → 68.6, BYOL은 재실험하지 않음 |

## 4. 이 저장소의 다른 분석과의 관계

- `../simclr/`: BYOL의 직접 비교 대상. SimCLR의 NT-Xent는 음성 합을 분모에 넣은 (2N−1)-클래스 교차 엔트로피이고(simclr `03`), BYOL 손실은 그 정렬 항만 남기되 예측기·타깃을 더한 것입니다(`03` §7: 2 − InfoNCE^{α,0}). SimCLR `04` C2가 "음성이 붕괴를 막는다"의 이후 문헌을 같은 논문들로 정리했으므로 이 `04`는 BYOL 쪽 질문(예측기·EMA의 역할)에 집중합니다.
- `../dinov2/`: DINOv2의 EMA 교사는 BYOL·DINO 계열을 잇습니다. dinov2 `03`은 "EMA로 천천히 움직이는 것만으로는 막지 못하고 BYOL류는 예측기·비대칭으로 막음"이라 쓰는데 이 분석에서 BYOL 쪽 사실(τ 0.996 → 1 코사인, 3.3절)을 원문으로 확인했습니다(dinov2 `02`는 "원문을 읽지 않음"이라고 표시). 우리 `03` §4의 "ξ = θ이고 예측기가 없으면 stop-gradient는 방향을 바꾸지 않는다"는 dinov2의 "EMA만으로는 못 막는다"와 합치합니다.
- `../mae/`: MAE는 같은 시기의 비대조 경로(픽셀 복원)이고 증강 의존이 약하다고 주장합니다(mae `02`). BYOL은 증강 의존이 있고(6절 한계), 표현 공간 예측이라 붕괴 문제가 있다는 점이 구조적 대비입니다.
- DINO, I-JEPA, CPC/InfoNCE는 이 저장소에서 따로 분석하고, 각 분석이 끝나면 이 노트와 서로 연결합니다.

## 5. 자료 표 (2026-12-27 확인)

| 자료 | 내용 | 라이선스 | 비고 |
|---|---|---|---|
| `deepmind/deepmind-research`의 `byol/` | 공식 JAX/Haiku 구현, 선형 평가, 설정 | Apache-2.0 | 별 15,402, 저장소 마지막 push 2026-06-17, `byol/` 마지막 커밋 2023-06-02, 얕은 clone HEAD `f5de0ede8430809180254ee957abf36ed62579ef`, `repo/`(sparse, 492 KB, 커밋하지 않음). 정적으로만 읽음 |
| 사전학습 가중치 | ResNet-50 1×(570 MB, README에 ~74.4%), ResNet-200 2×(4.6 GB, ~79.6%) | 코드와 같은 저장소 라이선스 | 내려받지 않음(재현은 승인 필요) |
| 논문 PDF | arXiv v3, 4.8 MB | arXiv 비독점 배포 라이선스 | 최신판 하나만 커밋 |
