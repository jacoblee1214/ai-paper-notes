# 02. 계보, 가까운 대안, 자료 표

## 0. 확인 기록

- **학회:** NeurIPS 2026 포스터. 공식 목록 `neurips.cc/static/virtual/data/neurips-2026-orals-posters.json`에서 id 148679, 제목 일치, decision "Accept (poster)", eventtype Poster, topic "Computer Vision->Image and Video Generation"(2026-12-10 직접 확인). 발표 페이지 `neurips.cc/virtual/2026/poster/148679`, OpenReview `forum?id=vtr94l6tFI`.
- **판본:** arXiv v1(2026-02-05), v2(2026-05-30). 제목은 두 판 모두 `Better Source, Better Flow: Learning Condition-Dependent Source Distribution for Flow Matching`입니다. 분석은 v2이고 차이는 `01` §5.
- **라이선스:** arXiv abs 페이지의 라이선스가 CC BY 4.0입니다(v1·v2 abs 모두 `creativecommons.org/licenses/by/4.0/`).

## 1. 계보

```
확산 모델의 N(0,I) 출발 (DDPM, DDIM, score SDE)
  └─ flow matching / rectified flow: 출발 분포에 제한 없음 (Lipman 2022 [37], Liu 2022 [40])
       ├─ 짝짓기를 고치되 가우시안 출발 유지
       │    ├─ 미니배치 OT (Pooladian 2023 [45], Tong 2023 [57])
       │    └─ C²OT: 조건 인식 OT (Cheng & Schwing 2025 [13])  -- 고차원 조건에서 어렵다고 보고
       ├─ 출발 분포 자체를 바꿈
       │    ├─ CPD (Issachar 외 2025 [28], arXiv:2502.09611): 별도 회귀로 조건부 사전을 만들고 FM과 분리
       │    ├─ CAR-Flow (Chen 외 2025 [9]): 조건 인식 재매개화로 출발·목표를 함께 이동
       │    ├─ CrossFlow (Liu 외 2025 [39]) / FlowTok [21]: 텍스트 표현을 출발로 쓰는 교차 모달 FM
       │    ├─ Ahn 외 2024 [1]: 확산 역변환 궤적에서 출발 생성기 학습
       │    └─ Lee 외 2025 [34] (arXiv:2512.18184): 출발 분포의 기하·집중도 탐구("너무 집중된 출발은 경로 얽힘"의 출처)
       └─ CSFM (이 논문): 출발 생성기를 FM 손실로 공동 학습 + 분산만 규제(VarReg) + 방향 정렬
```

구성 요소별 출처는 다음과 같습니다.

| 구성 요소 | 출처 | 이 논문이 더한 것 |
|---|---|---|
| 선형 보간과 속도 회귀(식 1–5) | rectified flow, flow matching | 없음(그대로) |
| 편향-분산 분해(식 6) | 표준 직교 분해, OT-FM 문헌의 "내재 분산" 논의 [45, 57], 내재 분산 0 ⇔ 교차 없는 곧은 흐름 [41] | 학습 가능한 결합에 적용(이 폴더 `03` §1에서 분해를 유리수로 검증) |
| 재매개화 샘플링(식 8) | VAE [31] | 조건부 가우시안 출발 |
| 분산만 KL(식 9) | VAE의 KL에서 평균 항 제거 | 평균 자유, 분산 고정. 기울기 `03` §5 |
| 방향 정렬(식 10) | 고차원 FM에서 방향의 중요성 [34] (Lee 외) | 출발 평균·표본과 데이터의 코사인 |
| 표현 공간 | RAE [70], REPA [68] | 목표 표현의 군집성이 이득을 좌우한다는 가설 |
| 안내 | AutoGuidance [29] (Karras 외 2024, 나쁜 자기 판본으로 안내) | CFG 대체(비조건 가지 없음) |

## 2. 가까운 대안과의 차이

| 방법 | 출발 | 학습 | 이 논문과의 차이(논문의 서술, 부록 E) | 표 2 FID |
|---|---|---|---|---|
| 표준 FM | N(0,I) | | | 3.036 |
| CrossFlow | 텍스트 임베딩 기반 | FM과 공동 | 교차 모달 정식화가 강한 조건 백본을 충분히 쓰지 못함 | 2.957 (VQAScore 0.2613) |
| C²OT | N(0,I) | 미니배치 OT | 고차원에서 미니배치 대응이 신뢰하기 어려움 | 3.365 |
| CPD | 조건부 사전 | FM 전에 100K 스텝 회귀 | FM 목적과 분리 | 3.219 |
| CAR-Flow | 재매개화 | 공동 | 제약된 매개화라 지지집합 적응이 제한됨 | 2.929 |
| CSFM | N(μ(c), σ²(c)) | 공동 + VarReg + 정렬 | | 2.453 |

- 모든 기준선은 저자가 같은 RAE-DINOv2 latent, UnifiedNextDiT, 100K 스텝, CLIP 인코더로 **다시 구현**했고, CrossFlow·CPD·CAR-Flow는 출발 생성기 파라미터 수를 맞췄다고 씁니다(부록 E). 하이퍼파라미터 탐색 예산은 CSFM의 λ(5.0, 1.0)만 적혀 있고 기준선의 것은 없습니다.
- CSFM의 "조건 평균을 학습하는 가우시안 출발" 자체는 CAR-Flow의 조건부 이동과 개념이 가깝습니다. 구분점은 (i) 분산을 학습 가능한 확률 지지로 두고 VarReg로 고정한다는 것, (ii) 정렬 손실입니다. 표 1이 보여 주는 FID 기여는 VarReg만으로 −0.27, 정렬로 추가 −0.31(총 −0.58 중 각각 46%, 54%)입니다(`03` §4).
- 이웃 분석과의 관계: `../sd3_rectified_flow/`(T2I FM의 시간 표본기와 MM-DiT, 이 논문의 MMDiT 백본 원출처), `../meanflow/`(평균 속도 한 스텝 생성, 출발은 N(0,I) 고정), `../classifier_free_guidance/`(CSFM은 비조건 가지가 없어 CFG가 자연스럽지 않음, 부록 F), `../ddpm/`(N(0,I) 출발의 기원).

## 3. 자료 표

| 자료 | 주소 | 라이선스 | 크기·상태 |
|---|---|---|---|
| 논문 | arxiv.org/abs/2602.05951 | CC BY 4.0 | v2 PDF 15.5 MB(25 MB 미만이라 커밋) |
| 공식 코드 | github.com/junwankimm/CSFM | **LICENSE 파일 없음**(GitHub 라이선스 null). 파일 머리말은 "LICENSE file in the root directory"를 가리키나 루트에 없음 | 별 50, 포크 4, 이슈 0, 크기 34 MB, 마지막 push 2026-09-24, 분석 커밋 `0f8f284`(2026-02-06, "citation") |
| 캡션 데이터 | huggingface.co/datasets/junwann/CSFM-ImageNet1K-Caption | 카드 태그 `license:mit`(ImageNet 이미지는 별도) | train.jsonl 437.6 MB(받지 않음), val.jsonl 18.2 MB(받아서 `04` C7에 사용), 다운로드 76회 |
| 프로젝트 페이지 | junwankimm.github.io/CSFM | | 열어 보지 않음 |
| RAE 디코더·통계 | huggingface.co/nyu-visionx/RAE-collections | | 받지 않음(크기 미확인) |
| 의존성 | `torch==2.8.0`(cu129), `transformers==4.57.1`, `timm==0.9.16`, `torchdiffeq`, `torch-fidelity`, `wandb` | | 설치하지 않음 |

- 공식 코드는 학습(`src/train_t2i.py`)과 평가(`src/test_t2i.py`, ADM FID 통계 `VIRTUAL_imagenet256_labeled.npz`)를 모두 담고 있고 `configs/csfm.yaml`, `configs/fm.yaml` 두 개만 공개합니다. 백본 3종(LightningDiT, MMDiT, UnifiedNextDiT)의 파일은 있으나 표 1의 다른 구성(KL, MSE, Qwen3, 1.3B)을 재현하는 config는 없습니다. 체크포인트와 문항별 결과는 공개되지 않았습니다.
