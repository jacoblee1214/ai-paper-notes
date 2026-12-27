# 02. 계보와 관련 연구

arXiv API로 제목·초록을 확인한 논문은 "초록 확인"으로, 이름과 번호만 아는 논문은 "미확인"으로 표시합니다(2026-12-27). 웹 검색 0회(arXiv API, Crossref, `gh api`). 이후 문헌은 본문을 읽지 않았습니다. 이 저장소의 `mae/`, `dino/`, `dinov2/`에서 읽은 내용은 해당 폴더 분석을 가져온 것입니다.

## 1. 구성 요소별 출처 (논문 참고문헌 기준)

| 구성 요소 | 출처 | 이 논문에서 하는 일 |
|---|---|---|
| 에너지 기반 틀, JEPA | LeCun 2022 [48] "A path towards autonomous machine intelligence", LeCun 외 2006 [49] | §2의 틀. 불변(JEA), 생성(GA), 예측(JEPA) 세 구조로 자기지도 학습을 분류하고, I-JEPA를 이미지·마스킹 한 사례로 제시 |
| 마스크 이미지 모델링 | MAE He 외 2022 [36] (이 저장소 `mae/`), BEiT [9], SimMIM [71], context encoders [57], denoising AE [67] | 보이는 패치만 인코더에 넣는 효율 구조를 MAE에서 가져오고 예측 대상을 픽셀에서 잠재 표현으로 바꿈 |
| 잠재 공간 예측 + EMA 타깃 | data2vec [8] (초록 확인, 2202.03555), Context Autoencoders CAE [22], MSN [4] | 가장 가까운 선행. data2vec은 온라인 타깃 인코더의 표현을 마스크된 패치에서 예측. I-JEPA는 블록 마스킹과 좁은 예측기, 단일 이미지 뷰 |
| 평균 교사 | Mean Teacher [61], MoCo [37], BYOL [35] (이 저장소 `byol/`, 이 폴더는 읽지 않음), DINO [18] (`dino/`) | 타깃 인코더를 문맥 인코더의 EMA로 만드는 틀. "ViT 학습에 EMA가 필수"를 [18, 25, 79]에서 가져옴 |
| 붕괴 방지 | 대조 음성 [15, 24, 37], 중복 최소화 VICReg·Barlow Twins [10, 74], 클러스터링 [4, 5, 18], 비대칭 구조 [8, 24, 35] | I-JEPA는 마지막 부류(비대칭 구조)에 의존. 부록 B가 이 분류를 서술 |
| 위치 조건 예측 | CPC [55] (`cpc_infonce/`), Henaff 2020 [39] | 부록 B가 "이미지 패치 아래쪽 패치 표현 예측"의 CPC와 비교. 비대조이고 위치 조건 예측기를 씀 |
| 증강 사용 방식의 비교 대상 | SimCLR v2 [21], iBOT [79], DINO [18], MSN [4] | 표 1–4의 "extra view augmentation" 행 |
| 시각화 | RCDM Bordes 외 2022 [13] | 그림 6–8: 표현을 입력으로 하는 확산 디코더 |
| 백본 | ViT Dosovitskiy 외 [29] (`vit/`) | 문맥·타깃 인코더와 예측기 모두 ViT, [cls] 없음, 평균 풀링 |

## 2. 이후 문헌: 이 논문 위에 쌓였거나 이 논문의 주장을 건드린 것

표시: **초록 확인**은 arXiv API로 초록만 읽은 것, 본문은 읽지 않았습니다.

| 논문 | arXiv | 관계 |
|---|---|---|
| V-JEPA: Revisiting Feature Prediction for Learning Visual Representations from Video (초록 확인) | 2404.08471 | 같은 "잠재 공간 마스크 예측 + EMA 타깃"을 영상으로. 초록은 "재구성, 음성 샘플, 사전학습 이미지 인코더 없이 특징 예측만으로" 학습했다고 씀. 영상 마스킹 세부와 이미지 I-JEPA와의 차이는 본문 미확인 |
| V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning (초록 확인) | 2506.09985 | 행동 없는 JEPA를 100만 시간 이상 영상으로 키우고 행동 조건 예측기로 로봇 계획까지. |
| Learning and Leveraging World Models in Visual Representation Learning, Image World Models (초록 확인) | 2403.00504 | JEPA의 예측 과제를 마스킹에서 전역 광도 변환으로 확장. 성능은 조건화·예측 난이도·용량 세 가지에 달렸고 추상 수준을 조절할 수 있다고 주장 |
| MC-JEPA: A Joint-Embedding Predictive Architecture for Self-Supervised Learning of Motion and Content Features (제목만 확인, 초록·본문 미읽음) | 2307.12698 | 제목상 움직임·내용 특징을 함께 학습하는 JEPA. 내용은 미확인 |
| How JEPA Avoids Noisy Features: The Implicit Bias of Deep Linear Self Distillation Networks (초록 확인) | 2407.03475 | 선형 모형에서 JEPA는 회귀 계수가 큰(영향이 큰) 특징을 먼저 배우는 암묵 편향이 있다고 보임. "잠재 공간 예측이 저수준 노이즈를 거른다"는 I-JEPA의 동기(P2)에 대한 이론적 한 설명 |
| Connecting Joint-Embedding Predictive Architecture with Contrastive Self-supervised Learning, C-JEPA (초록 확인) | 2410.19560 | 초록은 I-JEPA의 EMA가 **완전 붕괴를 막지 못하고** 패치 표현의 평균을 정확히 배우지 못한다고 지적하며 VICReg를 결합. NeurIPS 2024(Crossref) |
| LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics (초록 확인) | 2511.08544 | 등방 가우시안이 JEPA 임베딩의 최적 분포라는 이론과 SIGReg 정규화. 초록은 정지 기울기, 교사-학생, 일정 없이 학습된다고 주장(I-JEPA의 EMA·정지 기울기가 필수가 아님을 시사) |
| Gaussian Embeddings: How JEPAs Secretly Learn Your Data Density (초록 확인) | 2510.05949 | 붕괴 방지 항이 데이터 밀도를 추정한다는 이론. 정지 기울기 + EMA 계열이 아니라 명시적 붕괴 방지 항이 있는 JEPA를 다룸 |
| PEIRA: Why JEPA Self-Distillation May Collapse and How to Prevent It (초록 확인) | 2605.17671 | I-JEPA, DINO, BYOL, SimSiam 같은 자기 증류를 정규화된 선형 회귀 모형으로 분석: **붕괴 평형도 안정한 끌개일 수 있다**. 명시적 목적을 가진 PEIRA를 제안 |
| Drive vs. Decay: On the Training Dynamics of Joint-Embedding Predictive Architectures (초록 확인) | 2610.02344 | JEPA 붕괴 방지 휴리스틱(예측기 크기, 마스킹 비율, EMA)을 초기 안정성 이론으로 묶음. I-JEPA 사전학습(CIFAR, STL-10, ImageNet)에서 ResidualPred 예측기가 유효 순위와 정확도를 높였다고 보고 |
| DINOv2 (`dinov2/`) | 2304.07193 | 같은 시기(2023-04)의 비교 대상. I-JEPA는 DINOv2와 직접 비교하지 않음(논문 제출 시점이 앞섬). DINOv2는 iBOT식 패치 잠재 예측 손실(마스크된 패치에서 교사 출력을 맞춤) + DINO 손실 + 증강을 씀 |

## 3. 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `mae/` | **직접 대조 대상.** 같은 효율 구조(보이는 패치만 인코더)이고 예측 대상만 다름(픽셀 대 잠재). MAE의 마스킹은 이미지별 무작위 75%라 인코더가 약 25% 토큰을 처리하고 I-JEPA의 문맥은 배치 크기에 따라 약 27–43%(`03` §2). I-JEPA는 타깃 인코더가 전체 토큰을 한 번 더 처리해 한 반복의 MAC가 MAE의 약 2.3배(`03` §4) |
| `dino/`, `dinov2/` | 자기 증류 계열. I-JEPA는 DINO의 EMA 모멘텀 일정(0.996→1)과 가중치 감쇠 증가를 가져오고 클러스터·소프트맥스 머리 없이 **연속 잠재 회귀**를 씀. DINO는 붕괴 방지에 센터링+샤프닝을 쓰고 I-JEPA는 비대칭 구조만 씀(`dino/` 03 §2의 센터링·샤프닝 2×2와 이 폴더 `03` §5 "붕괴 고정점" 대비) |
| `byol/` | 같은 "EMA 타깃 + 예측기 + 정지 기울기" 계열(`byol/`은 이 분석에서 읽지 않음) |
| `cpc_infonce/` | 위치 조건 예측이라는 점에서 먼 조상. CPC는 음성 대조, I-JEPA는 회귀 |
| `vit/`, `vit_registers/` | 백본. 레지스터 논문의 고노름 토큰 문제가 I-JEPA 타깃에 있는지는 이 논문이 다루지 않음(미확인) |
| `simclr/`, `clip/`, `siglip/` | 대조 계열의 기준선. 이 논문은 SimCLR v2만 표에 넣음 |

## 4. GitHub·자료 표

| 자료 | 라이선스 | 별 | 마지막 push | 비고 |
|---|---|---|---|---|
| `facebookresearch/ijepa` | **CC BY-NC 4.0**(저장소 LICENSE 전문 확인, GitHub는 "other"로 표시) | 3,497 | 2023-05-08 | **보관됨(archived)**. 커밋 `52c1ae95d05f743e000e8f10a1f3a79b10cff048`(2023-06-13), 316 KB. 사전학습 체크포인트 링크(IN1K ViT-H/14 300 에폭 등)가 README에 있으나 받지 않음 |
| arXiv 2301.08243 | arXiv 비독점 배포 라이선스(CC BY 아님) | | v3 2023-04-13 | 논문 그림 게시 불가 |
| Crossref 10.1109/cvpr52729.2023.01499 | | | | CVPR 2023, 쪽 15619–15629 |
