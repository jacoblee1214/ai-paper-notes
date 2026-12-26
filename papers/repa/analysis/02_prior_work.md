# 02. 계보와 관련 연구

## 1. 계보

- **표현 학습과 확산의 접점:** denoising score matching 대 denoising autoencoder(Vincent 2011), 확산 모델의 은닉 표현이 판별적이라는 관찰(Mukhopadhyay 2021, Xiang 2023 DDAE, Chen 2024c DAE, Li 2023a), 확산 모델을 표현 학습기로 증류(RepFusion, DreamTeacher)(§5, 부록 I).
- **외부 사전학습 표현으로 확산을 돕기:** Würstchen(의미 지도를 먼저 생성), RCG(1차원 잠재를 먼저 생성) 같은 **두 단계 생성**은 추론에도 두 번째 모델이 필요합니다. REPA는 학습 때만 쓰는 정규화라 추론 비용이 같다는 점이 다릅니다(§5).
- **보조 자기지도 과제:** MaskDiT(MAE식 마스크 복원), SD-DiT(판별 자기지도 손실)(부록 I). REPA는 외부 고정 인코더의 특징을 직접 맞춥니다.
- **GAN의 사전학습 특징 판별자:** Projected GAN 등(부록 I). 특징 공간을 학습 신호로 쓴다는 점에서 같은 계열입니다.
- **구성 요소 출처:** 학습 틀은 DiT(Peebles & Xie 2023)와 SiT(Ma 외 2024a), 정렬 측정은 CKNNA(Huh 외 2024, Platonic representation), 대조 손실 NT-Xent는 SimCLR, 가이던스 구간은 Kynkäänniemi 외 2024, 평가는 ADM 평가 모음(부록 E).

## 2. 이후 문헌 (arXiv API로 제목·초록 확인, 2026-12-26)

| arXiv | 제목 | REPA와의 관계 |
|---|---|---|
| 2501.01423 | Reconstruction vs. Generation (VA-VAE, LightningDiT) | 정렬을 확산이 아닌 **토크나이저 학습**에 적용. DiT 21배 수렴 가속 주장(초록) |
| 2504.10483 | REPA-E | VAE를 REPA 손실로 확산과 **끝-대-끝** 학습. REPA 대비 17배, 기준선 대비 45배 가속 주장(초록) |
| 2505.16792 | REPA Works Until It Doesn't (HASTE) | REPA가 초기 에폭에는 가속하나 **이후 정체·악화**한다고 주장하고 단계적 종료 제안. 기준선 FID에 50 에폭, REPA 최적에 500 에폭, 28배 단계 감소 주장(초록) |
| 2512.10794 | What matters for Representation Alignment (iREPA) | 표적의 **전역 정확도가 아니라 공간 구조**가 생성을 좌우한다고 27개 인코더로 주장, MLP 대신 합성곱 사영. REPA의 "강한 인코더일수록 좋다"(A3)를 수정 |
| 2510.11690 | Diffusion Transformers with Representation Autoencoders (RAE) | VAE 자체를 DINO·SigLIP·MAE 표현 인코더 + 학습 디코더로 교체, 정렬 손실 없이 수렴 가속 주장 |
| 2507.01467 | REG | 추론에도 클래스 토큰을 함께 생성(정렬이 추론에 없다는 한계를 겨냥) |
| 2506.09027 | Dispersive Loss | 외부 사전학습·추가 파라미터 없이 흩뜨리는 정규화. REPA의 외부 의존을 제거하려는 대안 |
| 2503.08253 | SARA | 패치 정렬에 자기상관·적대적 분포 정렬을 더함(구조·전역 보완) |
| 2504.05741 | DDT | 인코더·디코더 분리 변환기(REPA와 함께 쓰는 설정이 있음, 초록은 SOTA만 언급) |
| 2503.18414, 2505.23656 | U-REPA, VideoREPA | U-Net, 영상으로 확장 |

위 요약은 초록 수준입니다. 본문 수치는 확인하지 않았습니다(04에서 C 판정은 "초록 수준"으로 표시).

## 3. 이 저장소·이웃 저장소와의 관계

- `dinov2/`: REPA의 표적 인코더. DINOv2의 패치 특징 품질과 증류 인코더(ViT-B/L은 ViT-g에서 증류)가 표 2의 "크기 차이가 작다"를 설명합니다(논문의 가설, 본문 §4.2).
- `mae/`: 표 2에서 가장 약한 표적(MAE-L, FID 12.5). 복원형 사전학습은 "정보를 버리지 않는다"는 논문의 논지와 맞습니다.
- `clip/`, `siglip/`: 표 2의 CLIP-L 11.0, SigLIP-L 10.2. 언어 지도 인코더도 ImageNet 없이 도움이 됨(표 6).
- `vit/`: 정렬 대상이 ViT 패치 토큰이라 패치 격자 일치(SiT 16×16, DINOv2 224/14 = 16×16)가 전제.
- `ddpm/`, `classifier_free_guidance/`, `sd3_rectified_flow/`, `score_sde/`: 식 1–7의 배경, cfg·가이던스 구간(표 4, 10), SiT 계열 목적 함수.
- `meanflow/`, `alphaflow/`, `decoupled_meanflow/`, `semidiscrete_fm/`: 적은 스텝·쌍 선택 쪽 개선. REPA는 **학습 효율**이라는 다른 축이며 결합 가능성은 iREPA가 MeanFlow 변형에서 시험했다고 초록이 적습니다.
- `transfusion/`, `chameleon/`, `janus/`: 이해 표현과 생성을 한 모델에서 맞추는 쪽의 이웃.

## 4. 자료 표

| 자료 | 주소 | 라이선스 | 별 | 마지막 push | 비고 |
|---|---|---|---|---|---|
| 공식 코드 | github.com/sihyun-yu/REPA | MIT | 1,750 | 2025-03-16 | 분석 커밋 67f7145(2025-01-23), `repo/`에 얕은 clone(7.7 MB, gitignore) |
| 프로젝트 페이지 | sihyun.me/REPA | 확인 안 함 | | | |
| 논문 | arxiv.org/abs/2410.06940 | CC BY 4.0 | | v4 2025-06-18 | |
| 4M 체크포인트 | 코드 `utils.download_model`이 받는 `last.pt` | 확인 안 함 | | | 가중치라 받지 않음 |
| 표적 인코더 | `torch.hub` facebookresearch/dinov2 등 | 확인 안 함 | | | 받지 않음 |
