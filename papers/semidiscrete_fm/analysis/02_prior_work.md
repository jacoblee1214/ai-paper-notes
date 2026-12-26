# 02. 계보와 관련 연구

## 1. 계보: 이 논문이 어디에 서는가

```
Benamou-Brenier (2000): 최소 작용 = OT, 직선 경로
  Genevay 외 (2016): 확률적 쌍대(semidual) SGD ──────────┐ 이 논문의 SD-OT 해법
  Cuturi-Peyré (2018), An 외 (2020 AE-OT): semidiscrete OT  │
Liu 외 (2022) rectified flow / Reflow: 사후 직선화 ────────┤
Lipman (2023), Albergo (2023): FM, 확률 보간 ────────────┤
  ├─ OT-FM: Pooladian (2023), Tong (2024): 미니배치 OT  (n≈256)
  ├─ Davtyan (2025) LOOM-CFM: 헝가리안 쌍 버퍼 (O(n^3))
  └─ Zhang 외 (2025, arXiv:2506.05526) 거대 Sinkhorn(n≈1e6)  ← 같은 저자군, 직접 비교 대상
        └─ **SD-FM (이 논문)**: 배치 대신 N차원 포텐셜 g + MIPS
Lee 외 (2023): 곡률 정의 C(Z)=E_t‖z1−z0−∂z_t/∂t‖², Liu의 straightness와 같음
Geng 외 (2025) MeanFlow ← 이 논문의 §5.4가 SD 쌍을 얹어 봄
```

- 구성 요소 출처: 소프트 c-변환·Algorithm 1(Genevay 2016 Alg. 2), 비용 $-x^\top y$와 $\varepsilon$ 상대 척도(Zhang 2025 §3), AdaGrad(Duchi 2011), U-Net·학습 설정(Pooladian 2023 부록 E), PCA로 쌍만 계산(Zhang 2025), 곡률(Lee 2023), CFG(Ho & Salimans), 보정 가중(Bradley & Nakkiran, Skreta 2025의 Feynman-Kac 보정에 대응).
- 가까운 대안: (a) OT-FM·Sinkhorn(배치 기반), (b) Reflow(사전학습 모델이 필요, 생성 비용), (c) 소스 분포 학습(조건 의존 시작 분포, `csfm_flow_source/`), (d) 증류·flow map(MeanFlow 계열).
- "곧게 한다"는 목표의 층위가 다릅니다. SD-FM은 **학습 쌍의 분포**를 바꾸고(학습 전 비용 한 번), MeanFlow·flow map은 **학습 목적**을, 증류는 **사후 학생**을 바꿉니다.

## 2. 이 저장소·이웃 저장소의 관련 분석

| 폴더 | 관계 |
|---|---|
| `sd3_rectified_flow/` | rectified flow의 시간 표본기·가중. SD-FM과 직교(쌍 대 시간 분포), 같은 선형 보간 위 |
| `csfm_flow_source/` | 소스 분포를 학습해 쌍의 곡률을 줄임. SD-FM은 소스는 고정이고 쌍만 OT로 바꿈. 두 접근은 결합 가능성이 열려 있음 |
| `meanflow/` | §5.4의 대상. 이 논문의 그림 6은 그 설정(JAX, 잠재 ImageNet-256)을 따라 함 |
| `alphaflow/` | MeanFlow 개선. SD 쌍과 AlphaFlow의 FM 사전학습/즉시 전환은 서로 다른 축에서 1-NFE를 개선, 결합 실험 없음 |
| `ddim/`, `score_sde/` | 점수–속도 관계(식 4.1)와 확률 흐름 ODE의 배경 |

## 3. GitHub·자료 표

| 항목 | 값 |
|---|---|
| 공식 구현 | github.com/ott-jax/ott (JAX, Apache-2.0, 별 781, 마지막 push 2026-11-20, 릴리스 0.6.0 2025-11-04). 초록의 `Code:` 링크가 이 라이브러리 |
| SD 관련 파일 | `src/ott/solvers/linear/semidiscrete.py`(솔버), `geometry/semidiscrete_pointcloud.py`, `neural/data/semidiscrete_dataloader.py`, `problems/linear/semidiscrete_linear_problem.py`. 마지막 커밋(`7ecebc9`, 2026-02-05) |
| 논문 실험 코드(U-Net 학습, FID, 곡률) | 저장소에 없음(확인: SD 관련 파일과 docs/tutorials 목록) |
| 포텐셜 공개 | 부록 C.1이 "게재 시 공개"라고 썼으나 확인하지 못함 |
| 재사용 | `repo/`에는 SD 관련 4개 파일만 받음(전체 저장소 약 208 MB라 sparse) |
