# 01. 논문 분석: PAGE-4D

*PAGE-4D: Disentangled Pose and Geometry Estimation for VGGT-4D Perception* (Kaichen Zhou, Yuhan Wang, Grace Chen, Xinhai Chang, Gaspard Beaudouin, Fangneng Zhan, Paul Pu Liang, Mengyu Wang. Harvard, MIT Media Lab 외). 분석 판은 arXiv v8(2026-08-04)이고 v1은 2025-10-20입니다. ICLR 2026 포스터입니다. 식과 표 번호는 v8 기준입니다.

## 1. 문제와 주장

사전학습된 VGGT는 정적 장면에서 강하지만 사람, 차량, 변형 물체가 움직이는 장면에서 정확도가 떨어집니다. 논문은 그 원인을 두 과제의 충돌로 봅니다. 카메라 자세는 정적 화소에만 성립하는 에피폴라 제약을 쓰므로 움직이는 영역을 억제해야 하고, 기하(깊이·점 지도)는 움직임 단서가 필요하므로 그 영역을 써야 한다는 것입니다(§1, §3.1). 해법은 (a) VGGT를 동적 데이터로 가운데 층만 미세조정하고, (b) 동적 영역을 예측하는 마스크를 만들어 카메라·레지스터 토큰에게는 동적 키를 가리고 패치 토큰에게는 가리지 않는 비대칭 어텐션을 쓰는 것입니다(§3.2). 추론 때 마스크를 빼는 "학습 전용 마스킹" 변형도 제공합니다(서론 기여 4).

## 2. 방법

| 항목 | 내용 | 위치 |
|---|---|---|
| 입력·출력 | N장 RGB → 프레임별 g_i∈R⁹(내외부 파라미터), 깊이 D_i, 점 지도 P_i | §3 |
| 정적 기하 | x_t = K[R D_r(x_r) K⁻¹x_r + t] (식 1), 에피폴라 x̃_tᵀE x̃_r = 0, E=[t]×R (식 2) | §3.1 |
| 동적 기하 | 변위 M_{t←r}를 더함 (식 3). 에피폴라 잔차 δ ≈ (1/Z_r) n(x_r)ᵀΔX⊥ (식 4) | §3.1 |
| 구조 | 집계기를 N1층(전역+프레임) → 마스크 예측 → N2층(동적 인지 전역 어텐션+프레임) → N3층으로 나눔. 깊이·점 머리와 카메라 머리는 VGGT 그대로 | §3.2, 그림 3 |
| 마스크 예측 | 패치 토큰 z_p에 선형 사상 + 깊이별 합성곱 머리 → 마스크 로짓 m∈R^{(B·S)×1×H_P×W_P}. 자기 지도(마스크 정답 없음) | §3.2.1 |
| 마스크 어텐션 | Attn = softmax(QKᵀ/√d + M̃)V (식 5). 카메라·레지스터 질의는 동적 키를 억제, 패치 질의는 마스크 없음 | §3.2.2 |
| 메모리 효율 마스크 | 벡터 r,c∈R^N을 q,k에 이어 붙여 qᵢ'·kⱼ'/√d' = qᵢ·kⱼ/√d + rᵢcⱼ. O(N) 메모리 | §3.2.2 |
| 미세조정 | 가운데 10층만 갱신, "모델의 30%". 나머지 집계기와 디코더는 동결 | §3.3 |
| 손실 | L = λ_c L_camera + L_depth + L_pmap, λ_c=5 (식 6). 추적 머리는 쓰지 않음 | §3.3 |
| 학습 | AdamW lr 1e-5, wd 0.01, bf16, 518×518. 데이터는 표 8의 7종 합성·실제 혼합 | 부록 9 |

## 3. 실험과 표

| 표 | 내용 | 비교 | 핵심 수치 |
|---|---|---|---|
| 1 | 영상 깊이(Sintel, Bonn, DyCheck) × 정렬 3종(scale, scale&shift, 단안) | DUSt3R, MASt3R, MonST3R, CUT3R, Fast3R, FLARE, VGGT | Sintel scale Abs Rel 0.484 → 0.357, δ 0.553 → 0.699. FPS 43.2는 VGGT와 같음 |
| 2 | 자세(Sintel, TUM): ATE, RPE 병진·회전 | MonST3R(최적화), DUSt3R, Spann3R, CUT3R, VGGT | Sintel ATE 0.214 → 0.178, TUM ATE 0.028 → 0.016 |
| 3 | DyCheck 점 지도 Acc, Comp, Overall | MonST3R, DUSt3R, CUT3R, DAS3R, VGGT | Acc 평균 1.051 → 0.403 |
| 4 | Nerfie 5장면 신규 시점 합성(PSNR, SSIM, LPIPS) | dust3r, monst3r, cut3r, vggt | 평균 PSNR 16.861 → 17.593 |
| 5 | 절제(scale 영상 깊이): VGGT* 전체, VGGT* 가운데 층, 가운데 층+마스크 | — | Sintel 0.405 / 0.409 / 0.357 |
| 6 | VGGT 모듈별 파라미터 | — | 집계기 909.1M, 합 1.2566B |
| 7 | VGGT 가중치에 마스킹을 훈련 없이 적용(Odyssey) | Normal, Input-MSK, DD-MSK, 층 교란 | DD-MSK Static-D 0.085 → 0.566 |
| 8 | 학습 데이터 | — | 프레임 합 2.631M, 장면 합 25.8K |

## 4. 한계 (논문 서술과 우리 점검)

- 논문이 적은 한계: 추적 머리를 쓰지 않음(VGGT에 학습 코드가 불명확하다는 이유, §3.3).
- 논문이 적지 않은 것(`03`, `04`에서 근거): 표가 어느 변형(추론 때 마스크 켬 또는 끔)의 결과인지, 기준선 VGGT가 같은 데이터로 미세조정되었는지, 절제가 자세와 점 지도를 포함하는지, 시드와 시퀀스 수.
