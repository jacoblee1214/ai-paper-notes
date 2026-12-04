# 04. 논문 대 공식 코드, 라이선스, 학회 확인, 주장 검증

작성일 2026-12-04. 공식 코드 `facebookresearch/vggt` 커밋 `a288dd0f14786c93483e45524328726ab7b1b4ce`(2026-05-18, 얕은 clone 126 MB는 `repo/`에 있고 gitignore)를 **정적으로만** 읽었습니다. 실행, import, 설치, 체크포인트 다운로드는 없습니다. `evaluation` 브랜치의 `test_co3d.py`와 README는 `gh api`로 읽었습니다. 줄 번호는 커밋 기준이 아니라 파일 이름과 클래스·함수로 적었습니다.

## 1. 구현 대응 (M, 일치한 것)

| 번호 | 논문 | 코드 | 판정 |
|---|---|---|---|
| M1 | AA: 프레임 어텐션과 전역 어텐션 24쌍, 폭 1024, 16헤드(부록 B) | `models/aggregator.py` `Aggregator(depth=24, num_heads=16, embed_dim=1024)`, `frame_blocks`와 `global_blocks`가 각 24개, 한 쌍씩 번갈아 호출(`aa_order=["frame","global"]`) | 일치 |
| M2 | 카메라 토큰 1 + register 4, 첫 프레임은 별도 학습 토큰(§3.3) | `camera_token (1,2,1,C)`, `register_token (1,2,4,C)`, `slice_expand_and_flatten`이 첫 프레임에 0번, 나머지에 1번 사용 | 일치 |
| M3 | 첫 프레임 외 순열 등변(§3.1) | 프레임 위치 임베딩 없음. 첫/나머지 구분은 토큰뿐 | 일치 |
| M4 | QKNorm, LayerScale 초기 0.01(부록 B) | `qk_norm=True`, `init_values=0.01` | 일치 |
| M5 | DPT에 블록 4, 11, 17, 23의 출력(부록 B) | `cached_layer_indices=(4,11,17,23)`, 프레임·전역 출력을 이어붙여 2048차원으로 헤드에 전달 | 일치 |
| M6 | 첫 카메라 외부 파라미터는 항등(§3.3) | 학습은 정답을 첫 카메라 기준으로 정규화. 모델에 강제하는 코드는 없고 학습으로 배움 | 일치(논문 서술대로 "토큰으로 식별") |
| M7 | 우연 불확실도 | `DPTHead`가 `(preds, conf)`를 출력, `conf_activation="expp1"` | 일치 |
| M8 | 깊이+카메라로 점을 만드는 쪽이 더 정확(표 3) | README: "which usually leads to more accurate 3D points than point map branch", `unproject_depth_map_to_point_map` 제공 | 일치 |
| M9 | 추적 모듈은 CoTracker2 구조(§3.3) | `heads/track_modules/`가 CoTracker 계열(상관 피라미드 7단계, 반경 4, 가상 트랙 64개, 시간·공간 어텐션 6+6) | 일치 |
| M10 | 기울기 클리핑 1.0, bf16(§3.3) | `training/config/default.yaml` `max_norm: 1.0`, `amp_dtype: bfloat16` | 일치 |

## 2. 논문과 다른 점·논문에 없는 규칙 (D)

| 번호 | 논문 | 코드 | 영향 |
|---|---|---|---|
| D1 | "DINO로 패치화"(§3.2), 부록 B "DINOv2 + 위치 임베딩" | `patch_embed="dinov2_vitl14_reg"`: **24층 ViT-L/14 전체 + 자체 register 4개**(출력 `x_norm_patchtokens`만 사용, 자체 cls와 register는 버림). 학습 가능(마스크 토큰만 동결). 3.04억 파라미터(전체의 24%) | 큼. 논문 문장만으로는 파라미터와 계산량이 안 맞음(`03` §1). register가 두 곳(DINO 안, AA 앞)에 있음 |
| D2 | 위치 임베딩(부록 B) | AA 블록 안에 **2D RoPE**(`rope_freq=100`), 카메라·register 토큰은 위치 0(회전 항등). DINO는 별도로 학습형 위치 임베딩 | 중간. RoPE는 논문에 없음. 해상도 일반화에 영향 가능(미측정) |
| D3 | 카메라 헤드 "추가 자기 어텐션 4층 + 선형층"(§3.3) | `CameraHead`: **폭 2048 블록 4개**를 **4회 반복**, adaLN 변조(DiT 방식)로 이전 예측 포즈를 되먹임, 마지막은 MLP. 반복마다 `detach`. 2.16억 파라미터(17%) | 큼. 카메라 예측은 반복 정제 구조인데 논문은 한 번 서술 |
| D4 | 카메라 손실 Huber, 세 손실 가중 없음("범위가 비슷해 가중 불필요", §3.4) | 학습 설정 `camera.loss_type: "l1"`(주석: "논문은 smooth l1, 더 안정적이라 l1"), `camera.weight 5.0`, 깊이 1.0, 반복 단계별 γ=0.6 가중, 이동 1.0·회전 1.0·초점 0.5 | 중간. 논문 서술과 다름. 공개 코드는 재구현이라 저자가 밝힘 |
| D5 | 깊이 손실 = 불확실도 가중 L1 + 기울기 항 − α log Σ, α 미기재 | `regression_loss`: `gamma * loss_reg * conf - alpha * log(conf)`, **alpha 0.2**, `valid_range: 0.98`(상위 2% 오차 제외), 기울기 손실 "grad" | 중간. α와 이상치 제외는 논문에 없음 |
| D6 | 160K 스텝, 최대 학습률 2e-4, 워밍업 8K(5%), 코사인(§3.3) | 기본 설정 `lr 5e-5`(미세조정), 20 에폭, 워밍업 5% 선형 후 코사인, `weight_decay 0.05`, `accum_steps: 2`(원 학습에서는 미사용), 기본 `frozen_module_names: "*aggregator*"` 예시(트렁크 동결) | 큼(재현 관점). 공개 학습 설정은 사전학습 재현이 아니라 **미세조정** 예제 |
| D7 | 데이터 17종 이상(§3.4) | 학습 코드는 `data/datasets/co3d.py`와 `vkitti.py`만. 나머지 15종 로더 없음 | 큼. 사전학습 재현 불가 |
| D8 | 점 지도·추적을 포함한 다중 과제 손실(식 2) | 기본 설정은 **깊이 + 카메라만**(`point: null`, `track: null`). 추적 손실은 `raise NotImplementedError("Track loss is not cleaned up yet")`. 점 지도 손실은 주석으로 켤 수 있음 | 큼. 표 6의 추적 절제 설정은 공개 코드로 재현 불가 |
| D9 | 추적 헤드의 특징 위치 임베딩(코드 암묵) | 평가 README: 공개 체크포인트의 `TrackHead`는 **`pos_embed`가 잘못 False**로 설정됨. 수정판은 추적 헤드만 미세조정한 별도 체크포인트(`VGGT_tracker_fixed`). 기본 체크포인트는 BA에서 AUC@30이 약 0.3% 낮을 수 있음 | 작음. 피드포워드에는 영향 없음 |
| D10 | 입력: 긴 변 518, 짧은 변 168–518(§3.4, 부록 B) | `load_and_preprocess_images`: `crop`이면 너비 518, 높이는 14의 배수로 반올림하고 **518 초과는 중앙 자름**. `pad`이면 518×518 정사각형에 흰색 패딩. `demo_colmap.py`는 1024 정사각 패딩 후 518로 축소 | 중간. 표 9의 336×518과 다른 해상도가 기본이라 토큰이 1.5배(`03` §2) |
| D11 | 표 9 메모리 | 2026-05-15 커밋 `9e4fa662`("cache"): 옛 코드는 24개 층의 [프레임 + 전역] 연결 출력을 **모두 보관**, 수정 후 4개(`cached_layer_indices`)만 보관. README: "같은 메모리로 2–3배 많은 프레임" | 큼(메모리). 표 9는 수정 전 코드 기준으로 보이고 현재 코드는 더 적게 씀 |
| D12 | 헤드 정밀도 | `VGGT.forward`가 헤드를 `autocast(enabled=False)`로 **fp32**로 실행(트렁크는 bf16/fp16) | 중간. DPT 헤드 메모리 0.2 GB/프레임(논문 서술)과 일치 |
| D13 | 점·깊이 활성 | 깊이 `exp`, 점 지도 `inv_log`(부호 있는 로그 역함수), 신뢰도 `1 + exp` | 작음. 논문에 없음 |
| D14 | 평가: 시퀀스·프레임 샘플링, AUC 정의 | `evaluation/test_co3d.py`: 41개 "SEEN" 범주, 시퀀스당 10프레임 무작위, 50장 미만 시퀀스 제외, 범주별 쌍 풀링 후 41개 범주 평균(`03` §4.1). 평가 README: 전체 평가 89.5(논문 88.2) | 중간. 논문 값과 1.3점 차 |
| D15 | 평가 코드 범위 | **CO3D 카메라 자세만.** Re10K, DTU, ETH3D, ScanNet-1500, TAP-Vid, IMC, GSO 평가 코드는 공개되지 않음 | 큼. 표 2, 3, 4, 7, 8, 10은 독립 재현 불가 |
| D16 | 표 8 `CoTracker + VGGT` 학습 | 이 조합의 학습·평가 코드 없음(추적 헤드는 있으나 CoTracker 교체 학습 설정 없음) | 중간 |

## 3. 라이선스 (로봇 적용에 중요)

- **논문:** arXiv 비독점 배포 라이선스(CC BY 아님). PDF에서 회사 저작권(©) 고지를 찾지 못했고 저자 소속은 Oxford VGG와 Meta AI입니다.
- **코드와 가중치는 따로입니다.**

| 대상 | 라이선스 | 근거 |
|---|---|---|
| 저장소 코드 전체 | **VGGT License v1(2025-07-29 갱신)**: 연구 재료(코드, 모델, 가중치, 문서)를 사용·복제·배포·수정 가능, 재배포는 같은 약관 아래, 허용 사용 정책(AUP) 포함. README: "상업 사용 허용(군사 제외)" | `LICENSE.txt`, README 2025-07-29 항목 |
| 원 체크포인트 `facebook/VGGT-1B` | **CC BY-NC 4.0(비상업)** | Hugging Face 모델 카드(API `cardData.license`) |
| 상업용 체크포인트 `facebook/VGGT-1B-Commercial` | 상업 사용 가능, **HF에서 수동 승인(gated manual)**, 라이선스 `other`. README: "원 체크포인트는 비상업으로 유지", 성능은 비슷(Co3D AUC@30 90.37 대 89.98) | README, HF API |

- **AUP가 로봇에 미치는 영향(법률 자문 아님):** AUP 2항은 "사망 또는 신체 상해 위험이 있는 활동의 계획·개발을 돕는" 사용 중 군사·핵·ITAR, 무기, 불법 약물, **"중요 기반시설, 운송 기술, 중장비의 운용"**, 자해 등을 금지합니다. 산업용·서비스 로봇이 "중장비"에 해당하는지 약관은 정의하지 않으므로 상용 배포 전 법무 검토가 필요합니다. 약관은 Meta가 일방적으로 개정할 수 있다고 적었습니다(8항).
- 연구 목적의 개인 사용은 원 체크포인트(비상업)로 가능하지만, 파생 모델(미세조정 결과)도 같은 약관을 따라야 하고 상업 사용이 막힙니다.
- 저장소 GitHub 자동 판별은 NOASSERTION이므로 라이선스 판별 도구에서 상업 사용 가능으로 자동 분류되지 않을 수 있습니다.

## 4. 학회 확인

- **CVPR 2025 구두, 최우수 논문상(Best Paper).** CVF open access 목록(`openaccess.thecvf.com/CVPR2025?day=all`)에 제목 "VGGT: Visual Geometry Grounded Transformer"가 있고 논문 페이지는 `.../Wang_VGGT_Visual_Geometry_Grounded_Transformer_CVPR_2025_paper.html`, 쪽 5294–5306입니다(2026-12-04).
- 공식 프로그램 JSON(`cvpr.thecvf.com/static/virtual/data/cvpr-2025-orals-posters.json`)에 같은 제목의 항목이 둘 있습니다: 포스터 "Poster Session 2"(ExHall D, 2025-06-13), 구두 "Oral Session 2A: 3D Computer Vision"(Karl Dean Grand Ballroom). 구두 페이지 `cvpr.thecvf.com/virtual/2025/oral/35294`에는 "Award Candidate" 표시가 있습니다.
- **최우수 논문상:** 공식 보도 페이지 `cvpr.thecvf.com/Conferences/2025/News/Awards_Press`가 "CVPR 2025 Best Paper: VGGT: Visual Geometry Grounded Transformer"를 CVPR Awards Selection Committee 만장일치로 선정했다고 적습니다(2026-12-04 확인). 저자 README의 "Best Paper Award" 서술과도 일치합니다.
- 분석한 본문은 arXiv v1이고 CVF 게재본과 본문 차이는 비교하지 않았습니다. 웹 검색 0회.

## 5. 주장 검증 (C)

| 번호 | 주장 | 판정 | 근거 |
|---|---|---|---|
| C1 | 피드포워드가 Re10K, CO3Dv2에서 최적화 기반 방법을 이긴다 | **조건부 확인.** 격차 +6.4, +4.8. CO3Dv2는 학습 분포 내. 평가 코드(CO3D만)는 공개, 공개 평가가 89.5로 논문과 1.3점 차 | `03` §4.2, D14 |
| C2 | IMC에서도 이긴다 | **부분 반증.** 피드포워드는 VGGSfMv2에 AUC@3 −20.1, AUC@5 −15.0, AUC@10 −5.6. BA를 붙여야 +7~8 | `03` §4.3 |
| C3 | 약 1.2B 파라미터 | **재계산 일치**(1.2565B) | `03` §1 |
| C4 | 수백 장을 1초 미만에 | **표 9와 어긋남**(백본만 N≈48까지가 1초) | `03` §2.3 |
| C5 | 다중 과제가 이득, 깊이 헤드는 한계적 | 방향 일치. 깊이 제거(+0.018)는 검정 불가. 공개 학습 코드는 추적 손실 미구현이라 재현 불가 | `03` §6, D8 |
| C6 | 교대 어텐션이 전역만, 교차보다 낫다 | 방향 일치(0.118–0.352), 단일 실행, 공개 코드로 재현은 가능하나 학습 규모 불가 | `03` §6, D7 |
| C7 | 표 2에서 DTU Overall 0.382 | 재계산 일치. PatchmatchNet 행 Overall 불일치(논문 오류) | `03` §5.1 |
| C8 | 미터 깊이 | **검증 대상 아님.** 모든 평가가 정렬·각도 | `03` §5.2, §8 |
| C9 | 상업 사용 | **원 체크포인트는 불가**, 상업 체크포인트만 가능(수동 승인), AUP 제한 | §3 |
