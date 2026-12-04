# 04. 논문 대 공식 코드, 라이선스, 학회 확인, 주장 검증

작성일 2026-12-04. 공식 코드 `ByteDance-Seed/Depth-Anything-3` 커밋 `3d835ec1a5802d64a8b8b15f817a1ab54809bfe4`(2026-07-27, 저장소 전체 이력이 커밋 1개, 얕은 clone 47 MB는 `repo/`에 있고 gitignore)를 **정적으로만** 읽었습니다. 실행, import, 설치, 체크포인트 다운로드는 없습니다. 체크포인트 크기는 Hugging Face에 HEAD 요청(`content-length`)만 보냈고 모델 카드 정보는 HF API(JSON)입니다. 코드 경로는 `src/depth_anything_3/` 기준입니다.

## 1. 구현 대응 (M, 일치한 것)

| 번호 | 논문 | 코드 | 판정 |
|---|---|---|---|
| M1 | 단일 DINOv2 백본, 구조 변경 없이 토큰 재배열로 다시점(§3.2) | `model/dinov2/vision_transformer.py`: 블록은 DINOv2 그대로, `process_attention`이 `(b s) n c`(프레임 내)와 `b (s n) c`(전역)로 재배열. Giant는 SwiGLU ViT-g(40층, 1536) | 일치 |
| M2 | Dual-DPT: 재조립 공유, 융합 둘, 출력층 둘(그림 3) | `model/dualdpt.py`: `projects`, `resize_layers`, `layer*_rn`은 공유, `refinenet1–4`(깊이)와 `refinenet1–4_aux`(광선)는 분리, 출력 합성곱 별도 | 일치 |
| M3 | 단안 입력이면 추가 비용 없이 단안 깊이로 환원(§3.2) | 같은 모델이 `S = 1`로 동작(전역 어텐션이 한 프레임 안에서 국소와 동일, 기준 시점 선택은 3장 이상일 때만, `THRESH_FOR_REF_SELECTION = 3`) | 일치 |
| M4 | 광선 지도 6채널 + 신뢰도(§3.1, 식 3 근처) | `DualDPT`의 보조 출력 7채널 = 광선 6 + 신뢰도 1, 깊이 출력 2채널 = 깊이 + 신뢰도. 활성은 깊이 `exp`, 신뢰도 `expp1` | 일치 |
| M5 | 카메라 파라미터 f(2), q(4), t(3)(§3.1) | `model/cam_dec.py`: `fc_t` 3, `fc_qvec` 4, `fc_fov` 2(ReLU) | 일치(구조는 D3) |
| M6 | 카메라 조건: 자세가 있으면 MLP가 토큰을, 없으면 학습 토큰(§3.2) | 자세가 있으면 `CameraEnc`가 토큰 생성, 없으면 `camera_token` 학습 파라미터 사용 | 일치(세부는 D2, D4) |
| M7 | 메트릭 깊이: 정규 초점거리 300(§4.4) | `utils/alignment.py` `apply_metric_scaling(..., scale_factor=300.0)`, README FAQ "metric = focal × net_output / 300" | 일치 |
| M8 | 표 8의 백본·Dual-DPT·카메라 헤드 파라미터 | 닫힌 식과 0.01 B 안에서 일치(`03` §2) | 일치. 카메라 인코더는 표 8에 없음(D4) |
| M9 | 자세·재구성 평가: 장면당 최대 100장, 고정 시드(§6.1) | `bench/configs/eval_bench.yaml` `max_frames: 100` | 일치 |
| M10 | 해상도: 기본 504(§3.4) | `api.py` `process_res=504`, `process_res_method="upper_bound_resize"`(긴 변 기준 상한 리사이즈) | 일치 |
| M11 | 학습 해상도가 14의 배수(§3.4) | 패치 크기 14, 입력 처리에서 14의 배수로 맞춤 | 일치 |

## 2. 논문과 다른 점·논문에 없는 규칙 (D)

| 번호 | 논문 | 코드 | 영향 |
|---|---|---|---|
| D1 | 앞 L_s층은 프레임 내 어텐션, 뒤 L_g층은 교대. **L_s : L_g = 2 : 1**(§3.2) | `alt_start`가 Small·Base 4/12, Large 8/24, Giant 13/40이라 L_s : L_g = **1 : 2**. 전역 층은 `alt_start` 이후 홀수 층(Giant 14층 = 35%) | 중간. 논문 서술이 코드와 반대 비율. 표 7의 "제안 구조"가 어느 쪽인지 확정 못 함(코드가 맞다면 전역 층이 전체의 1/3) |
| D2 | 모든 프레임에 카메라 토큰을 **앞에 붙임**. 자세가 없으면 **공유 학습 토큰 c_l**(§3.2) | 카메라 토큰을 따로 붙이지 않고 `alt_start` 층에서 **클래스 토큰 자리(`x[:, :, 0]`)를 덮어씀**. 학습 파라미터 `camera_token (1, 2, C)`: 첫 번째가 **기준 시점**, 두 번째가 나머지 시점. 3장 이상이고 자세가 없으면 **기준 시점을 골라**(`saddle_balanced`: 클래스 토큰 유사도, 노름, 분산) 맨 앞으로 재정렬하고 출력에서 원 순서로 복원 | 큼. VGGT의 "첫 프레임 별도 토큰"과 같은 설계가 코드에는 있는데 논문에는 없음. 기준 시점 선택 전략은 결과를 바꿀 수 있음(`bench` 기본은 `first`, API 기본은 `saddle_balanced`) |
| D3 | 카메라 헤드 D_C는 "카메라 토큰에 작용하는 transformer"(§3.1) | `CameraDec`: Linear-ReLU-Linear-ReLU 뒤 세 개의 선형 출력. **MLP이고 트랜스포머가 아님**(8.4 M, Large) | 작음(표 8의 0.008B와 일치해 크기는 맞음) |
| D4 | 자세 조건 인코더 "lightweight MLP E_c"(§3.2) | `CameraEnc`: MLP 2층 뒤 **4블록 트랜스포머 트렁크**(폭 = 임베딩 폭, 16헤드) + LayerNorm. Large 50.9 M, Giant 114.5 M(전체의 12%, 8.7%) | 중간. 크기가 "경량"이 아니고 표 2·8의 파라미터에 빠져 있음(`03` §2) |
| D5 | 광선 → 카메라: 원점 **평균**(식 1), 첫 3채널이 원점, 마지막 3채널이 방향. 호모그래피 H = K R를 **DLT로 한 번**(식 2), **RQ 분해** | `utils/ray_utils.py`: **앞 3채널을 방향, 뒤 3채널을 원점**으로 읽음. 원점은 **신뢰도 가중 평균**. 호모그래피는 상위 30% 신뢰도 점에서 8점 표본 **RANSAC 100회**(문턱 0.2, 정규 격자 [−1, 1]) 후 인라이어(최대 8,000개를 무작위 추출)로 가중 DLT 재적합, **QL 분해**의 L에서 초점거리 1/L00, 1/L11, 주점 L20, L21(+1)을 읽음 | 중간. 식 자체가 논문 문장과 다르고(`03` §1), 무작위 표본이라 같은 입력에서도 매번 약간 다름. 주점이 중심이 아니면 정확 복원이 아님(`03` §1, 합성 광선 가정) |
| D6 | 메트릭 모델은 **단안 전용**(§4.4, 표 11). 본문에 다시점 메트릭 경로 없음 | `NestedDepthAnything3Net`: Giant 다시점 + 메트릭 Large를 한 모델로 묶어, 메트릭 깊이(예측 내부 파라미터의 평균 초점거리로 환산)에 다시점 깊이를 **최소제곱 스칼라 하나**로 맞추고 외부 파라미터의 이동도 같은 스칼라로 곱함. 하늘 영역은 99% 분위 깊이로 채움 | 큼(적용 관점). 다시점 메트릭 출력은 논문에 없는 구성이고 정확도 평가가 없음 |
| D7 | 학습 코드, 데이터 처리, 교사 모델, 자세 조건 학습(§3.3–4) | **없음.** 저장소에는 추론, 앱, 내보내기, 벤치마크 평가만. 손실, 교사 학습, RANSAC 정렬(식 8), 데이터 로더, 학습 설정 모두 없음 | 큼. 사전학습 재현 불가, 식 3–8과 §3.4의 설정은 논문 서술로만 확인 가능 |
| D8 | 논문 표는 공개 체크포인트와 같은 모델이라고 가정 | README: **"-1.1" 접미사 모델은 학습 버그를 고친 재학습**이고 원래 `DA3-GIANT`, `DA3-LARGE`, `DA3NESTED-GIANT-LARGE`는 deprecated. "-1.1은 특히 거리 장면에서 훨씬 좋아질 것". HF 최종 수정일: 원판 2025-11-13~19, -1.1 2025-12-11 | 중간. 논문(v1, 2025-11-13)의 표는 원판 기준이고 공개 권장 모델과 다름. 공식 문서의 기대 결과는 "DA3-GIANT"(원판 기본값)임 |
| D9 | 벤치마크 장면 수: HiRoom 29(표 1)/30(§6.3 본문), DTU 22, ETH3D 모든 프레임 사용(§6.3) | `docs/BENCHMARK.md`: HiRoom 검증 장면 **24개**, 자세는 **DTU-64(13개 장면, 64뷰)**, 재구성은 DTU 22개 장면. **ETH3D는 5개 장면의 39장을 제외**(`ETH3D_FILTER_KEYS`: "unusual camera rotations") | 중간. 논문이 "all frames", "89 scenes"라고 쓴 평가가 공개 평가 파이프라인과 다름. ScanNet++ 자세는 COLMAP으로 재보정(공식 문서) |
| D10 | 표 2의 자세 | README의 `cam_head` AUC3가 논문 표 2 Giant와 **소수 첫째 자리까지 일치**. 광선 경로(`use_ray_pose=True`)는 4/5 데이터셋에서 더 높음. 기본값은 `False` | 중간. "광선 지도만으로 충분"의 주장과 달리 보고된 자세는 카메라 헤드의 출력(`03` §5) |
| D11 | 파라미터(표 2: Giant 1.10B 등) | README 모델 카드: Giant 1.15B, Large 0.35B, **Small 0.08B**, Base 0.12B. HF 체크포인트: 1.356B, 0.411B, **34.3 M**, 135.4 M | 작음~중간. 세 곳이 모두 다르고 Small은 README가 2배 이상 큼 |
| D12 | Dual-DPT의 보조 가지 | 4단계를 모두 만들고 계산하지만 마지막 단계만 출력. 3단계분 4.54 M 파라미터(Large·Giant)가 출력에 기여하지 않음 | 작음(파라미터 9.6%, 계산 낭비) |
| D13 | 모델 다중 해상도·종횡비(§3.4) | 추론은 `upper_bound_resize` 등 처리 방식 선택 가능. 위치 임베딩은 518 격자에서 보간(`interpolate_pos_encoding`), 위치는 RoPE(2D, `rope_freq = 100`, `rope_start = alt_start`) | 논문에 RoPE 언급 없음. 해상도 일반화에 영향 가능(미측정) |
| D14 | QK 정규화 | `qknorm_start = alt_start`: 교대 층부터만 QK-Norm | 논문에 없음 |

## 3. 라이선스와 공개 범위 (확인일 2026-12-04)

- **코드:** Apache-2.0(`LICENSE`, `pyproject.toml`). 소스 헤더에 "Copyright (c) 2025 ByteDance Ltd. and/or its affiliates". `read_write_model.py`는 COLMAP의 ETH Zurich 코드를 포함(원 헤더 유지). DA3-Streaming은 VGGT-Long 기반이고 SALAD 가중치(깃허브 릴리스, 약 340 MiB)와 faiss-gpu, pypose 등을 따로 받음(라이선스 미확인).
- **가중치 라이선스(Hugging Face API의 `license` 태그, README 표):**

| 모델 | HF 라이선스 | README 라이선스 | 체크포인트 크기 |
|---|---|---|---|
| DA3NESTED-GIANT-LARGE(-1.1) | CC BY-NC 4.0 | CC BY-NC 4.0 | 6.76 GB(1.1) |
| DA3-GIANT(-1.1) | CC BY-NC 4.0 | CC BY-NC 4.0 | 5.42 GB |
| DA3-LARGE | CC BY-NC 4.0 | CC BY-NC 4.0 | 1.64 GB |
| **DA3-LARGE-1.1** | **Apache-2.0** | **CC BY-NC 4.0** | 약 1.64 GB(파라미터 같음) |
| DA3-BASE | Apache-2.0 | Apache-2.0 | 0.54 GB |
| DA3-SMALL | Apache-2.0 | Apache-2.0 | 0.14 GB |
| DA3METRIC-LARGE | Apache-2.0 | Apache-2.0 | 1.34 GB |
| DA3MONO-LARGE | Apache-2.0 | Apache-2.0 | 1.34 GB |

  - **상업 사용:** Giant와 Nested(-1.1 포함)는 비상업, Base, Small, Metric-Large, Mono-Large는 상업 가능, Large는 **원판 비상업, -1.1은 HF 카드와 README가 서로 다름**(HF Apache-2.0, README CC BY-NC 4.0). 상업 용도에는 HF 카드와 README를 모두 확인하고 저자에게 문의가 필요합니다.
  - 교사 모델(DA3-Teacher)과 학습 데이터는 공개되지 않았습니다.
- **벤치마크 데이터:** `depth-anything/DA3-BENCH`(HF 데이터셋)의 각 원 데이터셋 라이선스를 따릅니다(ETH3D 14.1 GB, ScanNet++ 10.1 GB 등). 받지 않았습니다. ScanNet++는 연구용 이용 약관 동의가 필요합니다(공식 문서의 원 데이터셋 링크).
- **논문(arXiv):** 비독점 배포 라이선스(`licenses/nonexclusive-distrib/1.0`). CC BY 아님. PDF에 © 고지는 없고 소속은 ByteDance Seed.

## 4. 학회 확인

- 공식 목록 `https://iclr.cc/static/virtual/data/iclr-2026-orals-posters.json`(15 MB, `.scratch/iclr26.json`)에서 제목 "Depth Anything 3: Recovering the Visual Space from Any Views"로 두 항목이 확인됩니다. 둘 다 `decision`이 **"Accept (Oral)"**입니다.
  - 구두: 세션 "Oral Session 2E 3D Reconstruction", 2026-04-23 11:27(−07:00).
  - 포스터: "Poster Session 1 Pavilion 4", 위치 P4-#3206, OpenReview `https://openreview.net/forum?id=yirunib8l8`.
- reading_list 14절의 "ICLR 2026 구두 ✓"와 일치합니다. 웹 검색 0회. ICLR 게재본과 arXiv v1의 본문 차이는 비교하지 않았습니다.

## 5. 주장 검증 (C)

| 번호 | 논문의 주장 | 우리 판정 |
|---|---|---|
| C1 | 단일 평범한 트랜스포머로 충분(초록, §7.2.2) | **부분 지지.** 구조는 DINOv2 하나에 일부 층 교대(M1)이지만 코드는 카메라 인코더에 별도 4블록 트랜스포머, RoPE, QK-Norm, 기준 시점 토큰을 둠(D2, D4, D13, D14). 표 7(b)의 "VGGT 스타일" 비교는 사전학습 활용 차이와 섞여 있음(`03` §5) |
| C2 | 깊이+광선이 최소·충분한 목표(§3.1, §7.2.1) | **부분 지지.** 표 6에서 depth+ray가 depth+cam보다 AUC3가 모든 데이터셋에서 큼. 그러나 최종 모델은 depth+ray+cam이고 손실에 점 항과 카메라 항이 있으며(§3.3), 표 2의 자세는 광선이 아니라 카메라 헤드 출력(D10) |
| C3 | VGGT 대비 자세 평균 +35.7%, 기하 +23.6% | **재현 못 함.** 기하 +25.1%, +21.5%만 재현. 자세는 어떤 평균 정의로도 35.7%가 안 나옴(`03` §3) |
| C4 | 20칸 중 18칸에서 SOTA | **17칸.** DTU AUC30, DTU w/ pose, 7Scenes w/ pose에서 타사 우위(`03` §3). DTU Giant 두 칸이 같은 값 1.85라 전사 오류 의심 |
| C5 | 단안 깊이에서 DA2와 VGGT를 이김(표 4) | **ETH3D 한 칸이 전부.** ETH3D 제외 평균은 DA3 90.90 < DA2 91.22. DA2 Sintel 값이 DA2 논문(75.2)과 2.0점 다름(`03` §4) |
| C6 | 교사-학생이 디테일을 높임(그림 8, 표 7(e)) | **방향은 지지, 이득이 합성 벤치마크에 쏠림.** 7/10칸에서 교사가 낫고 HiRoom에서 +28~31, 메트릭 정확도는 KITTI AbsRel 0.067 → 0.086으로 나빠짐(`03` §5) |
| C7 | 메트릭 깊이 SOTA(표 11) | **3/10칸 1위.** ETH3D와 SUN-RGBD AbsRel. NYU, KITTI에서는 UniDepth, Metric3Dv2보다 낮음. Metric3Dv2 DIODE δ1 0.018은 오타로 보임 |
| C8 | VGGT보다 작고 빠름(표 8) | **Large는 약 3배 작고 2.3배 빠름. Giant는 약 5% 크고 10% 빠름**(`03` §2). 표 2의 Giant 1.10B는 카메라 인코더를 뺀 값 |
| C9 | 새 벤치마크가 공정(§6) | **검증 못 함.** 공식 평가 코드가 있어 재현 가능하지만 장면별 결과가 없어 표본 오차를 측정 못 함. 공개 파이프라인이 논문 서술과 다름(D9). ScanNet++는 학습 데이터, HiRoom은 저자 쪽 합성(`03` §6) |
| C10 | 3DGS 백본으로 최적(표 5) | **검증 대상 아님(서술 인용).** 모든 방법을 DL3DV로 재학습했다고 서술. 장면 140 + 6 + 19개 |
