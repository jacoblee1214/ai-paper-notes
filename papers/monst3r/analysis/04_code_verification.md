# 04. 논문 대 공개 코드 대조, 라이선스, 학회, 주장 검증

공식 코드 `Junyi42/monst3r`(커밋 `574cc77ad278bad582f470e5382624e01f8769a7`, 2025-06-16)를 `repo/`(gitignore)에 얕게 clone해 **정적으로만** 읽었습니다. 실행, import, 설치, 체크포인트·데이터셋 다운로드는 하지 않았습니다. 서브모듈 `croco`와 `viser`는 받지 않았고 `third_party/RAFT`와 `third_party/sam2`는 저장소에 들어 있는 코드를 읽었습니다.

## 1. 일치한 것

| 항목 | 논문 | 코드 | 일치 |
|---|---|---|---|
| 데이터 비율 | 표 1: PO 50%, TA 25%, Spring 5%, Waymo 20% | 학습 명령 `10_000 / 5_000 / 1_000 / 4_000` 쌍/에폭(합 20,000) | 예 |
| 에폭당 쌍 수 | 20,000(§4.1) | 위와 같음 | 예 |
| 간격 확률 | 1–9, p(9) = 2 p(1)(§3.2) | `dist_type='linear_1_2'`, `strides=[1..9]`(PO, TA, Spring) | 예 |
| 인코더 동결 | 인코더 동결, 디코더와 헤드 미세조정(§3.2) | 모델 문자열 `freeze='encoder'`(마스크 토큰, 패치 임베딩, 인코더 블록 동결) | 예 |
| 모델 구조 | DUSt3R와 같음, ViT 인코더, "ViT-Base 디코더"(§4.1) | `enc_embed_dim=1024, enc_depth=24, dec_embed_dim=768, dec_depth=12, head_type='dpt'`. 인코더는 ViT-L, 디코더는 ViT-B | 예 |
| 손실 | DUSt3R와 같은 신뢰도 인식 회귀(§3.2) | `ConfLoss(Regr3D(L21, norm_mode='avg_dis'), alpha=0.2)` | 예 |
| 학습률 | 5×10⁻⁵(§4.1) | `--lr=0.00005 --min_lr=1e-06 --warmup_epochs=3` | 예(최소·워밍업은 논문에 없음) |
| 전역 최적화 설정 | Adam, 300 반복, 학습률 0.01, w_smooth = w_flow = 0.01(§4.1) | `--n_iter 300`, 최적화 `lr = 0.01`, `--temporal_smoothing_weight 0.01`, `--flow_loss_weight 0.01` | 예 |
| 창과 보폭 | w = 9, 보폭 2(§4.1) | `scene_graph_type='swinstride-5-noncyclic'`: 간격 {1, 3, 5, 7, 9}의 이웃(5개) | 예(표기는 다름, `03` §4) |
| 평가 시퀀스 | Sintel 14개, TUM·ScanNet 90프레임 보폭 3(§4.3) | `eval_metadata.py`의 14개 목록, `prepare_tum.py` `[::3][:90]`, `prepare_scannet.py` `[:90*3:3]` | 예 |
| 상대 자세 해법 | PnP + RANSAC(식 1) | `init_im_poses.py`의 PnP 기반 초기화(정적으로 확인하지 않음) | 확인하지 않음 |

구조 문자열이 DUSt3R `ViTLarge_BaseDecoder_512_dpt`와 같아서 총 571,171,208개 파라미터(`../dust3r/` 분석이 적은 HF 체크포인트 값)를 같다고 가정하면 학습 대상은 268.07 M(46.9%)입니다(`03` §2). 체크포인트 파일은 열지 않았습니다.

## 2. 논문 ↔ 코드 차이 (D1–D12)

| 번호 | 논문 | 코드 | 영향 |
|---|---|---|---|
| D1 | 25 에폭, GPU당 배치 4(§4.1). 누적 언급 없음 | 공개 학습 명령 `--epochs=50`, `--batch_size=4 --accum_iter=4` | 명령대로 하면 100만 쌍으로 논문의 두 배, 유효 배치 32. 논문 수치가 어떤 설정의 결과인지 불명 |
| D2 | 광류는 SEA-RAFT(Wang et al., 2024d)(§3.3) | `get_flow(sintel_ckpt)`: **Sintel 평가에서만** `raft-sintel.pth`(RAFT v1, `load_RAFT()` 기본 경로)를 로드하고, 나머지는 SEA-RAFT 계열 `Tartan-C-T-TSKH-spring540x960-M.pth`를 로드 | 저장소가 포함한 RAFT 학습 스크립트(`train_standard.sh`)의 `raft-sintel` 단계는 `--stage sintel`이고 `datasets.py`가 이 단계에 Sintel **training** clean과 final을 쓴다. `raft-sintel.pth`가 그 스크립트로 만든 체크포인트라면(내용은 열지 않음) 평가 대상인 Sintel 시퀀스의 정답 흐름을 학습에 쓴 모델이 마스크와 흐름 손실을 만든다. 표 4(Sintel 열)와 표 5의 흐름 손실·마스크 절제가 모두 Sintel이라 영향이 큼 |
| D3 | 정적 마스크: 절대 임계 α(식 3). 최적화 중 전역 파라미터로 갱신(식 12) | 흐름 차이의 L2 노름을 **쌍마다 최소–최대 정규화**, 프레임이 속한 쌍에 대해 평균, 0.35로 이진화(`motion_mask_thre`). 갱신 코드는 찾지 못함(`dynamic_masks`는 초기화 때만 대입, 세 forward 함수는 읽기만). 선택 기능 `sam2_mask_refine`(SAM2로 마스크 정제)는 논문에 없고 평가 기본값은 끔(`False`), `demo.py`는 인자를 안 넘겨 클래스 기본값(`True`)으로 SAM2를 씀 | 식 3의 α가 코드에는 없음. 식 12의 갱신 서술은 구현에 대응하지 않음. 데모와 평가 경로의 마스크가 다름 |
| D4 | 식 4: 창마다 쌍을 합(창이 겹치면 한 쌍이 여러 번) | `make_pairs`가 쌍 집합으로 중복 제거, 한 번만 더함 | 문자 그대로 읽으면 w = 9에서 간격 1 대 9의 가중 9:1이나 구현은 균등(`03` §3.3) |
| D5 | 간격 1–9, 확률이 선형으로 증가(§3.2). 모든 데이터셋에 적용되는 것처럼 읽힘 | Waymo는 `waymo_make_pairs.py`가 간격 1–9의 모든 쌍을 나열한 파일(`waymo_pairs_video.npz`)을 쓰고 5개 카메라 트랙을 모두 씀 | Waymo의 간격 가중이 PO·TA·Spring의 선형 증가와 다름(거의 균등, 큰 간격은 쌍이 약간 적음) |
| D6 | 식 5: 회전 Frobenius + 병진 L2 | `relative_pose_loss`: 회전 + `translation_weight` × 병진(평가 CLI 기본 1, 클래스 기본 0.1, KITTI 명령 1e-3). c2w 자세에서 inv(P_t)P_{t+1} | 병진 가중은 논문에 없음. 병진은 장면 척도에 비례(`03` §3.1) |
| D7 | 식 10: π(D K^{t′} R^{t′}R^{t⊤}K^{t,−1}x̂ + K^{t′}(T^{t′} − T^t)) − x | `get_relative_transform`: R_{t′}^⊤R_t, R_{t′}^⊤(T_t − T_{t′})(c2w) | 식 10은 어느 규약에서도 오차가 있는 표기 오류(최대 픽셀 오차 6.3–173.5). 구현은 정확(`03` §3.2) |
| D8 | 흐름 손실은 평균이 20 아래일 때 켬, 흐름 손실 50 초과 픽셀로 마스크 갱신(§4.1). L1(식 6) | 흐름 손실은 smooth-L1의 마스크 평균, 픽셀별 손실이 `pxl_thre = 50` 이상이면 그 픽셀 제외, 한 반복의 평균이 `flow_loss_thre = 20`(데모 25)을 넘으면 **그 반복의 손실을 0으로**(반복마다 판정), 시작 시점 `flow_loss_start_epoch = 0.1`(전체 반복의 10%) | 서술과 반복 단위 게이팅이 다름. KITTI 명령은 `--flow_loss_weight 0 --translation_weight 1e-3`으로 **흐름 손실을 끄고** 돌리며, README는 "갱신한 하이퍼파라미터가 Abs Rel 0.089, δ 91.11을 준다"고 적음(논문 KITTI 0.104, 89.5). 데이터셋별 하이퍼파라미터가 논문에 없음 |
| D9 | 학습 설정만 서술 | 학습 명령의 `--test_dataset`에 `SintelDUSt3R(dset='final')`가 들어 있고 어느 검증 집합이든 검증 손실 중앙값이 기록 최저이면 `best` 체크포인트를 저장. `--pose_eval_freq` 기본 0, `--save_best_pose`로 Sintel 자세 ATE가 가장 낮을 때 저장하는 옵션이 코드에 있음 | 공개 체크포인트가 어떤 기준으로 골라졌는지 문서에 없음. Sintel이 평가 집합이므로 선택 기준이 Sintel이었다면 낙관적. 확인 불가 |
| D10 | 자세 평가: 14개 시퀀스, Sim(3) 정렬 후 ATE 등(§4.3). 시간에 따라 변하는 K^t를 다룰 수 있다고 서술 | 평가 기본은 `shared_focal = not not_shared_focal`로 **영상 전체가 하나의 초점거리를 공유**(데모도 `True`). 메모리 부족, 퇴화 공분산, 고유값 미수렴이 나면 그 시퀀스를 건너뛰고 평균은 남은 시퀀스의 단순 평균. 깊이는 Sintel **전체**(`--full_seq`, 23개), 자세는 14개 | "정답 내부 파라미터 없이"는 맞으나 프레임별 내부 파라미터가 아니라 영상당 하나. 건너뛴 시퀀스 수는 논문에 없고 평균은 생존 시퀀스 기준 |
| D11 | 비디오 깊이: 시퀀스당 하나의 scale(+shift) 정렬(§4.2). 지표 평균 방식 미서술 | `depth_eval.py`: scale & shift는 L1 절대오차를 **Adam(lr 1e-4, 1000회)** 으로 근사, scale 정렬은 중앙값 정렬(노트북 주석). 지표는 시퀀스별 계산 뒤 유효 픽셀 수 가중 평균. Sintel과 Bonn은 정답 깊이 70 m 상한 | 정렬이 닫힌 해가 아님(§3.5의 장난감: 이동 복원 범위 0.1 m대). 유효 픽셀이 많은 시퀀스가 지표를 지배 |
| D12 | 부록 C: "순방향 재구성, 약 40 FPS, 실시간 가능성" | README: "결과가 전역 최적화 모드보다 나쁘고 카메라 운동이 작은 경우에만 적용된다" | 논문은 질적 결과만 싣고 정량 지표가 없음 |

- **D2 단서.** 체크포인트 내용, 학습 데이터, 로드 경로의 존재는 확인하지 않았고, 파일 이름과 저장소 내 RAFT 학습 스크립트에서 추정한 것입니다. 비-Sintel 평가에 쓰는 `Tartan-C-T-TSKH` 체크포인트의 약어가 Things, Sintel, KITTI, HD1K를 가리킨다는 해석은 SEA-RAFT 저장소의 이름 규칙(외부 지식, 확인하지 않음)입니다. 사실이면 KITTI 시퀀스(깊이 선택 검증 세트)와도 일부 관계가 있을 수 있습니다. 확인 방법은 흐름 모델을 Things만 학습한 모델로 바꿔 Sintel을 다시 재는 것입니다.
- **D3의 SAM2.** `optimizer.py` 첫머리가 `sam2.build_sam`을 import하므로 SAM2는 항상 설치해야 하는 의존성입니다. 논문 본문과 부록에는 SAM2가 나오지 않습니다.

## 3. 라이선스

- 코드: `LICENSE`가 "MonST3R is licensed under the Creative Commons Attribution-NonCommercial-ShareAlike 4.0 License"라고 적습니다(GitHub API의 SPDX는 NOASSERTION). 비상업 조건이라 공개 저장소에 코드를 옮기지 않았습니다.
- 의존: `dust3r/` 코드는 CC BY-NC-SA 4.0(파일 헤더 확인), `third_party/RAFT`는 BSD-3 Clause(princeton-vl, `LICENSE` 확인), `croco` 서브모듈은 받지 않아 확인하지 못했고, SAM2 코드와 체크포인트의 라이선스도 확인하지 않았습니다.
- 데이터: README가 "각 데이터셋 제공자의 라이선스를 직접 확인하라"고 적습니다. PointOdyssey, TartanAir, Spring, Waymo의 라이선스는 확인하지 않았습니다. 체크포인트 가중치의 사용 조건도 확인하지 않았습니다.
- 논문: arXiv 비독점 배포 라이선스(`https://arxiv.org/licenses/nonexclusive-distrib/1.0/`, abs 페이지, 2026-12-28 확인). CC BY가 아니라서 논문 그림은 공개본에 넣지 않습니다. PDF에는 회사 저작권 고지가 없습니다(미 정부 재배포 권한 문장만 있음).

## 4. GitHub 자료 (`gh api`, 2026-12-28)와 README의 서술

| 항목 | 값 |
|---|---|
| 저장소 | `Junyi42/monst3r` |
| 별 / 포크 | 1,397 / 84 |
| 생성 / 마지막 push | 2024-10-07 / 2025-06-16 |
| 클론 | 24 MB(`repo/`, gitignore) |
| README 변경 기록 | 체크포인트(10/07), 전역 최적화 추론 코드(10/18), 4D 시각화(10/18), 학습 코드와 데이터 준비(10/19), 평가 코드(10/20), 메모리 절약 최적화(12/25), 실시간 모드(1/20), 창 단위 모드(3/5) |
| 메모리 | 65프레임 16:9 영상에 약 33 GB VRAM, 비배치 최적화는 약 23 GB(README) |
| 미해결 | Gradio 데모 미완 |

- README의 KITTI 평가 설명이 "갱신한 하이퍼파라미터로 Abs Rel 0.089, δ 91.11"이라고 적은 것은 논문 표 2의 KITTI(0.104 / 89.5)와 다른 설정에서 얻은 값입니다(D8).
- 33 GB VRAM은 표 A1(최대 29.5 GB)보다 큽니다. 공개 README의 65프레임 설정(흐름 손실 포함)과 표 A1의 측정 조건이 같은지 알 수 없습니다.

## 5. 학회 확인

- **ICLR 2025 스포트라이트**(공식 JSON `https://iclr.cc/static/virtual/data/iclr-2025-orals-posters.json`, 2026-12-28 내려받음, 4,040건). 항목 id 28524: `decision = "Accept (Spotlight)"`, `eventtype = "Poster"`, `session = "Poster Session 3"`(2025-04-24, Hall 3 + Hall 2B, 포스터 #97), 주제 Applications->Computer Vision, OpenReview `https://openreview.net/forum?id=lJpqxFgWCM`.
- 같은 JSON의 분포: Accept (Poster) 3,185, Accept (Spotlight) 380, Accept (Oral) 항목 426(포스터 행사 213 + 구두 행사 213), Accept 49. 이 논문은 구두가 아니라 스포트라이트 결정의 포스터 세션 발표입니다.
- 이 논문을 ICLR 2025 포스터로 적는 목록이 있으나 공식 목록의 결정은 스포트라이트입니다(위 JSON 기준).

## 6. 주장 검증 (C1–C12)

| 번호 | 주장(위치) | 우리 검증 | 판정 |
|---|---|---|---|
| C1 | DUSt3R 가중치를 동적 영상으로 미세조정하면 자세·깊이가 크게 좋아진다(표 5) | Sintel ATE 0.354 → 0.108(−69.5%), Abs Rel 0.482 → 0.335. 값은 표 2·4와 일관됨 | 재계산 일치. 단일 실행, Sintel 한 곳(`03` §5.4) |
| C2 | 소규모 데이터 미세조정으로 충분(§1, 결론) | 규모는 총 1.37 M 프레임, 1,129 장면, 50만 쌍(DUSt3R 사전학습의 5.9%)으로 맞음. 비율은 코드와 일치 | 맞음. 실제 영상은 Waymo 하나(20%) |
| C3 | 인코더 동결이 최선(표 5) | 전체 미세조정 ATE +68%, 헤드만 +71%. 대조에 학습률 조정이 없고 단일 실행 | 방향은 지지, 크기는 설정 의존 |
| C4 | 비디오 깊이에서 DepthCrafter도 능가(§4.2, 표 2) | 2024-09판 대비 6칸 중 3승 3패, 최신판 대비 1승 4패 1무. Bonn·KITTI 우위는 시퀀스 5·13개로 확인되지 않음 | **칸 일부에서만 성립**(`03` §5.1, §6) |
| C5 | scale 정렬만 쓰면 큰 폭으로 앞선다(§4.2) | 6전 6승, 단 DepthCrafter는 이동 불변 출력이라 비교 범주가 다름 | 수치는 맞고 해석은 제한적 |
| C6 | 미세조정 뒤에도 단일 프레임 깊이는 DUSt3R와 "경쟁적"(§4.2, 표 3) | 5승 3패. Bonn Abs Rel −46%, NYU(정적) +13.8% | 부분적으로 맞음. 정적 장면 열화를 서술하지 않음 |
| C7 | 깊이·자세 동시 추정 방법 중 Sintel과 ScanNet에서 가장 정확(§4.3, 표 4) | ScanNet 3/3, Sintel 1/3(ATE만), TUM ATE는 CasualSAM이 낫다 | **Sintel은 ATE 한정**(`03` §5.3) |
| C8 | 자세 전용 방법과 경쟁적, 정답 내부 파라미터 없이(§4.3) | LEAP-VO 대비 5승 4패(Sintel +21%, TUM +61%, ScanNet −2.9% ATE). 내부 파라미터는 영상당 하나로 공유(D10). LEAP-VO 행이 자기 보고와 2.4배 다름 | 부분적. 기준선 행 일부가 재측정으로 보임 |
| C9 | 최적화 기반 방법보다 빠르다(서론, §4.3) | 시간 표가 없음. ParticleSfM이 "5배 느리다"는 서술과 60프레임 약 90초(쌍별 30초 + 전역 1분)만. 계산량은 일관(`03` §2) | **표로 검증되지 않음** |
| C10 | 제안 손실이 깊이에는 거의 영향 없이 자세를 개선(§4.5, 표 5, A2) | 깊이 Abs Rel 0.333–0.339(1.8%), ATE +17.6–29.6%. 흐름 모델이 Sintel로 미세조정된 체크포인트(D2) | 방향은 지지, 일반성은 미확인 |
| C11 | 거의 순방향의 4D 재구성이 가능하다(부록 C) | 정량 지표 없음. README는 전역 최적화보다 나쁘다고 적음(D12) | 질적 주장 |
| C12 | 어려운 장면에서 강건하다(서론, 그림 A3–A5) | 정량 지표 없음. 시퀀스별 오차 분포가 없음 | 검증 불가 |

## 7. 참고: 논문 내부 서술 불일치

- 표 A1의 기본값 칸 Abs Rel 0.345와 본문 표 2·5의 0.335(`03` §4).
- ChronoDepth Sintel Abs Rel 0.687(DepthCrafter 표 0.587)(`03` §5.1).
- 식 5의 합 상한 N과 식 8의 N−1, 식 10의 규약, 식 12의 실수·논리 혼용(`03` §3).
- 본문 "Sintel과 ScanNet에서 동시 추정 방법 중 최고"와 표 4(`03` §5.3).
- 표 3의 MonST3R Sintel Abs Rel 0.345가 표 2의 scale 정렬 값과 같음(`03` §5.2).
- v1과 v2의 본문 차이는 비교하지 않았습니다.

## 8. R 실행으로 확인(2026-12-28)

- R3(a): 100만 점 두꺼운 꼬리 합성 깊이에서 Adam 정렬(`depth_eval.py` 방식)과 닫힌 LAD 정렬을 비교했습니다. 이동이 3 m만 있어도 Adam의 Abs Rel이 약 20배(0.520 대 0.026)이고 중앙값 척도 정렬과 거의 같습니다. D11의 결론이 큰 표본에서도 같습니다(`03` §3.5, `analysis/align_lad_check.py`).
- R4: ParticleSfM, Robust-CVD, DPVO 원 논문과 표 4 행을 대조했습니다. Sintel의 ParticleSfM, Robust-CVD, DROID-SLAM 행은 ParticleSfM 논문 표 1과 일치하고, ScanNet 열과 DPVO 행은 원 논문 값이 아니며, CasualSAM은 대조하지 못했습니다(`03` §5.3). 기존 결론(기준선에 재측정이 섞임)은 같고 범위가 구체화되었습니다.
