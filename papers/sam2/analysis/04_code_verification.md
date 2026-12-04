# 04. 논문 대 공식 코드, 주장 검증, 학회 확인

작성일 2026-12-04. 공식 코드 `facebookresearch/sam2` 커밋 `2b90b9f5ceec`(2024-12-15, 얕은 clone 117 MB는 `repo/`에 있고 gitignore)를 **정적으로만** 읽었습니다. 실행, import, 설치, 체크포인트 다운로드는 없습니다. 기준은 SAM 2.1 설정(`sam2/configs/sam2.1/*.yaml`)이고 첫 릴리스 설정(`sam2/configs/sam2/`)과 다른 부분은 따로 적었습니다. 논문 본문 표는 개선된 버전의 값입니다(§1 각주). 코드 줄 번호는 이 커밋 기준입니다.

## 1. 구현 대응 (M, 일치한 것)

| 번호 | 논문 | 코드 | 판정 |
|---|---|---|---|
| M1 | Hiera 이미지 인코더, 단계 전환 풀링, 일부 층만 전역 어텐션(§D.1, 표 12) | `modeling/backbones/hieradet.py`(`Hiera`, `MultiScaleBlock`, 전역 블록은 `window_size=0`) | 일치 |
| M2 | 메모리 어텐션 L = 4, 2D RoPE, 객체 포인터는 RoPE 제외(§D.1) | 설정 `num_layers: 4`, `RoPEAttention`(`rope_theta` 10000, `feat_sizes [64,64]`), 교차 어텐션 `rope_k_repeat` | 일치 |
| M3 | 전역 어텐션 블록 번호 T 5-7-9, S 7-10-13, B+ 12-16-20, L 23-33-43(표 12) | 설정의 `global_att_blocks`가 같음. 단계 수 T (1,2,7,2), S (1,2,11,2), B+ (2,3,16,3), L (2,6,36,4) | 일치 |
| M4 | 메모리 6개 과거 프레임(§A.2.1) | `num_maskmem: 7` 주석 "default 1 input frame + 6 previous frames"(`sam2_base.py` 28줄) | 일치(1은 조건 프레임) |
| M5 | 메모리 특징 64채널, 객체 포인터 256차원을 4개의 64차원 토큰으로(§D.1) | `memory_encoder out_dim: 64`, `obj_ptrs.reshape(-1, B, C // mem_dim, mem_dim)`(`sam2_base.py` 약 640줄) | 일치 |
| M6 | 가림 예측 헤드(§4, §D.1), 가림 프레임 메모리에 학습된 임베딩 | `pred_obj_scores: true`, `no_obj_embed_spatial: true`(SAM 2.1) | 일치(2.1에서 추가, 첫 릴리스 설정에는 없음) |
| M7 | 모호할 때 다중 마스크, 선택은 예측 IoU 최고(§4) | `multimask_output_in_sam`, `multimask_output_for_tracking: true`(2.1, 첫 클릭만이 아니라 추적에도) | 일치 |
| M8 | 손실 비 focal:dice:IoU:가림 = 20:1:1:1, IoU는 ℓ1, 모든 다중 마스크 IoU 감독(§D.2.1) | 학습 설정 `weight_dict loss_mask 20, loss_dice 1, loss_iou 1, loss_class 1`, `iou_use_l1_loss: true`, `supervise_all_iou: true` | 일치 |
| M9 | 8프레임 시퀀스, 프롬프트 프레임 최대 2, 초기 프롬프트 GT 마스크 0.5, 클릭 0.25, 박스 0.25, 보정 클릭 7개(§4, §D.2.2) | 학습 설정 `num_frames 8`, `prob_to_use_pt_input_for_train 0.5`, `prob_to_use_box_input_for_train 0.5`(0.5 x 0.5 = 0.25), `num_correction_pt_per_frame 7`, `num_init_cond_frames_for_train 2`, `max_num_objects 3` | 일치 |
| M10 | 가중치 감쇠 0.1, 기울기 클리핑 ℓ2 0.1, B+ 층별 감쇠 0.9(표 12) | 학습 설정 `weight_decay 0.1`, `max_norm 0.1`, `layer_decay_value 0.9` | 일치 |
| M11 | SA-V 평가: 첫·마지막 프레임 제외(DAVIS 반자동 평가 방식) | `sav_dataset/sav_evaluator.py`, `utils/sav_benchmark.py`의 `skip_first_and_last=True`("SA-V val and test, same as in DAVIS") | 논문 본문에 적혀 있지 않던 규약을 코드에서 확인 |
| M12 | 코드·체크포인트 Apache-2.0, SA-V CC BY 4.0(§1, 부록 H) | `LICENSE`(Apache-2.0), `sav_dataset/README.md`(CC BY 4.0). GitHub 자동 판별 Apache-2.0 | 일치 |

## 2. 논문과 다른 점·논문에 없는 규칙 (D)

| 번호 | 논문 | 코드 | 영향 |
|---|---|---|---|
| D1 | 프롬프트를 받은 프레임을 FIFO로 **최대 M개** 유지(§4) | `max_cond_frames_in_attn` 기본값 -1(제한 없음, `sam2_base.py` 39줄), 설정에서도 바꾸지 않음. 조건 프레임은 모두 메모리에 들어감(`select_closest_cond_frames`는 한도가 있을 때만 거름) | M은 코드 기본값에서 없음. 클릭을 여러 프레임에 주면 메모리 토큰이 K=7 + 조건 프레임 수만큼 늘어 비용이 늘어남(`03` §2) |
| D2 | 프롬프트 프레임에는 시간 위치 정보를 넣지 않음(§4) | 조건 프레임도 `t_pos = 0`으로 `maskmem_tpos_enc[num_maskmem - 1]`(학습되는 임베딩)을 더함(`sam2_base.py` 582줄). 최근 프레임은 `t_pos` 1–6에 따라 다른 임베딩 | 시간 거리 정보가 없는 것은 같지만 "조건 프레임 표지" 임베딩이 하나 있음. 논문 서술이 부정확하거나 임베딩 의미를 그렇게 본 것 |
| D3 | 객체 포인터의 시간 위치는 논문에 없음 | SAM 2.1 설정 `add_tpos_enc_to_obj_ptrs`, `proj_tpos_enc_in_obj_ptrs`, `use_signed_tpos_enc_to_obj_ptrs: true`(첫 릴리스 설정은 `add_tpos_enc_to_obj_ptrs: false`). 포인터는 조건 프레임 전부 + 직전 최대 15개(`max_obj_ptrs_in_encoder: 16`) | 객체 포인터에 시간 거리 정보가 들어감. 논문 표는 "improved version" 값이라 이 변경이 반영된 쪽일 수 있음 |
| D4 | 메모리 인코더는 "출력 마스크를 다운샘플" 한다고만 서술(§4) | 마스크 로짓에 sigmoid 후 x20 - 10으로 스케일(`sigmoid_scale_for_mem_enc: 20`, `sigmoid_bias_for_mem_enc: -10`). 클릭으로 얻은 프레임은 이진화해 메모리에 넣음(`binarize_mask_from_pts_for_mem_enc=true`, `build_sam.py` 127줄) | 재구현에 필요한 값이 논문에 없음 |
| D5 | 후처리 언급 없음 | 영상 예측기 생성 시 기본 `apply_postprocessing=True`로 안정성 기반 동적 다중 마스크(`dynamic_multimask_stability_delta 0.05`, `thresh 0.98`, `build_sam.py` 85, 123줄)와 `fill_hole_area=8`(작은 구멍 메움, 129줄) | 평가에서 이 후처리가 켜졌는지는 논문에 없음. 켜는 것이 공개 기본값 |
| D6 | 이미지 인코더는 프레임마다 한 번 돌고 결과를 재사용(§4: "run once for the entire interaction") | 프레임 특징 캐시는 **가장 최근 한 프레임**만 유지(`sam2_video_predictor.py` 707–717줄, 주석 "we can use an LRU cache for more frames in the future") | 같은 영상에서 새 프롬프트를 주고 다시 전파하거나 이전 프레임으로 돌아가면 인코더를 다시 돌림. 상호작용 지연 추정에 영향 |
| D7 | 스트리밍으로 프레임을 하나씩 소비(§4) | `init_state`가 영상 **전체**를 1024x1024 float32 텐서(`num_frames x 3 x 1024 x 1024`)로 미리 올림(`utils/misc.py` 267줄). `offload_video_to_cpu` 옵션으로 CPU에 둘 수 있음. 파일(JPEG 폴더, 동영상) 입력 | 카메라 스트림에 바로 쓰는 API가 아님. 1분 30 fps 영상은 입력 텐서만 21.1 GiB(`analysis/arch_cost_results.json`) |
| D8 | 메모리 뱅크는 FIFO로 최근 N 프레임만 유지(§4) | 어텐션은 직전 6프레임만 읽지만 `non_cond_frame_outputs`에 프레임별 메모리를 계속 저장하고 `reset_state`나 `clear_non_cond_mem_around_input`(기본 False) 외에 비우지 않음(`sam2_video_predictor.py` 137, 524줄) | 긴 영상에서 저장 메모리가 프레임 수에 선형. 공간 메모리 1프레임 1객체가 0.5 MiB(bfloat16)라 1분 30 fps에서 약 0.88 GiB(객체 1개). `offload_state_to_cpu` 옵션 있음 |
| D9 | 다중 객체는 객체별 독립 추론(§D.1) | 2024-12-11 이후 `SAM2VideoPredictor`가 객체별 독립(이미지 특징 공유), 이전 구현은 `sam2_video_predictor_legacy.py`에 보존(릴리스 노트). 이전 구현은 객체를 배치로 묶어, 한 프레임에서 일부 객체만 클릭하면 나머지 객체는 그 프레임에 없다고 가정함(릴리스 노트) | 논문 수치를 낸 구현이 어느 쪽인지 논문에 없음 |
| D10 | 학습 데이터에 Internal(62.9K 영상) 포함(§5.2) | 내부 데이터는 공개되지 않음. 공개 학습 설정은 MOSE 미세조정 예제(`sam2.1_hiera_b+_MOSE_finetune.yaml`) 하나뿐이고 lr 5e-6/3e-6, 40 epoch, 드롭 패스 0.1로 논문 표 12(사전학습 4e-4, 전체 학습 3e-4/6e-5, B+ 드롭 패스 0.2)와 다름 | 논문 본 학습(SA-1B 사전학습, SA-V + Internal + SA-1B 혼합, 16프레임 미세조정)은 공개 자료로 재현 불가. 미세조정 예제만 재현 가능 |
| D11 | 학습 증강에 모자이크 2x2(확률 10%) 포함(§D.2.2, 표 12) | 코드에 `random_mosaic_frame`(`training/dataset/transforms.py` 414줄)이 있으나 공개 MOSE 설정은 사용하지 않음(설정에 없음) | 정적 확인. 미세조정 예제에서는 꺼져 있음 |
| D12 | 인코더 위치 정보: "windowed absolute positional embedding"(§D.1) | `window_pos_embed_bkg_spatial_size`가 B+만 기본값 (14,14)이고 T, S, L은 (7,7)(설정). 윈도 크기(8, 4, 14, 7 / L은 8, 4, 16, 8)는 논문 표에 없음 | 파라미터 수와 FLOPs 재계산에는 코드 값이 필요(`03` §1, §2) |
| D13 | 마스크 입력 프롬프트 | `use_mask_input_as_output_without_sam: true`: 마스크 프롬프트 프레임은 디코더를 거치지 않고 입력 마스크를 그대로 출력(`sam2_base.py` 751줄) | GT 마스크 프롬프트(표 4, 6)에서 첫 프레임은 GT와 같아서, 첫 프레임을 평가에서 빼는 규약(M11)과 맞물림 |
| D14 | 스트리밍 메모리의 FPS(§7: B+ 43.8, L 30.2) | README FPS B+ 64.8/64.1, L 39.7/39.5(torch 2.5.1, 전체 컴파일은 `vos_optimized=True`, 기본 False). 논문과 README가 다른 조건 | `03` §2.3 |
| D15 | 이미지 FPS 표 15(B+ 130.1, L 61.4) | 이 수를 내는 스크립트는 저장소에 없음(`sam2/benchmark.py`는 영상 FPS를 재는 스크립트, 이미지 배치 10 측정 없음) | 속도 비교(6배)는 코드로 재현 불가 |

## 3. 주장 검증 (C)

| 번호 | 주장 | 판정 | 근거 |
|---|---|---|---|
| C1 | "SAM보다 6배 빠르고 더 정확"(초록, §6.3) | **부분 일치.** 속도비 130.1 / 21.7 = 6.00은 표 5와 맞음. 정확도는 SA-1B 학습 B+의 SA-23 +0.8, 이미지 도메인 +0.0, 신규 영상 14개 -2.5 | `03` §4 |
| C2 | "영상 분할에서 3배 적은 상호작용"(초록) | 그림 5 판독으로 오프라인 약 4배, 온라인 약 5배(기준선이 8프레임까지 포화한다는 가정의 하한). 판독값은 ±0.5 | `03` §6.2 |
| C3 | "DAVIS, MOSE, LVOS, YTVOS 등에서 최고 성능"(§7, 표 6) | MOSE, LVOS, SA-V는 큰 차이. **DAVIS 2017 val(+2.1, 30영상)은 구별 불가**, YTVOS(+1.1)는 가정에 따라 갈림 | `03` §5.2 |
| C4 | SA-V 규모 50.9K 영상, 642.6K masklet, "53배 더 큰" | 산술 일치(53.2배). 공개 train과 val·test를 더하면 일치. 프레임 열은 6 fps 주석 프레임 | `03` §3 |
| C5 | 데이터 엔진이 "8.4배 빠르고 품질은 비슷" | 시간 비 8.40 일치. 품질(정렬 89.1 대 86.4)은 표본이 169영상·452 masklet이고 구별되지 않음(z 0.8~1.2) | `03` §3 |
| C6 | 객체 포인터가 필요(§A.2.3), GRU 재귀 메모리는 불필요 | 표 11(행 1 둘 다 없음, 행 2 GRU, 행 3 객체 포인터): 포인터는 SA-V val +3.8, LVOSv2 +4.6, 9개 제로샷 -0.2. GRU는 +0.8, +1.9, -0.4. 포인터 쪽이 LVOSv2·SA-V val에서 크다. 단일 실행, 시드 없음, 3클릭 J&F | 표 11 값 |
| C7 | 모든 모델 크기에서 실시간(§7, §D.3) | B+ 43.8, L 30.2 FPS는 A100 한 장, 배치 1, 단일 객체, torch.compile 인코더(§D.3). 프레임 지연 분포나 다중 객체 FPS는 논문에 없음. 우리 근사식으로는 객체 3개에서 프레임당 비용이 B+ 1.98배(`03` §2.2) | 로봇 실시간은 
| C8 | 공평성: "성별·나이 차이가 최소"(§E.1.1) | 3클릭·마스크에서는 맞음(1.0, 0.7점). **1클릭은 6.8점**이고 논문은 모호성으로 설명. 클립 수가 없어 검정 불가 | `03` §7 |
| C9 | 데이터 양에 따른 정확도 멱법칙(그림 6) | 로그 축 직선 판독. 시드·오차 막대 없음. 수치 표가 없어 재적합하지 않았음 | 미재계산 |

## 4. 학회 확인

- **ICLR 2025 구두.** `https://iclr.cc/static/virtual/data/iclr-2025-orals-posters.json`(2026-12-04에 받음, `.scratch/`)에서 제목 "SAM 2: Segment Anything in Images and Videos"를 확인했습니다. `decision: "Accept (Oral)"`, 구두 세션 "Oral Session 3F"(2025-04-24 20:06–20:18 PDT, Peridot 204-205, 구두 이벤트 id 31878), 포스터 세션 "Poster Session 4"(Hall 3 + Hall 2B, #77). 공식 구두 페이지 `https://iclr.cc/virtual/2025/oral/31878`의 제목도 같습니다. OpenReview 포럼 `Ha6RTeWMd0`.
- **상:** `iclr.cc/virtual/2025/awards_detail`을 받았으나 정적 HTML에 수상 목록이 실려 있지 않아(스크립트로 채우는 페이지) 이 논문의 수상 여부를 확인하지 못했습니다. 상은 쓰지 않습니다.
- 분석한 본문은 arXiv v2(2024-10-28)이고 ICLR 게재본과의 본문 차이는 비교하지 않았습니다. 웹 검색 0회.

## 5. 하지 않은 것

공식 코드 실행, 체크포인트와 SA-V 데이터셋 다운로드, 모델 추론, 첫 릴리스와 2.1 설정 외 코드(데모 프런트엔드, `training/` 전부)의 줄 단위 대조. 논문 본문과 공개 체크포인트가 같은 것인지는 확인하지 못했습니다.
