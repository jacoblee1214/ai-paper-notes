# 04. 논문 ↔ 공식 코드 대조, 라이선스, 학회, 주장 검증

작성일 2026-12-04. 공식 코드 `naver/dust3r` 커밋 `4c24a6ebf04809f2cfe59915e51779c8984aaa40`(2025-07-01 커밋, 2.0 MB)을 `repo/`(gitignore)에 `--depth 1`로 받아 **정적으로만 읽었습니다**(실행·import 없음, 체크포인트·데이터셋 받지 않음). 서브모듈 `croco`는 저장소에 비어 있어 `naver/croco` HEAD(`5d4dbc9`, 서브모듈 고정 커밋 `d7de070`과 다름)를 임시 폴더에 따로 받아 블록 구조만 읽었습니다(gitignore).

## 1. 일치하는 것 (M)

| 번호 | 논문 | 코드 | 판정 |
|---|---|---|---|
| M1 | ViT-L 인코더, ViT-B 디코더, 패치 16(§3.1, §4, 부록 F) | 학습 명령의 모델 인자: `enc_embed_dim=1024, enc_depth=24, enc_num_heads=16, dec_embed_dim=768, dec_depth=12, dec_num_heads=12`, `pos_embed='RoPE100'`(위치 인코딩은 논문 본문에 명시 없음) | 일치 |
| M2 | 두 가지가 디코더 블록마다 서로의 이전 층 토큰을 교차 어텐션(§3.1) | `AsymmetricCroCo3DStereo._decoder`: `blk1(f1, f2)`, `blk2(f2, f1)`을 같은 이전 층 출력 `final_output[-1]`로 계산. 블록은 self → cross → MLP(`croco` `DecoderBlock`, MLP 비율 4) | 일치 |
| M3 | 두 번째 점 지도 X^{2,1}를 첫 카메라 좌표계로 회귀 | `res2['pts3d_in_other_view'] = res2.pop('pts3d')`("view2의 점을 view1 좌표계로 예측"). 학습 정답은 `Regr3D.get_all_pts3d`가 `inv(gt1['camera_pose'])`로 두 뷰를 첫 카메라 좌표계로 변환 | 일치 |
| M4 | 식 3 정규화: 두 점 지도의 모든 유효 점의 평균 거리, 예측과 정답 각자 | `normalize_pointcloud(..., 'avg_dis', valid1, valid2)`: 두 뷰를 이어 붙이고 `all_dis.sum / (nnz1 + nnz2)`. 예측과 정답에 따로 적용(`gt_scale=False`) | 일치. `avg` 모드는 정규화 인자에 detach가 없음(기울기 통과, 중앙값 모드만 detach). 손실이 0차 동차라 기울기는 어차피 크기 방향 성분이 0 |
| M5 | 식 2: 유클리드 거리 | `L21Loss.distance = torch.norm(a - b, dim=-1)` | 일치 |
| M6 | 식 4: C ℓ − α log C, C = 1 + exp(C̃) | `ConfLoss`: `loss * conf − alpha * log(conf)`, 헤드의 `conf_mode=('exp', 1, inf)` = `1 + exp(x)`. 뷰별 화소 평균 후 두 뷰 합 | 일치 |
| M7 | 학습 쌍을 뒤집은 쌍도 함께 학습(부록 F.1) | `training.py`의 `symmetrize_batch=True` | 일치 |
| M8 | 쌍당 점 지도 + 신뢰도 헤드, 선형 또는 DPT(§3, 표 7) | `heads/linear_head.py`, `heads/dpt_head.py`, 출력 4채널(3 + 신뢰도) | 일치 |
| M9 | 수치 대조: 파라미터 | 닫힌 식 532,343,040(선형 헤드)이 체크포인트 크기/4와 −0.013%(`03` §3) | 일치 |

## 2. 논문과 다른 것 (D)

| 번호 | 논문 | 코드 | 영향 |
|---|---|---|---|
| D1 | α는 "하이퍼파라미터"(값 없음, 식 4) | 모든 학습 명령에서 `ConfLoss(Regr3D(L21, norm_mode='avg_dis'), alpha=0.2)` | 논문만으로는 손실을 재현할 수 없음. α = 0.2이면 최적 신뢰도 C\* = 0.2/ℓ(`03` §1.2) |
| D2 | 식 4의 신뢰도만 서술 | 점 좌표에 반경 변환: `depth_mode=('exp', -inf, inf)`로 `xyz / ‖xyz‖ · (exp(‖xyz‖) − 1)`(`heads/postprocess.py`) | 헤드의 반지름이 지수 변환(양수). 논문에 없는 출력 파라미터화 |
| D3 | 표 7: 224 단계 50 epoch, 쌍 700k/epoch. 데이터 8개에 Waymo 포함(표 8) | README의 224 선형 학습 명령: 8개 데이터셋 × 100,000 = 800k/epoch, `epochs=100`, 8번째 데이터셋이 `InternalUnreleasedDataset`이고 Waymo는 목록에 없음. 512 단계는 80k/epoch(논문 70k), epoch 100(일치). DPT 단계 epoch 90(일치) | 224 단계에서 본 쌍이 80 M 대 35 M(2.29배). 논문의 학습 설정과 공개 명령이 다름. README가 "쌍 목록이 학습에 쓴 것과 엄밀히 같지 않다"고 명시 |
| D4 | 식 5의 χⁿ는 이미지별 **자유 점 지도**. 카메라 복원은 "단순 확장"(§3.4) | 코드에는 자유 점 지도 형태가 없음. `PointCloudOptimizer`와 `ModularPointCloudOptimizer` 모두 이미지별 **log 깊이(HW) + 자세(쿼터니언+이동) + 초점거리(log, 주점 고정 기본)**로 점을 만듦(`optimizer.py`, `depth_to_pts3d`). 2장 전용 `PairViewer` | 논문 식 5의 일반형이 아니라 카메라 형태만 구현. 자유 점 지도의 결과는 공개 코드로 재현 불가 |
| D5 | 식 5 가중치 C, 제약 Π σ_e = 1, 쌍 간 합 | `conf='log'` 기본: 가중치 **log C**(`get_conf_trf`). 제약: σ_e 로그의 평균을 log 0.5로 맞춤(`base_scale = 0.5`, `get_pw_norm_scale_factor`). 손실을 `.sum() / total_area`로 정규화. 쌍별 `pw_adaptors`(xy/z 미세 스케일)는 기본 꺼짐 | 가중치 형태가 다름(`03` §1.3). 곱 = 0.5^E이고 논문은 1. 전역 크기 하나를 고정한다는 점은 같음 |
| D6 | "표준 경사하강, 수백 스텝" | `global_alignment_loop`: Adam(lr = 0.01, β = (0.9, 0.9)), 기본 300스텝(README), 스케줄 코사인(README 예시)과 **선형(Gradio 데모 기본)**. 초기화: `init='mst'`로 신뢰도 점수 최대 신장 트리를 만들고 쌍별 정합·PnP(10회)로 자세·초점거리·깊이를 초기화(`init_im_poses.py`) | 논문에 없는 초기화(MST + PnP)와 하이퍼파라미터. 수렴이 초기화에 의존할 수 있으나 검증 없음 |
| D7 | 연결 그래프: 이미지 검색을 쓰거나 모든 쌍을 F에 넣어 평균 신뢰도로 겹침을 재 낮은 쌍을 거름(§3.4) | `make_pairs(scene_graph=...)`: `complete`(기본), `swin-k`, `logwin-k`, `oneref-i`, `symmetrize=True`로 **두 순서 모두** 넣음(쌍 N(N−1)). 신뢰도로 쌍을 거르는 필터는 없고 `prefilter`는 프레임 번호 거리(`seq`, `cyc`)만. 신뢰도는 MST 간선 점수와 손실 가중치로 쓰임 | 순서 있는 쌍 수가 논문 서술보다 2배일 수 있음(`03` §4). 신뢰도 쌍 필터는 구현되지 않음 |
| D8 | 시험 시 "512 px로 비율 유지 재조정"(§4) | `load_images`: 긴 변 512로 리사이즈 후 **16의 배수로 중앙 잘라냄**(가로·세로 최대 15 px 손실). 정사각이면 4:3으로 잘라 냄(`square_ok=False`). 224 모델은 **짧은 변 224로 맞춘 뒤 중앙 정사각 자르기**(넓은 이미지의 양옆을 버림) | 표 1–3의 224 열은 입력 시야가 잘림. 표 평가 코드가 공개되지 않아 논문이 같은 처리를 했는지 확인 불가 |
| D9 | 표 1–4(다시점 자세, 깊이, DTU) 평가 | 공개 평가 코드는 **시각 위치 추정(`visloc.py`, `dust3r_visloc/`)뿐**: 7Scenes, Cambridge(표 1), Aachen, InLoc. 코드 전체에서 mAA, RRA, RTA, AbsRel, Chamfer 계산이 없음 | 표 2, 3, 4와 단안 깊이는 독립 재현 불가 |
| D10 | 신뢰도 문턱 설명 없음 | `visloc.py` 기본 `confidence_threshold = 3.0`, 데모 `min_conf_thr = 3` | 이 문턱의 의미는 이상화에서 평균 장면 거리의 6.7% 이하(`03` §1.2) |
| D11 | 학습 데이터 8개 | 코드의 데이터셋 클래스에 `WildRGBD`가 있고(논문 목록에 없음) README의 데이터셋 목록에 WildRGB-D가 추가됨 | 공개 체크포인트의 학습 혼합이 논문의 8개와 같은지 확인 불가 |

## 3. 라이선스

- **논문(arXiv v3):** arXiv 비독점 배포 라이선스(`https://arxiv.org/licenses/nonexclusive-distrib/1.0/`, abs 페이지, 2026-12-04). **CC BY가 아닙니다.** PDF 텍스트에서 회사 저작권(©) 고지는 찾지 못했습니다(저자 소속 Aalto University, Naver Labs Europe).
- **코드:** `LICENSE`가 **CC BY-NC-SA 4.0**("Naver Corporation, Copyright 2024-present"), 각 파일 머리말에 "non-commercial use only". `NOTICE`가 하위 구성요소로 `naver/croco`(CC BY-NC-SA 4.0)를 명시. GitHub는 NOASSERTION(맞춤 파일).
- **가중치:** README가 "체크포인트는 **CC BY-NC-SA 4.0**에 더해, 사용한 모든 공개 학습 데이터셋과 기본 체크포인트의 라이선스를 따르라"고 적었습니다. Hugging Face 모델 카드(`naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt`)에는 license 필드가 없습니다.
- **학습 데이터 라이선스(README 목록):** CO3Dv2 CC BY-NC 4.0, ARKitScenes CC BY-NC-SA 4.0, ScanNet++ 비상업·연구·교육, Waymo 비상업, BlendedMVS CC BY 4.0, Habitat-Sim·MegaDepth·StaticThings3D는 개별 확인 필요. **상업적 사용은 코드, 가중치, 학습 데이터 세 층에서 모두 막혀 있습니다.**
- **ShareAlike 전파:** 이 코드를 가져다 쓴 파생물은 같은 CC BY-NC-SA 조건을 따라야 합니다(BA-T의 공개 코드는 DUSt3R의 패치 임베딩, ViT 블록, 점 지도 헤드를 CC BY-NC-SA 4.0 파일 그대로 포함한다고 해당 분석이 기록함).
- 후속인 MASt3R도 GitHub가 NOASSERTION이고 DUSt3R와 같은 조건으로 알려져 있으나 LICENSE 본문은 읽지 않았습니다(`02` 표).

## 4. 학회와 자료

- **CVPR 2024 포스터.** CVF open access 목록(`https://openaccess.thecvf.com/CVPR2024?day=all`, 2026-12-04)에 같은 제목, 쪽 20697–20709, 공식 프로그램 JSON(`https://cvpr.thecvf.com/static/virtual/data/cvpr-2024-orals-posters.json`)에 `eventtype: Poster`, "Poster Session 5 & Exhibit Hall"(Arch 4A–E). 구두·상 정보는 확인하지 못해 적지 않습니다. 웹 검색 0회.
- GitHub(`gh api`, 2026-12-04): `naver/dust3r` 별 7,405, 포크 772, 열린 이슈 151, 생성 2024-02-21, 마지막 push 2025-09-24, 라이선스 NOASSERTION. `naver/mast3r` 별 3,190, 마지막 push 2025-06-30.
- 체크포인트(공식 다운로드 HEAD 요청): `..._512_dpt.pth` 2,285,005,731 바이트(≈ 2.3 GB), `..._512_linear.pth` 2,129,650,325, `..._224_linear.pth` 2,129,644,975. Hugging Face safetensors 571,171,208 파라미터. 받지 않았습니다.

## 5. 주장 검증 (C)

| 번호 | 주장 | 위치 | 검증 | 판정 |
|---|---|---|---|---|
| C1 | 두 갈래 CroCo 구조가 두 점 지도를 첫 카메라 좌표계로 회귀 | §3.1 | 코드 M1–M3 | 확인 |
| C2 | 정규화 3D 회귀 + 신뢰도 가중(식 2–4) | §3.2 | M4–M6, 숫자 검산(`03` §1) | 확인(α는 코드에서만 0.2) |
| C3 | 전역 정렬은 식 5이고 곱 제약으로 퇴화 방지 | §3.4 | 목적함수 1차 동차, 곱 제약이 크기 고정(`03` §2) | 식은 확인, **구현은 카메라 형태·log C 가중·MST 초기화**(D4–D6) |
| C4 | 같은 모델로 정합·자세·깊이·재구성 | §4 | 공개 코드는 시각 위치 추정만 평가 가능(D9) | 평가 부분 확인 불가 |
| C5 | 표 4 DTU 수치 | 표 4 | Overall 평균 13/13 일치(`03` §5.1) | 확인(값 자체는 재현 불가) |
| C6 | 표 3 다시점 깊이 평균, "GT 자세를 쓰는 방법까지 이긴다" | 표 3 | 평균 23/23 일치, 정렬 조건·ETH3D 의존(`03` §5.4) | 평균 확인, 비교 조건은 제한적 |
| C7 | 표 2 우 다시점 자세 최고 | 표 2 우, 표 5 | 수치 재확인, Re10K 학습 PoseDiffusion(~80) 대비 약 12 낮음(`03` §5.3) | 조건부 |
| C8 | 단안 깊이가 감독 기준선과 on-par | §4.3 | DDAD, KITTI, NYUD에서 두 감독 기준선보다 나쁨(`03` §5.2) | 약함 |
| C9 | 쌍당 약 40 ms(H100) | §3.4 | 쌍 MAC 0.74 T(512×384)이므로 유효 37 TFLOP/s와 모순 없음, 실측 아님 | 미검증 |
| C10 | 전역 정렬은 빠르고 수렴이 좋다 | §3.4 | 수치 없음. 저장량은 쌍 수에 선형(`03` §4.2) | 수치 부재 |

## 6. 재현 가능 범위

- **이 맥에서 한 것:** 표 재계산, 닫힌 식, 정적 코드 대조(수 초, 12 MB).
- **하지 않은 것:** 체크포인트 다운로드(2.3 GB), 모델 추론, 전역 정렬 실행, 데이터셋 내려받기. 후속 재현 제안으로 남깁니다.
