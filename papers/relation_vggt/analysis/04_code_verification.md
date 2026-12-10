# 04. 공식 코드 대조와 주장 검증

작성일 2026-12-10. 공식 저장소 `github.com/minsu1206/RelationVGGT`(커밋 `1e0cdd0`, 2026-12-09, 얕은 clone 1.7 MB)를 **정적으로만** 읽었습니다. 설치, 실행, 가중치 다운로드는 하지 않았습니다. 줄 번호는 이 커밋의 것이고 파일은 `relation_decoder.py` = `src/panst3r/model/relation_decoder.py` 처럼 줄여 씁니다.

## 1. 공개 범위

| 항목 | 상태 |
|---|---|
| 추론·평가 코드(`eval_benchmark.py`), 학습 코드(`train.py`), 설정(`configs/`) | 공개(2026-12) |
| 체크포인트 2개(디코더 가중치만, 각 208 MB) | 공개. 동결 백본 4개(Pi3X, DINOv2-L, SigLIP, Jina v3)는 HF에서 받음 |
| 벤치마크 주석(질의, 마스크) | 공개(HF), 이미지는 원 데이터셋에서 직접 복원하는 스크립트 `tools/prepare_benchmark.py` |
| **학습 데이터와 자동 주석 생성 코드** | **미공개**. `docs/DATA.md` "The generated data is too large to host", 생성 코드는 `TODO(before publishing)`. README 릴리스 계획 마지막 항목 미체크 |
| 라이선스 | PanSt3R 비상업 라이선스. 상업 사용 불가 |

논문 체크리스트 4번은 "We will provide open-source codes", 5번은 "We will provide it later"였습니다. 코드와 체크포인트는 지켜졌으나 **논문의 세 번째 기여(자동 주석 파이프라인)는 코드로 재현할 수 없습니다.**

## 2. 일치한 부분 (K)

| 번호 | 논문 | 코드 | 일치 |
|---|---|---|---|
| K1 | 관계 transformer는 ViT-S 구성(4절) | `relationvggt.yaml`: `hidden_dim 384`, `dec_layers 12`, `num_heads 6`, `ff_dim 1536`. 12 블록 파라미터 21.23M = ViT-S 12층 | 일치 |
| K2 | 교차 어텐션과 전역 자기 어텐션 교대(식 8) | `attn_mode: ca-sa`: 짝수 블록 전역 교차 어텐션(질의 B×N·P, 문맥 기준 시점 P), 홀수 블록 전역 자기 어텐션(`relation_decoder.py:975-1015`). 6+6 블록 | 일치(세부는 D6) |
| K3 | 다중 질의 시그모이드 focal + Dice, α=0.75, γ=1.5(식 10, 부록 B) | `loss_funcs: [multi-sigmoid-focal, multi-dice]`, `focal_alpha 0.75`, `focal_gamma 1.5` | 일치(가중치는 D7) |
| K4 | sigmoid(r·e), 고정 τ=0.3, 음성 프롬프트 정규화 없음(식 11–13) | `eval_benchmark.py` 기본 `--mode prob`: `sigmoid(sim)`, `--threshold 0.3`. 음성 정규화 모드(`norm`, 음성 "next to", "and", "none", 온도 10)는 코드에 있지만 기본이 아님 | 일치 |
| K5 | 학습 설정(4절): 200 에폭, 장치당 배치 7, 4 GPU, AdamW, lr 1e-4, 코사인 감쇠 | `epochs 200`, `batch_size 7`, `AdamW(lr 1e-4, betas (0.9, 0.95))`, `scheduler: CosineLR`, `train.py:508` | 일치(세부는 D7) |
| K6 | 텍스트 질의 인코더 Jina Embeddings v3 | `eval_benchmark.py:98-123`, 학습 데이터셋 `scannetpp_rel_mv.py:229`. 평가는 리비전 고정 | 일치(표기 D5) |
| K7 | 절제 표 3의 7개 변형 | `configs/ablation/`의 `pointmap_embed`, `no_dino`(= Pi3만), `no_vggt`(= DINOv2만), `attn_ca`, `attn_alternating`, `hard_select`, `no_postprocess`. 모두 `sa_kv_mode: current`(논문 동작) | 일치 |
| K8 | 벤치마크 119 질의, 31/48/40, 28종 술어(4절) | HF 주석: 질의 119, 대상 시점 833 = 119×7, LERF 31·Replica 48·ScanNet++ 40. 술어 문자열은 33종(`03` §1) | 일치(술어 수는 어형 변이 때문에 33 대 28) |
| K9 | 학습 파라미터 규모 | 구조에서 센 추정 53.3M, 체크포인트 파일 208,177,067 B ÷ 4 = 52.04M(2.4% 이내), README "52M" | 일치(`03` §6) |
| K10 | 논문 모델의 점수 | README의 `paper` 행 = 표 1의 Ours(0.446/0.640, 0.254/0.332, 0.445/0.675, 평균 0.382/0.549) | 일치 |

## 3. 차이 (D)

**D1. "Pi3 인코더 토큰"은 Pi3X 줄기 전체이고, DINOv2가 두 번 통과합니다.** 논문 3.2절은 "Pi3 인코더 토큰(task-specific head 이전)"이라고 씁니다. 코드의 `Pi3XEncoder.forward_before_head`(`pi3_utils.py:26-43`)는 DINOv2-L reg 인코더 → `self.model.decode`(`pi3x.py`: 36 블록, d=1024, 16 헤드)를 모두 거친 **마지막 은닉 상태**를 토큰으로 냅니다. 입력 믹서 입력 차원 3072 = Pi3X 토큰 2048 + DINOv2-L 1024(config 주석). 그리고 `rfvggt.py:88,165`가 **별도의 DINOv2-L reg를 `pretrained=True`로 한 번 더** 만들어 쓰므로(config의 `dino_encoder`는 `train.py:403`에서 "NO USED; Generated in the class"), 순전파마다 DINOv2-L이 두 번 돕니다. 논문 [9]의 π³ 대신 HF `yyfz233/Pi3X`(다중 모달 모듈을 제거해서 씀)를 쓰는데 논문은 "Pi3"라고만 적습니다. 영향: 동결 줄기가 학습 파라미터의 약 15배이고 순전파의 88%를 차지합니다(`03` §6, 20.4 TFLOP 대 디코더 쪽 2.8 TFLOP). 추론 효율 표 9의 해석에 필요한 정보입니다(C8).

**D2. 해상도가 다릅니다.** 논문 4절은 "dense relation predictions at 512 × 388"이라고 쓰나 `test_options.resolution: [[518, 336]]`(W×H), 학습도 같습니다(`eval_benchmark.py:41-43`). 512, 388은 14로 나누어떨어지지 않으므로(36.6 × 27.7 패치) 논문 값은 패치 격자에 맞지 않습니다. 평가는 이미지를 이 해상도로 보간한 뒤 원 해상도로 되돌려 채점합니다.

**D3. 시점 수가 서술되지 않았고 학습·평가가 다릅니다.** 학습: `n_src 1 + n_tgt 4`, `_num_views 6`(최대 6, 최소 2). 평가: `eval_benchmark.py`의 `evaluate_sample`에서 `N = target.shape[0] + 1`(주석 "N = 8 # 1 subject + 7 targets")로 질의당 **8장을 한 번에** 넣습니다. 논문은 학습 시점 수도, 평가의 7개 대상 시점도 적지 않습니다. 학습 때보다 더 많은 시점으로 평가하므로 시점 수에 대한 일반화가 결과에 섞입니다.

**D4. mAcc 정의가 서술과 다릅니다.** 논문 4절과 프로젝트 페이지: "mAcc is the fraction of queries with IoU above 0.25". 코드 `_compute_macc`(`eval_benchmark.py:164-175`)는 **시점 단위** IoU가 0.25를 **초과(>)**하는 비율을 질의별로 구한 뒤 질의 평균을 냅니다. 질의당 7시점이면 시점 단위 성공률과 같습니다. mIoU도 시점 IoU의 질의 평균입니다(IoU가 정의되지 않는 시점 `union = 0`은 제외, 이 벤치마크에는 정답이 빈 시점이 0개). 영향: 보고된 mAcc 값이 "질의 성공률"이 아니라 "시점 성공률"임. 시점 단위 해석에서만 표 1의 Ours 값이 격자에 맞습니다(`03` §2.4). README는 IoU 0.5 기준도 계산합니다(논문 모델 평균 0.379).

**D5. 텍스트 인코더 표기.** 그림 1의 "BERT"와 4절의 Jina Embeddings v3는 서로 다른 모델명입니다. 코드는 술어를 Jina v3로 임베딩합니다(`scannetpp_rel_mv.py`의 변수 이름이 `bert_model`). 한편 `RelationDecoder`는 `text_encoder: siglip`로 SigLIP 텍스트 인코더도 만들고(`relation_decoder.py:62`, README의 다운로드 목록에 `google/siglip-base-patch16-224`), `label_mode: semantic`, `close_vocab: true`입니다. SigLIP 경로가 평가 점수에 쓰이는지는 정적 읽기로 확정하지 못했습니다(PanSt3R 유산일 가능성).

**D6. 자기 어텐션의 키 마스크: 논문 모델은 기준 시점의 주체 마스크를 모든 시점에 복제합니다.** 논문 식 8과 본문은 "자기 어텐션이 모든 시점의 대상 패치끼리 정보를 주고받는다"고 서술합니다. 코드 `ca-sa` 홀수 블록(`relation_decoder.py:988-1015`)은 키 마스크를 두 방식으로 만듭니다.

- `sa_kv_mode: current`(논문 모델): `km_g = key_masks.repeat(1, N)` — 기준 시점의 주체 마스크를 **모든 시점 슬롯에 그대로 복제**해 키를 제한합니다. 즉 대상 시점 u 위치의 키는 "기준 시점에서 주체가 차지한 격자 좌표"에 있을 때만 어텐션됩니다. 코드 주석은 이를 "the current behavior that replicates the reference-view subject mask onto every view (view0 subject coords propagated to view1~N)"이라고 부르며 고쳐야 할 동작으로 적습니다.
- `sa_kv_mode: open`(공개 기본): 기준 시점만 주체 키로 제한하고 나머지 시점은 모두 열어 둡니다.

README는 공개 체크포인트가 `open`으로 학습되었고 `current`가 "논문에서 쓴 동작"이라고 밝힙니다. 영향: (1) 논문 서술(식 8)은 두 동작 어느 것과도 정확히 같지 않습니다(키 제한 자체가 서술에 없음). (2) 논문 모델의 자기 어텐션은 좌표 기반 키 제한이라 의미적이지 않은 귀납 편향을 갖습니다. (3) **공개 체크포인트의 수치(평균 mIoU 0.391)는 논문 구조의 재현이 아니라 수정된 구조의 결과**입니다. 절제 구성은 모두 `current`를 유지합니다(`configs/ablation/*` 주석). 식 6은 비주체 패치를 0으로 곱한다고 하나 코드는 키 마스크로 게이팅합니다(곱셈과 키 제거는 소프트맥스 후에 다릅니다).

**D7. 학습 세부 중 논문에 없는 것.**

| 항목 | 코드 값 | 논문 |
|---|---|---|
| 손실 가중 | focal 20(`mask_weight`), Dice 1(`m_dice_weight`) | 식 10의 w_focal, w_dice 값 없음 |
| 옵티마이저 | AdamW betas (0.9, 0.95), weight decay 0.05, 5 에폭 선형 warmup, min lr 1e-6, grad clip 1.0, bf16 | AdamW, lr 1e-4, 코사인 |
| 드문 술어 처리 | `rare_predicate_filter: True`: 빈도 ≤ 5인 술어를 Jina 임베딩 최근접 흔한 술어로 **치환**(`scannetpp_rel_mv.py:491-517`) | 서술 없음 |
| 술어 재표집 | `sampling_temperature: 7`(학습), 10(평가 분할): 샘플 가중치 = (가장 드문 술어 빈도)^(−1/T) | 서술 없음 |
| 관계 주석 파일 | `parsed_edges_postprocessed_v3_augment_fill_gpt5.2_r4.json`: 이름에 "augment_fill" | 3.5절의 4단계(필터, LLM 재표현)에 "fill" 단계가 없음 |

영향: 표 5의 "드문 표현" 강건성(훈련 어간 빈도 ≤ 20)과 롱테일 술어 처리는 이 치환·재표집과 얽혀 있으므로 논문 서술만으로는 해석이 안 됩니다.

**D8. 절제 "alternating attention [VGGT]"의 구현.** `attn_alternating.yaml`은 `attn_mode: alternating-reorder`: 전 블록이 자기 어텐션(홀수는 프레임별, 짝수는 전역)이고 **교차 어텐션이 없습니다**. 코드 주석 "context/reference is NOT used by the SA blocks". 주체 정보는 키 마스크(`current`: 기준 시점 주체 마스크를 모든 시점에 복제)로만 들어갑니다. 표 3의 이 행은 "VGGT의 교대 어텐션"이라기보다 "교차 어텐션 없이 마스크 게이팅으로만 주체를 주는 변형"이고, 비교 대상인 본 모델과 조건 주입 경로 자체가 다릅니다. 같은 이유로 `attn_ca`(교차 어텐션만)와 비교해도 자기 어텐션 유무만이 아니라 다른 요인이 섞여 있습니다.

**D9. 학습·평가 장면 분리의 서술.** 학습은 `train_ids.txt`/`test_ids.txt`로 ScanNet++를 장면 단위로 나누고(`scannetpp_rel_mv.py:109-407`), `DATA.md`의 벤치마크 ScanNet++ 장면 8개(`25f3b7a318` 외)가 학습 분할에서 제외되는지는 논문과 문서 어디에도 명시가 없습니다. 학습 데이터가 공개되지 않아 정적으로 확인 불가입니다. Replica와 LERF는 학습에 쓰지 않으므로(4절 "900 ScanNet++ scenes") 영향이 없습니다.

**D10. 논문에 없는 평가 변형과 절제 흔적.**
- `custom_testset.py`는 LERF의 `easy`와 `hard`(`__main__` 디버그 코드와 그 결과 주석에 둘 다 31 질의로 적혀 있음), `eval_benchmark.py`는 주석 처리된 "ScanNet++ Bench Long traj."(`scannetpp_long_distance`)를 가집니다. 논문과 공개 주석은 `lerf_rel_easy`만 다룹니다. `hard` 변형과 장거리 궤적 세트는 보고되지 않았습니다.
- README는 `no_llm_rephrase.yaml`(w/o LLM rephrasing)과 `mvggt.yaml`(MVGGT식 디코더, `ce+dice` 손실)을 "ablations in the paper"로 표에 올리지만 arXiv v2의 표 3에는 "w/o geometric edge filtering"만 있고 두 항목은 없습니다(카메라 레디 판에서 빠졌는지 알 수 없음).

**소소한 점.** 주석 메타의 LERF `ramen/pair_3`의 `scene` 필드가 `"below"`(`pair_id` 4). 평가 코드는 디렉터리 이름을 쓰므로 점수 영향 없음. `eval_benchmark.py`에는 디버그 출력(`print(imgs.shape)`)과 주석 처리된 코드가 남아 있음.

## 4. 주장 검증 (C)

| 번호 | 주장(위치) | 검증 | 판정 |
|---|---|---|---|
| C1 | 평균 mIoU 0.382/mAcc 0.549로 최강 기준선 RelationField 0.303/0.480을 크게 능가(4.1절, 표 1) | 평균은 데이터셋 3개 단순 평균과 일치. 질의 가중이면 0.396/0.572 대 0.307/0.488. ScanNet++(+0.138)와 Replica(+0.120)의 mIoU 우세는 SD 0.27, 장면 상관 ≤ 0.1에서 유의, 상관 0.3이면 경계. **LERF에서는 −0.022로 구분 불가**(3개 장면). Replica mAcc 우세는 표본 오차 안일 수 있음(`03` §3) | 부분 지지 |
| C2 | 대상 범주 없이 이긴다(4.1절) | RelationField가 정답 범주를 받는다는 점은 본 방법에 불리하므로 맞음. 그러나 Ours만 ScanNet++ 관계 주석으로 학습했고 평가의 ScanNet++ 열이 같은 데이터셋이라 "방법의 이득"과 "데이터의 이득"이 분리되지 않음. 도메인 밖인 LERF에서는 이득 없음 | 부분 지지 |
| C3 | 비디오 모델은 기준선이 넓어질수록 떨어지고 본 방법은 안정적(표 2) | 표 2 가중 mIoU: Ours 0.3956 대 UniPixel 0.3687, z 약 1.1로 구분 불가. 작은 기준선에서는 UniPixel이 앞섬. small → large 하락: Ours −0.051, UniPixel −0.069. 표 2의 Ours mAcc 가중 평균(0.588)이 표 1의 같은 모델 값(0.572)과 맞지 않음 | 약함 |
| C4 | 입력 특징, 어텐션 설계, 다중 질의 focal, 기하 필터가 모두 기여(표 3) | 7개 변형 모두 감소(7/7)이나 최대 −0.075가 40 질의 한 번 학습의 유의 경계(0.084–0.124) 아래. 시드·에폭 변동(0.005–0.014)과 같은 크기의 변화도 포함. D8처럼 변형 구현이 단일 요인이 아님 | 약함(방향만) |
| C5 | 정밀한 주체 경계가 필요 없다(표 4) | SAM2 클릭 0.383, 상자 0.382로 GT 0.382와 같음(경계 IoU 0.87–0.92에서도). 자동 주체(Qwen3-VL+SAM2 −0.025, GroundingDINO+SAM2 −0.060)는 열세, 저자는 같은 범주 다수 인스턴스(58%)를 원인으로 봄 | 지지(수동 프롬프트 범위) |
| C6 | 술어 문자열에 얽매이지 않는다(표 5) | Δ −0.006에서 −0.031, CI 없음, 동의어 구성은 서술만. 드문 술어는 학습 때 치환·재표집됨(D7) | 부분 지지 |
| C7 | 질의 텍스트에 반응한다(표 12) | 비호환 가족 −0.158 [−0.207, −0.111](0 제외), 대상 변경 −0.276. 원 대상 마스크를 정답으로 둔 통제라 "민감도"만 증명 | 지지 |
| C8 | 26 ms 대 288 s로 압도적으로 빠름(표 9) | 공개 설정(8시점, 줄기 포함)의 FLOPs 하한이 L40S에서 64 ms로 26 ms를 넘음. 줄기를 제외한 값(디코더 쪽)이거나 시점 수가 적을 때만 성립. 장면별 최적화 대비 수 자릿수 차이는 유지 | 조건부(줄기 제외 시) |
| C9 | 자동 주석 파이프라인이 정밀한 감독을 만든다(부록 A.2) | 표 6–8의 모든 값이 표 7에서 재계산 일치. 그러나 정밀도 67.2% [60.3, 73.5]는 학습 라벨의 약 3분의 1이 틀림. 감사 장면 25개의 군집 효과가 큼(설계 효과 3.6–10.8). 파이프라인 코드 미공개 | 수치 지지, 재현 불가 |
| C10 | 3D "공간 관계" 분할이라는 새 과제(1·3.1절) | 벤치마크 질의의 22%(26/119)가 유사·부분-전체 관계이고 10건은 주체와 대상 범주 이름이 같음(`03` §1) | 부분 지지 |
| C11 | 표 1과 표 11, 표 2의 일관성 | RelationField의 ScanNet++ 값이 표 1(0.307/0.491)과 표 11 결합(0.305/0.486)에서 반올림 범위를 벗어남. 표 2 Ours medium mAcc 0.640이 표 1 Replica 값과 같은 숫자이며 표 1과의 mAcc 가중 합이 0.016 어긋남 | 오기 가능성 있음 |

## 5. 정리

가장 확실한 것: 평균 mIoU 우세(ScanNet++, Replica), 질의 텍스트 반응(표 12), 수동 프롬프트 주체 마스크 강건성. 약한 것: 표 3 절제의 개별 기여, 비디오 모델 대비 "안정적", 표 2의 mAcc. 확인이 필요한 것: D6(논문 모델의 자기 어텐션 마스크), D1·C8(26 ms의 범위), 표 11과 표 1의 RelationField 값. 코드가 공개되어 있어 워크스테이션에서 `sa_kv_mode`, 시점 수, 텍스트 경로를 시험할 수 있으나 이 맥에서는 하지 않았습니다.
