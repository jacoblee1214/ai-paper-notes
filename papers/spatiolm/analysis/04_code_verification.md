# 04. 논문 대 공식 코드 대조(D1–D12)와 주장 검증(C1–C10)

대상: `xiaomi-research/spatio-lm` 커밋 `9cdbee0`(2026-08-06, Apache-2.0, 6.9 MB, `repo/`에 얕은 clone), HF 설정 파일 5개(`config.json`만, 가중치 미수령). **정적으로 읽었고 아무것도 실행하지 않았습니다.** 논문 v1과 맞추어 봅니다. 신뢰도 표시: 확인(코드나 설정에서 직접), 추정(읽기에서 유도).

## 1. 코드가 하는 일 (구조 요약)

- `models/internvl/modeling_internvl3r_chat.py`: InternVL 채팅 모델에 SV 모듈 입력을 추가. `extract_feature`가 ViT 은닉 상태 `hidden_states[select_layer]`를 픽셀 셔플하고 `condition_proj`를 거쳐 `vision_embeds`로 넘깁니다(L121–149).
- `models/modules/qwen{2,3}.py`: LM의 `Qwen*V3RModel`이 `layer_ids`(공식 설정 [4,8,12,16,20,24])의 층 앞에서 SV 블록을 돌리고(`past_key_values`가 비었을 때만, 곧 사전 채우기에서만) 층 뒤에서 `hidden_states[visual_pos_masks] += out_zero_proj(...)`로 더합니다.
- `losses/`, `swift/trainers.py`: LM + 토큰 증류 + 깊이 + 광선 손실. `cli/sft.py`가 MS-SWIFT 위에 `sft3d`를 얹습니다.
- `slm_eval/`: LMMs-Eval 확장. 과제: vsibench, scanqa, sqa3d, da2k, spatiolm_depth(MD-S/MD-M/DR), blink, cvbench, mmsi-bench, mindcube, viewspatialbench, sitebench, embspatialbench.

## 2. 차이 D1–D12

| # | 논문 | 코드·설정 | 영향 | 신뢰도 |
|---|---|---|---|---|
| **D1** | Frame Attention은 **프레임 안**의 토큰끼리(그림 3의 블록 대각 패턴) | `prepare_pos_attn_mask(frame_nums, …)`가 `make_vision_attn_mask(token_num, frame_nums, attn_type="frame")`을 부릅니다(qwen2.py L184–190, qwen3.py L186–192). 그 함수의 두 번째 인자 `frm_len`은 docstring이 **"단일 프레임의 토큰 수"**인데 넘기는 값은 `frame_num = vit_batch_size // B`, 곧 **프레임·타일 수**입니다(modeling_internvl3r_chat.py `frame_num = vit_batch_size // B`, qwen*.py의 `last_cond.view(batch, frame_num, -1, hidden)`와 assert 메시지도 "프레임 수"). 결과 마스크는 크기 `frame_num`의 블록을 대각으로 놓아, 프레임당 256토큰이라면 같은 프레임의 256토큰이 아니라 **연속한 `frame_num`개(예 12)** 토큰끼리만 봅니다. `analysis/mask_check.py`로 같은 규칙을 옮겨 확인: 프레임 3×토큰 4이면 같은 프레임 쌍 20개가 빠지고 다른 프레임 쌍 8개가 추가됨. 두 마스크가 같은 경우는 프레임 수 = 프레임당 토큰 수일 때뿐 | 공개 체크포인트가 이 코드로 학습됐다면 **논문이 서술한 "프레임 내 어텐션"이 아니라 국소 윈도 어텐션**이 학습됐습니다. 결과 수치는 바뀌지 않지만 "교번 어텐션이 프레임 내·프레임 간 기하를 분리한다"는 서술과 표 7(+1.2)의 해석은 지지되지 않습니다. 코드 정리 중 생긴 오류일 수도 있습니다 | 확인(정적), 의도 여부는 모름 |
| **D2** | 24층 ViT의 **16번째 층**(§3.2, PE 인용) | 공식 HF 설정 5개 모두 `select_layer: 18`, 코드는 `vit_outs.hidden_states[select_layer]`(은닉 상태 0번은 임베딩이라 18은 18번째 블록 출력) | 층 선택의 근거와 설정이 다름. 층 절제는 논문에 없음 | 확인 |
| **D3** | SV 블록은 프레임 어텐션과 전역 어텐션 각 한 번, "블록당 50M, 총 약 0.3B" | 블록 = 영 투영 2개 + **LLM 디코더 층 2개**(`Qwen*DecoderLayer`, 어텐션 + MLP, 중간 크기 1024, 16헤드, head_dim 32). 파라미터 56.9M(SenseNovaSI, 합 341M), 71.3M(InternVL3.5, 합 428M)(`03` §5.1). 어텐션은 `_attn_implementation="eager"`로 고정(주석 FIXME: sdpa에 문제) | "50M"은 SenseNovaSI에 대략, InternVL에는 ×1.43. 영 투영이 블록의 45–47% | 확인 |
| **D4** | 토큰 증류 손실 식 8: ‖H_s H_sᵀ − H_t H_tᵀ‖_F | `matrix_similarity`: 행을 L2 정규화한 뒤 코사인 Gram 행렬 S, T의 **비대각 원소 L1 평균**(`F.l1_loss(S[mask], T[mask])`) | 다른 손실(스케일 불변, L1). 식은 정규화·평균 방식을 숨김 | 확인 |
| **D5** | L_g = L_de + λ·L_ray, γ = 0.2, λ 미기재 | 가중치 LM 0.6, 토큰 0.2, 깊이 **0.1**, 광선 **0.1**(λ=1로 환원). 깊이·광선 손실은 **교사 신뢰도 가중 회귀 + 신뢰도 손실**(γ=1, α=0.2)이고 깊이에는 **기울기 손실**이 더해짐. DPT 헤드 학습률 ×10(`dpt_lr_scale`), 교사 입력 0.5배 축소(`teacher3d_input_downsample`) | 논문 식에 없는 구성요소 3개(신뢰도 가중, 기울기 손실, DPT 학습률 ×10, 입력 축소) | 확인 |
| **D6** | 교사는 "Depth Anything V3" | 예시는 `DA3-Large`. 학습기는 `AutoModelForDepthEstimation`로 읽는 **저자가 변환한 HF 레이아웃**이 필요하고 공개 DA3 레이아웃은 그대로 안 됨(README 주의) | 학습 재현에 변환 체크포인트가 필요. 교사 크기는 논문에 없음 | 확인 |
| **D7** | 지각 600에폭, 이해 2에폭, H200 64장 | 저장소 학습 예시는 1–2에폭, 8장 기준(`--num_train_epochs 1/2`). 600에폭 설정도 데이터 파이프라인(20,900 장면 샘플, 표 9)도 없음. 예시 스크립트는 **구 이름 `cvlm3d`** 를 부르고 `cvlm3d/swift/register.py`는 존재하지 않아 그대로는 실행되지 않음(pyproject 패키지명도 `controlvlm3d`) | 학습 재현 불가. 예시는 정리가 덜 됨 | 확인 |
| **D8** | VLA: 2B 두 변형(VLA-0 이산, OFT 연속) | HF에는 **Action-VLA0 2B만** 공개(OFT 없음). 학습 예시는 LIBERO 데이터와 **VSI-590K를 함께** 학습하고 InternVL3.5-1B 초기값을 씀(논문은 SenseNovaSI-2B) | 표 4의 SpatioLM-OFT 96.3은 검증 불가. 이산 행동 개선(+11.9)이 공간 QA 동시 학습과 섞일 수 있음 | 확인(공개 범위), 레시피는 추정 |
| **D9** | "하나의 통합 모델이 지각과 이해를 수행"(§3.2) | 체크포인트가 **Understanding과 Perception으로 분리**. 모델 카드도 용도를 나눔 | 표 1(깊이)과 표 2(VSI-Bench)의 "SpatioLM-SenseNovaSI-8B"가 서로 다른 모델일 수 있음 | 확인(공개 범위), 표 안 모델 대응은 추정 |
| **D10** | 표 15 상대 방향: 실패 120(SpatioLM)·166(기반) | 코드·설정으로 확인 불가. VSI-Bench 상대 방향은 968문항이므로 정확도 74.4, 72.7(표 2)과 모순(`03` §8) | 표 15의 상대 방향 줄을 인용하지 말 것 | 문서 내부 불일치 |
| **D11** | 일반 능력 평가(VideoMME, MVBench, MMMU, VideoMMMU) | `slm_eval`에 해당 과제가 없음. 평가 프레임 수의 기본값은 `VIDEO_SEGMENTS`=48(학습 예시는 12) | 평가 설정(프레임, 자막, 프롬프트)을 문서로 알 수 없음 | 확인 |
| **D12** | "추론 때 추가 오버헤드 없음" | SV 블록은 eager 어텐션으로 고정됨. 비전 토큰 N=12,288(48프레임)이면 전역 어텐션 가중치 텐서가 층당 16헤드×N²×2바이트 ≈ **4.8 GB**(bf16, 산술 추정, 실행 안 함). 사전 채우기 연산은 약 +5%(`03` §5.2) | 긴 영상 평가의 메모리가 "무시할 수준"인지는 미확인 | 추정(산술) |

일치하는 부분: 얼린 백본과 학습 대상 정규식(`language_model.*vision_3r.*`, `dpt_head`, `condition_proj`), 영 초기화 투영 두 개, 사전 채우기에서만 SV 실행(`past_key_values` 조건), 손실 기본 가중치 0.6/0.2, 증류 교사 사용, DPT 헤드 평가 때 제거, 설정의 6블록·4층 간격(k=4, s=4).

## 3. 주장 검증 C1–C10

| # | 주장(위치) | 우리 검증 | 판정 |
|---|---|---|---|
| C1 | 3D 입력·외부 공간 인코더 없이 공간 지각·이해 개선(초록, 표 1–3) | 추론 때는 사실. 학습은 DA3 교사의 토큰·깊이·광선에 의존(저자 한계 (1)). 깊이 개선은 한 기반(SenseNovaSI)에서 크고 InternVL에서는 주행 도메인이 안 따라옴(`03` §6) | 조건부 |
| C2 | VSI-Bench 71.6, "70을 넘은 첫 모델"(표 2) | 평균 8과제 일치. 기반 대비 +2.83은 z 2.7(ρ=0), Holm 후 과제 단위로는 유의 없음. 기준선 일부는 재평가, 일부는 보고값(`03` §3.1) | 인용 가능(단서 필요) |
| C3 | 일반 능력 유지(그림 6, 표 14, §4.3) | 동등 미성립: 6열 평균 TOST가 논문 한계(약 2점)를 통과 못함, InternVL MVBench −12.7, VideoMME −7.5, 하락이 "소수 과제"라는 서술은 InternVL에서 틀림. 비교 기준선은 다른 기반·다른 크기(`03` §2) | **인용 불가** |
| C4 | SV 모듈이 VSI-Bench에서도 일관된 개선(표 5) | 모듈만 +0.4(z 0.4). 이득은 증류 감독에서(`03` §4) | 불가(깊이 과제에는 가능) |
| C5 | 교번 어텐션이 자기 어텐션보다 낫다(표 7) | +1.2, z 1.2–2.6(ρ에 의존), 단일 학습. 코드의 "프레임 어텐션"은 국소 윈도(D1) | 불가 |
| C6 | LoRA보다 낫다(표 12) | 파라미터 예산이 8.5배 다르고 보조 감독 유무 불명(`03` §5.3) | 불가 |
| C7 | 깊이 벤치마크 최고 성능(표 1) | 기반 대비 증가는 사실이지만 SenseNovaSI 평균의 약 78%가 주행 한 데이터셋. 기준선(DepthLM, Cambrian-S)은 형식 불일치로 비정상적으로 낮음. DA-2K(공개, 학습에 없음) +12.0은 가장 깨끗함(`03` §3.2, §6) | DA-2K만 인용 가능 |
| C8 | LIBERO에서 경쟁력(표 4) | OFT +1.0은 z 1.6로 구분 안 됨. 이산 행동 +11.9는 학습 데이터가 섞였을 수 있음. OFT 체크포인트 미공개(D8) | 조건부 |
| C9 | 추론 때 추가 오버헤드 없음(§3.4) | 디코딩 비용·KV는 같음. 사전 채우기 약 +5%, eager 어텐션 메모리 미확인(D12) | 조건부 |
| C10 | 손실 가중치·블록 수에 둔감(표 6, 8) | 잡음 대역 안이라 둔감하다는 말은 맞고 기본값이 좋다는 증거는 아님(`03` §4) | 인용 가능(표현 주의) |

## 4. 미해결 질문 (저자에게)

1. 표 14의 체크포인트(Understanding인가 Perception인가)와 평가 설정(프레임, 자막)은? 모듈을 끈 상태의 점수는?
2. D1의 `frame_nums` 인자가 의도인가? 공개 체크포인트는 이 마스크로 학습됐는가?
3. `select_layer` 18과 논문의 16, 블록 구성 "50M"의 출처는?
4. 표 15 상대 방향의 문항 수와 기준 모델은? 표 14의 MVBench 60.5와 표 16의 평균 59.33은?
5. VLA 학습에 VSI-590K 동시 학습이 들어갔는가? OFT 체크포인트 공개 계획은?
