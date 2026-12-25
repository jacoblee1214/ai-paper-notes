# 04. 논문 ↔ 공식 코드 대조

대상: `github.com/kakaobrain/honeybee`, 커밋 `68a8d843404b00be65ff16bb149f6a0107c66dff`(main, 마지막 push 2024-05-10). 코드 라이선스 Apache-2.0, 가중치 CC-BY-NC 4.0. **정적으로만 읽었고** 실행, 설치, 체크포인트·데이터 다운로드는 하지 않았습니다. `timm` 구조는 요구 버전(0.9.8)의 `regnet.py` 소스를 GitHub에서 텍스트로만 읽었습니다. 체크포인트 안의 저장된 config는 받지 않아 확인하지 못했으므로, 아래 "코드 기본 설정"이 공개 가중치를 만든 설정과 같다고 단정할 수 없습니다.

## 1. 차이 D1–D9

| # | 논문 | 코드 | 영향 |
|---|---|---|---|
| D1 | 시각 특징은 **CLIP 끝에서 두 번째 층**(§5.1, 표 10 ii: 기본값 "Second-last") | `configs/model_config/c-abs.yaml`, `d-abs.yaml`, `linear.yaml`, `resampler.yaml` 모두 `feature_layer_index: -1`(주석 "-1: last layer"). `-2`는 `mlp.yaml`에만 있음. `modeling_honeybee.py`는 `hidden_states[layer_index]`를 그대로 씀 | 코드 기본값으로 학습하면 마지막 층. 논문 표 10 (ii)에서 둘의 차이는 AvgN 70.6 대 70.4(z 0.2)라 결과 영향은 작지만 재현 시 `feature_layer_index=-2`를 직접 지정해야 함 |
| D2 | 표 11: 사전학습 학습률 **3e-4**(D-Abstractor만 1e-4) | `configs/pretrain.yaml`: `learning_rate: 1e-4`. 나머지(배치 256/128, 워밍업 2000/150, 최소 LR 1e-5/1e-6, 가중치 감쇠 0.01/1e-4, 클리핑 1.0, AdamW β = (0.9, 0.98), ε = 1e-6, 코사인, 스텝 50k·4k(짧은 일정) 기본값)는 일치 | 코드 기본값은 C-Abstractor에도 1e-4. 짧은 일정에서 3e-4와 1e-4의 영향은 보고되지 않음 |
| D3 | C-Abstractor = ResNet 블록 L개 → 적응 평균 풀링 → L개 블록(그림 4a). 블록은 "squeeze-excitation 포함 ResNet bottleneck"(부록 B.3; 인용은 ResNeXt [51]). 그림 4a는 입력을 "시각 특징 + 위치 임베딩"으로 그리지만 본문에는 C-Abstractor의 위치 임베딩 설명이 없고, 읽기 MLP와 파라미터 수는 그림·본문 모두 없음 | `projectors/projectors.py`: 블록은 timm `RegStage`(RegNet Bottleneck: `bottle_ratio=1`, `group_size=1` → 3×3 합성곱이 채널별(depthwise), `se_ratio=0.25`, LayerNorm2d, SiLU). 풀링 뒤에 **`readout` MLP(`mlp_depth: 2`, 1024→4096→4096)**가 붙고 `pos_emb: True`, `hidden_size: 1024`. L = 3(스테이지 2개 × 3블록, 부록 C와 일치) | 파라미터 약 37 M(블록 15.8 + 읽기 MLP 21.0 + 위치 임베딩 0.26, `03` §8). 본문 설명에 읽기 MLP가 없고 위치 임베딩 통제도 리샘플러에만 있어 "합성곱 + 풀링"의 기여와 용량·위치 정보를 분리할 수 없음. 선형은 1 층 4.2 M |
| D4 | 리샘플러 기준선 = 학습 질의 M개 + cross-attention(§3.1) | `projectors/resamplers.py`: 6층, 16 헤드, hidden 1024. 각 층에서 **키·값이 [질의; 시각 특징]의 연결**(Flamingo식), 질의·특징 각각 LayerNorm, `visual_input_fc` 1024→1024와 `visual_output_fc` 1024→4096, 게이트형 FFN(w1, w3, w2 + 중간 LN), `pos_emb: False`. 파라미터 약 106 M(논문 105 M 일치) | 기준선의 구현 세부(키·값 구성, 정규화)는 논문에 없음. 연결기 순위(`03` §4)는 이 구현의 리샘플러에 대한 것 |
| D5 | 표 16: C-7B-256M = MM-Vet 35.6, MMMU 36.4, POPE 84.3. C-13B-256M = 38.1, 37.3, 85.5. 표 15의 M = 256(ScienceQA 93.19)은 본문이 13B라고 설명 | `README.md` 모델 표: **"Honeybee-C-7B-M256"** 행에 MMB 71.0, MME 1951.3, SEED 65.5, LLaVAW 70.6(7B가 맞음) + **ScienceQA 93.2, MM-Vet 38.1, MMMU 37.3, POPE 85.5**(논문의 13B 값). 표 6 묶음의 **"Honeybee-C-13B-M256"** 행에는 MM-Vet 35.6, MMMU 36.4, POPE 84.3(논문의 7B 값) | 7B/13B 칸이 뒤바뀐 것으로 보임. 논문 표 16 라벨을 믿으면 README가 틀린 것이고(13B가 모든 칸에서 7B보다 높은 쪽이 자연스러움), 반대라면 논문이 틀림. 어느 쪽이 옳은지는 이 세션에서 확인할 수 없음 |
| D6 | 멀티턴 + **중복 제거**가 표 5d에서 가장 좋음(70.6 대 69.5). 부록 E: 같은 타깃을 가진 쌍 중 하나만 남김 | `configs/data_config/train_dataset/*.yaml`: `dedup.whitelist: all`("all indicates no deduplication")인 데이터셋이 VQAv2, OCRVQA, RefCOCO계, VG이고 **`whitelist: null`(제거 활성)은 GQA뿐**. `base_task.py`는 `online=True`가 기본이라 중복 후보 중 하나를 `__getitem__`에서 무작위로 고름(정적 제거가 아님) | 기본 학습 설정에서 중복 제거는 GQA에만 적용. 표 5d의 +1.0(`03` §5, z 약 1)이 어느 데이터셋에서 왔는지 알 수 없음. 그림 5의 예가 GQA라는 점과는 부합 |
| D7 | (언급 없음) 객관식 데이터(ScienceQA, A-OKVQA)의 선택지 처리 | 템플릿 옵션 `shuffle: True`: 학습 때 선택지 순서를 `random.shuffle`로 무작위화(`base_task.py` `optionize`). 시드는 데이터로더 쪽에 의존 | 논문의 템플릿 절에 없는 증강. 표 4 D4(객관식 제거 시 MMB·SEED 형식 붕괴, `03` §5)와 연결될 수 있는 설계인데 표 5는 이를 통제하지 않음 |
| D8 | 평가는 "공식 구현의 공식 지표"(§5.1) | README "Strict Reproduction": 배치 추론으로 평가했고 **개별 점수가 ±0.1–0.2 달라질 수 있으며 정확히 재현하려면 GPU 8장이 필요**(배치 구성에 영향). 최대 모델(13B M576)은 배치 8. 평가 config는 모두 `do_sample: False`(탐욕), MMB 최대 128토큰, SEED/MME 20토큰. LLaVA-Bench 판정은 `gpt-4-0314`(Azure, 키 비움) | 평가 비결정성은 작지만(±0.1–0.2) 표 간 0.5점 이하 차이는 평가 배치 노이즈와 같은 자릿수. MMB의 GPT 매처 사용 여부는 코드에서 선택지이고 논문에 적혀 있지 않음 |
| D9 | 시드·반복 언급 없음 | `configs/default.yaml`: `seed: 42`, `deterministic: False`(기본). 학습 반복 설정 없음 | 모든 표가 단일 학습 실행이라는 `03`의 전제를 코드 설정이 확인해 줌(공개 결과 파일·로그 없음) |

## 2. 논문과 일치하는 것 (정적 확인)

| 항목 | 위치 | 확인 |
|---|---|---|
| 짧은 일정 기본 | `pretrain.yaml` 50000스텝, `finetune.yaml` 4000스텝("short schedule: 4000, long schedule: 10000") | 표 11과 §5.1 일치 |
| 사전학습: 투영기만 학습 | `module_to_update: [abstractor]` | §3.3 일치. 지시 튜닝은 `[abstractor, language_model]`로 LoRA 아님(`use_lora: False`) |
| 지시 단계 샘플링 비율 | `ft_default.yaml`의 `sampling_weights`(0.077, 0.103, 0.103, 0.051, 0.026, 0.051, 0.103×4, 0.051, 0.103, 0.026) | 표 12(7.7, 10.3, 10.3, 5.1, 2.6, 5.1, 10.3, 10.3, 10.3, 10.3, 5.1, 10.3, 2.6)와 일치, 합 1.003 |
| 사전학습 COYO : BLIP = 1 : 1 | `pt_default.yaml` `sampling_weights: [0.5, 0.5]` | 부록 C 일치 |
| 토큰 수 | `c-abs.yaml` `num_query_tokens: 144`, 선형 256, 리샘플러 64; `AdaptiveAvgPool2d((hw, hw))`가 제곱수를 요구(`assert is_integer`), CLS 토큰 제거(`postprocess_for_projector`) | §3.2.2 "임의의 제곱수"와 일치 |
| D-Abstractor | `d-abs.yaml`: `decoder_layers: 6`, `pooled_v_target: query`(v-pooled Q), `manual_init_refPoints: True`, `learnable_mRP: True`, `num_feature_levels: 1`. `dabs.py`: 질의 위치 임베딩 + 풀링된 시각 특징 초기화, 균일 기준점을 `nn.Parameter`로 | 부록 B.4(식 (2), v-pooled Q, M-RP)와 일치 |
| 템플릿 | `honeybee_default`, 데이터셋별 템플릿(`pipeline/data_utils/templates`), 이미지 토큰 없음 | §3.3, 부록 E와 방향 일치(템플릿 문구 전수 대조는 안 함) |
| 최적화기 | `adam_beta2: 0.98`, `adam_epsilon: 1e-6`(주석 "Adam HPs from Qwen-VL"), 그래디언트 체크포인팅, bf16 | 표 11, 부록 C와 일치 |
| 파라미터 | 리샘플러 106.1 M, 선형 4.2 M(`03` §8) | 부록 A의 105 M, 4 M과 일치 |

## 3. 대조하지 못한 것

- 최종 체크포인트 7종의 config(특히 `feature_layer_index`)와 가중치: 받지 않았습니다. 크기 확인도 하지 않았습니다(README에 `tar.gz` 링크만 있고 CC-BY-NC).
- 학습 데이터(COYO100M 필터 부분집합, BlipCapFilt)와 평가 데이터: 저장소에 없고, 받지 않았습니다.
- 학습·평가 결과 파일, 로그, 문항별 예측: 공개되어 있지 않아 짝 검정이나 시드 분산 추정이 불가능합니다.
- 템플릿 문구 전수 대조, 손실 마스킹(응답 토큰만 학습하는지): 읽지 않았습니다.
