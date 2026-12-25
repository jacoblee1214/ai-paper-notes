# 04. 논문 ↔ 코드 대조 (D1–D12)와 공개 체크포인트 설정 대조

공식 코드 `mu-cai/matryoshka-mm`(Apache-2.0, 커밋 `ec30cd37f54934789501c6bf78ddc59e950b8d9a`, 2025-01-22)를 `repo/`에 얕게 받아 **정적으로만** 읽었습니다(실행, 설치 없음). 체크포인트는 받지 않았고 Hugging Face 저장소의 작은 파일(`config.json`, `trainer_state.json`, `model.safetensors.index.json`, 각 2 KB–0.7 MB)만 `data/`에 받았습니다(크기 확인 뒤). 대조 스크립트는 `analysis/trainer_state.py`, 결과는 `trainer_state_results.json`입니다.

## 일치하는 항목

| 항목 | 논문 | 코드·체크포인트 | 일치 |
|---|---|---|---|
| 스케일 집합 | S ∈ {1, 9, 36, 144, 576}(§4.1) | `finetune.sh`: `--matryoshka_vis_token_scale "1,9,36,144,576"`, 체크포인트 config도 `[576, 144, 36, 9, 1]` | 예 |
| 풀링 | 2×2 평균 풀링 반복, 마지막 3×3(§3) | `F.avg_pool2d(kernel=stride=int(sqrt(576/scale)))`(직접 풀링). 24 = 2·2·2·3이라 연쇄와 값이 같음(`03` §7) | 예(D1 참고) |
| 목적식 3.2 | 스케일별 손실의 평균 | `loss += loss_item / len(matryoshka_vis_token_scale)`(`llava_llama.py` 155–175행) | 예 |
| 새 파라미터 없음 | §3 | 풀링은 `F.avg_pool2d`, 추가 모듈 없음 | 예 |
| 기반 모델과 초기화 | LLaVA-1.5·NeXT에서 LLM 초기화(§4.1) | `finetune.sh`: `--model_name_or_path liuhaotian/llava-v1.5-7b`, 체크포인트 `_name_or_path`가 `liuhaotian/llava-v1.5-7b`, `liuhaotian/llava-v1.6-vicuna-7b` | 예 |
| 학습률 | LLM 2e-5(1.5), 1e-5(NeXT), 시각 인코더 2e-5(§4.1) | `finetune.sh` 2e-5와 `--mm_vision_tower_lr 2e-5`. `trainer_state`의 워밍업 정점 학습률이 1.5는 2e-5(156스텝), NeXT는 1e-5(179스텝)로 3% 워밍업과 일치 | 예 |
| 데이터 규모 | 지시 데이터 그대로(§4.1) | 5,197스텝 × 128 = 665,216샘플(1.5, 처리량×시간으로 665,302), 5,936스텝 × 128 = 759,808샘플(NeXT, 759,795). 에폭 1 | 예 |
| 배치 | README: 전역 배치 128 | `finetune.sh` 장치당 4 × 누적 4 × 8 GPU = 128. NeXT는 `trainer_state`의 장치당 2 | 예 |
| 연결기·층 | LLaVA와 같음 | 2층 GELU MLP(`mlp2x_gelu`), CLIP ViT-L/14-336의 끝에서 두 번째 층(`-2`), CLS 제외(`patch`) | 예 |
| 영상 평가 | IG-VLM 6프레임 격자 한 장(§4.3) | `IG-VLM/`가 LLaVA에 `matryoshka_vis_token_scale`만 추가해 쓰고 `do_sample=False` | 예 |
| 추론 시 스케일 지정 | §1 | `generate(..., matryoshka_vis_token_scale=...)`, 평가 스크립트 `--matryoshka_vis_token_scale` | 예 |

## 차이와 유의점

**D1. 풀링은 CLIP 특징이 아니라 MLP 연결기 출력에 적용됩니다.** 논문 §3은 "CLIP 격자 24×24 토큰에 풀링을 적용한다"고 쓰고 그림 3도 CLIP 인코더 → 토큰 → LLM으로 그리지만, 코드의 `encode_images`는 `vision_tower → mm_projector`이고 `matryoshka_vis_token_process`는 **연결기를 지난 4096차원 토큰**에 풀링합니다(`llava_arch.py` 147–158행, 호출은 173–174행, 220–221행). 영향: (1) 풀링과 2층 MLP(비선형)는 순서를 바꿀 수 없으므로 "CLIP 토큰의 평균"이 아니라 "MLP 출력의 평균"입니다. (2) MLP 연결기(약 21 M 파라미터)는 매번 576토큰 모두에 실행되어 연결기 FLOPs(약 0.02 TFLOP)는 스케일과 무관합니다. 효율 표 9에는 연결기와 CLIP이 들어 있지 않습니다. 논문의 요지(새 파라미터 없음, 중첩)는 바뀌지 않습니다.

**D2. 공개 코드에서 CLIP에는 기울기가 흐르지 않습니다(정적 판독, 가장 중요한 차이).** 학습 스크립트는 `--unfreeze_mm_vision_tower True --mm_vision_tower_lr 2e-5`이고 `train.py` 955–957행이 `vision_tower.requires_grad_(True)`를 합니다. 그러나 `llava/model/multimodal_encoder/clip_encoder.py`의 `CLIPVisionTower.forward`(46행)와 `CLIPVisionTowerS2.forward`(134–135행)는 **`@torch.no_grad()`로 장식**되어 있습니다. 이 장식이 있으면 출력이 기울기 그래프에서 끊겨 CLIP 파라미터는 `requires_grad = True`여도 기울기를 받지 않습니다(AdamW는 기울기 없는 파라미터를 건너뛰거나, ZeRO-3에서 0 기울기와 `weight_decay 0`이면 값이 변하지 않음). 그러면 (a) §4.1과 §3의 "CLIP 시각 인코더를 최적화해 중첩 표현을 학습한다", (b) 표 7의 "LLM 동결(CLIP만 학습)" 열은 **이 코드만으로는 재현되지 않고**, 실제 학습은 연결기와 LLM만 학습했을 수 있습니다. 반론: 체크포인트 `config.json`에 `unfreeze_mm_vision_tower: true`가 있고 `model.safetensors.index.json`에 CLIP 가중치 391개 텐서가 들어 있으며(shard 3), 저자의 내부 학습 코드가 공개 코드와 같은 파일이라는 보장이 없습니다. 이 판단은 가중치를 받아 OpenAI CLIP-L/14-336과 대조하면 확정됩니다(가중치 다운로드는 저장소 규칙상 먼저 승인이 필요해 하지 않았습니다. CLIP 텐서만 범위 요청으로 받으면 약 0.6 GB). **확정 전에는 "CLIP이 학습되었다"를 인용에 쓰지 않습니다.** 서론의 "다른 학습 설정은 LLaVA와 같다"도 LLaVA-1.5가 CLIP을 동결한다는 점(이 저장소 `llava/` 분석)과 이 스크립트의 해동 플래그가 어긋납니다.

**D3. 학습은 스케일마다 전체 순전파를 5번 실행합니다(§4.1에 비용 서술 없음).** `LlavaLlamaForCausalLM.forward`는 `self.training`이고 스케일 목록이 있으면 스케일마다 `forward_single_matryoshka`를 호출하고, 각 호출이 `prepare_inputs_labels_for_multimodal`을 다시 불러 **CLIP과 연결기를 매번 다시 실행**합니다. 손실은 1/5로 나눠 더하고, `logits`는 5개를 시퀀스 차원으로 이어 붙입니다. 즉 한 스텝의 계산량은 SS 576의 약 1.6–3배(텍스트 길이 50–500 가정)이고 5개 SS 학습의 합과 같습니다(`03` §8). 이득은 저장·배포(한 세트의 가중치)에 있고 학습 계산량에는 없습니다. 비전 인코더 결과는 스케일과 무관한데 5번 재계산하는 중복도 있습니다(CLIP은 LLM보다 훨씬 작아 영향은 작음).

**D4. LLaVA-NeXT-M3의 학습 스크립트가 공개되어 있지 않습니다.** `scripts/v1_5/`에는 LLaVA-1.5-M3 학습만 있고 README의 릴리스 메모도 "llava-1.5-m3 학습, llava-1.5-m3와 llava-next-m3 평가 코드"만 말합니다. 표 2–8(모두 NeXT)의 학습은 저장소 스크립트로 재현되지 않고, 설정은 체크포인트 `config.json`과 `trainer_state.json`(anyres, 5개 격자 해상도, 장치당 배치 2, 5,936스텝, 정점 학습률 1e-5)에서만 복원됩니다. **SS 기준선(표 2)의 설정은 어디에도 없습니다**(체크포인트도 코드도 공개되지 않음).

**D5. 표 4·6의 샘플링 변형 코드가 공개되어 있지 않습니다.** 체크포인트 `config.json`에는 `matryoshka_vis_token_sample: "avg_pooling"`이 있으나 공개 코드에서 이 키를 읽는 곳이 **0곳**입니다. 순차·공간 샘플링(표 4, 6)을 만드는 코드도 없어 표 4·6은 재현되지 않습니다(그림 5는 논문에만 있음).

**D6. 영상 개방형 질문의 GPT-3.5 판정은 비고정 별칭을 씁니다.** `IG-VLM/evaluation/gpt3_evaluation_utils.py`는 `model="gpt-3.5-turbo"`(날짜 없는 별칭), `temperature` 지정 없음(기본 1.0), 시드 없음이고 문항별 응답을 파일로 캐시합니다. MSVD·MSRVTT·ActivityNet(표 3의 세 열)은 판정 모델의 변동과 별칭이 가리키는 모델의 변경에 노출됩니다. 논문은 판정 모델 버전과 반복을 쓰지 않습니다. 재현에는 API 호출이 필요해 하지 않았습니다.

**D7. MMBench(표 1, 2, 4–7)도 GPT로 선택지를 추출합니다.** NeXT 평가용 `lmms-eval`의 `mmbench_en_dev`는 `gpt_eval_score`를 쓰며 `mmbench_evals.py`가 OpenAI API로 모델 답에서 선택지를 뽑습니다(기본 `gpt-3.5-turbo-0613`). 이 모델명은 이후 지원이 끝났을 수 있습니다. API 키가 없으면 평가가 실행되지 않으므로 재평가는 API 승인 사항입니다. 인쇄값에서 복원한 MMBench n이 1,164(순환 평가 변형을 묶은 문항 수)이므로 이 판정은 문항 단위입니다(`03` 서두).

**D8. 스케일 지정은 `generate`에서만 작동하고, 학습 모드에서만 다중 스케일이 켜집니다.** `forward`의 평가 모드 분기에는 스케일 인자가 없어 `model.eval()` 상태에서 `forward`를 호출하면(예: 퍼플렉시티·손실 평가) 풀링 없이 576토큰이 쓰입니다. `generate`는 스케일 인자가 `None`이면 풀링하지 않으므로 **플래그를 빠뜨리면 조용히 576토큰으로 평가**됩니다(표의 576 열은 풀링 없는 경로와 같은 경로). 스케일 열을 만드는 평가 스크립트를 쓸 때 플래그 누락을 점검할 것.

**D9. 스케일 값의 검증이 없습니다.** `pool_size = int(np.sqrt(H_W / scale))`이므로 576/scale이 완전제곱이 아니면(예: 100) 내림으로 다른 토큰 수(144)가 조용히 만들어지고, 576/k²이 정수인 값(64, 16, 4)은 학습하지 않은 중간 스케일입니다(`03` §7). NeXT 경로(`spatial_unpad`)에서는 풀링이 모든 부분 이미지(기본 + 격자)에 같은 스케일로 적용된 뒤 **줄바꿈 토큰이 행마다 붙으므로** 이미지당 총 토큰은 스케일 × (부분 이미지 3–5개) + 줄바꿈입니다. 논문의 "격자당"은 줄바꿈 토큰을 세지 않습니다.

**D10. `finetune.sh`의 표기 오류.** 모델은 7B(`liuhaotian/llava-v1.5-7b`)인데 `--output_dir ./checkpoints/llava-v1.5-13b-m3`입니다(이름만 틀림). 시드는 지정하지 않아 `Trainer` 기본값을 따르고 모든 실행이 같은 시드라 **시드 분산을 측정할 수 없습니다**(`trainer_state.json`에도 시드 키 없음).

**D11. README의 BibTeX.** `@article`, 저널 필드가 "Proceedings of the International Conference on Learning Representation", 연도 2025. 공식 판본은 ICLR 2025 포스터이므로 인용 카드는 `@inproceedings`로 새로 썼습니다.

**D12. 공개 체크포인트의 학습 시간이 논문의 "8×H100" 서술과 맞는지 판단할 수 없습니다.** `trainer_state.json` 기준 LLaVA-1.5-M3는 94,382초(26.2시간, 초당 7.05샘플), LLaVA-NeXT-M3는 16,292초(4.5시간, 초당 46.6샘플)입니다. NeXT-M3는 격자 3–5개와 스케일 5개 때문에 샘플당 시각 토큰이 최소 수 배인데 **초당 샘플이 6.6배 높습니다.** 두 학습의 GPU 수가 다르거나 배치 설정이 다르다고 볼 수 있으나 논문은 둘 다 "8 NVIDIA H100"이라 씁니다. 또 NeXT의 `train_loss` 요약값 0.0428은 스텝별 기록 평균 0.5533과 크게 어긋나(1.5는 0.6054로 일치) 이 요약값은 신뢰하지 않습니다. 이 두 가지는 결론에 영향이 없지만 인용 시 "8×H100"을 그대로 옮기지 않습니다.

## 체크포인트 기록으로 본 학습 곡선

- `trainer_state.json`의 스텝별 손실은 **스케일 5개 평균**이라 스케일별 손실은 없습니다. 1.5는 처음 100스텝 평균 0.723, 마지막 500스텝 평균 0.615(표준편차 0.090), NeXT는 0.720, 0.580(0.079)입니다. NaN과 0 이하 값은 0개, 200스텝 이후 최대 손실은 0.793(1.5), 0.750(NeXT)로 발산은 없습니다.
- 스케일별 손실이 없으므로 "굵은 스케일이 학습을 방해하는지"(경쟁)는 이 기록으로 볼 수 없습니다.

## 재현에 필요한 것 (모두 이 맥에서는 하지 않음)

- GPU 8장(7B 전체 미세조정, `finetune.sh`)과 665K 지시 데이터·이미지(수십 GB), NeXT 760K 데이터. SS 5개와 시드 3개까지 하면 학습 15회 이상입니다.
- 평가는 MMBench에 OpenAI API(D7), 영상 세 벤치마크에 GPT-3.5(D6)가 필요합니다(승인이 필요).
