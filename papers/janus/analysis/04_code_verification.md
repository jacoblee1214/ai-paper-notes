# 04. 코드 대조와 주장 검증

공식 코드 `deepseek-ai/Janus`(코드 MIT, 커밋 `1daa72f`, 2025-02-01, 얕은 clone 16 MB)를 `repo/`에 받아 **정적으로만** 읽었습니다(실행, import, 설치, 가중치 다운로드 안 함). HF 모델의 `config.json`(2 KB)과 VLMEvalKit PR #541의 `janus.py`(`gh api`로 읽음)도 대조에 썼습니다. 파일 위치는 저장소 기준 경로입니다.

## 1. 공개된 것과 없는 것

| 논문 요소 | 코드 위치 | 상태 |
|---|---|---|
| 모델 구조(이해 인코더·어댑터, 생성 어댑터·헤드, VQ, LLM) | `janus/models/modeling_vlm.py`, `projector.py`, `siglip_vit.py`, `vq_model.py` | 있음(설정은 HF `config.json`) |
| 이해 추론, 이미지 생성 추론(CFG) | `inference.py`, `generation_inference.py` | 있음 |
| 이해 벤치마크 평가 | VLMEvalKit PR #541 | 있음(저장소 밖, 2024-10-23 병합) |
| **학습 코드**(3단계, 데이터 혼합, 시퀀스 패킹, 10% 조건 드롭) | | **없음** |
| **생성 평가**(COCO-30K·MJHQ-30K FID, GenEval 파이프라인) | | **없음** |
| **절제 A–F**(의미 토크나이저 포함) | | **없음.** 의미 토크나이저의 구조·가중치·학습 코드가 모두 없음 |
| 데이터(자체 생성 데이터 2M·4M 등) | | 없음 |

## 2. 논문 ↔ 코드 차이 (D1–D8)

**D1. 생성 임베딩은 VQ 코드북과 별도 모듈입니다.** 논문 §3.1은 "ID마다 **코드북 임베딩**을 생성 어댑터로 사상"한다고 쓰는데, 코드는 `self.gen_embed = nn.Embedding(image_token_size = 16384, n_embed = 8)`를 따로 두고 `prepare_gen_img_embeds`가 `gen_aligner(gen_embed(ids))`를 계산합니다(`modeling_vlm.py`). 이 임베딩이 VQ 코드북에서 초기화되어 고정되는지, 학습되는지는 가중치와 학습 코드가 없어 확인할 수 없습니다. 차원 8은 VQ의 코드북 임베딩 차원과 같습니다(`vq_model.py`: `codebook_embed_dim = 8`).

**D2. 생성 헤드는 2층 구조입니다.** 논문은 "무작위 초기화한 예측 헤드"라고만 씁니다. 코드의 `vision_head`는 `Linear(2048 → 2048)`, GELU, `Linear(2048 → 16384)`입니다(약 37.8 M 파라미터, `03` §1).

**D3. 어텐션 마스크.** 논문 §3.1의 "특별히 설계한 마스크 없음"과 일치합니다. 생성은 `language_model.model(inputs_embeds, use_cache=True)`로 표준 인과 어텐션을 한 토큰씩 돌립니다. 이해는 패딩 마스크만 씁니다(`processing_vlm.py`의 `attention_mask`, 왼쪽 패딩).

**D4. CFG 구현.** 논문 식 `l_g = l_u + s(l_c − l_u)`, s = 5와 코드(`logit_uncond + cfg_weight * (logit_cond − logit_uncond)`, `cfg_weight = 5`)가 일치합니다. 무조건 가지는 프롬프트의 첫 토큰과 마지막 토큰(이미지 시작 태그)을 남기고 나머지를 pad로 바꿉니다(`tokens[i, 1:-1] = pad_id`). 한 프롬프트에 16장(`parallel_size = 16`)을 동시에 뽑고 온도 1이며 top-k·top-p가 없습니다. **FID·GenEval을 이 설정으로 쟀는지는 코드로 알 수 없습니다**(평가 코드 없음). 논문도 샘플링 온도·top-k·이미지 수를 쓰지 않습니다.

**D5. 이미지 크기와 토큰 수.** 생성은 576 토큰(24×24), 디코딩 `shape = [B, 8, 24, 24]`, `num_image_tokens = 576`로 논문 §4.1(384 px, 16배)과 일치합니다. 이해 이미지 전처리는 긴 변을 384에 맞추고 짧은 변을 `(127, 127, 127)`로 채웁니다(`image_processing_vlm.py`, `image_mean`이 없을 때의 기본 배경색, SigLIP 평균 0.5 × 255 = 127). §4.1의 서술과 일치합니다.

**D6. LLM 크기 표기.** `config.json`: 폭 2048, 24층, 16헤드, KV 헤드 16, FFN 5632, 어휘 102,400, `max_position_embeddings` 16,384(논문 본문은 "최대 4,096 토큰"). 이 설정으로 계산한 파라미터는 비임베딩 1.233 B, 임베딩 0.210 B(묶으면 총 1.443 B, 안 묶으면 1.653 B)라 논문 표의 "1.3B"와 Janus-Pro 보고서의 "1.5B"는 서로 다른 세기(비임베딩 대 묶은 총합)로 보입니다(`03` §1).

**D7. 이해 평가 설정(VLMEvalKit PR #541의 `janus.py`).** 그리디 디코딩(`do_sample = False`, `max_new_tokens = 512`), bf16. POPE는 기존 프롬프트의 " Please answer yes or no."를 지우고 "Answer the question using a single word or phrase."를 붙이며 MMBench류 객관식은 "Answer with the option's letter from the given choices directly."를 붙입니다. **MM-Vet에는 시스템 프롬프트 "You are a helpful assistant. Please answer truthfully and write out your thinking step by step to be sure you get the right answer."를 설정하고 다른 벤치마크는 빈 시스템 프롬프트**입니다. 저장소 README는 이것이 "논문의 이해 결과를 재현하는 평가 코드"라고 합니다. 그러나 논문 자신은 이 설정을 서술하지 않고, 비교 대상(LLaVA-v1.5 등)의 보고값이 같은 프롬프트인지 확인되지 않습니다(`03` §4.1).

**D8. 공개 범위 밖의 것과 배포 이슈.** (1) 학습·생성 평가·절제 코드가 없어 논문 핵심 주장 중 **분리의 근거(표 5)와 생성 지표(표 3, 4)는 코드로 확인할 수 없습니다.** (2) 저장소 README의 2024-10-20 소식: "`tokenizer_config.json`의 버그로 이전 판은 CFG가 제대로 동작하지 않아 생성 품질이 상대적으로 나빴다"며 HF 모델의 토크나이저 설정을 고쳤습니다. 논문(2024-10-17)보다 3일 뒤이고, 논문의 생성 수치가 버그가 있는 설정에서 나온 것인지는 알 수 없습니다. 공개 가중치로 생성 품질을 평가하는 사람은 수정된 판인지 확인해야 합니다. (3) 모델 가중치 라이선스는 코드(MIT)와 다른 DeepSeek 모델 라이선스(`LICENSE-MODEL`)입니다.

## 3. 주장 검증 (C1–C8)

판정 기호: **지지**, **조건부**(범위를 좁혀야 성립), **약함**(이 자료로는 판단 불가), **반대**.

| # | 주장(위치) | 판정 | 근거와 단서 |
|---|---|---|---|
| C1 | 시각 인코딩의 분리가 통합 학습의 이해 성능 충돌을 줄인다(§4.5, 표 5) | **조건부 지지** | 공유(C−B)와 분리(E−D)의 이해 손실 차: MMBench 8.2점, SEED 4.8점(z 5.7, 5.9, Holm 후 < 1e-4), POPE 2.6점(z 3.4), MMMU 2.6점(z 0.9, 구분 안 됨)(`03` §6.3). 단 **A–C의 학습량이 논문에 없고** 시드 1회. D 대 B의 큰 격차는 인코더 사전학습·크기 차이와 섞여 "분리"로 귀속되지 않음(`03` §6.1) |
| C2 | 같은 규모 통합 모델 중 이해 최고(§4.4, 표 2) | **조건부** | Show-o 256 px 한 행 대비는 크게 앞서나 Show-o-512(Pro 표)와는 GQA +1.1점(z 1.8)(`03` §4.2). CVF 판의 SEED-X 17B 행은 MMB 등에서 앞섬. LLM 크기만 맞춘 비교(`03` §1) |
| C3 | LLaVA-v1.5 7B 등 큰 이해 전용 모델을 넘는다(§1, §4.4) | **조건부** | 8열 중 4승 4패. POPE(+1.1, z 2.2), MMB, SEED만 구분되고 **MM-Vet +3.2는 구분 안 됨**(z 0.8), MME-P·VQAv2·GQA·MMMU는 열세. 평가 설정(MM-Vet 단계별 사고 프롬프트)이 다를 수 있음(`04` D7) |
| C4 | GenEval 0.61로 Show-o, SDXL, DALL-E 2를 넘음(§4.4, 표 3) | **지지(범위 한정)** | Overall 재계산 일치(최대 차 0.007). 보수적 z: SDXL 2.3, Show-o 3.4, DALL-E 2 3.5. 우위는 위치(+0.31–0.35)와 색 속성이 만들고 개수는 Show-o보다 낮음(−0.19, z −2.5)(`03` §3). 생성 샘플링 설정 미공개 |
| C5 | COCO FID 8.53, 생성 전용 모델과 경쟁(§4.4, 표 4) | **약함** | 표 안 순위는 중상위(PixArt-α 7.32, Imagen 7.27, RAPHAEL 6.61보다 나쁨). 시드·구간·평가 절차가 없고 SDXL의 FID가 표에 없음. 서론의 "DALL-E 2와 SDXL을 넘는다"는 GenEval 기준(`03` §5) |
| C6 | 통합 학습이 이해·생성을 거의 해치지 않는다(§4.5, D 대 E, F) | **약함** | ±2점 동등 검정은 POPE만 통과(MMB −1.2 [−2.8, 0.4], SEED −1.1, MMMU 구간 넓음). 생성은 FID 8.53 대 8.92로 방향은 좋으나 구간 없음(`03` §6.4) |
| C7 | "Show-o 대비 MME 41%, GQA 30% 향상"(§4.4) | **오류** | MME-P +41.1% 일치, **GQA는 +21.4%**(+10.4점). 30.4%는 VQAv2(59.3 → 77.3). 해상도가 다른 Show-o 행과의 비교(`03` §2) |
| C8 | (이후 문헌) 인코더 분리는 규모를 키워도 유지되고, 원 Janus는 데이터·크기·학습 전략의 한계가 있었다 | **후속이 인정** | Janus-Pro 보고서(저장소 PDF 정독, 논문 §2.2–2.4): 짧은 프롬프트 생성 최적 아님, 생성 품질 불안정, Stage II의 ImageNet 66.67%는 "최적이 아니고 비효율"이라 Stage I로 옮김, 합성 미학 데이터 7,200만 추가, 7B로 확대하면 MMB 79.2, GenEval 0.80. **그러나 Janus-Pro는 분리를 다시 절제하지 않고(통제 비교 없음) 결과 개선을 이 방식의 확장성 근거로 씁니다.** 원 주장의 인과(분리가 이득의 원인)는 Pro에서도 새로 검증되지 않음 |
