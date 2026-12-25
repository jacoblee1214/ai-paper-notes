# 02. 계보와 관련 연구, 자료 표

## 1. 계보: 이 논문이 이어받은 것과 바꾼 것

| 구성 요소 | 출처(논문 §2·§6 인용) | Chameleon에서 달라진 점 |
|---|---|---|
| 이미지를 이산 토큰으로 바꿔 자기회귀로 생성 | DALL-E(Ramesh 외 2021), BEiT(Bao 외 2021), CM3(Aghajanyan 외 2022), CM3Leon(Yu 외 2023) | 같은 계열의 규모 확장(7B, 34B, 9.2T 토큰)과 텍스트 중심 벤치마크까지 경쟁(§6). 이전 모델들의 규모는 논문이 적지 않아 비교하지 않았습니다 |
| VQ 이미지 토크나이저 | Make-A-Scene(Gafni 외 2022) | 새로 학습(라이선스 이미지만), 512→1024 토큰, 코드북 8,192, 얼굴 2배 가중(§2.1) |
| 혼합 모달 스케일링 법칙 | Aghajanyan 외 2023(arXiv:2301.03728) | 법칙을 적용하지 않고 두 크기(7B, 34B)만 학습. 모달리티 간 "경쟁"을 안정성 문제로 해석 |
| Llama-2 구조 | Touvron 외 2023 | 구조는 그대로, 안정화만 수정(QK-norm, 노름 재배치, z-loss, 드롭아웃) |
| QK-norm, 출력 logit 표류, z-loss | Dehghani 외 2023(ViT-22B), Wortsman 외 2023 `small_scale_proxies`, Chowdhery 외 2022(PaLM) | **새 기법이 아니라 이 조합을 혼합 모달 설정에 적용**한 것. 논문 §2.3은 이를 "novel modifications"라 부르지만 QK-norm과 z-loss는 위 선행 연구의 것 |
| 노름 재배치(post-norm 계열) | Swin Transformer(Liu 외 2021), Swin v2(2022) | v2에서 Swin v2 인용 추가. 34B에서만 사용 |
| 늦은 융합(late fusion) | Flamingo(Alayrac 외 2022), LLaVA, IDEFICS | 대조군(§5.2 표 7). Chameleon은 별도 비전 인코더·디코더가 없다 |
| 이해 데이터와 정렬 | LIMA(Zhou 외 2023), Llama-2-Chat 안전 데이터, Rainbow Teaming | 소량 고품질 SFT |

## 2. 가까운 대안과의 관계

- **Gemini(Gemini 외 2023)**: 논문이 "가장 비슷하다"고 하는 모델입니다. 둘 다 이산 early fusion이지만 Gemini는 별도 이미지 디코더를 쓴다고 서술합니다(§6). 이 서술은 공개 기술 보고서에 근거한 것이어서 이번에 확인하지 않았습니다.
- **Transfusion(2408.11039, Meta, `../transfusion/`)**: 같은 그룹이 이산 토큰 대신 **연속 VAE 잠재 패치 + diffusion 손실**로 한 Transformer에서 이미지를 만듭니다. 그쪽 분석은 같은 FLOPs에서 Transfusion이 FID에서 훨씬 낫다고 보고하되 대조군은 **Meta가 공개한 Chameleon이 아니라 자체 재구현**(같은 VAE에 양자화 층만 바꿈)이라는 점, 동등 FLOP에서 이미지 수가 4배 다르다는 점, 25점이 5개 모델 군집이라 구간이 넓다는 점을 적었습니다. 따라서 "이산 토큰이 연속 패치보다 스케일링이 나쁘다"는 근거는 **Chameleon 논문이 아니라 Transfusion 쪽에 있고**, Chameleon 논문 자체에는 이미지 생성의 정량 지표가 없습니다(`03` §1.5).
- **Emu3(2409.18869)** 등 이후 이산 토큰 통합 모델과 Janus(158번, 이해용·생성용 인코딩 분리)는 `reading_list.md` 7축 목록에 있습니다. 이 분석에서는 읽지 않았고 비교하지 않았습니다.
- **공개 가중치**: 논문 발표 뒤 Meta가 7B와 30B 가중치(Chameleon Research License, 비상업)를 공개했습니다(저장소 `chameleon/download_data.py`가 `7B,30B` 선택지를 둠). 논문의 "34B"와 저장소의 "30B"가 같은 모델인지는 설정 파일이 승인 뒤 다운로드라 확인하지 못했습니다(`04` D4).

## 3. 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `../small_scale_proxies/` | QK-norm과 z-loss의 출처 분석. 그쪽은 `log²Z` z-loss의 기울기 식(`(p−onehot)+2c·logZ·p`)과 "qk-layernorm이 attention logit을 γ_qγ_k√d_h 이하로 묶는다"는 식을 검산했고, 4.8B 발산을 최대 logit 추세로 예측한 한 건을 확인했습니다. Chameleon §2.3의 안정화 기법 둘은 이 논문에서 온 것이라 **기법 자체의 효과는 그쪽이 더 직접적인 근거**이고, Chameleon은 혼합 모달에서의 사용 사례입니다 |
| `../transfusion/` | 위 2절. 같은 Meta 그룹의 연속 대안과 동등 FLOP 비교의 한계 |
| `../massive_activations/` | 출력 노름·내부 활성의 크기 성장. Chameleon의 "출력 노름이 발산을 예측한다"(그림 5a)와 같은 계열의 관찰이나 정의와 측정이 다릅니다(마지막 층 출력 노름 대 특정 차원의 극단값) |
| `../eval_error_bars/` | 평가 표준오차(CLT, 군집, 짝지은 차이). 이 분석의 `03` §3·§5의 구간 계산이 같은 기준을 따릅니다 |
| `../llava/`, `../blip2/`, `../cambrian1/`, `../qwen2_vl/`, `../paligemma/` | late fusion 계열 VLM의 기준. Chameleon은 이들과 달리 이해 벤치마크(표 7)가 3개뿐이고 MMBench·MMMU 같은 최근 표준 벤치마크가 없습니다 |

## 4. 이 논문 이후 확인·수정된 것(이 분석이 직접 확인한 범위만)

- 사람 평가 프롬프트 1,048개는 공식 저장소에 공개되어 있고 **논문과 수·범주 분포가 정확히 일치**합니다(`03` §6).
- 모델 응답, 평가자 응답, 원 점수는 공개되지 않아 표 11–14와 그림 9·10은 재집계할 수 없습니다.
- 안정화 요소별(특히 z-loss) 절제는 논문에도 저장소에도 없습니다.
