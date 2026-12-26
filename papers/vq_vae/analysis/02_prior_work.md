# 02. 계보와 관련 연구: VQ-VAE (arXiv:1711.00937)

근거 수준: 앞선 연구는 논문의 인용과 관련 연구 절(§2)에 따릅니다. 이후 연구는 **arXiv API로 확인한 제목·날짜·초록 수준**입니다(2026-12-26). 본문을 읽지 않았으므로 "초록이 주장하는 바"로만 적습니다. 코드 쪽은 GitHub API로 받은 파일을 정적으로 읽은 것입니다.

## 1. 구성 요소의 출처

| 구성 요소 | 출처 | VQ-VAE에서의 역할 |
|---|---|---|
| VAE, 변분 하한 | Kingma와 Welling [23], Rezende 외 [32] | 틀. 사후·사전·디코더 |
| 이산 잠재 VAE의 학습 | NVIL [27], VIMCO [28], Concrete [25]·Gumbel-softmax [19] | 비교 대상. §2가 분산·편향 때문에 연속 VAE와의 격차를 못 좁혔다고 진단 |
| 벡터 양자화, 사전식 학습(k-means) | 고전 VQ. 압축 쪽은 Agustsson 외 [1] (soft-to-hard), Theis 외 [36] (스칼라 양자화) | 코드북 항(식 3의 둘째 항). [1]의 연속 완화는 "디코더가 완화를 역으로 풀어 실제 양자화가 일어나지 않았다"며 처음부터 학습하지 못했다고 §2에 적음 |
| straight-through 추정기 | Bengio, Léonard, Courville [3] | 식 (2)의 기울기 복사 |
| 자기회귀 사전 | PixelCNN [29, 38], WaveNet [37] | 학습 뒤 이산 잠재 위에 적합(§3.3) |
| 강한 디코더에서의 잠재 무시 문제 | VLAE(Chen 외 [7]), PixelVAE [15] | posterior collapse. §1이 [7]의 "최고의 우도는 잠재 없는 강한 디코더"를 인정 |
| 이동 평균 코드북 갱신 | 부록 A.1 (v2에서 추가), 공식 구현 `VectorQuantizerEMA` | 식 (6)–(8), γ = 0.99 |

## 2. 계보 한 줄 정리 (9축, 생성 모델 · 토크나이저)

- **이산 잠재의 원전**: VQ-VAE(2017) → 계층·다중 스케일(VQ-VAE-2, 2019, Jukebox 2020) → 지각·적대 손실과 트랜스포머 사전(VQGAN, 2020) → 개선된 코드북 학습(ViT-VQGAN, 2021) → 이후 변형(RQ-VAE의 잔차 양자화 2022, FSQ의 유한 스칼라 양자화와 MAGVIT-v2의 토크나이저 2023).
- **이 저장소의 분석과의 관계**
  - `../var_nextscale/`(VAR): 다중 스케일 잔차 VQ-VAE 토큰 위의 다음 스케일 예측. 토크나이저가 VQ-VAE의 직계입니다.
  - `../chameleon/`: 이미지를 VQ 이산 토큰 1,024개(코드북 8,192)로 바꿔 텍스트와 같은 어휘로 학습하는 early fusion. "이산 시각 토큰"의 소비자입니다.
  - `../janus/`: 생성 쪽 입력으로 VQ 토크나이저를 쓰고 이해 쪽은 SigLIP으로 분리.
  - `../mar/`: **VQ 없는 AR**. 같은 코드베이스의 VQ-16과 KL-16을 비교한 표 1·2에서 FID 격차의 87–98%가 토크나이저 몫이라는 분해가 있어, 이산 코드북의 복원 한계(rFID 5.87 대 1.43)를 정량으로 보여 줍니다. 이 분석의 `03` §5.1과 `04` C12가 서로 가리킵니다.
  - `../transfusion/`: 이산화 없이 VAE 잠재 패치의 diffusion을 같은 트랜스포머에서 학습하는 반대편 선택.
  - `../ddpm/`, `../dmd/`: 같은 묶음의 확산·증류. 잠재 공간 확산(LDM)의 오토인코더가 KL/VQ 두 갈래를 모두 갖는다는 점에서 이어집니다.

## 3. 이후 문헌이 바꾼 것 (arXiv 초록 수준, 2026-12-26 API 확인)

| 논문 | 초록이 말하는 바 | 이 분석과의 관계 |
|---|---|---|
| Roy 외, *Theory and Experiments on Vector Quantized Autoencoders* (arXiv:1805.11063) | VQ-VAE의 EM 알고리즘과의 연결로 학습하는 대안, CIFAR-10 생성 개선, 비자기회귀 번역 | 부록 A.1의 EMA가 EM의 온라인 판이라는 읽기를 뒷받침(`04` C5) |
| Kaiser 외, *Fast Decoding in Sequence Models using Discrete Latent Variables* (arXiv:1803.03382) | "[1711.00937]에서 영감을 받아" 이산 잠재로 디코딩 병렬화 | 계열 확장 |
| Łańcucki 외, *Robust Training of Vector Quantized Bottleneck Models* (arXiv:2005.08520) | 코드북 학습이 나쁜 초기화와 군집된 인코더 출력의 비정상성에 시달리고, 코드북 학습률 증가와 주기적·데이터 의존적 코드워드 재초기화로 큰 코드북의 사용률을 크게 높임 | 죽은 코드·초기화 문제(`03` §2.5, §3.3, `04` C8) |
| Razavi 외, *Generating Diverse High-Fidelity Images with VQ-VAE-2* (arXiv:1906.00446) | 다중 스케일 계층과 더 강한 자기회귀 사전으로 이전보다 훨씬 일관되고 충실한 표본 | 4.2절의 정성 표본이 "고품질 이미지 생성"으로 확장됨(`04` C7) |
| Dhariwal 외, *Jukebox* (arXiv:2005.00341) | 다중 스케일 VQ-VAE로 원시 음성을 압축하고 트랜스포머 사전으로 음악 생성 | 4.3절 음성 쪽 계승 |
| Esser 외, *Taming Transformers for High-Resolution Image Synthesis* (VQGAN, arXiv:2012.09841) | CNN으로 문맥이 풍부한 어휘(코드북)를 배우고 트랜스포머로 조합을 모델링해 고해상도 합성 | 논문이 "미래 연구"로 둔 더 지각적인 손실의 계승으로 읽히지만, 손실 구성은 초록에 없어 본문 확인이 필요(`04` C7) |
| Yu 외, *Vector-quantized Image Modeling with Improved VQGAN* (ViT-VQGAN, arXiv:2110.04627) | 바닐라 VQGAN 위에서 "코드북 학습"까지 개선해 효율과 복원 충실도 향상 | 코드북 학습의 개선 요구(`04` C8) |
| Ramesh 외, *Zero-Shot Text-to-Image Generation* (DALL-E, arXiv:2102.12092) | 텍스트·이미지 토큰을 한 스트림으로 자기회귀 모델링 | 이산 이미지 토큰의 대규모 소비. 초록에는 토크나이저 세부 없음, dVAE의 세부는 본문 미확인 |
| Lee 외, *Autoregressive Image Generation using Residual Quantization* (RQ-VAE, arXiv:2203.01941) | 기존 VQ는 코드열을 짧게 하면서 고충실도를 내기 어렵다(rate-distortion)고 가정하고 잔차 양자화로 해결 | 단일 코드북의 복원 한계(`04` C9) |
| Zheng와 Vedaldi, *Online Clustered Codebook* (arXiv:2307.15139) | 코드북 붕괴를 "일부 코드벡터만 기울기를 받고 나머지는 죽는 것"으로 정의, 죽은 코드를 인코더 특징 앵커로 갱신 | `03` §2.5의 기계적 원인과 같은 진단(`04` C8) |
| Huh 외, *Straightening Out the Straight-Through Estimator* (arXiv:2305.08842) | 불안정성의 주원인이 임베딩과 코드벡터 분포의 불일치. 코드북 기울기의 희소성과 commitment 손실의 비대칭을 지목, 아핀 재매개화·교대 최적화 제안 | STE의 오차와 commitment 비대칭(`03` §2.2, §2.3, `04` C4) |
| Mentzer 외, *Finite Scalar Quantization: VQ-VAE Made Simple* (arXiv:2309.15505) | 차원을 낮춰 각 차원을 소수의 값으로 반올림(유한 스칼라 양자화), 코드북 붕괴가 없고 commitment 손실·재시드 같은 장치가 필요 없다고 주장하며 VQ와 경쟁력 있는 성능 | 식 (3)의 둘째·셋째 항과 EMA 장치 자체를 없애는 방향(`04` C8, C9) |
| Yu 외, *Language Model Beats Diffusion: Tokenizer is Key to Visual Generation* (MAGVIT-v2, arXiv:2310.05737) | 시각 생성에서 토크나이저가 핵심. 간결한 공통 어휘의 토크나이저로 LLM이 ImageNet·Kinetics에서 확산을 앞섬 | 이산 토큰 AR 경로의 정점(초록 기준)(`04` C9) |

공통된 줄거리: (1) VQ-VAE의 식은 거의 그대로 남고, (2) **코드북 학습과 사용률**이 가장 많이 고쳐진 부분이며, (3) 최근에는 룩업 코드북 자체를 없애거나(FSQ, LFQ) 이산화를 없애는(`../mar/`) 방향이 있습니다.

## 4. 자료 표 (공식 구현, 2026-12-26 `gh api`)

| 자료 | 라이선스 | 별 / 마지막 push | 비고 |
|---|---|---|---|
| `google-deepmind/sonnet` (`sonnet/python/modules/nets/vqvae.py`, v1 브랜치 `cd5b5fa`; v2 브랜치 `1c3b3e4`의 `sonnet/src/nets/vqvae.py`; `examples/vqvae_example.ipynb`) | Apache-2.0 | 9,981 / 2026-12-10, 보관 안 됨 | 논문의 저자 소속(DeepMind)이 공개한 구현의 양자화 층(`VectorQuantizer`, `VectorQuantizerEMA`)과 CIFAR10 예제. **PixelCNN·WaveNet 사전, 음성·비디오 실험 코드는 이 저장소에서 확인하지 못함**(`04` D9). 논문이 이 코드를 공식 구현으로 지정하지는 않았음 |
| `CompVis/taming-transformers` (`taming/modules/vqvae/quantize.py`, `3ba01b2`) | MIT | 2024-07-30 마지막 push | 후속 구현. β 위치가 뒤바뀐 `VectorQuantizer2`의 주석 확인(`03` §2.3) |

받은 파일은 `repo/`(gitignore)에 있고 `gh api`의 원문 그대로이며 실행하지 않았습니다.
