# 02. 계보와 관련 연구, 자료 표

## 1. 계보: 이 논문이 이어받은 것과 바꾼 것

| 구성 요소 | 출처(논문 번호) | Janus에서 달라진 점 |
|---|---|---|
| 이해 모델의 구조(비전 인코더 + 어댑터 + LLM) | LLaVA [51, 50] | 어댑터가 2층 MLP이고 인코더는 SigLIP-L/16-384 [92]. 구조 자체는 LLaVA 계열 그대로 |
| 이산 토큰 통합 모델 | Chameleon [77](VQ 토크나이저 하나로 이해·생성), LWM [52], Show-o [86], VILA-U [85] | **이해와 생성의 입력 인코더를 분리.** 출력은 전체 자기회귀 이산 토큰이라 Chameleon과 같은 계열 |
| 외부 확산 모델을 붙이는 방식 | Emu [75], NExT-GPT [84], SEED-X [29], DreamLLM [21] | 논문은 "LLM이 직접 이미지를 만들지 못하므로 진정한 통합이 아니다"라고 구분(§1) |
| 이미지 토크나이저 | LlamaGen [73]의 VQ-16(코드북 16,384, 임베딩 차원 8, 16배 다운샘플) | 그대로 사용. 생성 품질의 상한이 이 토크나이저의 재구성에 묶임(논문 §3.5가 MoVQGAN 등 교체를 확장으로 제시) |
| 생성 학습 커리큘럼 | PixArt-α [9]: ImageNet으로 픽셀 의존성, 이후 일반 T2I | Stage II 첫 120K 스텝을 ImageNet만(생성 스텝의 66.7%). 후속 Janus-Pro가 이것이 비효율이라 고침 |
| 추론 시 CFG | [8, 26, 73] (이 저장소 `../classifier_free_guidance/`) | 이산 토큰 로짓에 `l_u + s(l_c - l_u)`, s = 5. 확산의 ε 외삽이 아니라 로짓 외삽 |
| 데이터 | ShareGPT4V [10], ImageNet-1k [18], DeepSeek-VL [55]의 표·차트, 자체 생성 데이터 2M·4M(비공개) | 생성 데이터가 비공개라 재현 불가 |

## 2. 가까운 대안과의 관계

- **같은 방향의 이산 토큰 통합 모델:** Chameleon은 입력도 같은 VQ 토큰이라 이해가 약하다는 것이 Janus의 출발점입니다. 이 저장소에서 Chameleon(157)은 아직 분석 중이라 비교는 157이 끝난 뒤 보강합니다.
- **연속 패치 통합 모델 Transfusion** (`../transfusion/`): 생성에 확산 손실을 쓰고 이미지 블록 안은 양방향이며 한 인코더(패치 임베딩)를 이해·생성이 공유합니다. Janus-Pro의 GenEval 표는 Transfusion 0.63을 Janus 0.61 옆에 둡니다(Pro Table 4). 두 모델은 인코더 분리 여부, 손실(이산 CE 대 확산), 마스크(전체 인과 대 이미지 안 양방향)가 모두 다르므로 GenEval 값 하나로 "분리 대 공유"를 말할 수 없습니다.
- **후속:** JanusFlow(arXiv:2411.07975, 생성에 rectified flow, 저장소 README가 안내)와 Janus-Pro(arXiv:2501.17811, 1B·7B로 확대, 학습 단계·데이터 조정)는 인코더 분리를 유지합니다(JanusFlow는 저장소 코드의 `vision_und_enc_model`·`vision_gen_enc_model`, Janus-Pro는 보고서 §2.1). Janus-Pro는 Janus의 한계를 직접 적습니다(`04` C8).
- **인코더 분리의 다른 형태:** 이 저장소의 `../perception_encoder/`는 한 인코더의 층마다 최적 과제가 다르다는 것을 보이고, `../prismatic_vlms/`·`../cambrian1/`은 여러 인코더를 합치는 설계(이해 쪽 인코더 선택)를 비교합니다. Janus의 분리는 "과제(이해 대 생성)별 인코더"이고 이 분석들의 합치기는 "과제 하나를 위한 여러 인코더"라 방향이 다릅니다.

## 3. 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 |
|---|---|
| `../transfusion/` | 위 비교. 이해·생성 통합의 다른 쪽(연속, 확산 손실). 같은 표본 오차 점검 틀(단일 실행, 평가 설정 변화 크기)을 이번에도 적용 |
| `../siglip/` | Janus의 이해 인코더. SigLIP-L/16-384는 시그모이드 손실로 사전학습된 대형 인코더라 B의 증류 토크나이저(ImageNet 40 에폭 + 5천만 장)와 사전학습 규모가 다름(`03` §6) |
| `../clip/` | 인코더가 의미를 담는 이유(언어 감독). 절제 A(VQ)가 이해에서 거의 우연 수준인 이유와 이어짐 |
| `../llava/`, `../prismatic_vlms/`, `../cambrian1/`, `../paligemma/`, `../qwen2_vl/` | 이해 쪽 구조·평가 설정의 기준. 표 2의 LLaVA-v1.5 7B 수치는 `../llava/` 계열의 보고값 |
| `../perception_encoder/` | "한 인코더의 특징이 과제마다 다른 층에서 최적"이라는 결과. Janus가 분리의 근거로 드는 "이해와 생성이 다른 표현을 요구한다"의 인코더 쪽 증거 |
| `../classifier_free_guidance/` | 추론의 CFG. 이산 로짓 버전에서 s = 5가 어떻게 정해졌는지는 논문에 없음 |
| `../eyes_wide_shut/` | 시각 인코더의 결함이 이해 오류로 이어진다는 틀. A의 이해 성능이 우연 수준에 가까운 것(MMMU 24.7)을 읽을 때 참고(인과는 이 논문에서 검증되지 않음) |
| `../sd3_rectified_flow/`, `../ddpm/` | JanusFlow 쪽(생성 손실을 확산류로 바꾼 것)과 대조 |

## 5. GitHub·자료 표

| 항목 | 값 (2026-12-25, `gh api`) |
|---|---|
| 저장소 | `deepseek-ai/Janus` |
| 코드 라이선스 | MIT(`LICENSE-CODE`) |
| 모델 라이선스 | DeepSeek License Agreement 1.0(`LICENSE-MODEL`) |
| 별 / 마지막 push | 17,771 / 2025-02-01 |
| 받은 커밋 | `1daa72fa409002d40931bd7b36a9280362469ead` (2025-02-01), 얕은 clone 16 MB |
| 코드 범위 | 이해·생성 **추론**(`inference.py`, `generation_inference.py`, `janus/models/`)과 JanusFlow 코드. **학습·평가·절제 코드는 없음** |
| 가중치 | HF `deepseek-ai/Janus-1.3B`(받지 않음. 설정 `config.json` 2 KB만 읽음) |
| 이해 평가 코드 | VLMEvalKit PR #541(`Add Janus-1.3B`, 2024-10-23 병합). 저장소 README가 "논문의 이해 결과를 재현하는 평가 코드"라고 안내 |
| 후속 보고서 | `janus_pro_tech_report.pdf`(저장소에 포함, 2.8 MB, arXiv:2501.17811) |
