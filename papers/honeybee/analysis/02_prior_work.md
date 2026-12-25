# 02. 계보와 관련 연구

## 1. 계보 (연결기 설계의 세 갈래)

| 갈래 | 대표 | 토큰 수 | 국소성 | 이 논문의 위치 |
|---|---|---|---|---|
| 선형·MLP 투영 | LLaVA, LLaVA-1.5, Shikra | M = N 고정 | 일대일이라 보존 | 기준선(표 3 B4, 표 8, 표 9). 2층 MLP는 선형과 같고 6층은 약간 낮음(표 9) |
| 질의 기반 압축 | Flamingo 리샘플러, BLIP-2 Q-Former, MiniGPT-4, mPLUG-Owl, Qwen-VL, InstructBLIP | M 자유 | salient 영역에 쏠린다고 이 논문이 주장 | 기준선 "리샘플러"(표 3 B2·B5, 표 8, 9) |
| **지역성을 넣은 압축** | **Honeybee C-/D-Abstractor** | M 자유(제곱수) | 합성곱 또는 deformable attention으로 보존 | 제안 |

- **구성 요소별 출처**(논문 §3.2, 부록 B): C-Abstractor = ResNet 블록(논문이 "ResNet [51]"로 인용한 문헌은 ResNeXt, Xie 외 2017) + squeeze-excitation([19]) + 적응 평균 풀링. 합성곱 변형 비교 대상은 ConvNeXt([37])와 표준 3×3 합성곱([49], VGG). D-Abstractor = Deformable DETR의 deformable attention([67]) + 두 초기화 기법(저자 신규). 학습 레시피: 템플릿은 LLaVA-1.5([33])에서, 세분화된 템플릿은 FLAN류([50])에서, Adam β2 = 0.98은 Qwen-VL([2])에서 가져옴(공식 코드 `configs/default.yaml` 주석).
- **가까운 대안과의 차이**: 리샘플러는 질의 M개가 모든 특징에 cross-attention하므로 위치 귀납 편향이 없고, C-Abstractor는 입력을 2D 격자로 복원해 3×3 합성곱(RegNet 스테이지)으로 이웃을 섞은 뒤 격자 풀링하므로 위치 순서가 구조에 들어 있습니다. 이 차이가 "국소성"의 정의이고, 논문은 이를 정량 지표로 정의하지 않습니다(`03` §6).

## 2. 이 저장소의 다른 분석과의 관계

| 폴더 | 관계 | 이 논문과 대조할 점 |
|---|---|---|
| `llava/` | 선형 연결기 + 지시 튜닝의 원형. Honeybee의 템플릿·데이터 일부(LLaVA150K)와 LLaVA-1.5 기준선 | Honeybee 표 1·6의 "Previous SoTA"가 LLaVA-1.5(13B, 336px, 576토큰, 1 에폭 665K 지시 + 558K 정렬)입니다. 학습 자료량은 Honeybee 긴 일정이 사전학습 약 92배, 지시 약 1.9배(`03` §7) |
| `blip2/` | Q-Former(질의 32개) 압축 연결기의 원형 | 리샘플러·Q-Former 계열이 "토큰 수 유연성은 주지만 공간 정보가 줄 수 있다"는 이 논문의 전제를 BLIP-2 분석의 토이(질의 수가 늘면 위치 정확도가 크게 오름)가 방향 면에서 뒷받침합니다 |
| `cambrian1/` | 36토큰 압축 비교(표 5)에서 **C-Abstractor를 기준선으로 평가**한 후속 연구. SVA가 General +1.1, OCR +5.3, 비전 중심 +2.6으로 앞선다고 보고(`cambrian1` 03 §6). 코드에 `CAbstractor` 구현 있음(D10) | Honeybee가 제안한 연결기의 이후 위치를 보여 주는 독립 평가입니다. 단 Cambrian-1의 비교도 단일 학습입니다 |
| `prismatic_vlms/` | 동일 설정(LLaVA-1.5 재현)에서 설계 선택을 한 번에 하나씩 바꾼 비교(2층 MLP 투영기, 동결/비동결, 융합) | Honeybee의 "선형 ≈ 2층 MLP"(표 9)는 같은 방향입니다. Prismatic은 12개 벤치마크로 MDE 기반 판정, Honeybee는 3개 지표와 구간 없음 |
| `eyes_wide_shut/` | CLIP 시각 특징의 한계(세부 패턴 구분 실패) | Honeybee의 국소성 주장은 연결기 단계만 다루고 인코더 한계는 다루지 않음 |
| `clip/`, `siglip/`, `vit/` | 시각 인코더. 이 논문은 CLIP ViT-L/14의 끝에서 두 번째 층 특징 고정 | 인코더 층 선택의 근거는 표 10(ii) 한 줄뿐(AvgN 70.6 대 70.4) |
| `qwen2_vl/` | 동적 해상도 + 2×2 토큰 병합 MLP로 토큰 수를 줄이는 다른 방식 | 같은 목적(토큰 수 조절)을 인코더 쪽 해상도·병합으로 달성하는 사례. 연결기 설계 대 입력 해상도 설계의 대조 |

## 3. 공식 코드와 자료 표

| 항목 | 값 |
|---|---|
| 저장소 | `github.com/kakaobrain/honeybee` |
| 확인한 커밋 | `68a8d843404b00be65ff16bb149f6a0107c66dff`(기본 브랜치 main, 커밋 17개) |
| 라이선스 | 코드 Apache-2.0(`LICENSE.apache-2.0`), 사전학습 가중치 CC-BY-NC 4.0(`LICENSE.cc-by-nc-4.0`). GitHub API의 license 필드는 NOASSERTION |
| 별 / 포크 | 472 / 23 (2026-12-25 `gh api`) |
| 생성 / 마지막 push | 2023-12-06 / 2024-05-10 (이후 갱신 없음) |
| 크기 | clone 23 MB(`repo/`, gitignore). 실행·설치 안 함 |
| 구성 | `honeybee/`(모델 382줄, 투영기 `projectors/`: 선형·MLP `projectors.py` 177줄, 리샘플러 520줄, D-Abstractor 369줄), `configs/`(Hydra), `pipeline/`, `tasks/`(MMB, MME, SEED, SQA, LLaVA-Bench, MM-Vet, MMMU, POPE, OwlEval) |
| 체크포인트 | README에 PT/FT tar.gz 링크(7B·13B, M144·M256·M576). 크기는 확인하지 않았고 받지 않음 |
| 데이터 | 학습 데이터는 저장소에 없음(COYO100M 필터 부분집합, BlipCapFilt 등은 외부 다운로드). 평가 코드는 있음 |

## 4. 이후 문헌 (이 세션에서 직접 확인한 범위)

- 직접 확인한 것: `cambrian1/`의 점검(위 표), 이 저장소 `llava/`, `blip2/`, `prismatic_vlms/` 분석.
- 이 세션에서 열지 않은 것: MobileVLM V2(LDPv2), 이후 Honeybee 인용 논문 전반. 이들과의 정량 비교는 하지 않았습니다.


