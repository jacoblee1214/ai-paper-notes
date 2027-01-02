# 04. 논문 대 공식 코드 대조와 주장 검증

공식 평가 코드 `guangzhaohe/PersistBench`(MIT, 커밋 `c888e25`)와 데이터 생성 코드 `guangzhaohe/PersistBenchDataGen`(MIT, 커밋 `0b243d4`)을 `repo/`에 얕게 clone해 **정적으로만** 읽었습니다. 실행, 설치, import는 하지 않았습니다. 읽은 파일은 `src/persistbench/_legacy/scores/*.py`(Perm, Cont, App), `_legacy/metrics/persist_bench.py`(엔진), `_legacy/utils/{sam2_utils,image_utils,qwen_utils}.py`, `docs/{metrics,data-format,dataset,validation}.md`, `README.md`, `baselines/`와 `serving/qwen/checkpoint_provenance.json`입니다. 데이터 생성 코드는 목록과 README만 확인했고 최적화 코드는 읽지 않았습니다.

## 1. 공개 범위

| 항목 | 공개 여부 |
|---|---|
| 지표 코드(Perm, Cont, App), 집계, 제출 패키징 | 공개(MIT) |
| 데이터 생성 파이프라인 | 공개(MIT) |
| 데이터 | 주석과 레시피만 공개(HF, CC BY-NC 4.0). 영상은 YouTube에서 `yt-dlp`로 다시 받아 재구성 |
| 논문 기준선 12개의 추론 코드·어댑터 | **미공개.** README 체크리스트 "Release code for baselines in the paper"가 미체크이고 `baselines/`에는 참조 영상을 복사하는 오라클 진단(`reference`)만 있음 |
| 모델별 출력 영상, 사례별 원자료 | 공개되지 않음. 리더보드 Space에 표 1 수치와 유효 사례 수만 있음 |
| 판정자(VLM) | 개발 환경에서 `Qwen/Qwen3.8-27B` 개정 `1d4bf0f`로 고정(`checkpoint_provenance.json`). DashScope API(`qwen3.8-27b`) 또는 자체 서빙(A6000 48GB 두 장) |

## 2. 차이와 일치

### 일치하는 항목

| 번호 | 항목 | 논문 | 코드 |
|---|---|---|---|
| K1 | Cont 식 | 식 4, α = 1.0, 면적 정규화 | `exp(-center_distance / sqrt(average_mask_area))`, 프레임별로 계산해 평균 (`motion_continuity.py`) |
| K2 | 추적 프레임 집계 | 추적된 프레임에서만 Cont·App | 예측 마스크가 비면 그 프레임은 NaN이고 평균에서 제외 |
| K3 | 참조 면적 정규화 | 점수 시작 이후 평균 면적 | `_average_mask_area`가 `track_start_frame_idx` 이후 비NaN 마스크 평균 |
| K4 | App 풀링 | 전체 프레임 특징을 마스크 안에서 평균 풀링 (식 5) | `_GlobalDINOScorer`가 전체 프레임에서 패치 토큰을 뽑아 마스크 격자(영역 보간)로 평균 풀링하고 정규화, 마스크에 패치가 없으면 전체 패치 사용(부록 B와 같음) |
| K5 | Perm | SAM2 ∧ VLM (식 3) | `bitwise_and_exist = min(tracked_available, vlm_visible)`, VLM은 적응적 표집(K = 16)과 인접 라벨 보간 |
| K6 | VLM 프롬프트 | 그림 10 | `VLM_PERMANENCE_PAIR_JUDGE_PROMPT_TEMPLATE`와 같은 내용, 온도 0.0 |
| K7 | 점수 시작 | 첫 가시 프레임 | `track_start_frame_idx = argmax(visible_mask)` |
| K8 | 사례 가중 | 사례 점수에 같은 가중 (표 5 캡션) | 집계가 사례마다 같은 가중이고 NaN 사례는 유효 수에서 제외 (`docs/metrics.md`) |
| K9 | 초기 매칭 | DINOv3로 첫 가시 프레임에서 매칭, 마스크를 "기하적으로 옮김"(부록 B) | DINOv3 특징에서 FFT 상관으로 상자를 찾고 **참조 마스크를 잘라 예측 상자 크기에 맞춰 붙여 넣은 마스크**를 SAM2 첫 프레임 프롬프트로 사용 (`find_best_match`, `place_mask_by_bboxes`) |
| K10 | 표 1 재집계 | — | 저장된 프레임 점수를 다시 평균해 138개 수치를 소수 둘째 자리까지 재현했다고 `docs/validation.md`와 `audit.json`이 적음. 우리도 표 1 ↔ 리더보드 일치를 독립적으로 확인(`03` §1) |

### 차이 D1–D8

| 번호 | 항목 | 논문 | 코드·자료 | 영향 |
|---|---|---|---|---|
| D1 | Cont·App의 모집단 | 표 1은 사례 수 없이 평균만 보고. 표 5 캡션에서만 "3 of 10 cases" | 사례별 결과가 NaN이면 평균에서 빠지고 요약 `summary.json`에 유효 사례 수가 있음. 리더보드 파일 기준 CUT3R 동적 267/1,000 | 높음(`03` §3) |
| D2 | 보임·안 보임 정의 | 본문에 임계값 없음. 4.2절은 "처음 보이고 나중에 떠남", 부록 A.3은 "안 보임 → 보임 → 안 보임" | 입력 뷰 가시성 > 0.7이 보임, < 0.3이 안 보임, **0.3–0.7은 어느 구간에도 속하지 않음**(`data-format.md`) | 중. 구간 경계 프레임이 버려지는데 그 수와 비율이 보고되지 않음 |
| D3 | 첫 예측 마스크 | 3.2절은 SAM2로 예측 물체를 추적한다고만 서술 | 참조 마스크를 매칭 상자에 붙인 마스크가 추적의 시작점이고, 읽은 범위에서는 매칭 점수가 나쁜 사례를 걸러내는 단계가 보이지 않음 | 중. Cont의 첫 구간 오차가 매칭 품질에 좌우되고 모델의 물체 표현이 아님 |
| D4 | Perm의 시간 단위 | 식 3은 T 프레임 전체 평균 | 점수 시작 이후, 구간별(보임·안 보임) 평균. VLM은 최대 16프레임을 표집해 같은 라벨 사이를 채움 | 낮음(서술 차이). 라벨 보간이 짧은 이탈을 놓칠 수 있음 |
| D5 | App 특징 모델 | "DINOv2-L/14" | `dinov2_vitl14_reg`(레지스터 포함)를 `torch.hub.load('facebookresearch/dinov2', ...)`로 불러오고 커밋 고정이 없음 | 낮음–중. 변형과 코드 개정이 달라지면 코사인이 달라질 수 있음 |
| D6 | 재현성 | 표 1은 12개 공개 모델 | 기준선 코드 미공개, `validation.md`가 "real-case validation with fixed checkpoints and serving settings remains pending"이라고 밝힘 | 높음. 표 1의 모델 수치는 저자 보고에 의존하고 독립 재현은 사용자 모델에만 가능 |
| D7 | 점수 규약의 개정 | — | 현재 규약 `default-three-paper-v3`이고, 이전 bounded-v1/v2와 원시 거리(legacy) 결과는 재평가가 필요하다고 명시. 즉 공개 전에 Cont·App 정의가 바뀐 이력이 있음 | 중. 논문 표가 어느 규약 판에서 만들어졌는지는 재집계 점검으로만 확인됨 |
| D8 | 데이터 재구성 | "2,000 high-quality sequences"(5절) | YouTube 영상을 다시 내려받아 재구성하고, 코드가 "source encodes can change, so reconstructed RGB pixels can differ from historical videos"라고 경고. 픽셀 해시 점검 없음 | 중. 영상이 삭제·재인코딩되면 사례가 달라지고 점수가 달라질 수 있음 |

## 3. 주장 검증 C1–C8

| 번호 | 주장 | 판정 | 근거 |
|---|---|---|---|
| C1 | 표 1이 저자 공개 점수와 일치한다 | **확인** | 138칸 불일치 0(`03` §1.1) |
| C2 | 모든 모델이 안 보이는 구간에서 보이는 구간보다 나쁘다 | **확인**(표에서). 해석은 단서가 필요 | 66칸 모두 하락(`03` §1.2). 구간 간 시간 위치와 정적·동적 차이는 통제되지 않음(`03` §2.3) |
| C3 | 명시적 조건화(GEN3C, TrajectoryCrafter, NeoVerse)가 기억이 더 좋다 | **조건부** | 사후에 고른 세 모델에서만 유의(Perm p = 0.03–0.06), 표 1의 Memory 열 기준에서는 유의하지 않음, 프레임 수·해상도·백본 교락(`03` §6) |
| C4 | 정적 기억이 동적 기억을 예측한다 | **약함** | Perm은 상위 8개 모델에서 r = 0.30(구간 −0.51–0.83)(`03` §7.1) |
| C5 | 360° 모델은 동적에서 크게 떨어진다 | **지지되지 않음** | 360°가 아닌 ReCamMaster, NeoVerse도 비슷하게 떨어짐(`03` §7.2) |
| C6 | 지표는 모델 교체·카메라 흔들림에도 순위를 대체로 유지한다 | **대체로 확인** | 표 3의 108개 값 가운데 최소 0.776, 안 보이는 구간 대부분 0.93 이상. 트래커 교체와 회전 우세 부분집합은 보이는 구간 Perm에서 0.78–0.83(`03` §9.3). 순위 상관이라 절대 점수 변화는 보여 주지 못함 |
| C7 | 사람 판단과 잘 맞는다 | **Perm, App 확인. Cont 불확정** | ρ = 0.944, 0.986은 구간이 좁고, Cont ρ = 0.566은 구간이 0을 포함. 설문 45% 제외(`03` §9) |
| C8 | 원인은 학습 데이터 편향이다 | **미검증** | 논문이 "we conjecture"라고 쓰고 데이터 구성을 바꾼 실험이 없음 |
| C9 | 범주마다 점수가 다르고 동물의 Cont가 장식보다 낮은 방법이 있다(부록 E.2, 그림 18) | **지지되지 않음** (범주별 사례 수와 오차가 없음) | R 실행으로 확인(2027-01-02): 공개 메타데이터에서 동적은 사람 883·차량 104·동물 8·장식 5개, 정적은 구조물 655부터 가구 20개까지. 동물 대 장식은 사례 수준 분산 상한으로 약 56 %p 이상 차이가 나야 구분되고, 안 보이는 구간 Cont의 유효 사례는 모델당 동물 약 2–8개, 장식 약 1–5개. 범주 이름은 9개(11칸)로 본문의 "10개"와 다름(`03` §8.1) |

## 4. 인용·후속 사용에 영향을 주는 코드 사실

- 평가 결과는 **지표 코드 + 세 판정 모델(DINOv3, SAM2.1 Large, Qwen3.8-27B 개정 `1d4bf0f`)의 조합**에 묶여 있습니다. 판정 모델이나 추론 환경이 달라지면 같은 영상에서도 점수가 달라질 수 있습니다. 논문이 보인 교체 절제(표 3)는 순위 상관이고 절대 점수의 변화는 아닙니다.
- Perm에서 SAM2 추적이 끊긴 프레임은 VLM 호출 없이 "없음"으로 처리됩니다(`_mark_empty_mask_frames_not_visible`). 그러므로 Perm은 "SAM2가 비어 있지 않은 마스크를 유지한 시간" 위에 VLM 판정을 곱한 값입니다.
- 새 모델을 이 벤치마크에서 평가하려면 `persistbench infer`와 `evaluate`로 2,000개 전부를 처리해야 리더보드 제출이 받아들여지고, 판정자 서빙에 GPU(48GB 두 장)가 필요합니다. **이 맥에서는 재현할 수 없고, GPU가 필요한 재현은 이 저장소 규칙으로 하지 않습니다.**
