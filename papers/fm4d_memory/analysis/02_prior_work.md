# 02. 계보와 관련 분석: PersistBench

## 1. 계보

```
인지과학: 물체 영속성(Baillargeon 1987), 시공간 연속성(Spelke 1992), 외형 기반 개체화(Xu & Carey 1996)
        │  (기억을 영속성·운동·외형으로 나누는 근거, 2절 "Visual memory in cognitive science")
        ▼
참조 없는 영상 평가: VBench, WorldScore, WCS ── 화소·내적 일관성 (일반 영상 품질)
복원 평가: PSNR·SSIM·LPIPS (held-out view)  ── 렌더링 충실도
VLM 공간기억: VSI-Bench, VSI-SUPER           ── 텍스트 질의응답
동시 연구: Ma 외 "Out of sight, out of mind?"(상태 진화), LiveWorld(시야 밖 동역학)
        │
        ▼
PersistBench = 360° 영상을 전지적 정답으로 쓰는 참조 기반·물체 중심 평가
  (SAM2 추적 + VLM 존재 판정 + 마스크 중심 거리 + DINOv2 마스크 풀링)
```

기여는 모델이 아니라 **평가 설계**입니다. 새 아이디어는 (i) 같은 360° 장면에서 입력과 참조를 분리해 시야 밖 정답을 만드는 것과 (ii) 그 정답 위에서 기억을 영속성, 운동, 외형 세 지표로 쪼개는 것입니다.

## 2. 구성 요소별 출처

| 구성 요소 | 출처 | 역할 | 이 저장소 분석 |
|---|---|---|---|
| 360° 영상 | 360-1M (Wallingford 외, NeurIPS 2024), Argus (Luo 외, ICCV 2025)의 수집 절차 | 입력·참조 쌍의 원천 | 없음 |
| 카메라 자세 | ViPE (Huang 외), GeoCalib (ECCV 2024) | 정답 카메라 궤적 | 없음 |
| 물체 발견 | Qwen3-VL-Plus | 클립당 5프레임에서 정적·동적 물체 선택 | 없음 |
| 물체 추적(데이터) | SAM3 (ICLR 2026) | 360° 영상의 인스턴스 추적 | `sam3/` |
| 마스크 정제·평가 추적 | SAM2.1 Large | 참조 마스크 정제, 모델 출력에서 물체 추적 | `sam2/` |
| 초기 매칭 | DINOv3-L/16 | 첫 가시 프레임에서 물체 위치 찾기 | `dinov3/` |
| 외형 특징 | DINOv2-L/14 (코드는 레지스터 포함 `dinov2_vitl14_reg`) | App 지표 | `dinov2/` |
| 존재 판정(VLM) | Qwen3.8-27B | Perm의 VLM 항 | `llm_as_judge/` |
| 카메라 궤적 최적화 | B-spline, L-BFGS-B | 보임/안 보임 일정을 만족하는 궤적 | 없음 |
| 지표 설계 | 지수 감쇠·크기 정규화 거리는 Ronchi & Perona (ICCV 2017, 다인 자세 추정 오차 진단)의 정규화 방식을 따른다고 3.2절이 인용함(논문 [62]. 어느 식을 가리키는지는 확인하지 않음) | Cont | 없음 |

## 3. 가까운 대안

| 대안 | 무엇을 측정하나 | PersistBench와의 차이 |
|---|---|---|
| WorldScore (Duan 외, ICCV 2025) | 월드 생성의 제어성·품질·동적 | 참조 없음, 물체 단위가 아님. 논문 부록 C.8이 12개 방법 순위에서 상관이 0 이하인 칸이 절반 이상이라고 보고 |
| VBench 계열 | 영상 품질 다차원 | 화소·내적 일관성 |
| VSI-Bench, VSI-SUPER | VLM의 공간 기억 질의응답 | 텍스트로 환원, 시각 출력이 아님 |
| 복원 벤치(Mip-NeRF 360, 동적 NVS reality check) | held-out view 렌더링 충실도 | 물체 중심이 아님 |
| Ma 외 (state evolution), LiveWorld | 시야 밖 동역학, 물체 영속성 | 논문이 "동시 연구"로 가장 가깝다고 인정하며 참조 기반·다면 평가라는 점을 차별점으로 제시 |

## 4. 이 저장소와 연결되는 분석

| 폴더 | 관계 |
|---|---|
| `point4d/` | 장기 4D 운동 재구성. PersistBench는 점 구름을 내는 모델을 범위 밖으로 두었고(2절), 점 추적·재구성 계열의 "기억"은 렌더링 인터페이스를 붙여야 평가할 수 있습니다 |
| `vggt/`, `dust3r/`, `pi3_geometry/` | 정적 다시점 기하 모델. 논문은 DUSt3R류를 "렌더 가능하지 않은 출력"으로 분류해 평가하지 않았습니다. 비교 조건(집계 방식, 초기화) 점검의 틀은 `pi3_geometry/`가 먼저 정리했습니다 |
| `ovggt/` | 스트리밍 기하 모델의 상수 비용 KV 메모리. CUT3R 같은 재귀 상태 모델은 PersistBench에서 Perm 3.14%(정적)로 가장 낮아 "상태가 있어도 기억하지 않는다"는 사례입니다 |
| `cotracker/` | 점 추적기. PersistBench의 추적은 SAM2이고 점 추적기와 다릅니다. 가려짐 뒤에도 점을 유지하는 능력은 비슷한 질문이지만 평가 단위(점 대 물체)가 다릅니다 |
| `sam2/`, `sam3/`, `dinov2/`, `dinov3/` | 지표에 쓰인 도구. 모델 교체 절제가 순위를 대체로 유지한다는 논문 주장(부록 C.5)의 입력입니다 |
| `benchmark_health_index/`, `eval_error_bars/`, `quantifying_variance/`, `llm_as_judge/` | 벤치마크 점수의 표본 오차, 판정자 의존성을 점검하는 틀. 이 폴더의 `03` §3–§8이 같은 틀로 PersistBench를 점검합니다 |
| `lingbot_map/`, `depth_anything_3/` | 기하·지도 모델. DA3는 CogNVS, GEN3C의 깊이 추정기로 쓰입니다(부록 F.1) |

## 5. 자료 표

| 자료 | 주소 | 라이선스 | 크기·별 | 마지막 갱신 | 메모 |
|---|---|---|---|---|---|
| 평가 코드 `PersistBench` | github.com/guangzhaohe/PersistBench | MIT | 2.4 MB, 별 2 | 2026-10-05 (커밋 `c888e25`) | 사용자 모델 추론·평가·집계. 논문 기준선 코드는 "공개 예정" 체크리스트(미완) |
| 데이터 생성 `PersistBenchDataGen` | github.com/guangzhaohe/PersistBenchDataGen | MIT | 34 MB(clone), 별 2 | 2026-10-02 (커밋 `0b243d4`) | 360° 영상에서 쌍을 만드는 파이프라인. 예시 두 개 포함 |
| 데이터 `PersistBenchDataset` | huggingface.co/datasets/therealguangzhaohe/PersistBenchDataset | CC BY-NC 4.0 | 주석 parquet, `data.db`, 레시피(`recipes/*.npz`) | 2026-10-05 | 영상은 YouTube에서 `yt-dlp`로 다시 받아 재구성하는 방식(원본 영상은 배포하지 않음). 2027-01-02에 `data.db`(2.3 MB)만 받아 집계함(`03` §8.1), 원자료는 공개본에 넣지 않고 파생 통계만 넣음 |
| 리더보드 Space | huggingface.co/spaces/therealguangzhaohe/PersitBenchLeaderboard | 명시 없음 | 점수 CSV 4.9 KB, 사례 목록 137 KB | 2026-10-05 | 표 1과 같은 수치에 **유효 사례 수**가 붙은 `scores.csv` 포함 |
| 프로젝트 페이지 | guangzhaohe.com/persistbench | — | — | — | 표 1(정적) 재게시, 시각화 |

- 데이터는 YouTube 원본을 사용자가 다시 내려받는 구조라, 영상이 삭제되면 사례가 사라지거나 `success`가 달라질 수 있습니다. 코드 문서에는 삭제된 영상의 처리 규칙이 없습니다(`persistbench dataset download`가 실패한 사례를 다루는 방식은 확인하지 못했습니다).
- 리더보드 Space의 `audit.json`은 24개 보고서(12개 모델 × 정적·동적)와 사례 24,000개를 점검해 표 1의 138개 수치가 불일치 0이라고 적습니다. 이것은 **저장된 프레임 점수를 다시 평균한 점검**이지 모델과 판정자를 다시 돌린 것이 아닙니다(`04` D6).
