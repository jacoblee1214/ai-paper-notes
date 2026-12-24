# OVGGT (arXiv:2603.05959, ECCV 2026 스포트라이트) 분석 노트

Lu, Chen, Hsu, Jhong, Cheng, Chen(국립대만대, 국립대만과학기술대)의 "고정 예산 KV 캐시로 긴 영상을 처리하는 스트리밍 VGGT"를 논문 표와 공식 코드(`VAISR/OVGGT`, 커밋 `43304e4`)로 다시 확인했습니다. 모델 추론, 가중치·데이터 다운로드, 코드 실행, 설치, API 호출은 하지 않았습니다. 논문은 `https://arxiv.org/abs/2603.05959`, 프로젝트는 `https://vaisr.github.io/OVGGT/`, 코드는 `https://github.com/VAISR/OVGGT`에서 볼 수 있습니다.

## 요약

- "O(1)"은 GPU KV 캐시와 프레임당 전역 어텐션에서만 산술로 맞습니다. B = 200K는 24층 합계라 캐시 0.82 GB(층당 평균 8프레임 분량)이고 약 8프레임 뒤부터 상수입니다. 논문의 "B = 200K가 약 10 GB"는 산술과 맞지 않고 10 GB는 전체 예약 VRAM입니다. 총 계산량과 호스트 결과 보관(코드 기본)은 길이에 선형이고 자세 오차는 길이에 L^0.6-0.9로 계속 늘어납니다.
- 전체 캐시(StreamVGGT)보다 오차가 낮은 구간이 있습니다(7-Scenes 200프레임 Acc -37%, KITTI 100프레임 Abs Rel -23%). 그러나 같은 예산의 최근 창 + 첫 프레임 기준선이 없어 이득의 원인이 분리되지 않습니다.
- 표 1 36칸 중 Ours는 단독 1위 21칸, 공동 1위 9칸, 뒤지는 6칸(모두 NRGBD 300-500프레임의 Comp·NC)입니다. 야외 ETH3D에서 기본 예산 Acc는 StreamVGGT보다 4.5% 나쁘고 예산 400K에서 11% 좋아집니다. NRGBD는 예산이 클수록 나쁩니다.
- 평가 시퀀스 수와 분산이 논문에 없고 하이퍼파라미터를 평가 벤치마크에서 골랐습니다. 평활 α 효과는 0.001-0.002, K_max 1-10 차이는 0.5%입니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 결과, 주장, 판본과 학회 |
| `analysis/02_prior_work.md` | 계보, 가까운 대안, 자료 표 |
| `analysis/03_analysis.md` | 재계산, KV 캐시·MAC 산술, 정확도 대가, 통계 점검 |
| `analysis/04_code_verification.md` | 코드 대조 D1-D10, 주장 검증 C1-C8 |
| `analysis/verify_tables.py`, `cache_cost.py`, `plot_figures.py` | 표 재계산, 산술, 그래프 |
| `analysis/*_results.json` | 결과(집계값만) |
| `report/figures/` | 우리가 그린 그래프 4장 |

## 재실행

```bash
# numpy, matplotlib 필요
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/verify_tables.py   # 표 재계산, 길이별 이득, ATE 지수 적합, 민감도
python3 -I analysis/cache_cost.py      # KV 캐시, MAC, 타이밍, 호스트 메모리 산술(추정)
python3 -I analysis/plot_figures.py    # 그래프(먼저 위 두 스크립트를 실행)
```

`verify_tables.py` 안의 표 값은 논문 PDF에서 손으로 옮겼으니 원문과 대조해 쓰세요. `cache_cost.py`의 값은 bf16, 폭 1024, 518x392, 전역 어텐션 24층 가정과 논문 그림 1, 6에서 읽은 FPS·VRAM(오차 0.5)에 기댄 추정이고 측정이 아닙니다.

## 출처와 라이선스

논문 그림은 쓰지 않았습니다(arXiv 라이선스가 비독점 배포이고 그림 대부분이 실제 이미지 위 점군 시각화입니다). 공식 코드(라이선스 NOASSERTION, LICENSE.txt는 CC BY-NC-SA 4.0 표기)와 체크포인트는 옮기지 않았고 결과 JSON은 우리가 계산한 집계입니다.
