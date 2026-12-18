# Measuring AI Ability to Complete Long Software Tasks (arXiv:2503.14499) 분석 노트

*Measuring AI Ability to Complete Long Software Tasks*(Kwa 외, METR, NeurIPS 2025 포스터)의 50% 시간 지평과 배가 시간을 저자 공개 실행 자료(`METR/eval-analysis-public`, 커밋 52cb829)로 다시 계산한 자료입니다. 식 (1) 재적합, 계층 부트스트랩, 모델 집합·기간별 배가 시간, 가중·SWAA·난이도 정의 민감도, 사람 baseline 구성, 표 7·그림 3·표 2 재계산을 담았습니다. **모델 호출, 학습, 합성 시뮬레이션, 설치는 하지 않았습니다.** 논문은 arXiv에서 CC BY 4.0이라 그림 1과 3(차트)을 넣었고 직접 그린 그래프 세 장이 더 있습니다. 원문은 arxiv.org/abs/2503.14499에서 받을 수 있습니다. 저자 저장소에는 라이선스 파일이 없어 `runs.jsonl`은 포함하지 않았습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 주장과 근거 위치, 한계, 판본 비교, 학회 확인 |
| `analysis/02_prior_work.md` | 계보, 대안, 공개 자료 표 |
| `analysis/03_analysis.md` | 재적합, 배가 시간과 민감도, 사람 baseline, 과제 구성, 표 2 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C16, 가정 A1-A6 |
| `analysis/*.py`, `analysis/*_results.json` | 재계산 스크립트와 결과 |
| `report/figures/` | 논문 그림 2장, 직접 그린 그래프 3장 |

## 재실행

```bash
git clone --depth 1 https://github.com/METR/eval-analysis-public.git repo   # 커밋 52cb829에서 분석
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd analysis
python3 refit_horizons.py
python3 bootstrap_horizons.py 10000 42 main   # 상위 폴더 .scratch/ 가 있어야 함
python3 doubling_time.py
python3 baseline_stats.py
python3 sensitivity.py
python3 swaa_effect.py
python3 tables_recompute.py
python3 plot_figures.py
```

numpy, scipy, pandas, scikit-learn, matplotlib이 필요하고 CPU에서 각 수 초에서 1분이며 메모리는 약 450 MB 이하입니다. 스크립트는 저장소 폴더 구조(`analysis/`, `repo/`, `.scratch/`)를 가정합니다.

## 출처와 라이선스

논문은 arXiv CC BY 4.0입니다. 이 폴더의 분석과 스크립트는 공개 자료를 다시 계산한 것이며 원문 PDF와 저자 자료는 포함하지 않습니다.
