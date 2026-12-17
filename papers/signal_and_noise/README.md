# Signal and Noise (arXiv:2508.13144) 분석 노트

*Signal and Noise: A Framework for Reducing Uncertainty in Language Model Evaluation*(Heineman 외, NeurIPS 2025 스포트라이트)을 저자가 공개한 평가 결과(HF allenai/signal-and-noise의 core 24 MB, random_seeds 3.4 MB)로 다시 계산한 자료입니다. 신호 정의 점검, SNR과 결정 정확도의 상관(과제 단위 부트스트랩), 체크포인트 평균, MMLU 부분집합 선택(교차 적합), 표 4의 잡음 이상치, 표 2의 n 논증, 시드 잡음 상관, 표 사이 일관성을 확인했고 공식 코드(Apache-2.0)는 정적으로만 읽었습니다. **모델 추론, 학습, 합성 시뮬레이션, 코드 실행, 설치는 하지 않았습니다.** 그림은 모두 직접 그린 것이고 원문 PDF와 받은 데이터는 넣지 않았습니다. 원문은 arxiv.org/abs/2508.13144(CC BY 4.0)에서 받을 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 헤드라인 결과와 근거 위치, 한계 |
| `analysis/02_prior_work.md` | 계보, 관련 분석, 자료 표 |
| `analysis/03_analysis.md` | 재계산과 통계 검정 |
| `analysis/04_code_verification.md` | 논문과 코드 차이 D1-D7, 주장 검증 C1-C9 |
| `analysis/*.py`, `*_results.json`, `*.csv` | 재계산 스크립트와 결과 |
| `report/figures/` | 그래프 |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p data && cd data
curl -L -o core.parquet https://huggingface.co/datasets/allenai/signal-and-noise/resolve/main/data/core-00000-of-00001.parquet
curl -L -o random_seeds.parquet https://huggingface.co/datasets/allenai/signal-and-noise/resolve/main/data/random_seeds-00000-of-00001.parquet
cd ..
curl -L -o paper/paper.pdf https://arxiv.org/pdf/2508.13144v1 && pdftotext -layout paper/paper.pdf paper/paper.txt
python3 -I analysis/parse_tables.py && python3 -I analysis/recompute_small_scale.py && python3 -I analysis/recompute_interventions.py
python3 -I analysis/noise_checks.py && python3 -I analysis/table_checks.py && python3 -I analysis/plot_figures.py
```

각 스크립트는 CPU에서 수 초이고 메모리는 약 350 MB 이하입니다(numpy, pandas, pyarrow, scipy, matplotlib 필요).

## 출처와 라이선스

논문은 CC BY 4.0, 공식 코드는 Apache-2.0, 평가 결과는 Ai2 사용 지침(연구·교육 용도)을 따릅니다. 이 폴더의 분석과 스크립트는 공개 평가 결과를 다시 계산한 것입니다.
