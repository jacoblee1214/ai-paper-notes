# Language models scale reliably with over-training and on downstream tasks (arXiv:2403.08540) 분석 노트

Gadre 외(ICLR 2025 포스터)를 검증 모드로 분석한 노트입니다. 저자가 공개한 결과 파일(모델 104개의 손실 JSON, 46과제 평가 JSON, 메타데이터 CSV, 약 1.2 MB)을 받아 식 (4)·(5)의 적합, 그림 5·7·10, 표 2·6·7, 순위 상관을 numpy·scipy로 다시 계산했습니다. **저자 코드는 실행하지 않았고** 학습, 모델 추론, 표본 추출, 가중치 다운로드는 없습니다. 논문은 CC BY 4.0이라 차트인 그림 1, 2, 3, 5를 출처와 함께 넣었고 나머지 그림은 직접 그렸습니다. 원문 PDF와 저자 데이터는 넣지 않았습니다.

## 검증 결과 (요약)

- 표 6의 계수, 그림 5의 92칸, 그림 7·10의 칸, 표 2·7, 그림 12, 순위 상관 0.883, 17과제 선택 규칙이 모두 재현됩니다. 저자 코드의 매개변수화는 논문과 달라 변환이 필요합니다.
- 식 (4)는 5점에 모수 4개(자유도 1)입니다. 6.9B M=20 예측은 M=20 점 4개의 N 외삽이라 과대학습 항과 무관합니다(5번째 점을 27-28개로 바꿔도 4.30/0.73/1.62%).
- 하류 6.9B의 0.05%는 17과제 평균 오차의 이항 표준오차 0.65%p의 3% 크기이고, 손실 단계(C4 -4.3%)와 식 (5) 단계(+5.6%)의 오차가 상쇄한 값입니다. 1.4B 과대학습의 하류 오차는 3.6%, 9.6%, 5.6%이고 표본 오차의 2.6-7.3배입니다.
- "300배 적은 계산"은 6.9B에서 236배이고 하이퍼파라미터 탐색(추정 약 1e21 FLOPs)은 빠져 있습니다. 같은 6.9B 손실 예측이 평가 집합에 따라 0.7%에서 10.3%까지 갑니다.
- 계산 최적 배수 M*(3.4-7.4)는 식별되지 않고 M=20의 손해는 1% 미만입니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험, 한계 |
| `analysis/02_prior_work.md` | 계보, 자료 표, 이후 문헌 |
| `analysis/03_analysis.md` | 재계산과 통계 점검 |
| `analysis/04_code_verification.md` | 코드 대조 D1-D9, 주장 검증 C1-C12 |
| `analysis/ot_lib.py`, `ot_checks.py`, `ot_checks_results.json`, `table4_params.json` | 재구현, 재계산, 결과, 논문 표 4의 구조별 파라미터 수 |
| `analysis/plot_figs.py` | 직접 그린 그래프 |
| `report/figures/` | 논문 그림 1, 2, 3, 5와 직접 그린 그래프 |

## 재실행

```bash
git clone --depth 1 https://github.com/mlfoundations/scaling /tmp/scaling && mkdir -p data && cp -r /tmp/scaling/exp_data/models /tmp/scaling/exp_data/evals /tmp/scaling/exp_data/eval_metadata.csv data/
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 analysis/ot_checks.py && python3 analysis/plot_figs.py
```

실행은 CPU 5초 안팎, 메모리 약 160 MB입니다(numpy, scipy, pandas, matplotlib). 저자 저장소(MIT)의 데이터는 이 노트에 포함하지 않았습니다.

## 출처와 라이선스

논문은 CC BY 4.0입니다. 저자 코드와 결과 파일은 MIT(github.com/mlfoundations/scaling)입니다.
