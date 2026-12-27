# ScholarCatalyst (arXiv:2610.02202) 분석 노트

*ScholarCatalyst: A Benchmark for Retrieving Papers That Inspire New Research* (arXiv v1, 2026-10-01)를 공개 라벨 재계산, R@20 차이의 표본 오차 검토, 라벨링 절차와 코퍼스 구성 점검, 공식 코드 정적 대조로 분석한 자료입니다. 논문 원문 PDF, 공식 코드, 데이터셋은 넣지 않았습니다 (논문과 데이터 라이선스는 아래).

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 구성, 실험, 쟁점 |
| `analysis/02_prior_work.md` | 계보, 자료 표, 학회 |
| `analysis/03_analysis.md` | 재계산, 차이의 표본 오차, 풀링 편향, 코퍼스 구성, 라벨링 절차 |
| `analysis/04_code_verification.md` | 논문 대 코드 대조, 주장 검증 |
| `analysis/recompute.py` | 재계산 (numpy, 수 초) |
| `analysis/plot_figures.py` | 그래프 두 장 (matplotlib) |
| `report/figures/` | 우리가 그린 그래프 두 장 |

## 재실행

```bash
pip install numpy matplotlib
mkdir -p data/rels
B=https://huggingface.co/datasets/ScholarCatalyst/ScholarCatalyst/resolve/main
curl -sL $B/queries.jsonl -o data/queries.jsonl
curl -sL $B/rels/core_query.jsonl -o data/rels/core_query.jsonl
curl -sL $B/rels/subfield_query.jsonl -o data/rels/subfield_query.jsonl
python3 -I analysis/recompute.py
python3 -I analysis/plot_figures.py
```

## 출처와 라이선스

- 논문은 arXiv에 CC BY 4.0으로 공개되어 있습니다. 이 자료에는 논문 그림을 넣지 않고 우리가 그린 그래프만 넣었습니다.
- 공식 코드와 데이터셋은 CC BY-NC 4.0입니다. 이 자료에는 넣지 않았고 코드를 실행하지도 않았습니다.
