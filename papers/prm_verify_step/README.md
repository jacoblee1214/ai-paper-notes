# Let's Verify Step by Step (arXiv:2305.20050, ICLR 2024) 분석 노트

*Let's Verify Step by Step* (arXiv v1, 2023-05-31)를 점수 산술과 공개 자료로 검증한 자료입니다. 논문 원문 PDF는 넣지 않았습니다 (arXiv:2305.20050에서 받을 수 있습니다). 논문 그림은 arXiv 라이선스가 CC BY가 아니어서 넣지 않았고, 그래프 세 장은 우리가 PDF의 점을 읽거나 식으로 계산해 새로 그린 것입니다.

## 구현 가능성 (요약)

- **모델 추론, 학습, 가중치 다운로드는 하지 않았습니다.** 최소 구현(`minimal_impl.py`)은 검증기 점수가 주어졌다고 보고 best-of-N과 다수결의 기대 정답률을 정확히 계산합니다(순서통계량 식, 구적법, 다항분포 DP). 반복 시뮬레이션이 아닙니다.
- pytest 54개: 집계 성질, 유한 풀 식 대 모든 부분집합 열거, 이진 검증기와 다수결 대 모든 열 열거, 큰 N의 거동. 수 초에 돕니다(numpy, scipy).

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` | 문제, 방법(절 위치), 주장과 근거 위치, 한계 |
| `analysis/02_prior_work.md` | 계보, 이후 연구, 공개 자료 표 |
| `analysis/03_analysis.md` | 식 유도 검산, 그림 3 판독과 짝 검정 범위, best-of-N·다수결 정확식, 표 1 일치, 2.6배, 공개 라벨 재계산 |
| `analysis/04_claim_verification.md` | 이후 문헌 대조 C1-C10 (초록 수준 표시) |
| `analysis/minimal_impl.py`, `test_minimal_impl.py` | 점수 산술과 정확한 기대 정답률, 시험 |
| `analysis/digitize_figures.py` | 그림 3, 4a, 4b, 6의 벡터 점 판독, 2.6배 재계산 |
| `analysis/benchmark_stats.py` | 500문항 짝 검정 범위, 표 1·3·4 일치 |
| `analysis/prm800k_stats.py` | PRM800K 공개 라벨 분포와 풀이 점수 분석 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 세 장 |

## 재실행

```bash
pip install numpy scipy matplotlib pymupdf pytest
mkdir -p paper data
curl -sL -o paper/paper.pdf https://arxiv.org/pdf/2305.20050
# 공개 라벨 (Git LFS, 50 MB 이하 파일만 받음)
for f in data/phase1_test data/phase1_train data/phase2_test math_splits/test; do
  curl -sL -o data/$(basename $f).jsonl \
    https://media.githubusercontent.com/media/openai/prm800k/7ecc794703b2877f63226f2477a49b34f9b25163/prm800k/$f.jsonl
done
cd analysis
python3 -I digitize_figures.py
python3 -I benchmark_stats.py
python3 -I prm800k_stats.py
python3 -I minimal_impl.py
python3 -I plot_figures.py
python3 -m pytest -q
```

## 출처와 라이선스

- 논문은 arXiv의 non-exclusive 배포 라이선스로 공개되어 있습니다. 이 노트는 arXiv v1 기준이며 논문 그림은 싣지 않았습니다.
- 저장소 `github.com/openai/prm800k`(MIT)의 라벨 파일 중 50 MB 이하만 사용했습니다(`phase2_train.jsonl` 456 MB는 받지 않음).
