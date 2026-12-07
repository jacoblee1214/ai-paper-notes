# RMCB (arXiv:2601.08134, EACL 2026) 분석 노트

*How Reliable are Confidence Estimators for Large Reasoning Models?*(Anthology 판, 86쪽)의 표 27, 28, 32-37, 46을 다시 계산하고 15개 주장을 검증한 자료입니다. 논문 그림은 넣지 않았고 그래프는 모두 우리가 다시 그렸습니다. 원문은 aclanthology.org/2026.eacl-long.78 또는 arXiv:2601.08134에서 받을 수 있습니다.

## 구현 가능성 (요약)

- **모델 호출, 학습, 설치, 공식 코드 실행은 하지 않았습니다.** 입력은 논문에 인쇄된 표이고 스크립트는 numpy, scipy, matplotlib로 수 초 안에 돕니다.
- **공식 코드(github.com/ledengary/RMCB)는 있으나 추정기의 확신 점수와 결과 파일이 없습니다.** 공개 데이터(Hugging Face, 2.83 GB)는 트레이스 원문과 정답 라벨뿐이라 받지 않았습니다. 그래서 같은 트레이스에서의 짝지은 DeLong, 문항 군집 부트스트랩, ECE 구간 수 민감도는 하지 못했고 칸(모델 x 데이터셋 36개) 단위로 계산했습니다.
- **재현하려면** 6개 LRM의 은닉 상태 추출과 추정기 훈련(GPU), 또는 저자의 트레이스별 확신 점수가 필요합니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 판본 비교, 벤치마크 구성, 추정기 목록, 결과, 주장 목록 |
| `analysis/02_prior_work.md` | 계보, 가까운 대안, 자료 표 |
| `analysis/03_analysis.md` | 전사 정합, 표본 구조, 라벨과 기준률, 추정기 차이의 통계, 상수 바닥과 ECE, 전이, 길이 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C15와 코드 정적 대조 D1-D6 |
| `analysis/parse_tables.py`, `parse_stats.py` | 표 32-37, 27, 28을 JSON으로 옮김 (`tables32_37.json`, `tables27_28.json`) |
| `analysis/recompute.py`, `recompute_results.json` | 재계산 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 네 장 |

## 재실행

```bash
mkdir -p paper
curl -sL https://aclanthology.org/2026.eacl-long.78.pdf -o paper/paper.pdf
pdftotext -raw paper/paper.pdf paper/paper_raw.txt
cd analysis
python3 -I parse_tables.py ../paper/paper_raw.txt tables32_37.json
python3 -I parse_stats.py ../paper/paper_raw.txt tables27_28.json
python3 -I recompute.py       # recompute_results.json (numpy, scipy)
python3 -I plot_figures.py    # matplotlib
```

## 출처와 라이선스

논문은 arXiv abs와 ACL Anthology 모두 CC BY 4.0으로 표기되어 있으나 Anthology PDF 첫 쪽에 "(c)2026 Association for Computational Linguistics" 고지가 있어 논문 그림은 넣지 않았습니다. 이 폴더에는 우리가 다시 그린 그래프와 표에서 옮긴 수치만 있습니다.
