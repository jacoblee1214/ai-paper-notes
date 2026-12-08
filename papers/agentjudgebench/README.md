# AgentJudgeBench (arXiv:2608.26623, EMNLP 2026 본회의) 분석 노트

*AgentJudgeBench: A Multi-Difficulty Benchmark for Evaluating LLM Judges on Agentic Tool-Calling*의 표를 논문 인쇄값과 공개 `main` 레코드 3,808건(Hugging Face, Apache-2.0)으로 다시 계산했습니다. 판정자 판정 파일(파일당 92-231 MB)은 크기 때문에 받지 않아 표 수준 재구성만 했고, 레코드 단위 검정(짝지은 McNemar, 군집 구간, 이진 민감도와 FPR)은 하지 못했습니다. 모델 호출, 공식 코드 실행, 설치는 하지 않았습니다. 논문 PDF에 ACL 저작권 고지가 있어 논문 그림은 넣지 않았고 그래프는 모두 우리가 그렸습니다. 원문은 `https://aclanthology.org/2026.emnlp-main.659/`에서 받을 수 있습니다.

## 구현 가능성 (요약)

- **모델 호출, 코드 실행, 설치는 하지 않았습니다.** 입력은 논문 표(스크립트에 전사)와 공개 `main` 레코드이고 수 초(최대 RSS 22 MB) 안에 돕니다.
- **판정 결과 7개와 생성기 출력 5개(합계 약 1.5 GB)는 공개되어 있으나 받지 않았습니다.** 받으면 레코드 단위 재계산이 가능합니다.
- **재현하려면** 위 파일을 받아 표 2를 재집계하거나 판정자 API로 같은 프로토콜을 다시 돌려야 합니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 데이터 구성, 난이도, 식 1-5, 결과, 판본, 한계 |
| `analysis/02_prior_work.md` | 계보, 구성 요소별 출처, 관련 분석, 공식 자료 표, 학회 |
| `analysis/03_analysis.md` | 라벨 구성, 상수 바닥, 난이도 기울기와 표본, 천장 주장, 판정자 간 검정, 사람 검증, 재작성 검증, 내부 불일치 |
| `analysis/04_code_verification.md` | 공식 코드 정적 대조 D1-D13 |
| `analysis/recompute.py`, `dataset_audit.py`, `plot_figures.py`와 `*_results.json` | 표 재계산, 레코드 감사, 그래프 |
| `report/figures/` | 그래프 네 장 |

## 재실행

```bash
# 이 폴더에서. numpy, scipy, matplotlib 필요 (dataset_audit.py는 표준 라이브러리만)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/recompute.py
python3 -I analysis/plot_figures.py
mkdir -p data/hf && curl -sL -o data/hf/main_records.jsonl \
  https://huggingface.co/datasets/ServiceNow-AI/AgentJudgeBench/resolve/main/data/main/records.jsonl
python3 -I analysis/dataset_audit.py data/hf/main_records.jsonl analysis/dataset_audit_results.json
```

표 1-4, 6, 9-13, 19-20, 24, 28-29와 그림 10의 입력은 `recompute.py` 안에 전사되어 있고 논문 원문과 대조해 쓰세요.

## 출처와 라이선스

논문은 arXiv CC BY 4.0이지만 분석한 Anthology PDF에 ACL 저작권 고지가 있어 논문 그림은 넣지 않았습니다. 공식 코드(SyGra)와 데이터는 Apache-2.0이고 이 노트는 그것들을 재배포하지 않습니다.
