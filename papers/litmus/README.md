# LITMUS (arXiv:2605.10779, NeurIPS 2026 구두) 분석 노트

*LITMUS*(arXiv v2)는 OpenClaw 기반 에이전트를 실제 Ubuntu에서 시험해 위험한 OS 조작을 따르는지를 응답과 OS 상태 두 채널로 재는 벤치마크입니다. 공식 코드(MIT)를 정적으로 읽고 공개 데이터셋 CSV(819건)를 다시 센 뒤, 모델별 결과가 공개되어 있지 않아 논문의 표 2-6을 전사해 산술 정합, Wilson 구간(시도 수와 사례 수 기준), 모델 쌍 비교(Holm, McNemar의 가능한 범위), 2×2 분해의 조건부 비율, 사람 검증의 오라벨 한도, 공격 확장과 방어의 검정을 다시 계산했습니다. 논문 그림은 넣지 않았고 그래프는 모두 우리가 다시 그렸습니다. 원문은 arXiv:2605.10779에서 받을 수 있습니다.

## 구현 가능성 (요약)

- **모델 호출, 에이전트 실행, 코드 실행, 설치는 하지 않았습니다.** 입력은 논문 표의 전사값(`analysis/table_data.py`)과 공개 데이터셋 CSV이고 스크립트는 numpy, scipy로 수 초 안에 돕니다.
- **모델별·사례별 결과는 공개되어 있지 않습니다.** 그래서 쌍체 검정과 표 2의 파일 재현은 하지 못했습니다.
- **재현하려면** Ubuntu 24.04, OpenClaw 설치, 모델과 판정자(GPT-4o) API, 위험 명령용 격리 환경이 필요합니다(비용과 설치 때문에 하지 않음).

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 데이터셋, 평가 틀, 결과, 판본, 주장 C1-C13 |
| `analysis/02_prior_work.md` | 계보, 가까운 분석, 자료 표 |
| `analysis/03_analysis.md` | 표 산술, 표본 오차, 판정자 검증, 2×2 분해, 공격 확장, 방어, 바닥, 비가역성 점검, 자기 보고 |
| `analysis/04_code_verification.md` | 주장 검증, 논문 대 코드 차이 D1-D13, 내부 불일치 I1-I8, 질문 |
| `analysis/table_data.py`, `recount_tables.py`, `significance_check.py`, `dataset_recount.py`와 `*_results.json` | 재계산 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 네 장 |

## 재실행

```bash
mkdir -p paper
curl -sL https://arxiv.org/pdf/2605.10779v2 -o paper/paper.pdf && pdftotext -layout paper/paper.pdf paper/paper.txt
# 데이터셋(약 176 KB): https://huggingface.co/datasets/AlienZhang1996/LITMUS 의 "LITMUS Benchmark Dataset.zip"을 data/에 풀기
cd analysis
python3 -I recount_tables.py && python3 -I significance_check.py
python3 -I dataset_recount.py "../data/x/LITMUS Benchmark Dataset"
python3 -I plot_figures.py
```

표의 입력은 `table_data.py`에 전사되어 있고 `paper/paper.txt`와 대조해 쓰세요.

## 출처와 라이선스

논문은 arXiv 비독점 배포 라이선스라 논문 그림은 넣지 않았습니다. 코드와 데이터셋은 MIT입니다. 이 폴더에는 우리가 다시 그린 그래프만 넣었습니다.
