# ECHO (arXiv:2605.24517, NeurIPS 2026 스포트라이트) 분석 노트

*ECHO: Terminal Agents Learn World Models for Free*(arXiv v1)의 논문 표를 전사해 산술 정합, TB2 pass@1과 내부 평가의 유의성(Fisher, 설계 효과 민감도, 과제 군집 부트스트랩, Holm), SFT 격차 회복 비율의 불확실성을 다시 계산하고, 학습 곡선(그림 2)을 색으로 읽어 ECHO와 GRPO의 차이를 복원했으며, 공식 코드(microsoft/echo-rl)를 정적으로만 읽어 논문과 대조한 자료입니다. 논문 그림은 넣지 않았고 그래프는 모두 우리가 다시 그렸습니다. 원문은 arXiv:2605.24517에서, 코드는 github.com/microsoft/echo-rl에서 받을 수 있습니다.

## 구현 가능성 (요약)

- **학습, 모델 호출, 에이전트 실행, 공식 코드 실행, 설치는 하지 않았습니다.** 입력은 논문 표의 전사값(`analysis/table_data.py`)과 그림 2의 이미지이고 스크립트는 numpy, scipy로 수 초 안에 돕니다.
- **학습 코퍼스, 평가 스크립트, 과제별 결과 파일, 체크포인트가 공개되어 있지 않습니다.** 그래서 짝지은 검정과 학습 시드 간 분산은 계산하지 못했고 경계로만 보였습니다.
- **재현하려면** 8 GPU로 구성당 24-48시간 학습, SkyRL·Harbor·vLLM 설치, 비공개 데이터가 필요합니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법(식 번호), 설정, 결과, 주장 C1-C10 |
| `analysis/02_prior_work.md` | 계보, 가까운 대안, 자료 표 |
| `analysis/03_analysis.md` | 표 산술, 본문 문장 대 표, 유의성, 학습 곡선, SFT 격차 비율, 환경 토큰 CE, 추론 통계, 대조군 부재 |
| `analysis/04_code_verification.md` | 논문 ↔ 코드 차이 D1-D12, 외부 이슈, 주장 검증 C1-C10, 논문 내부 불일치 |
| `analysis/table_data.py` | 논문 표 전사 |
| `analysis/recount_tables.py`, `significance_check.py`, `digitize_fig2.py`와 `*_results.json` | 재계산 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 세 장 |

## 재실행

```bash
mkdir -p paper
curl -sL https://arxiv.org/pdf/2605.24517 -o paper/paper.pdf && pdftotext -layout paper/paper.pdf paper/paper.txt
cd analysis
python3 -I recount_tables.py && python3 -I significance_check.py
# digitize_fig2.py 는 원문 PDF 6쪽의 그림 2 이미지(.scratch/fig2.png)가 필요하다(pymupdf 로 꺼냄)
python3 -I plot_figures.py
```

표의 입력은 `table_data.py`에 전사되어 있고 `paper/paper.txt`와 대조해 쓰세요.

## 출처와 라이선스

논문은 arXiv 비독점 배포 라이선스(CC BY 아님)라 논문 그림을 넣지 않았습니다. 코드는 MIT입니다. 이 폴더에는 우리가 다시 그린 그래프만 넣었습니다.
