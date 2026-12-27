# Do Coding Agents Deceive Us? (arXiv:2606.07379, NeurIPS 2026 포스터) 분석 노트

*Do Coding Agents Deceive Us? Detecting and Preventing Cheating via Capped Evaluation with Randomized Tests* (arXiv v3, 2026-11-16)를 정확 이항 계산, 표 재계산과 통계 검정, 공개 데이터 감사, 공식 코드 정적 대조로 분석한 자료입니다. 논문 원문 PDF는 넣지 않았습니다 (arXiv:2606.07379에서 받을 수 있습니다). 논문 그림은 도식(그림 1)과 차트(그림 7)만 넣었고 출처를 적었습니다.

## 구현 가능성 (요약)

- **논문 수치 재현은 하지 않았습니다.** 에이전트 실행(API, Docker)과 GRPO 학습이 필요하고, 저자는 모델별 점수나 궤적 파일을 공개하지 않았습니다.
- **정확 이항 계산, 표 재계산과 검정, 공개 데이터 감사는 수 초에 재현됩니다** (numpy, scipy, pandas).
- **공식 코드는 실행하지 않았습니다.** 두 저장소를 정적으로만 읽었습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용, 논문 그림 두 장 포함) |
| `analysis/01_paper_analysis.md` | 문제, 방법(CapCode, CapReward), 실험, 주장과 근거, 논문이 말하지 않는 것 |
| `analysis/02_prior_work.md` | 계보, ImpossibleBench와의 설계 비교, 구성 요소의 출처, 자료 표 |
| `analysis/03_analysis.md` | 정확 검정의 크기·검정력, 표 6·7 재구성, 순위 보존 비용, CapReward 수학, 표 재계산, 데이터 감사 |
| `analysis/04_code_verification.md` | 공식 코드 대조(D1–D9), 주장 판정 C1–C8 |
| `analysis/recompute.py` | 정확 이항 계산과 표 재계산 (numpy, scipy, 수 초, `paper/paper.txt` 필요) |
| `analysis/audit_dataset.py` | 공개 데이터(MBPP+ 378문항) 구조 감사 (HF parquet 2개 필요) |
| `analysis/plot_figures.py` | 그래프 세 장 생성 (matplotlib) |
| `report/crop_figures.py` | 논문 그림 두 장을 PDF에서 자르기 (pymupdf) |
| `report/figures/` | 그래프 세 장 (우리가 그림)과 논문 그림 두 장 (© 저자, CC BY 4.0) |

## 재실행

```bash
pip install numpy scipy pandas pyarrow matplotlib pymupdf
mkdir -p paper data/case data/task
curl -sL -o paper/paper.pdf https://arxiv.org/pdf/2606.07379v3
pdftotext -layout paper/paper.pdf paper/paper.txt
curl -sL -o data/case/test.parquet https://huggingface.co/datasets/ishidalab/capcode/resolve/main/mbppplus-case-capped/test-00000-of-00001.parquet
curl -sL -o data/task/test.parquet https://huggingface.co/datasets/ishidalab/capcode/resolve/main/mbppplus-task-capped/test-00000-of-00001.parquet
python3 analysis/recompute.py
python3 analysis/audit_dataset.py
python3 analysis/plot_figures.py
python3 report/crop_figures.py
```

## 출처와 라이선스

- 논문은 arXiv에 CC BY 4.0으로 공개되어 있습니다 (arXiv 라이선스 페이지 확인). 원문 PDF에 저작권 표시는 찾지 못했습니다.
- 논문 그림 두 장 (그림 1, 7)은 저작자 표기와 함께 실었습니다 ("© 저자, CC BY 4.0, 출처 arXiv:2606.07379").
- 공식 코드는 `github.com/ishida-lab/capcode`와 `github.com/ishida-lab/capreward`에 있고 둘 다 MIT입니다. 데이터셋은 HF `ishidalab/capcode`(MIT)입니다. 이 저장소에는 코드와 데이터를 넣지 않았고, 코드는 실행하거나 설치하지 않았습니다.
- 가중치는 받지 않았습니다.
