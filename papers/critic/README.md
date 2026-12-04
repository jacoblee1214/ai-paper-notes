# CRITIC: Large Language Models Can Self-Correct with Tool-Interactive Critiquing (arXiv:2305.11738, ICLR 2024 포스터) 분석 노트

*CRITIC* (arXiv v4, 2024-02-21)의 표를 다시 계산하고(Wilson, McNemar 민감도, Holm), 반복 곡선을 PDF 벡터에서 읽고, 공식 코드를 정적으로 대조한 자료입니다. 논문의 arXiv 라이선스가 CC BY가 아니라서 논문 그림과 원문 PDF는 넣지 않았고(arXiv:2305.11738에서 받을 수 있습니다), 그래프는 모두 우리가 표 값과 벡터 좌표에서 다시 그렸습니다.

## 구현 가능성 (요약)

- **모델 호출, 에이전트 실행, 패키지 설치는 하지 않았습니다.** 저자가 문항별 결과를 공개하지 않아 입력은 논문 표를 옮겨 적은 값이고, 스크립트는 표준 라이브러리와 PyMuPDF로 1초 안에 돕니다.
- **논문 수치의 재현은 어렵습니다.** 출력과 검색 캐시가 공개되지 않았고 text-davinci-003이 폐기됐으며 공개 QA 도구 경로에 미정의 이름(`arg`)이 있고 SVAMP, TabMWP의 추론 코드가 없습니다.
- **공식 코드는 `repo/`에 받아야 합니다.** 이 폴더에는 코드를 넣지 않았습니다(`demo_stats.py`만 `repo/`가 필요합니다).

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험 설정, 결과, 주장 목록 |
| `analysis/02_prior_work.md` | 계보, 관련 분석, 자료 표 |
| `analysis/03_analysis.md` | 표 정합성, 격자 검사, 도구 대 w/o Tool 짝 민감도, 반복 곡선, 전환 분해, 자기 검증 |
| `analysis/04_code_verification.md` | 논문 대 공식 코드 차이와 주장 검증 |
| `analysis/recompute.py`, `recompute_results.json` | 표 재계산과 통계 |
| `analysis/extract_curves.py`, `curves_results.json` | PDF 벡터에서 반복 곡선 복원 (PyMuPDF, 논문 PDF 필요) |
| `analysis/demo_stats.py`, `demo_stats_results.json` | QA 수정 데모의 "바꿈 대 유지" 세기 |
| `analysis/plot_figures.py` | 그래프 네 장 |
| `report/figures/` | 그래프 네 장 |

## 재실행

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/microsoft/ProphetNet repo   # 커밋 5cf70eb 기준, 읽기만
git -C repo sparse-checkout set CRITIC
mkdir -p paper && curl -sL https://arxiv.org/pdf/2305.11738 -o paper/paper.pdf   # extract_curves.py가 읽음
cd analysis && python3 -I extract_curves.py && python3 -I recompute.py
pip install matplotlib && python3 -I plot_figures.py
```

`recompute.py`는 `curves_results.json`을 읽습니다. `extract_curves.py`와 `demo_stats.py`는 각각 `paper/paper.pdf`, `repo/CRITIC/`가 `analysis/`의 상위 폴더에 있다고 가정합니다.

## 출처와 라이선스

- 논문은 arXiv 기본 배포 허가(nonexclusive-distrib)이며 이 폴더에는 논문 그림과 원문을 넣지 않았습니다.
- 공식 코드 `github.com/microsoft/ProphetNet`의 `CRITIC/` (MIT, 커밋 5cf70eb)는 읽기만 했고 이 폴더에 코드를 넣지 않았습니다.
