# dapo (arXiv:2503.14476) 분석 노트

*DAPO: An Open-Source LLM Reinforcement Learning System at Scale*(Yu 외, NeurIPS 2025 포스터)의 표, 그림 벡터에서 읽은 학습 곡선, 식, 공개 코드(평가 스크립트, verl 레시피)를 다시 본 자료입니다. 표 1과 곡선의 대응과 최고값 선택 편향, 공개 재현 표와의 기법 귀속 비교, 토큰 단위 손실의 가중 식 검산, Dynamic Sampling의 속도·표집 비용 산술, AIME 2024 30문항의 표본 오차, 논문 대 코드 대조 D1-D11, 주장 검증 C1-C9를 담았습니다. **모델 학습, 추론, 몬테카를로, API 호출, 설치, 가중치·데이터 다운로드, 공식 코드 실행은 하지 않았습니다.** 논문 그림은 넣지 않고(arXiv 비독점 배포 라이선스) 자체 그래프만 넣었습니다. 원문은 arxiv.org/abs/2503.14476(v2)에서 받을 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법(식 번호), 실험, 한계, v1·v2 차이 |
| `analysis/02_prior_work.md` | 계보, 가까운 대안, 자료 표 |
| `analysis/03_analysis.md` | 표·곡선 재계산, 식 유도, 표본 오차, 산술 |
| `analysis/04_code_verification.md` | 논문 대 코드 D1-D11, 주장 C1-C9, 이후 문헌 |
| `analysis/digitize_figures.py`, `digitize_results.json` | PDF 벡터 그림에서 곡선 점 읽기(11 MB, 1초) |
| `analysis/recompute.py`, `recompute_results.json` | 재계산과 검산(12 MB, 1초) |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 |

## 재실행

원문 PDF를 `paper/paper.pdf`에 받아 둡니다(`curl -L -o paper/paper.pdf https://arxiv.org/pdf/2503.14476`).

```bash
python3 -I analysis/digitize_figures.py                     # pymupdf, numpy
OMP_NUM_THREADS=1 python3 -I analysis/recompute.py          # numpy, scipy, sympy
python3 -I analysis/plot_figures.py                         # matplotlib
```

곡선 값은 PDF 벡터 선분에서 축 눈금 글자로 보정해 읽은 것이라 인쇄된 수치가 아니며, 보정 점검은 그림 5a의 최고값이 표 1의 30, 36과 맞는 것입니다.

## 출처와 라이선스

논문은 arXiv 비독점 배포 라이선스(CC BY 아님)라 논문 그림을 넣지 않았습니다. 원문 PDF와 공식 코드는 넣지 않았습니다. 인용한 공개 코드는 BytedTsinghua-SIA/DAPO(평가 스크립트, 파일 머리에 Apache-2.0 고지)와 verl-project/verl-recipe, verl(Apache-2.0)이며 이 폴더에는 그 코드를 복사하지 않았습니다.
