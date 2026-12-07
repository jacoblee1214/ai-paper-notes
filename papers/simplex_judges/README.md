# LLMs Judging LLMs: A Simplex Perspective (arXiv:2505.21972, AISTATS 2026) 분석 노트

*LLMs Judging LLMs: A Simplex Perspective*(arXiv v3 = PMLR 300:1603-1611)의 식별 가능성 정리(식 (1), 정리 1-4)를 증명대로 수치 검산했고, 판정자 불확실성을 무시한 구간과 반영한 구간의 포함 확률을 직접 짠 numpy 토이로 비교했으며(Stan이 아닌 해석적 근사), 표 1·3-6과 본문 수치를 인쇄값으로 재계산했습니다. 공식 코드(`jjfenglab/judging-llms-on-a-simplex`)는 정적으로만 읽었고 Stan 실행, 설치, LLM 호출은 하지 않았습니다. 원문은 `https://arxiv.org/abs/2505.21972`(CC BY 4.0)에서 받을 수 있습니다. 논문 그림 4장(그림 2, 4, 5, 6: 도식과 차트)과 우리가 그린 그래프 다섯 장을 넣었습니다.

## 구현 가능성 (요약)

- **Stan 실행, 모델 호출, 설치는 하지 않았습니다.** 토이와 재계산은 numpy, scipy, matplotlib으로 2-75초 안에 돕니다(메모리 최대 57 MB).
- **공식 저장소에는 결과·판정 점수 파일과 라이선스 파일이 없어** 표 1을 코드로 재현하지 못했고 인쇄된 표로 재계산했습니다. 표 1의 칸별(후보 x 층) 결과와 구간 폭은 저자에게 요청해야 합니다.
- **재현하려면** CmdStan과 판정 LLM API(후보 18-19개 x 판정자 2개 x 문항)가 필요합니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 모형, 식별 정리, 베이즈 모형, 실험, 판본과 학회, 한계 |
| `analysis/02_prior_work.md` | 계보, 가까운 대안, 관련 분석, 자료 표 |
| `analysis/03_analysis.md` | 정리 검산, 베이즈 사전, 토이 A-C, 표 1 재계산, 판본 변화, 부록 표 점검 |
| `analysis/04_code_verification.md` | 공식 코드 정적 대조 K1-K6, D1-D12 |
| `analysis/identifiability.py`, `coverage_toy.py`, `recompute.py`, `plot_figures.py`와 `*_results.json` | 정리 검산, 토이, 표 재계산, 그래프 |
| `report/figures/` | 논문 그림 4장과 우리 그래프 5장 |

## 재실행

```bash
# 이 폴더에서. numpy, scipy, matplotlib 필요
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/identifiability.py
python3 -I analysis/coverage_toy.py
python3 -I analysis/recompute.py
python3 -I analysis/plot_figures.py
```

표 입력은 `recompute.py` 안에 손으로 옮겼으니 원문과 대조해 쓰세요.

## 출처와 라이선스

논문은 arXiv CC BY 4.0이고 PDF에 회사·출판사 저작권 고지가 없습니다(Copyright 2026 by the author(s)). 논문 그림은 도식과 차트(그림 2, 4, 5, 6)만 넣었습니다. 공식 코드는 라이선스 파일이 없어 넣지 않았습니다.
