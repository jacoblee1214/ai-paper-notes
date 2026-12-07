# Evaluation of Large Language Models via Coupled Token Generation (arXiv:2502.01754) 분석 노트

*Evaluation of Large Language Models via Coupled Token Generation*(Corvelo Benz 외, AISTATS 2026)의 결합 생성 정의, 명제 1–5, 표본 절감과 승률 순위 주장을 식으로 유도해 검산하고, 저자가 공개한 문항별 정오표(MMLU, GSM8K, HumanEval, 모델 쌍 159개)와 LMSYS 판정 결과(74,634개 비교)로 다시 계산한 자료입니다. 문항 군집 부트스트랩, 영 가정에서의 이득 통계량 분포, 승률의 질문 군집 검정, 작은 numpy 몬테카를로 토이(주변 보존, 분산, 순위, 다단계, 필요 그룹 수)를 포함합니다. **모델 호출, 학습, 추론, 공식 코드 실행, 설치는 하지 않았습니다.** 논문은 arXiv에서 CC BY 4.0이고 PDF에 출판사·회사 고지가 없어 도식과 차트인 그림 1–3만 넣었습니다. 원문은 arxiv.org/abs/2502.01754에서 받을 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법(식 1–6, 명제 1–5), 실험, 한계, 판본 v1–v3와 PMLR 대조, 학회 확인 |
| `analysis/02_prior_work.md` | 계보, 가까운 대안, 이 저장소 분석과의 관계, 자료 표 |
| `analysis/03_analysis.md` | 주변 보존 유도, 정리 검산과 가정 H1–H8, 표본 절감 재계산, 절차 편향, LMSYS 재계산, 에이전트 평가 확장 조건, 토이 |
| `analysis/04_code_verification.md` | 주장 검증 C1–C16, 논문 ↔ 코드 대조 D1–D11 |
| `analysis/recompute_benchmarks.py`, `benchmarks_results.json` | 문항별 정오표 재계산 |
| `analysis/recompute_fig2.py`, `fig2_results.json` | 그림 2c 재현과 이득 통계량의 영 가정 분포 |
| `analysis/recompute_lmsys.py`, `lmsys_results.json` | 그림 3 재현, 질문 군집 검정, 순위 |
| `analysis/toy_coupling.py`, `toy_results.json` | 몬테카를로 토이 T1–T5 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 |

## 재실행

```bash
# 공식 결과 파일(얕은 clone, 약 172 MB, 이 폴더의 repo/에 둔다)
git clone --depth 1 https://github.com/Human-Centric-Machine-Learning/coupled-llm-evaluation repo
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/recompute_benchmarks.py
python3 -I analysis/recompute_fig2.py
python3 -I analysis/recompute_lmsys.py
python3 -I analysis/toy_coupling.py
python3 -I analysis/plot_figures.py
```

모든 스크립트는 CPU에서 각 수 초에서 1분이고 메모리는 0.7 GB 이하입니다. 스크립트는 이 폴더 기준 상대 경로(`repo/outputs/...`)를 읽습니다.

## 출처와 라이선스

논문은 arXiv CC BY 4.0이고 분석한 PMLR 판 PDF의 고지는 "Copyright 2026 by the author(s)"뿐입니다. 이 폴더의 분석과 스크립트는 저자의 공개 결과 파일을 다시 계산한 것이고 공식 코드와 결과 파일, 원문 PDF는 포함하지 않습니다.
