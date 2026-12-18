# Holistic Evaluation of Language Models (arXiv:2211.09110) 분석 노트

*Holistic Evaluation of Language Models*(HELM, Liang 외, TMLR 2023)의 헤드라인 주장을 논문 표 4·5, 그림 4·26의 값과 공개 HELM 집계표(논문 시점 스위트 `runs/v0.1.0`의 요약표 33 MB)로 다시 계산한 자료입니다: 범위 산술, 비용 합계, 평균 승률 재현, 인용 수치 대조, 일대일 승률 순서, 지표 간 상관과 기계적 결합, 순위 부트스트랩, 시드 범위, 규모·BPB, 객관식 적응 민감도. 공식 코드는 정적으로만 읽었습니다. **모델 추론, 학습, 합성 시뮬레이션, 코드 실행, 설치, API 호출은 하지 않았습니다.** 그림은 모두 직접 그린 것이고 원문 PDF와 공개 결과 파일은 넣지 않았습니다. 원문은 arxiv.org/abs/2211.09110(CC BY 4.0)에서 받을 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 헤드라인 결과와 근거 위치, 한계, 판본 비교 |
| `analysis/02_prior_work.md` | 계보, 관련 분석, 코드·자료 표 |
| `analysis/03_analysis.md` | 재계산과 통계 검정 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C14 |
| `analysis/*.py`, `helm_checks_results.json` | 논문 표 옮김, 재계산 스크립트, 결과 |
| `report/figures/` | 그래프 |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# 공개 결과(33 MB): classic 스위트의 집계표
B=https://storage.googleapis.com/crfm-helm-public/classic/benchmark_output
mkdir -p data/v0.1.0/groups
for f in groups/core_scenarios groups/ablation_in_context groups/ablation_multiple_choice groups/ablation_prompts groups/targeted_evaluations; do
  curl -sf -o data/v0.1.0/$f.json $B/runs/v0.1.0/$f.json; done
curl -sf -o data/v0.1.0/costs.json $B/runs/v0.1.0/costs.json
for r in v0.3.0 v0.4.0; do mkdir -p data/$r/groups; curl -sf -o data/$r/groups/core_scenarios.json $B/releases/$r/groups/core_scenarios.json; done
python3 -I analysis/helm_checks.py && python3 -I analysis/plot_figures.py
```

`helm_checks.py`는 CPU에서 약 3초이고 메모리는 약 130 MB입니다(numpy, scipy, matplotlib 필요). `analysis/`와 같은 층에 `data/`가 있어야 합니다.

## 출처와 라이선스

논문은 CC BY 4.0입니다. HELM 코드는 Apache-2.0(github.com/stanford-crfm/helm)입니다. 이 폴더의 분석과 스크립트는 논문 표와 공개 집계표를 다시 계산한 것입니다.
