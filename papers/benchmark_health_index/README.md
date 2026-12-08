# Benchmark Health Index (arXiv:2602.11674) 분석 노트

*Benchmark Health Index: A Systematic Framework for Benchmarking the Benchmarks of LLMs*(Zhu 외, NeurIPS 2026 E&D 구두)의 지수 구성, 타당화, 순위 안정성, 결론의 범위를 저자 공개 결과표(MIT, github.com/SKYLENAGE-AI/Benchmark_Health_Index)로 재계산해 검증한 자료입니다. 원 점수 행렬은 공개 저장소에 없어 파이프라인 전체는 돌리지 못했고, **모델 호출, 학습, 시뮬레이션, 설치, 공식 코드 실행은 하지 않았습니다.** 논문은 arXiv 비독점 배포 라이선스라 논문 그림은 넣지 않았고 그래프는 결과표로 직접 그렸습니다. 원문은 arxiv.org/abs/2602.11674(v3)에서 받을 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 식 번호별 구성, 결과, 판본(v1-v3), 한계, 학회 확인 |
| `analysis/02_prior_work.md` | 계보, 구성 요소별 출처, 이 저장소 분석과의 관계, 자료 표 |
| `analysis/03_analysis.md` | 식 재계산, 가중치 민감도, 표본 모델 수, 4월-6월 안정성, 외부 검증, 구조적 성질 |
| `analysis/04_code_verification.md` | 논문 대 코드 차이 D1-D5, 입력 판정, 주장 검증 C1-C9 |
| `analysis/bhi_recompute.py`, `bhi_recompute_results.json` | 재계산 스크립트와 결과 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 |

## 재실행

저자 저장소를 `repo/`에 clone한 뒤(`git clone --depth 1 https://github.com/SKYLENAGE-AI/Benchmark_Health_Index.git repo`, 분석 커밋 567f9ae5) 실행합니다.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/bhi_recompute.py
python3 -I analysis/plot_figures.py
```

스크립트는 CPU에서 각 수 초이고 메모리는 약 200 MB 이하입니다(numpy, pandas, scipy, matplotlib 필요). 가중치 격자와 Dirichlet 가중 섭동의 시드는 20261208이고 4월-6월 부트스트랩은 같은 시드 계열을 씁니다.

## 출처와 라이선스

논문은 arXiv 비독점 배포 라이선스입니다. 코드와 결과표는 MIT입니다. 이 폴더의 분석과 스크립트는 공개 결과표를 다시 계산한 것이며 원문 PDF는 포함하지 않습니다.
