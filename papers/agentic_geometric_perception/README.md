# Agentic Geometric Perception (arXiv:2612.06322) 분석 노트

*Agentic Geometric Perception*(Seokju Cho 외, NVIDIA와 KAIST, arXiv v1)의 표, 비교 공정성, 통계, 공식 자료를 검증한 자료입니다. 학회 표기는 없습니다(arXiv). **모델 추론, 에이전트 실행, 설치, 가중치·데이터 다운로드는 하지 않았고** 공식 저장소(`NVlabs/SpatialClaw`, 커밋 15e8772)는 정적으로만 읽었습니다. 논문 PDF에 회사 저작권 고지가 있어 논문 그림은 넣지 않았고 그림은 모두 직접 그린 차트입니다. 원문은 arxiv.org/abs/2612.06322(v1)에서 받을 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 정식화, 하네스, 벤치마크와 표본 수, 실험 요약, 주장 대 근거 위치, 한계, 판본과 학회 |
| `analysis/02_prior_work.md` | 계보, 구성 요소별 출처, 가까운 대안, 이 저장소 분석과의 관계, 코드·자료 표 |
| `analysis/03_analysis.md` | 표 합치성, 에이전트 정의와 예산 산술, 오라클·고정 프로그램 공정성, 표본 크기와 통계, 반복 분산, 도구 분해, 오류 수정 증거 |
| `analysis/04_code_verification.md` | 공개 범위, 논문 대 공식 자료 차이 D1-D6, 주장 검증 C1-C12, 논문 내부 불일치 N1-N6 |
| `analysis/agp_recompute.py`, `agp_results.json` | 표 재계산, McNemar 범위, 부호 뒤집기 검정, 비용 산술 스크립트와 결과 |
| `analysis/plot_figures.py`, `report/figures/` | 차트 여섯 장 |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/agp_recompute.py
python3 -I analysis/plot_figures.py
```

스크립트는 CPU에서 각 1초 안팎이고 메모리는 약 13 MB입니다(numpy, scipy, matplotlib 필요). 입력은 스크립트에 옮겨 적은 논문 표이고 난수, 재표집, 학습 반복은 쓰지 않습니다(구간은 이항·t 분포의 해석식, 부호 뒤집기는 전수).

## 출처와 라이선스

논문은 arXiv 라이선스 CC BY 4.0이지만 PDF에 회사 저작권 고지가 있어 그림은 게시하지 않았습니다. 공식 저장소의 LICENSE는 비상업 과학 연구 한정의 맞춤 라이선스이며 이 폴더에는 코드를 넣지 않았습니다. 이 폴더의 분석과 스크립트는 논문 표를 다시 계산한 것이며 원문 PDF는 포함하지 않습니다.
