# REPA, Representation Alignment for Generation (arXiv:2410.06940) 분석 노트

*Representation Alignment for Generation: Training Diffusion Transformers Is Easier Than You Think*(Yu, Kwak, Jang, Jeong, Huang, Shin, Xie, ICLR 2025 구두)의 "17.5배" 분해(같은 FID 반복 수 비), 교사 순전파 계산량 산술, FID 잡음 가정 아래 절제 차이, 표적 인코더 정확도와 FID의 상관, 가이던스 구간 선택 편향, 표 사이 불일치, 공식 코드 정적 대조를 정리한 자료입니다. **학습, 모델 추론, 설치, 공식 코드 실행, 가중치·데이터 다운로드는 하지 않았습니다.** 논문은 CC BY 4.0이라 차트(그림 2, 3, 5)만 넣었고 나머지 그래프는 직접 그렸습니다. 공식 코드(MIT)는 넣지 않았습니다. 원문은 arxiv.org/abs/2410.06940에서 받을 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법(식 번호), 실험, 주장 A1-A9, 한계, 판본 |
| `analysis/02_prior_work.md` | 계보, 이후 문헌 표, 자료 표 |
| `analysis/03_analysis.md` | 17.5배 분해, 계산량, 잡음 가정 절제, 선택 편향, 표 간 불일치 |
| `analysis/04_code_verification.md` | 논문 대 코드 대조 K1-K8, D1-D11, 주장 검증 C1-C12 |
| `analysis/repa_tables.py`, `tables_results.json` | 재계산 스크립트와 결과 |
| `analysis/plot_figures.py` | 그래프 스크립트 |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd analysis
python3 -I repa_tables.py && python3 -I plot_figures.py
```

스크립트는 CPU 한 스레드에서 각각 수 초이고 메모리는 약 80 MB 이하입니다(numpy, scipy, matplotlib 필요). `plot_figures.py`는 결과 JSON을 읽고 `report/figures/`에 그림을 씁니다.

## 출처와 라이선스

논문은 CC BY 4.0입니다. 공식 구현은 github.com/sihyun-yu/REPA(MIT)이며 이 폴더에는 포함하지 않았습니다. 이 폴더의 분석과 스크립트는 논문 표와 식을 다시 계산한 것이며 원문 PDF는 포함하지 않습니다.
