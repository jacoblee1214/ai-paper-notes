# KVTC (arXiv:2511.01815) 분석 노트

*KV Cache Transform Coding for Compact Storage in LLM Inference*(Staniszewski, Łańcucki, NVIDIA·바르샤바 대학, ICLR 2026 포스터)의 인쇄된 표 산술, 인쇄된 표준오차를 이용한 동등성 점검, 부록 B.15 식으로 센 창·싱크 포함 실효 압축률, 보정 집합 변동, 지연·PCA 기저 저장·vLLM+LMCache 세기를 논문 표로 재계산해 검증한 자료입니다. 공식 저장소가 없고 문항별 결과도 공개되지 않아 **짝 검정은 하지 못했고, 모델 호출, 시뮬레이션, 학습, 설치, 코드 실행, 데이터·가중치 다운로드는 하지 않았습니다.** 논문은 CC BY 4.0이라 도식과 차트(그림 1, 2, 4)만 넣었고 나머지 그래프는 직접 그렸습니다. 원문은 arxiv.org/abs/2511.01815(v2)에서 받을 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법(식 번호), 실험 설정, 결과 위치, 절제, 한계, 판본(v1 대 v2)·학회·라이선스 |
| `analysis/02_prior_work.md` | 계보(줄이는 대상 x 시점), 구성 요소 출처, 기준선과의 위치, 코드·자료 표 |
| `analysis/03_analysis.md` | KV 바이트, 식 검산, 표 2·20 표본 오차와 동등성, 실효 압축률, 추론 모델·70B, 지연, PCA 저장, 보정 변동, vLLM+LMCache |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C14(코드가 없어 논문 대 코드 대조는 없음) |
| `analysis/kvtc_recompute.py`, `kvtc_recompute_results.json` | 표 재계산, 통계, 유도 검산, 비용 세기 스크립트와 결과 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -I analysis/kvtc_recompute.py
python3 -I analysis/plot_figures.py
```

스크립트는 CPU 한 스레드에서 각각 수 초이고 메모리는 약 15 MB 이하입니다(numpy, scipy, sympy, matplotlib 필요). 입력은 스크립트에 옮겨 적은 논문 표이고 표본 오차는 논문이 인쇄한 값을 씁니다(재표집 없음, 식 항등식 확인에만 고정 시드 난수를 씀).

## 출처와 라이선스

논문은 CC BY 4.0입니다. 공식 저장소는 없습니다(논문에 주소가 없음, 2026-12-26 확인). 이 폴더의 분석과 스크립트는 논문 표를 다시 계산한 것이며 원문 PDF는 포함하지 않습니다.
