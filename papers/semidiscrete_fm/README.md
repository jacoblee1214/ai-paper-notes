# Flow Matching with Semidiscrete Couplings (arXiv:2509.25519) 분석 노트

*Flow Matching with Semidiscrete Couplings*(Mousavi-Hosseini, Zhang, Klein, Cuturi, Apple, ICLR 2026 포스터)의 명제 3 수치 점검, 보조정리·식 3.5 정확 검산, 표 2·3 재계산과 NFE 등가 배수, 총 시간 추정, OTT-JAX 구현 정적 대조를 정리한 자료입니다. **학습, 모델 추론, 설치, 공식 코드 실행, 가중치·데이터 다운로드는 하지 않았습니다.** 논문은 CC BY 4.0이라 도식과 차트(그림 1, 2, 3, 4, 6)만 넣었고 나머지 그래프는 직접 그렸습니다. 구현 코드(OTT-JAX, Apache-2.0)는 넣지 않았습니다. 원문은 arxiv.org/abs/2509.25519에서 받을 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법(식 번호), 실험, 주장 A1-A10, 한계, v1·v2 비교 |
| `analysis/02_prior_work.md` | 계보, 구성 요소 출처, 구현 자료 표 |
| `analysis/03_analysis.md` | 명제 3 점검, 곡률·생성 분포, 보조정리 검산, 표 재계산, NFE 등가, 총 시간 |
| `analysis/04_code_verification.md` | 논문 대 코드 대조 K1-K7, D1-D9, 주장 검증 C1-C10 |
| `analysis/*.py`, `*_results.json` | 검산·재계산 스크립트와 결과 |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd analysis
python3 -I derivation_check.py && python3 -I paper_tables.py && python3 -I plot_figures.py
```

스크립트는 CPU 한 스레드에서 각각 수 초이고 메모리는 약 110 MB 이하입니다(numpy, scipy, sympy, matplotlib 필요). `plot_figures.py`는 결과 JSON을 읽고 `report/figures/`에 그림을 씁니다.

## 출처와 라이선스

논문은 CC BY 4.0입니다. 구현은 github.com/ott-jax/ott(Apache-2.0)이며 이 폴더에는 포함하지 않았습니다. 이 폴더의 분석과 스크립트는 논문 표와 식을 다시 계산한 것이며 원문 PDF는 포함하지 않습니다.
