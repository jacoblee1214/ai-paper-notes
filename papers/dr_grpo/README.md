# Dr. GRPO, Understanding R1-Zero-Like Training (arXiv:2503.20783) 분석 노트

*Understanding R1-Zero-Like Training: A Critical Perspective*(Liu, Chen, Li, Qi, Pang, Du, Lee, Lin, COLM 2025)의 GRPO 편향 식 검산(응답 4개 예, 표본 조합 전체 열거), 표 1·4 재계산과 Wilson·Fisher 점검, 그림 5·8·9의 벡터 곡선 판독(3개 시드 밴드 검정), 공식 코드 정적 대조, 학습 질문과 평가 문항의 겹침을 정리한 자료입니다. **학습, 모델 추론, 설치, 공식 코드 실행, 가중치 다운로드는 하지 않았습니다.** 논문은 CC BY 4.0이라 차트·도식(그림 3, 4, 5, 6, 9)만 넣었고 나머지 그래프는 직접 그렸습니다. 공식 코드(MIT)는 넣지 않았습니다. 원문은 arxiv.org/abs/2503.20783에서 받을 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험, 주장 A1-A9, 한계, 판본 |
| `analysis/02_prior_work.md` | 계보, 이후 문헌, 자료 표 |
| `analysis/03_analysis.md` | 편향 식 검산, 표 재계산, 곡선 판독, 겹침 |
| `analysis/04_code_verification.md` | 논문 대 코드 대조 K1-K7, D1-D8, 주장 검증 C1-C15 |
| `analysis/*.py`, `*.json` | 재계산 스크립트와 결과 |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd analysis
python3 -I bias_derivation.py && python3 -I plot_figures.py
```

`dr_grpo_tables.py`는 원문 PDF(`paper/paper.pdf`)를, `data_overlap.py`는 공식 저장소 clone(`repo/`)을 필요로 합니다. 각 스크립트는 CPU 한 스레드 수 초, 메모리 약 100 MB 이하입니다(numpy, scipy, sympy, pymupdf, pyarrow, matplotlib).

## 출처와 라이선스

논문은 CC BY 4.0입니다. 공식 구현은 github.com/sail-sg/understand-r1-zero(MIT)이며 포함하지 않았습니다. 원문 PDF는 포함하지 않습니다.
