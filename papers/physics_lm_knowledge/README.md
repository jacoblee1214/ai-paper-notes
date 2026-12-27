# Physics of Language Models: Part 3.1 (arXiv:2309.14316) 분석 노트

Allen-Zhu와 Li(ICML 2024 스포트라이트)의 합성 전기 실험을 구현 모드로 분석한 노트입니다. **학습 없이** 표를 다시 계산하고, 설계의 성질을 닫힌 식으로 확인하고, 데이터 생성기·증강·QA 분할·탐침 위치와 무작위 초기화 트랜스포머의 순전파를 PyTorch로 짰습니다(CPU, pytest 36개). 논문 원문 PDF와 논문 그림은 넣지 않았습니다(arXiv 라이선스가 CC가 아니라서). 공식 코드는 없습니다.

## 결과 요약

- 표(Figure 1a, 3, 17) 46개 행의 "mean acc" 열이 모두 여섯 속성의 산술평균보다 0.17–1.32%p 작습니다(평균 0.57%p). 정의가 본문에 없습니다.
- 사전학습 횟수 산술(단계 × 배치 96 × 512 ÷ (10만 × 전기 토큰))이 논문의 540, 1000, 1350회와 맞고, 혼합 학습은 같은 단계에서 전기를 약 107.7회, 사전학습 + 미세조정(538.7회)의 1/5만 봅니다.
- "증강이 많을수록 좋다"는 multi2 → multi5에서 순서 섞기 없이 41.1 → 41.0, +fullname에서 84.0 → 82.4로 일부 비교에서 성립하지 않습니다. 시드·반복은 논문에 없습니다.
- 문장 순서 720가지 전수로, company_city를 맥락만으로 아는 칸의 평균이 7/6개(company_city 칸의 1/3)입니다.
- 앞선 두 속성(생일 + 도시)이 N = 100k에서 99.26%의 사람을 유일하게 식별해 P-probing 위치 2 이후의 높은 정확도가 이름 위치 저장의 증거인지 가르기 어렵습니다(이 노트의 해석).
- 이후 문헌(Part 3.2·3.3, Pre-instruction-tuning, EntiGraph 등)은 초록 수준으로 C1–C10에 정리했습니다.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` ... `04_claim_verification.md` | 논문 분석, 계보, 검산과 최소 구현 시험, 이후 문헌 C1-C10 |
| `analysis/minimal_impl.py`, `test_minimal_impl.py` | 구현과 pytest 36개 |
| `analysis/run_checks.py`, `results.json`, `paper_tables.py` | 표 재계산과 닫힌 식, 결과, 옮겨 적은 표 값 |
| `analysis/mean_def_test.py`, `mean_def_results.json` | 평균 열 정의 후보 시험 |

## 재실행

```bash
pip install torch pytest
cd analysis
python3 -m pytest test_minimal_impl.py -q
python3 run_checks.py
```

## 출처와 라이선스

- 논문: arXiv 2309.14316v3, arXiv 비독점 배포 라이선스(CC 아님). 표 값은 `paper_tables.py`에 옮겨 적은 숫자이며 그림은 넣지 않았습니다.
- 구현은 논문 설명으로 직접 짰고, 생성된 데이터는 논문의 이름·도시 목록이 아니라 합성 토큰입니다.
