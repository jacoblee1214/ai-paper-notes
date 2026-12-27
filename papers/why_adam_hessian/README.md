# Why Transformers Need Adam: A Hessian Perspective (arXiv:2402.16788) 분석 노트

Zhang 외(NeurIPS 2024 포스터)가 "Transformer에서 SGD가 Adam보다 나쁜 것은 블록별 Hessian 스펙트럼이 크게 달라서이고 Adam은 블록마다 다른 학습률로 이를 다룬다"고 주장한 논문을 검증 모드로 분석한 노트입니다. 이론은 닫힌 식과 고정 입력의 선형대수로 검산했고(이차 함수 사례 3, 4와 정리 1, 명제 1, 표 1·3의 재계산, 가우스 평활 JS 거리의 민감도), 공식 코드(`github.com/zyushun/hessian-spectrum`)는 정적으로만 읽어 대조했습니다. **모델 학습, 모델의 Hessian 계산, 표본 추출 시뮬레이션, 코드 실행, 데이터·가중치 다운로드, 설치는 하지 않았습니다.** 논문의 arXiv 라이선스는 CC BY 4.0이라 도식과 차트인 그림 7, 8은 출처를 적고 넣었고 나머지 그래프는 직접 그렸습니다. 원문 PDF는 넣지 않았습니다(arxiv.org/abs/2402.16788).

## 검증 결과 (요약)

- 정리 1과 증명은 맞습니다. 한 스텝 보장이 고정 시작점 6개 × 사례 2개, 12개에서 정확한 최악 비율로 모두 성립합니다. 그러나 경계는 실제(최적 η) 반복 수보다 45–3,100배 느슨하고, §4.2의 "Adam이 약 5배 빠를 수 있다"는 max κ_l ≈ 1이라는 계산에 기대는데 Case 3의 첫 블록 {1, 2, 3}은 κ₁ = 3이라 r ≤ 1000에서 1.67배입니다(정리가 GD를 이기는 조건은 r < 1,667).
- 명제 1(GD 하한)의 계수는 q²입니다. 증명(식 11)이 손실의 지수를 t로 적었고 올바른 값은 2t라서 κ = 5000에서 정확한 한 스텝 비는 0.99920이고 식 (5)의 0.99960이 아닙니다. Õ(κ)는 그대로이고 손실 1e-6배까지 17,269회입니다.
- 사례 3, 4에서 GD는 같고(같은 스펙트럼) 갈리는 것은 Adam(β2 = 1, 고정 전처리 GD)입니다. Case 3에서 11.6–134회(GD의 1/129–1/1,491), Case 4에서 8,372–33,657회(GD의 0.49–1.95배).
- JS⁰는 재현할 수 없습니다. 표 1의 7개 값 중 5개가 JS 거리의 상한 0.833을 넘고, 공식 코드에 JS 계산이 없으며, Case 4 스펙트럼의 JS 거리는 평활 폭 σ에 따라 0.78에서 0.047로 변합니다. 모델별 SGD 격차 수치가 없어 상관은 계산할 수 없고 이진 분리 검정의 최소 p는 0.048입니다.
- 그림 5(a)는 점진적 악화가 아니라 절벽입니다(SGD가 c = 9에서 0.94, c = 10에서 0.21, c ≥ 11에서 0.10, 눈으로 읽음). 모든 실험이 단일 실행이고 오차 막대가 없습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 실험, 한계, 버전 간 차이 |
| `analysis/02_prior_work.md` | 계보, 관련 연구, 자료 표 |
| `analysis/03_analysis.md` | 명제 1, 사례 3·4와 정리 1, JS 민감도, 표 1·3 검산 |
| `analysis/04_code_verification.md` | 코드 대조와 논문 내부 불일치 D1-D9, 주장 검증 C1-C13 |
| `analysis/hessian_checks.py`, `hessian_checks_results.json` | 검산 스크립트와 결과 |
| `analysis/plot_figs.py` | 직접 그린 그래프 |
| `report/figures/` | 직접 그린 그래프(`own_*`)와 논문 그림 7, 8(`paper_fig*`, CC BY 4.0, 출처 Zhang 외 arXiv:2402.16788) |

## 재실행

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHONDONTWRITEBYTECODE=1 python3 -I analysis/hessian_checks.py
MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 python3 -I analysis/plot_figs.py
```

`hessian_checks.py`는 numpy만 쓰고 약 5초, 메모리 약 11 MB입니다. `plot_figs.py`는 matplotlib이 필요합니다.

## 출처와 라이선스

논문은 CC BY 4.0(arXiv abs 페이지)입니다. 논문 그림 7, 8은 같은 라이선스로 출처를 밝히고 넣었습니다. 인용한 외부 수치(표 1, 3)와 이후 문헌의 서술은 해당 논문의 값입니다.
