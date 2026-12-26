# QLoRA: Efficient Finetuning of Quantized LLMs (arXiv:2305.14314) 분석 노트

Dettmers, Pagnoni, Holtzman, Zettlemoyer (University of Washington, NeurIPS 2023 구두)를 구현 모드로 분석한 노트입니다. NF4 값표, 블록별 absmax 양자화, 이중 양자화, 양자화된 기저 + LoRA 선형층을 무작위 초기화한 작은 모듈(PyTorch, float64, CPU, 학습·사전학습 가중치·데이터셋·표본 평균 없음)에 구현해 pytest 32개로 결정적 성질을 확인했습니다. 기댓값은 닫힌 식(정규분포 구간 적분)과 구적으로 계산했습니다. 논문 표 2-7, 11-13과 그림 6의 숫자를 재계산했고, 공식 코드(artidoro/qlora)와 bitsandbytes의 값표·양자화 함수는 정적으로만 읽었습니다(실행 안 함).

## 검증 결과 (요약)

- NF4는 구간 확률이 균등하지도 MSE 최적도 아닙니다. 블록 64, i.i.d. N(0,1)에서 항목 확률은 0.017-0.092(엔트로피 3.885비트, INT4 3.500, FP4 3.818)이고 원소당 MSE는 NF4 8.46e-3, INT4 11.58e-3, FP4 11.17e-3, 양 끝 고정 MSE 최적 7.90e-3입니다. 부록 E의 값표는 식 (4)의 글자 그대로가 아니라 공식 구현의 방법(offset 0.9677083)으로 재현됩니다(최대 차이 1.1e-7).
- 이중 양자화 산술(0.127비트, 0.373비트 절감, 65B에서 3.04 GB)은 정확합니다. 같은 저장 비트에서 블록을 4배 작게 하면(B = 256 -> DQ B = 64) MSE가 13% 줄어듭니다.
- 표 4(MMLU, 8셀): NF4 + DQ - BF16 평균 -0.05(90% 구간 [-0.64, +0.54]), FP4 - NF4는 8셀 모두 음수(정확 부호 검정 p = 0.0078). 인쇄된 NF4 평균 53.1은 재계산 52.99입니다.
- 표 3: T5-11B에서 전체 미세조정(62.0)이 모든 어댑터 행(60.7-60.9)보다 1.1-1.3 높습니다. 표 11의 크기·에폭 효과는 최대 3.4점으로 본문의 0.0-0.5와 다릅니다.
- 표 6의 Open Assistant 33B와 Vicuna 13B 행이 네 칸 모두 같고, 표 1의 Elo ±1은 프롬프트 표본 오차가 아닙니다(쌍당 80-240회 가정 시 SE 39-22점).
- 780 GB 주장은 12 B/파라미터 x 65.286B = 783.4 GB로 맞고, 그림 6의 옵티마이저 막대는 가중치 기울기의 정확히 4배입니다.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` | 문제, 방법, 표·그림 요약, 한계, 논문 안의 모호함과 불일치 |
| `analysis/02_prior_work.md` | 구성 요소 출처, 계보, 후속 연구(arXiv 초록 수준), 자료 표 |
| `analysis/03_analysis.md` | 식 유도 검산, 구현이 확인한 성질, 메모리 산술, 표 재계산 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C16, 공식 코드 대조 D1-D10 |
| `analysis/minimal_impl.py` | 최소 구현 (PyTorch): 값표, 블록 양자화, 이중 양자화, QLoRA 선형층, 닫힌 식 MSE |
| `analysis/test_minimal_impl.py` | pytest 32개 (약 2초) |
| `analysis/recompute.py`, `recompute_results.json` | 표 재계산 (scipy 필요) |
| `analysis/plot_levels.py`, `figures/qlora_levels_masses_mse.png` | 값표 위치, 항목 확률, 블록 크기별 MSE 차트 (우리가 그림) |
| `figures/paper_fig*.png` | 논문 그림 1, 2, 3, 6 (CC BY 4.0, 도식·차트만) |

## 재실행

```bash
pip install torch scipy pytest matplotlib numpy
cd analysis
python3 -m pytest test_minimal_impl.py -q    # 32 passed
python3 recompute.py                           # recompute_results.json
python3 plot_levels.py                         # ../figures/qlora_levels_masses_mse.png
```

## 출처와 라이선스

- 논문: arXiv 2305.14314 v1, CC BY 4.0(abs 페이지 확인). 논문 그림 1, 2, 3, 6은 도식과 차트라 넣었습니다(© 저자, CC BY 4.0). 사진, 사람 얼굴, 예시 문장이 든 그림은 넣지 않았습니다.
- 학회: NeurIPS 2023 구두(neurips.cc 공식 목록과 Crossref에서 확인, DOI 10.52202/075280-0441).
- 공식 코드 artidoro/qlora와 bitsandbytes는 MIT 라이선스이며 이 노트에는 포함하지 않았습니다.
