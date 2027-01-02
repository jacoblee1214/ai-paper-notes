# LoRA (arXiv:2106.09685) 분석 노트

Hu 외의 *LoRA: Low-Rank Adaptation of Large Language Models*(ICLR 2022 포스터)를 구현 모드로 분석한 노트입니다. 무작위로 초기화한 작은 모듈(차원 256 이하, PyTorch CPU float64)로 LoRA 선형층, Wq·Wv에만 붙인 어텐션, 병합·해제, 다중 어댑터 배치 계산, 식 (4)의 부분공간 유사도, 표 7의 사영 노름, B만 한 스텝 갱신의 닫힌 식을 구현하고 pytest 44개(후속 점검 10개 포함)로 확인했습니다. 학습, 모델 추론, 체크포인트·데이터셋 사용, 공식 코드 실행, GPU 지연 측정은 하지 않았습니다. 논문 원문 PDF와 공식 코드(github.com/microsoft/LoRA, MIT)는 넣지 않았고(원문은 arXiv:2106.09685), 논문 그림은 라이선스상 넣지 않았습니다.

## 결과 요약

- B = 0이면 출력이 기저 층과 비트 단위로 같고, 병합은 float64에서 1e-12 이내로 정확합니다. 병합 후 빼서 복원하는 왕복의 상대 오차는 float32 2.7e-9, bfloat16 1.9e-4이고, 과제를 바꿔 가며 1,000번 반복하면 1% 어댑터에서 bfloat16 1.0e-3까지 커집니다(같은 어댑터의 반복은 누적되지 않음).
- B = 0에서 첫 스텝 크기는 SGD에서 s² r에 비례(α/√r이 랭크 불변), Adam 첫 스텝에서 s r에 비례(논문의 α/r이 랭크 불변)합니다. 10스텝까지의 단일 표본 토이에서 Adam과 α/r의 랭크 불변은 유지됩니다. 수천 스텝의 장기 동역학은 학습이 필요합니다.
- 식 (4)의 φ는 독립 무작위에서 기대값 max(i, j)/d(부호 있는 순열군 전수 평균으로 확인)이고, 상위 i < r 방향의 값은 (B, A) 게이지에 의존하고(같은 ΔW에서 φ(1, 1)이 0에서 1까지, 하르 게이지 평균 max(i, j)·φ_full/max(r_A, r_B)) 그림 3의 φ > 0.5는 ΔW의 성질이 아닙니다. 표 7의 무작위 열은 r‖W‖_F/d로 재현됩니다.
- 표 15의 GPT-3 LoRA 파라미터는 모두 재현되고 "10,000배"는 9,285배입니다. 1.2TB 대 350GB는 3.43배(기준 미기재), 처리량 25%는 토큰당 시간 24.6% 감소(처리량 +32.6%)입니다. GPT-2, DeBERTa의 파라미터 표기는 식과 다릅니다.
- 표 2의 RoBERTa-base LoRA 우위 +0.8은 RTE 한 과제에서 오고, GPT-3 WikiSQL 격차는 표본 오차 안입니다(검증 8,421문항은 논문 부록 D.3에 있음).

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` ... `04_claim_verification.md` | 논문 분석, 계보와 이후 문헌(초록 수준), 검산·표 재계산, 주장 C1-C14와 코드 대조 D1-D9 |
| `analysis/minimal_impl.py`, `test_minimal_impl.py`, `test_followup.py` | 구현과 pytest 34개, 후속 점검 10개 |
| `analysis/r1_merge_cycles.py`, `r2_wikisql_threshold.py`, `r3_gauge_phi.py`, `r4_multistep_scaling.py`, `r5_adapter_svd.py`와 `_results.json` | 후속 계산(R5는 공개 어댑터 파일을 `data/`에 받아야 다시 돌릴 수 있음) |
| `analysis/run_checks.py`, `run_checks_results.json` | 표 재계산, 산술, 배율 표와 결과 |
| `analysis/plot_figures.py`, `figures/` | 우리가 그린 그래프 두 장 |

## 재실행

```bash
pip install torch matplotlib pytest numpy
cd analysis
python3 -m pytest -q -p no:cacheprovider
python3 run_checks.py
python3 plot_figures.py
python3 r1_merge_cycles.py && python3 r3_gauge_phi.py && python3 r4_multistep_scaling.py && python3 r2_wikisql_threshold.py
# R5: data/banking77, data/python에 어댑터 받은 뒤(safetensors 필요): python3 r5_adapter_svd.py
```

## 출처와 라이선스

- 논문: arXiv 2106.09685v2, arXiv 비독점 배포 라이선스. 표 수치는 논문 PDF에서 옮긴 값이고 논문 그림은 넣지 않았으며 그래프는 우리가 계산해 그렸습니다.
- 공식 코드(microsoft/LoRA)는 MIT이며 복사하거나 실행하지 않았고, 이 폴더의 구현은 논문 식으로 직접 짰습니다.
