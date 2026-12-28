# RAFT (arXiv:2003.12039) 분석 노트

Teed, Deng의 *RAFT: Recurrent All-Pairs Field Transforms for Optical Flow*(ECCV 2020 최우수 논문상)를 구현 모드로 분석한 노트입니다. 전 화소 쌍 상관 볼륨, 4단 피라미드, 반지름 r 색인, 합성곱 GRU 갱신을 무작위 초기화한 작은 모듈과 고정 시드 합성 특징으로 확인하고(PyTorch CPU, pytest 63개) 논문 표를 다시 계산했습니다. 학습, 모델 추론, 체크포인트·데이터셋 사용, 공식 코드 실행은 하지 않았습니다. 논문 원문 PDF와 논문 그림, 공식 코드는 넣지 않았습니다(arXiv 라이선스가 CC가 아니라서. 원문은 arXiv:2003.12039, 공식 코드는 github.com/princeton-vl/RAFT, BSD-3-Clause).

## 결과 요약

- 색인은 상관값의 쌍선형 샘플링이고, 풀링한 f₂를 보간해 내적하는 O(NM) 구현(볼륨 없음)과 값이 1e-4 안에서 같습니다. 반지름 0 색인의 레벨 0 채널은 ⟨f₁, Warp(f₂)⟩/√D입니다.
- 색인 창은 논문 식 2(L1 반지름 r, r = 4에서 41칸)와 코드(정사각 81칸, 4레벨 324채널)가 다릅니다. 논문 그림 7의 인코더 폭(64/128/192)은 파라미터 6.63M이라 논문의 4.8M과 맞지 않고 코드의 64/96/128이 4.81M으로 맞습니다.
- Sintel의 30%(final)·36%(clean) 감소는 워밍 시작과 추가 데이터 기준이고, 같은 모델의 두 프레임 값은 같은 데이터 그룹 기준 23.0–23.7%, Sintel만 쓴 그룹 기준 16.8–17.8%입니다.
- 1/8 해상도, fp32에서 전 화소 쌍 볼륨은 436×1024에서 0.20 GB, 1088×1920에서 4.26 GB(피라미드 5.27 GiB)로 해상도에 4제곱으로 늘어납니다. 논문의 "상관 95 ms, 전체 550 ms"는 17.3%이고 1080Ti 최대 성능의 51%입니다.
- 표 2에서 상관이 워핑보다 크게 낫다는 결과는 합성곱 GRU 갱신기에서 얻은 것이고, 후속 WAFT는 트랜스포머 갱신기에서 둘이 비슷하다고 보고합니다.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` ... `04_claim_verification.md` | 논문 분석, 계보와 이후 문헌, 검산·표 재계산, 주장 C1–C12와 불일치 D1–D12 |
| `analysis/minimal_impl.py`, `test_minimal_impl.py` | 구현과 pytest 63개 |
| `analysis/run_checks.py`, `run_checks_results.json` | 표 재계산과 산술, 레벨별 argmax 토이와 결과 |
| `analysis/r5_r6_baseline_tables.py`, `r7_train_scripts_static.py`와 결과 json | FlowNet2 3.14 대 3.54 출처, 후속 논문의 RAFT 기준선 복사 확인(옮긴 표 값 대조), 공식 학습 스크립트와 표 3 정적 대조(r7은 공식 clone이 있어야 다시 돌릴 수 있음) |
| `analysis/plot_figures.py`, `figures/` | 우리가 그린 그래프 두 장 |

## 재실행

```bash
pip install torch matplotlib pytest
cd analysis
python3 -m pytest test_minimal_impl.py -q -p no:cacheprovider
python3 run_checks.py
python3 plot_figures.py
```

## 출처와 라이선스

- 논문: arXiv 2003.12039v3, arXiv 비독점 배포 라이선스(CC가 아님). 그래프는 모두 우리가 그렸습니다.
- 공식 코드는 BSD-3-Clause이나 복사하거나 실행하지 않았고, 이 폴더의 구현은 논문 설명과 정적 읽기로 직접 짰습니다. 표 수치는 논문 PDF에서 옮긴 값입니다.
