# Latent Diffusion (arXiv:2112.10752) 분석 노트

Rombach 외의 *High-Resolution Image Synthesis with Latent Diffusion Models*(CVPR 2022)를 구현 모드로 분석한 노트입니다. 무작위로 초기화한 작은 모듈(차원 16 이하, 토큰 77개 이하)의 순전파와 기울기 한 번(갱신 없음), 닫힌 식 산술로 교차 어텐션의 성질, U-Net·복호기의 MAC과 파라미터, 잠재 배율 0.18215의 효과를 검산했습니다(PyTorch CPU float64, pytest 31개). 학습, 모델 추론, 체크포인트·데이터셋 사용, 공식 코드 실행, FID 재현은 하지 않았습니다. 논문 원문 PDF와 공식 코드는 넣지 않았고(원문은 arXiv:2112.10752, 공식 코드는 github.com/CompVis/latent-diffusion, MIT), 논문 그림은 넣지 않았습니다.

## 결과 요약

- 공개 설정의 잠재 배율 0.18215는 잠재 표준편차 5.49의 역수이고 논문 본문에 없습니다. KL 벌점(10^-6)은 분산을 붙들지 못하며(가중 후 0.053), 배율이 없으면 유효 SNR이 30배가 되어 SNR이 1 아래로 가는 시각이 354에서 816으로 밀립니다(SD 일정, 닫힌 식).
- 조건이 토큰 하나(클래스 라벨)이면 교차 어텐션 출력은 질의와 무관한 상수 벡터입니다. 논문의 클래스 조건 모델이 이 경우입니다.
- 축소율 f는 압축 수준의 단독 척도가 아닙니다. 표 13의 원소 압축률 3f^2/c는 1, 6, 16, 48, 96, 96배이고, 같은 2M 스텝에서 본 이미지가 14M에서 224M으로 16배 다릅니다.
- U-Net MAC·파라미터 닫힌 식은 FlopCounterMode와 정확히 일치하고 표 13의 모델 크기를 0.2% 안에서 맞춥니다(LDM-4만 +2.5%). 복호기 포함 표집 비용은 f=8에서 화소 공간의 1/9.4이고 f=32에서는 복호기가 42%입니다.
- 표 6의 FID 개선 1.6배는 어텐션 없는 VQ 변형에서 1.55배이고, 표 2의 FID는 GLIDE, Make-A-Scene보다 나쁩니다.

- 후속(2027-01-02): 0.18215는 LDM, SD v1, SVD, DiT, SiT가 공유하고(암시 표준편차 5.49) SDXL 0.13025(7.68), SD3와 FLUX는 평균 이동을 더한 (z-shift)*s, Wan 2.1은 채널별 통계를 씁니다. 표 13 설정 MAC은 합성곱 57-93%, 교차 어텐션 0.6-4.2%이고 NFE 50의 복호기 비중은 6-42%(f=4-32), NFE 1-4에서는 44-97%입니다.
| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` ... `04_claim_verification.md` | 논문 분석, 계보와 이후 문헌(초록 수준), 검산·표 재계산, 주장 C1-C15와 코드 대조 D1-D10 |
| `analysis/minimal_impl.py`, `test_minimal_impl.py` | 구현과 pytest 39개(후속 8개 포함) |
| `analysis/run_checks.py`, `run_checks_results.json` | 표 재계산, 복호기·표집 비용, 배율 산술, SNR 표와 결과 |
| `analysis/r1_scale_audit.py`, `r2_mac_breakdown.py`와 결과 json | 후속: 공개 설정의 잠재 배율 감사표, MAC 종류별 분해와 복호기 비중 |
| `analysis/plot_figures.py`, `figures/` | 우리가 그린 그래프 두 장 |

## 재실행

```bash
pip install torch matplotlib pytest numpy
cd analysis
python3 -m pytest test_minimal_impl.py -q -p no:cacheprovider
python3 run_checks.py
python3 plot_figures.py
```

## 출처와 라이선스

- 논문: arXiv 2112.10752v2(arXiv 기본 비독점 배포권). 논문 그림은 넣지 않았고 그래프는 우리가 계산해 그렸습니다. 표 수치는 논문 PDF에서 옮긴 값입니다.
- 공식 코드(CompVis/latent-diffusion)는 MIT이며 복사하거나 실행하지 않았고, 이 폴더의 구현은 논문 식으로 직접 짰습니다.
