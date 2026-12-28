# 3D Gaussian Splatting (arXiv:2308.04079) 분석 노트

Kerbl et al.(ACM TOG 2023, SIGGRAPH 2023)의 3D Gaussian Splatting을 구현 모드로 분석한 노트입니다. 공분산 분해, 투영, 앞에서 뒤로 알파 합성, 타일 정렬 래스터화를 무작위 초기화한 작은 PyTorch 모듈로 짜서(CPU, 학습 없음, pytest 29개) 성질을 확인했습니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(ACM 판 서식의 출판사 라이선스 고지가 있어서). 공식 코드(`graphdeco-inria/gaussian-splatting`, 비상업 연구 라이선스)는 읽기만 했고 이 폴더에 넣지 않았습니다.

## 결과 요약

- 공분산 Σ = R S Sᵀ Rᵀ는 s와 q가 무엇이든 양의 준정부호입니다. 쿼터니언 정규화는 PSD가 아니라 "s가 축 길이"라는 의미를 지키려고 필요합니다. 부록 A 식 (11)은 autograd와 오차 0.0으로 맞습니다.
- 투영 Σ' = J W Σ Wᵀ Jᵀ는 직교 투영에서 정확한 한계화이고 원근에서는 2차 근사입니다(σ/z = 0.2에서 17%, 0.05에서 0.9%).
- 알파 합성은 NeRF 구적과 1e-12 안에서 같지만 알파의 정의가 달라, 정확한 부피 알파가 3DGS 프로파일보다 크거나 같습니다(중심 광학 깊이 2에서 최대 0.205 차이). 평균 깊이 정렬은 깊이로 겹치면 부피 렌더와 최대 0.30 차이가 납니다.
- 표 재계산: 표 1 평균이 장면별 표와 반올림 안에서 맞습니다. Mip-NeRF360 PSNR은 27.21 대 27.69로 낮고 9장면 중 3장면에서만 앞서며, 학습 시간 "35-45분"은 T&T(26.9분)에서 표와 어긋납니다.
- 공식 코드 정적 대조: 복제가 위치를 옮기지 않음, 논문에 없는 저역 필터 0.3과 FOV 클램프, 밀도화 500-15000번, 부록 C는 (1-alpha)로 나눔.
- 래스터라이저 버퍼 산술: Gaussian당 79 B, 복제당 24 B(+정렬 보조 추정 12 B), 화소당 16 B. 311만 Gaussian, 1080p에서 평균 복제 2타일이면 약 503 MB.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` ... `04_claim_verification.md` | 논문 분석, 계보, 식 검산·표 재계산, 이후 문헌 C1-C12와 공식 코드 정적 대조 D1-D12 |
| `analysis/minimal_impl.py`, `test_minimal_impl.py` | 구현과 pytest 29개 |
| `analysis/arith_checks.py`, `arith_results.json` | 알파 차이, 정렬 오차, 투영 오차, 타일 대 조밀, 메모리 표, 기울기 검사 |
| `analysis/verify_tables.py`, `verify_results.json` | 표 1-9 재계산, 장면별 승패 |
| `analysis/r4_...`, `r5_...` (정적 읽기), `r6_hand_gradient.py`, `r7_stopthepop_toy.py`, `r8_alpha_conversion_toy.py`와 결과 json | simple-knn 정의, 워밍업 코드 위치, 손 기울기 대 autograd, 화소별 정렬 토이, α 변환 토이 (r4, r5는 공식 코드 clone이 있어야 다시 돌릴 수 있음) |
| `analysis/plot_figures.py`, `figures/` | 우리가 그린 그래프 두 장 |

## 재실행

```bash
pip install torch scipy matplotlib pytest
python3 -m pytest analysis/test_minimal_impl.py -q
cd analysis
python3 arith_checks.py
python3 verify_tables.py
python3 plot_figures.py
```

## 출처와 라이선스

- 논문: arXiv 2308.04079v1, arXiv abs의 라이선스는 CC BY 4.0이나 ACM 판 PDF에 출판사 저작권 고지가 있어 논문 그림은 쓰지 않았습니다. 그래프는 모두 우리가 그렸습니다.
- 공식 코드는 Inria와 MPII의 비상업 연구용 라이선스이며 복사하거나 실행하지 않았고, 이 폴더의 구현은 논문 설명으로 직접 짰습니다.
