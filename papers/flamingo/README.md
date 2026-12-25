# Flamingo (arXiv:2204.14198) 분석 노트

Alayrac 외, *Flamingo: a Visual Language Model for Few-Shot Learning* (DeepMind, NeurIPS 2022 포스터)를 구현 모드로 분석한 노트입니다. Perceiver Resampler, tanh 게이트 교차 어텐션(GATED XATTN-DENSE), 이미지별 어텐션 마스크를 식으로 다시 쓰고, 무작위 초기화한 작은 모듈(PyTorch float64, CPU, 학습·사전학습 가중치·데이터 없음)로 구현해 pytest 41개로 결정적 성질을 확인했습니다. 논문의 인쇄 수치(표 1, 3, 5, 10)는 재계산했습니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(원문은 arXiv:2204.14198). 공식 코드·가중치·데이터는 공개되어 있지 않습니다.

## 검증 결과 (요약)

- 게이트가 0이면 모델 로짓이 얼린 LM과 비트까지 같고, 게이트를 열면 편차가 α에 1차로 비례합니다. 볼 키가 없는 어텐션 행이 NaN이 되는 구현이면 항등이 깨집니다.
- 시작 시점의 기울기는 게이트 스칼라에만 흐르고 교차 어텐션 가중치와 Resampler의 기울기는 정확히 0입니다.
- 이미지별 마스크에서 토큰당 어텐션하는 키 수는 이미지 수와 무관하게 0 또는 R입니다. 모든 이전 이미지를 보는 변형은 키·질의 쌍이 (N+1)/2배입니다.
- Resampler는 한 프레임 안의 패치 순서에 불변이고 프레임 순서는 시간 임베딩만 구분합니다.
- 표 10 (iv) C4 행 MSVDQA 60.6은 오류로 보이고(30.6이면 Overall이 맞음), 표 1 캡션의 "seven tasks"는 직접 세면 6개이며, "4층마다 66% 빠름"은 표의 스텝 시간과 맞지 않습니다.
- 절제는 단일 실행이고 검증 질의가 1024개라 작은 차이(약 2점 이하)는 표본 오차와 구분되지 않습니다.

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` | 문제, 방법(식·절·그림 번호), 실험, 한계 |
| `analysis/02_prior_work.md` | 계보, 이후 문헌, 이 저장소의 관련 분석, 자료 표 |
| `analysis/03_analysis.md` | 식 검산, 인쇄 수치 재계산, 표본 오차, 최소 구현과 테스트 |
| `analysis/04_claim_verification.md` | 주장 검증 C1–C16 |
| `analysis/minimal_impl.py` | 최소 구현 (PyTorch) |
| `analysis/test_minimal_impl.py` | pytest 41개 (약 1초) |
| `analysis/recompute.py`, `recompute_results.json` | 인쇄 수치 재계산, 표본 오차, 산술 |

## 재실행

```bash
pip install torch pytest
cd analysis
python3 -m pytest test_minimal_impl.py -q    # 41 passed
python3 recompute.py                           # recompute_results.json
```

## 출처와 라이선스

- 논문: arXiv 2204.14198 (arXiv.org perpetual, non-exclusive license, CC BY가 아님). 이번 게시본에는 논문 그림을 넣지 않았습니다.
- 학회: NeurIPS 2022 포스터(proceedings.neurips.cc 2022, 35권 23716-23736쪽).
