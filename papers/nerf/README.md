# NeRF (arXiv:2003.08934) 분석 노트

Mildenhall et al.(ECCV 2020 구두, 최우수 논문 명예상)의 NeRF를 구현 모드로 분석한 노트입니다. 부피 렌더링의 구간 상수 구적(알파 합성), 위치 부호화, 계층 샘플링의 역 CDF, 공식 코드 구조의 MLP를 무작위 초기화한 작은 PyTorch 모듈로 짜서(CPU, 학습 없음, pytest 24개) 성질을 확인했습니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(arXiv 라이선스가 CC가 아니라서). 공식 코드(`bmild/nerf`, MIT)는 읽기만 했고 이 폴더에 넣지 않았습니다.

## 결과 요약

- 구간 상수 밀도·색에서 식 3은 식 1과 정확히 같고(1e-13), 매끄러운 밀도에서는 1차로 수렴합니다(차수 0.82에서 0.99). 투과율은 단조 감소이고 가중치 합은 1 - exp(-Σσδ) 이하이며 뒤에서 앞으로의 재귀와 같은 값입니다.
- 밀도 기울기의 닫힌 식 ∂C/∂σ_j = δ_j[T_{j+1} c_j - Σ_{i>j} w_i c_i]가 autograd와 1e-12 안에서 일치하고, c_j가 뒤쪽 합성색과 같으면 0입니다.
- 위치 부호화는 2의 거듭제곱 선 스펙트럼이고 선형 표현으로는 그 주파수만 만들어집니다. 한 성분의 기울기 노름은 π²(4^L - 1)/3입니다.
- 역 CDF 표본의 CDF가 u와 1e-12 일치하고 칸별 표본 수가 N_f ŵ_i에서 1 이내입니다.
- 논문 식과 공식 코드가 위치 부호화의 π와 입력 항, 층화 구간, 마지막 구간 길이(10^10), 계층 샘플링 구간(중점, w[1:-1])에서 다릅니다. 두 망 파라미터는 1,191,688개로 4.77 MB입니다.
- 이후 문헌: 점 표본의 앨리어싱과 두 망 통합(Mip-NeRF, arXiv:2103.13415), 자세 전제(NeRF--, BARF), 유계 장면 전제(NeRF++, Mip-NeRF 360), 속도(DVGO, Instant-NGP).

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` ... `04_claim_verification.md` | 논문 분석, 계보, 식 검산·표 재계산, 이후 문헌 C1-C13과 공식 코드 정적 대조 D1-D9 |
| `analysis/minimal_impl.py`, `test_minimal_impl.py` | 구현과 pytest 24개 |
| `analysis/arith_checks.py`, `arith_results.json` | 파라미터·저장량·MAC·학습 계산량 산술, 표 1-2 재계산 |
| `analysis/r5_thin_shell_scan.py`, `r6_last_delta_white_bg.py`, `r7_mipnerf_tables.py`와 결과 json | 얇은 껍질 놓침 임계 스캔, 마지막 δ와 흰 배경 상호작용, Mip-NeRF 표 2 옮김·재계산 |
| `analysis/plot_figures.py`, `plot_results.json`, `figures/` | 우리가 그린 그래프 두 장 |

## 재실행

```bash
pip install torch matplotlib pytest
python3 -m pytest analysis/test_minimal_impl.py -q
cd analysis
python3 arith_checks.py
python3 plot_figures.py
```

## 출처와 라이선스

- 논문: arXiv 2003.08934v2, arXiv 비독점 배포 라이선스(CC 아님). 그래프는 모두 우리가 그렸습니다.
- 공식 코드는 MIT이나 복사하거나 실행하지 않았고, 이 폴더의 구현은 논문 설명으로 직접 짰습니다.
