# The Polar Express (arXiv:2505.16932) 계보와 관련 연구

## 1. 계보

| 시기 | 연구 | 이 논문과의 관계 |
|---|---|---|
| 1970–1991 | Kovářík 1970, Björck & Bowie 1971, Leipnik 1971, Higham 1986, Kenney & Laub 1991: 다항식 Padé 반복(Newton–Schulz 포함)과 Newton 반복 | 정리 3.3의 수렴 차수와 증명 도구(Kenney & Laub, Theorem 3.1)의 출처 (§B, 부록 D) |
| 2010 | Nakatsukasa, Bai, Gygi: QDWH(QR 기반 가중 Halley) | 유리 함수 방식. 역행렬·QR이 필요해 GPU에 맞지 않는다고 §1.2에서 제외 |
| 2012 | Nakatsukasa & Higham: 극분해 반복의 후진 안정성 | 비단조 다항식에서 부호가 뒤집히는 정밀도 손실의 출처(부록 G의 쿠션) |
| 2014 | Chen & Chow: Newton–Schulz의 적응 스케일링(미출판 보고서) | d = 3에서 이 논문과 같은 방법. 쿠션의 출처. 일반 차수와 전역 최적성 증명은 없음 (§B) |
| 2016 | Nakatsukasa & Freund: Zolo-pd(Zolotarev 최적 유리 함수의 적응 반복) | "구간에 맞게 최적 근사를 고르고 매 단계 구간을 갱신"하는 틀의 원형. 이 논문은 같은 틀을 다항식으로 옮김 |
| 2022 | Lee 외: 동형 암호용 부호 함수의 합성 다항식 minimax | 스칼라 부호 함수에 대한 독립적 유사 방법(§B). 차수·반복 수 튜닝이 초점 |
| 2024 | Jordan 외(Muon 블로그), Bernstein & Newhouse: Muon과 5차 NS 반복 | 개선 대상. 계수 (3.4445, −4.7750, 2.0315)는 휴리스틱 탐색 |
| 2025 | Cesista, You, Jordan: 6단계 계수 | 두 번째 기준선(논문에는 계수 미기재, 공식 저장소 노트북에 있음) |
| 2025-05 | **Polar Express**(arXiv:2505.16932) | 이 문서의 대상 |
| 2025-06 | Grishina, Smirnov, Rakhuba: CANS(arXiv:2506.10935) | 동시 연구. 3차 최적 계수, 고차는 Remez. 논문 §B는 전역 최적성 증명과 유한 정밀도 처리가 없다고 구분함 |

## 2. 이후 문헌 (arXiv API 메타데이터와 초록 수준으로만 읽음)

| 연구 | 이 논문과의 관계 |
|---|---|
| PRISM(arXiv:2601.22137, 2026-01) | 스케치로 현재 스펙트럼에 다항식을 적합해 스펙트럼 경계 추정이 필요 없는 적응 방식. ℓ 추측 문제를 우회함. 5차 직교화는 X(I + R/2 + αR²)이고 α는 식 (3)의 최소화(§4, 표 1)입니다. 본문 알고리즘을 읽고 스케치 없이 구현해 비교했습니다(`03` §6.1) |
| Cost-free Spectral Estimation(arXiv:2609.33047, 2026-09) | NS 내부의 Gram 행렬에서 스펙트럼 모멘트를 공짜로 얻어 층·시간별로 다항식 선택. 고정 ℓ의 한계를 다룸. 본문 §5.1, 부록 F를 읽었습니다: 기준선이 PE[10⁻⁵, 1]이고 표 22는 기본 PE[10⁻³, 1]가 그 기준선보다 손실이 0.004–0.007 높습니다(`03` §6.1) |
| Polar Switch(arXiv:2610.26742, 2026-10) | 대칭 행렬곱 "회로"로 같은 차수를 더 적은 FLOPs로. Polar Express 대비 정사각 행렬에서 런타임 15.5–18.7% 감소(초록의 주장) |
| Gram Newton-Schulz(`Dao-AILab/gram-newton-schulz`, 블로그) | NS를 Gram 행렬 XXᵀ 위에서 반복하는 수학적 동치 재구성과 대칭 GEMM 커널. 저자에 Amsel이 포함됩니다. README와 `coefficients.py`를 읽었고(2026-12-28) 계수는 논문 원계수를 안전 계수 1.05로 나눈 것이라 이 논문 Implementation 1과 다릅니다(`03` §6.1) |
| How Much Orthogonalization Does Muon Need?(arXiv:2606.00371) | 절단한 Polar Express, Muon-Jordan, 3차 NS, FP32 SVD가 GPT-2 Small에서 최종 손실이 거의 같다고 보고함 |
| On MUON optimization(arXiv:2608.04607), Training-Loss Guarantees(arXiv:2610.03306), Convergence of Muon with Newton-Schulz(arXiv:2601.19156) | 유한 단계 NS(Polar Express 포함)를 쓰는 Muon의 수렴·비수렴 분석. 이 논문이 "바로 따라온다"고 한 수렴 보장(§3.1 끝)을 별도로 다룸 |

이 표에서 PRISM, 2609.33047, Gram Newton-Schulz 저장소는 본문(알고리즘·실험 절)과 계수 파일을 읽었고(2026-12-28, CANS(arXiv:2506.10935)는 부록 J의 계수를 읽음) 나머지는 초록과 메타데이터만 읽었습니다. 나머지의 세부 주장은 `04`에서 "초록 수준"으로 표시했습니다.

## 3. 자료 표

| 자료 | 라이선스 | 별 | 마지막 push | 비고 |
|---|---|---|---|---|
| `NoahAmsel/PolarExpress` (HEAD `f717e2c6b3ef6f67a5e00ab7f5371a85377e6fbe`) | MIT | 40 | 2026-10-04 | `polar_express.py`(Algorithm 2와 `PolarExpress` 함수, 약 90줄), `plotsforpolar.ipynb`, README. 정적으로만 읽음 |
| `modichirag/GPT-opt`(polar 브랜치) | 라이선스 표기 없음 | 6 | 2026-10-29 | 논문 학습 코드. 읽지 않음 |
| `Dao-AILab/gram-newton-schulz` | 라이선스 표기 없음 | 196 | 2026-07-02 | "Fast Polar Decomposition for Muon". 읽지 않음 |
| arXiv:2505.16932 | arXiv 비독점 배포 라이선스 | | v5 2026-05-04 | 논문 그림은 게시하지 않음 |

## 4. 이 저장소의 다른 분석과의 관계

- `muon_scalable/`: Muon의 5차 Jordan 계수에서 f(1) = 0.70이고 특이값이 [0.68, 1.13]을 맴돈다는 성질을 확인했습니다(`muon_scalable/analysis/03`). 이 폴더의 `03` §6이 같은 값(0.318 오차 바닥, 반복 후 범위 [0.47, 1.20])을 다시 얻고, Polar Express가 이 성질을 어떻게 바꾸는지(1 근처로 수렴, 대신 ℓ 이하는 0으로) 보입니다.
- `muon_heavy_tail/`: 부정확한 극분해를 이론에서 다루는 쪽입니다. 이 논문의 5–6회 근사가 정확한 극분해와 같은 학습 성능을 낸다는 주장(그림 5)은 그쪽 이론이 가정하는 "정확한 lmo"와 닿아 있습니다.
- `soap/`, `optimizer_benchmark/`: Muon 계열 비교의 맥락입니다. `optimizer_benchmark/`의 D-Muon이 어떤 NS 계수를 쓰는지는 이 폴더에서 확인하지 않았고, Polar Express로 바꾼 결과는 그 벤치마크에 없습니다.
- 로봇 쪽 분석과 겹치는 논문은 없습니다.
