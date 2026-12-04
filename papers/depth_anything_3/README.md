# Depth Anything 3 (arXiv:2511.10647, ICLR 2026 구두) 분석 노트

*Depth Anything 3* (arXiv v1, 2025-11-13)를 광선 지도 복원식 검산, 표 재계산, 파라미터 닫힌 식, 장면 수 기반 표본 오차 민감도, 공개 코드 정적 대조로 분석한 자료입니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(arXiv 라이선스가 CC BY가 아님. 논문은 arXiv:2511.10647에서 받을 수 있습니다). 그래프는 모두 우리가 그린 것입니다. 이 폴더에는 통합 PDF가 없습니다(PDF 생성 단계가 메모리 한도에서 중단되어 만들지 않음).

## 구현 가능성 (요약)

- **모델 추론, 체크포인트·데이터셋 다운로드, 공식 코드 실행은 이 분석에서 하지 않았습니다.** 검산과 재계산은 수 초에 돕니다.
- **논문의 사전학습은 공개 자료로 재현되지 않습니다.** Giant는 128 H100 약 10일이고 학습 코드, 교사 모델, 데이터 처리가 공개되지 않았습니다 (`analysis/04`).
- **장면별 결과가 없어 표본 오차는 짝지음 차이의 표준편차를 가정한 근사입니다.**

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` | 문제, 방법(식), 학습, 벤치마크, 실험표 요약, 한계 |
| `analysis/02_prior_work.md` | 계보, 가까운 대안, GitHub·자료 표 |
| `analysis/03_analysis.md` | 광선 복원식, 파라미터·구조 비용, 표 재계산, 표본 오차, 척도 세 질문 |
| `analysis/04_code_verification.md` | 논문 대 공개 코드 대조, 라이선스, 학회 확인, 주장 검증 |
| `analysis/ray_recovery.py` | 광선 지도에서 카메라 복원 검산 (numpy) |
| `analysis/arch_cost.py` | 파라미터 닫힌 식 (표준 라이브러리) |
| `analysis/table_check.py` | 표 재계산과 표본 오차 민감도 (표준 라이브러리) |
| `analysis/plot_figures.py` | 그래프 다섯 장 생성 (matplotlib) |
| `report/figures/` | 그래프 다섯 장 |

## 재실행

```bash
pip install matplotlib numpy
cd analysis && python3 ray_recovery.py && python3 arch_cost.py && python3 table_check.py && python3 plot_figures.py
```

## 출처와 라이선스

- 논문은 arXiv에 비독점 배포 라이선스로 올라 있고 CC BY가 아니라서 논문 그림과 원문 PDF를 넣지 않았습니다.
- 공식 코드 `github.com/ByteDance-Seed/Depth-Anything-3`(Apache-2.0, 커밋 3d835ec1a5802d64a8b8b15f817a1ab54809bfe4)는 읽기만 했고 이 폴더에 코드를 넣지 않았으며 실행하거나 설치하지 않았습니다. 가중치는 받지 않았고, 크기별 가중치 라이선스(Apache-2.0 또는 CC BY-NC 4.0)는 `analysis/04`에 정리했습니다.
