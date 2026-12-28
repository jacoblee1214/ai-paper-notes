# MonST3R (arXiv:2410.03825, ICLR 2025 스포트라이트) 분석 노트

*MonST3R* (arXiv v2, 2025-05-08)를 학습 규모와 파라미터·계산량 산술, 식 검산(부드러움 항, 카메라 운동 흐름), 표 2–5와 부록 표 A1·A2 재계산, 평가 표본 수와 부호 검정 문턱, 공개 코드 정적 대조로 분석한 자료입니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(arXiv 라이선스가 CC BY가 아님. 논문은 arXiv:2410.03825에서 받을 수 있습니다). 그래프는 모두 우리가 그린 것입니다.

## 요약

- **모델 추론, 체크포인트·데이터셋 다운로드, 공식 코드 실행은 이 분석에서 하지 않았습니다.** 검산과 표 재계산은 수 초에 돕니다.
- **DepthCrafter 우위는 2024-09판 기준 6칸 중 3칸, 최신판 기준 1칸입니다.** 동시 추정 방법 중 Sintel 최고는 ATE 한 칸입니다.
- **Sintel 평가의 흐름 모델이 Sintel 학습 단계를 거친 체크포인트일 수 있습니다(추정).** 식 10은 표기 오류이고 코드는 정확하며, 식 12의 마스크 갱신은 코드에서 찾지 못했습니다.
- **시퀀스가 5–23개라서 칸 단위 우위는 대부분 시퀀스 단위로 확인되지 않습니다.**

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` | 문제, 방법(식 1–12), 학습, 실험표 요약, 한계 |
| `analysis/02_prior_work.md` | 구성 요소별 출처, 후속 계보, 다른 분석과의 관계 |
| `analysis/03_analysis.md` | 규모·계산량 산술, 식 검산, 표 재계산, 표본 수와 부호 검정 문턱 |
| `analysis/04_code_verification.md` | 논문 대 공개 코드 대조, 라이선스, 학회 확인, 주장 검증 |
| `analysis/monst3r_checks.py` | 규모·계산량, 식 검산, 표 재계산, 부호 검정, 정렬 장난감 (numpy) |
| `analysis/plot_figures.py` | 그래프 세 장 생성 (matplotlib) |
| `report/figures/` | 그래프 세 장 |

## 재실행

```bash
pip install matplotlib numpy
cd analysis && python3 monst3r_checks.py && python3 plot_figures.py
```

## 출처와 라이선스

- 논문은 arXiv에 비독점 배포 라이선스로 올라 있고 CC BY가 아니라서 논문 그림과 원문 PDF를 넣지 않았습니다.
- 공식 코드 `github.com/Junyi42/monst3r`(CC BY-NC-SA 4.0, 커밋 574cc77ad278bad582f470e5382624e01f8769a7)는 읽기만 했고 이 폴더에 코드를 넣지 않았으며 실행하거나 설치하지 않았습니다. 체크포인트 가중치와 학습 데이터셋의 사용 조건은 확인하지 않았습니다.
- 가중치와 데이터셋은 받지 않았습니다. DepthCrafter와 LEAP-VO 논문은 표 대조를 위해 읽었습니다.
