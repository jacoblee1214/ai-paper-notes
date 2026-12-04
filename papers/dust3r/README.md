# DUSt3R: Geometric 3D Vision Made Easy (arXiv:2312.14132, CVPR 2024 포스터) 분석 노트

*DUSt3R* (arXiv v3, 2024-12-02)를 손실·전역 정렬 식의 숫자 검산, 파라미터·쌍 수·저장량·계산량 근사식, 표 재계산, 공개 코드 정적 대조로 분석한 자료입니다. 논문 원문 PDF와 논문 그림은 넣지 않았습니다(arXiv 라이선스가 CC BY가 아님. 논문은 arXiv:2312.14132에서 받을 수 있습니다). 그래프는 모두 우리가 그린 것입니다.

## 구현 가능성 (요약)

- **모델 추론, 체크포인트(2.3 GB)·데이터셋 다운로드, 공식 코드 실행은 이 분석에서 하지 않았습니다.** 검산과 표 재계산은 수 초에 돕니다.
- **논문의 학습은 공개 자료로 그대로 재현되지 않습니다.** 공개 학습 명령이 논문 표 7과 다르고(224 단계 80 M 대 35 M 쌍, 8번째 데이터셋 내부 데이터), 공개 평가 코드는 시각 위치 추정뿐입니다 (`analysis/04`).
- **평가 장면 수는 대부분 논문에 없어 표본 오차는 가정에 의존합니다.**

| 경로 | 내용 |
|---|---|
| `analysis/01_paper_analysis.md` | 문제, 방법(식 1–5), 학습, 실험표 요약, 한계 |
| `analysis/02_prior_work.md` | 구성 요소별 출처, 후속 계보, 자료 표 |
| `analysis/03_analysis.md` | 손실·전역 정렬 검산, 파라미터·쌍 수·저장량·MAC, 표 재계산, 척도 질문 |
| `analysis/04_code_verification.md` | 논문 대 공개 코드 대조, 라이선스, 학회 확인, 주장 검증 |
| `analysis/loss_ga_check.py` | 손실, 게이지, 초점거리, 파라미터, MAC, 쌍 수 검산 (numpy) |
| `analysis/verify_tables.py` | 표 재계산, 순위, 정렬 효과, leave-one-out (표준 라이브러리만) |
| `analysis/plot_figures.py` | 그래프 다섯 장 생성 (matplotlib) |
| `report/figures/` | 그래프 다섯 장 |

## 재실행

```bash
pip install matplotlib numpy
cd analysis && python3 loss_ga_check.py && python3 verify_tables.py && python3 plot_figures.py
```

## 출처와 라이선스

- 논문은 arXiv에 비독점 배포 라이선스로 올라 있고 CC BY가 아니라서 논문 그림과 원문 PDF를 넣지 않았습니다.
- 공식 코드 `github.com/naver/dust3r`(CC BY-NC-SA 4.0, 커밋 4c24a6ebf04809f2cfe59915e51779c8984aaa40)는 읽기만 했고 이 폴더에 코드를 넣지 않았으며 실행하거나 설치하지 않았습니다. 가중치는 CC BY-NC-SA 4.0이고 학습 데이터 일부가 비상업입니다 (`analysis/04`).
- 가중치와 데이터셋은 받지 않았습니다.
