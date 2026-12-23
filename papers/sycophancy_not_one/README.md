# Sycophancy Is Not One Thing (arXiv:2509.21305) 분석 노트

*Sycophancy Is Not One Thing: Causal Separation of Sycophantic Behaviors in LLMs*(Vennemeyer 외, EMNLP 2026 본회의)의 인쇄 표와 식을 다시 점검한 자료입니다. 균형 요인 설계에서 평균 차이 방향의 코사인(sympy), 무작위 방향의 |cos| 기준(닫힌 식), 부분공간 제거의 항등식, 선택도 지표의 판본 간 비교, TruthfulQA 표 10의 비짝 보수적 검정, 혼동 행렬 구간을 계산했습니다. **공식 저장소에 결과 파일이 없어 활성값과 조향은 재현하지 못했고, 모델 호출, 추론, 학습, 설치, 다운로드, 공식 코드 실행은 하지 않았습니다.** 논문 그림, 데이터셋 문장, 모델 출력은 옮기지 않았습니다. 원문은 aclanthology.org/2026.emnlp-main.2533(분석 판)과 arxiv.org/abs/2509.21305(v4, 본문 같음)에서 받을 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 주장, 판본 비교 |
| `analysis/02_prior_work.md` | 계보와 자료 표 |
| `analysis/03_analysis.md` | 재계산과 통계 점검 |
| `analysis/04_code_verification.md` | 논문 대 공식 코드 대조 D1-D11 |
| `analysis/recompute.py`, `recompute_results.json` | 재계산 (결정적, 난수 없음, 1초) |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 |

## 재실행

```bash
OMP_NUM_THREADS=1 python3 -I analysis/recompute.py
python3 -I analysis/plot_figures.py
```

논문의 인쇄 수치(표 2, 3, 4, 7, 8, 9, 10)는 `recompute.py` 안의 상수입니다(논문에서 옮김). 모델 은닉 차원은 공개 설정 파일 값입니다.

## 출처와 라이선스

논문의 arXiv 라이선스는 비독점 배포(nonexclusive-distrib)이고 분석 판에 ACL 저작권 고지가 있어 논문 그림은 넣지 않았습니다. 저자 저장소에는 LICENSE가 없어 코드와 입력 자료는 넣지 않았습니다.
