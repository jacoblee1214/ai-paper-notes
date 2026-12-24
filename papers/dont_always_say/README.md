# Reasoning Models Don't Always Say What They Think (arXiv:2505.05410) 분석 노트

*Reasoning Models Don't Always Say What They Think*(Chen 외, Anthropic)의 그림 1, 3, 4, 5, 7을 막대 라벨과 오차막대 픽셀에서 읽어 다시 계산한 자료입니다. 그림 1 평균과 비정렬 평균, "1% 이상" 설정 수, 그림 1이 그림 4의 단순 평균인지, 무작위 변경 정규화 식의 sympy 검산, MMLU 대 GPQA의 비짝 z 검정(Holm), 오차막대로 역산한 칸별 표본 수, RL 곡선 평균, 보상 해킹 환경의 분모를 바꾼 언급률, 판정자 오류 민감도(가상 값)를 점검했습니다. **공식 코드와 문항이 없어 그림에서 읽은 값만 썼고, 모델 호출, 추론, 학습, 설치는 하지 않았습니다.** 논문 그림, CoT 원문, 프롬프트 전문, 보상 해킹 예시는 옮기지 않았습니다. 원문은 arxiv.org/abs/2505.05410(v1, 개정판 없음)에서 받을 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 충실도 정의, 설정, 주장과 근거 위치, 한계 |
| `analysis/02_prior_work.md` | 계보와 자료 표 |
| `analysis/03_analysis.md` | 재계산과 통계 검정 |
| `analysis/04_claim_verification.md` | 주장별 판정 C1-C9 |
| `analysis/extract_errorbars.py`, `errorbars.json` | 그림 1·4 오차막대 픽셀 읽기 (PDF 필요, 메모리 약 800 MB) |
| `analysis/recompute_metrics.py`, `recompute_results.json` | 재계산, 검정, sympy 검산 (결정적, 난수 없음) |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 |

## 재실행

```bash
curl -L -o paper/paper.pdf https://arxiv.org/pdf/2505.05410v1
OMP_NUM_THREADS=1 python3 -I analysis/extract_errorbars.py
OMP_NUM_THREADS=1 python3 -I analysis/recompute_metrics.py
OMP_NUM_THREADS=1 python3 -I analysis/plot_figures.py
```

`extract_errorbars.py`는 `paper/paper.pdf`가 필요합니다. 막대 라벨 값과 그림 3·5·7에서 읽은 값은 `extract_errorbars.py`, `recompute_metrics.py` 안의 상수입니다(논문 그림에서 옮김, 라벨 정수 반올림 ±0.5%p, 읽은 값 ±1–1.5%p). 오차막대를 평균의 표준오차로 보고 베르누이를 가정해 표본 수를 역산했으며, 오차막대가 힌트 변형 간 변동이면 성립하지 않습니다.

## 출처와 라이선스

논문의 arXiv 라이선스는 비독점 배포(nonexclusive-distrib)라 논문 그림은 넣지 않았습니다. 공식 코드는 없습니다.
