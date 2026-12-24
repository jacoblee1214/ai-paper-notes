# Monitoring Reasoning Models for Misbehavior (arXiv:2503.11926) 분석 노트

*Monitoring Reasoning Models for Misbehavior and the Risks of Promoting Obfuscation*(Baker 외, arXiv v1 2025-03-14)의 표 1, 2와 그림 3·4의 눈금 읽기값을 다시 점검한 자료입니다. 표 안의 산술 일관성(합산 재현율 = 해킹별 재현율의 가중 평균), 표본 수를 모를 때 성립하는 하한(짝 McNemar), 가정 표본 수에서의 Wilson 구간, 정밀도에서 역산한 감시기 플래그 수, 압력 실험의 학습 끝 무렵 읽기값과 필요 표본 수를 계산했습니다. **논문은 코드, 결과 파일, 정규식 양성 수, 학습 실행 수를 공개하지 않았고, 모델 호출, 추론, 학습, 설치, 다운로드는 하지 않았습니다.** 논문 그림, CoT 원문, 감시기 프롬프트 전문, 보상 해킹 코드 예시는 옮기지 않았습니다. 원문은 arxiv.org/abs/2503.11926(v1)에서 받을 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 설정, 결과 위치, 한계 |
| `analysis/02_prior_work.md` | 계보와 자료 표 |
| `analysis/03_analysis.md` | 재계산과 통계 점검 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C10 |
| `analysis/recompute.py`, `recompute_results.json` | 표 재계산 (결정적, 난수 없음, 1초) |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 |

## 재실행

```bash
OMP_NUM_THREADS=1 python3 -I analysis/recompute.py
python3 -I analysis/plot_figures.py
```

논문의 인쇄 수치(표 1, 2)와 그림 눈금 읽기값(±0.03)은 `recompute.py` 안의 상수입니다. 표본 수를 모르므로 구간은 가정 N에서의 값이고 표본 추출 오차만 다룹니다(학습 실행 간 변동 제외).

## 출처와 라이선스

논문의 arXiv 라이선스는 비독점 배포(nonexclusive-distrib)라 논문 그림은 넣지 않았습니다. 공식 코드는 없습니다.
