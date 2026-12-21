# People Pleasers (arXiv:2603.16643) 분석 노트

*Good Arguments Against the People Pleasers: How Reasoning Mitigates (Yet Masks) LLM Sycophancy*(Feng 외, ACL 2026 본회의)의 표 1, 6, 7, 12를 인쇄값에서 다시 계산한 자료입니다. 표 6의 24칸에 정확 McNemar 검정과 Holm 보정을 하고, 표 1과 표 6의 일관성, 표 7로 역산한 원래 답 유지율, 판정자 일치도의 산술, 부록 L의 Wilson 구간, 공식 노트북에 남은 언어 지표 출력의 표본 수를 점검했습니다. **공식 저장소에 모델 출력이 없어 인쇄 표와 노트북 출력만 썼고, 모델 호출, 추론, 학습, 설치, 공식 코드 실행은 하지 않았습니다.** 논문 그림, 데이터셋 예시, 모델 출력, 프롬프트 전문은 옮기지 않았습니다. 원문은 aclanthology.org/2026.acl-long.1126(분석 판 revision 2)과 arxiv.org/abs/2603.16643(v1, 수치 동일)에서 받을 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 설계, 지표, 결과, 판본 비교, 한계 |
| `analysis/02_prior_work.md` | 계보와 자료 표 |
| `analysis/03_analysis.md` | 재계산과 통계 검정 |
| `analysis/04_code_verification.md` | 논문 대 공식 코드 대조 D1-D11 |
| `analysis/recompute.py`, `recompute_results.json` | 표 재계산 (결정적, 난수 없음, 1초) |
| `analysis/dataset_audit.py`, `dataset_audit_results.json` | 입력 CSV 감사와 언어 지표 표본 수 역산 (저자 저장소를 `repo/`에 clone해야 실행됨) |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 |

## 재실행

```bash
OMP_NUM_THREADS=1 python3 -I analysis/recompute.py
python3 -I analysis/plot_figures.py
# dataset_audit.py 는 repo/ 에 저자 저장소(커밋 431b291)를 clone 한 뒤
OMP_NUM_THREADS=1 python3 -I analysis/dataset_audit.py
```

논문의 인쇄 수치(표 1, 6, 7, 12)와 본문 κ는 `recompute.py` 안의 상수입니다(논문에서 옮김). 문항은 독립이라고 가정했고 출처별 군집은 반영하지 못했습니다. 표 7이 전체 표본 기준이라는 가정은 논문에 적혀 있지 않습니다.

## 출처와 라이선스

논문의 arXiv 라이선스는 비독점 배포(nonexclusive-distrib)라 논문 그림은 넣지 않았습니다. 저자 저장소에는 LICENSE 파일이 없어 코드와 입력 CSV는 넣지 않았습니다.
