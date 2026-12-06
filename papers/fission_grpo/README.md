# Fission-GRPO (arXiv:2601.15625, ACL 2026) 분석 노트

*Robust Tool Use via Fission-GRPO: Learning to Recover from Execution Errors*(ACL Anthology 판, arXiv v2와 본문 같음)의 표 1·2·4와 그림 3을 옮겨 적어 재계산하고(Wilson, Fisher, 짝지은 McNemar의 가능한 범위, Holm), 저자 공개 저장소(`zxzadm/Fission-GRPO`, 커밋 ebcf553)의 학습 데이터 630개를 BFCL 데이터와 대조하고 코드를 정적으로 읽어 논문 서술과 맞춘 자료입니다. 논문은 CC BY 4.0이지만 논문 그림은 넣지 않았고(도구 호출 대화 예시가 든 그림이 있음) 그래프는 모두 우리가 그렸습니다. 논문은 arXiv:2601.15625 또는 aclanthology.org/2026.acl-long.1880에서 받을 수 있습니다.

## 구현 가능성 (요약)

- **학습, 모델 호출, 공식 코드 실행, 설치는 하지 않았습니다.** 입력은 스크립트 안에 옮겨 적은 논문 표와 저자 저장소의 학습 데이터(207 KB)이고 `scipy`·`pyarrow`로 수 초(최대 RSS 약 75 MB) 안에 돕니다.
- **문항별·시행별 결과 파일, 체크포인트, 시뮬레이터 가중치가 공개되어 있지 않아** 문항 짝 검정은 하지 못했고 비짝 검정과 짝지은 McNemar의 가능한 범위로 냈습니다.
- **학습 재현에는 8×H800급 GPU가 필요합니다**(논문 §4.1). 이 폴더는 학습을 재현하지 않습니다.
- **저자 코드와 데이터는 이 폴더에 넣지 않았습니다.** 아래 절차로 받으면 `data_overlap.py`, `query_overlap.py`, `prompt_audit.py`와 `04`의 코드 대조를 직접 확인할 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법(식 1-6), 설정, 결과, 판 차이, 한계 |
| `analysis/02_prior_work.md` | 계보, 구성 요소별 출처, 관련 분석, 자료 표 |
| `analysis/03_analysis.md` | 표 산술, TAU 시행 수 추정, BFCL 검정, 회복률 분해, 절제·계산량 맞춤, 학습-평가 겹침, 시뮬레이터, 보상 해킹 |
| `analysis/04_code_verification.md` | 논문 대 코드 정적 대조(D1-D12) |
| `analysis/recompute.py`, `recompute_results.json` | 표 옮겨 적기와 통계 |
| `analysis/data_overlap.py`, `query_overlap.py`, `prompt_audit.py` (+ 결과 JSON) | 학습 데이터와 BFCL의 도구·질의 겹침, 시뮬레이터 프롬프트 감사 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 네 장 |

## 재실행

```bash
# 공식 저장소(정적으로만 읽음, 약 57 MB), 커밋 ebcf553 기준. 이 폴더 안에 repo/로 둔다
git clone --depth 1 https://github.com/zxzadm/Fission-GRPO repo
# 재계산(수 초). recompute.py의 입력은 논문 표를 옮겨 적은 값
OMP_NUM_THREADS=1 python3 -I analysis/recompute.py          # scipy
OMP_NUM_THREADS=1 python3 -I analysis/data_overlap.py       # pyarrow, repo/ 필요
OMP_NUM_THREADS=1 python3 -I analysis/query_overlap.py      # pyarrow, repo/ 필요
OMP_NUM_THREADS=1 python3 -I analysis/prompt_audit.py       # repo/ 필요
cd analysis && python3 -I plot_figures.py                   # matplotlib
```

각 스크립트는 자기 폴더에 결과 JSON을 씁니다.

## 출처와 라이선스

- 논문은 arXiv·ACL Anthology 모두 CC BY 4.0입니다. 이 폴더에는 우리가 그린 그래프만 넣었습니다.
- 저자 저장소(GitHub 라이선스 필드 null, 하위 폴더에 Apache-2.0과 MIT 파일)의 파일은 읽기만 했고 이 폴더에 복사하지 않았습니다.
