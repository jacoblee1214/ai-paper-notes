# Agent-as-a-Judge (arXiv:2410.10934) 분석 노트

*Agent-as-a-Judge: Evaluate Agents with Agents*(Zhuge 외, ICML 2025)의 표와 본문 수치를 저자 공개 판정 파일(사람 합의 라벨, 에이전트 gray-box 판정, MIT)로 다시 계산한 자료입니다. 정렬률을 모두 실패 상수 바닥과 비교하고, 요구 사항이 과제 55개에 묶인다는 점을 과제 군집 부트스트랩(2,000회, 고정 시드), Wilson, 정확 McNemar, Holm으로 반영했으며, 공개되지 않은 LLM과 black-box 판정자는 논문 표 3의 인쇄값(정렬률과 충족율)에서 민감도, 특이도, Youden J를 역산했습니다. 비용 산술, ICML 카메라 레디판 부록의 산술, 공식 코드의 정적 대조를 포함합니다. **모델 호출, 판정자 실행, 설치는 하지 않았습니다.** 논문은 arXiv에서 CC BY 4.0이고, 게시한 논문 그림은 차트인 그림 4, 5, 7뿐입니다. 원문은 arxiv.org/abs/2410.10934에서 받을 수 있습니다(분석 판 v2).

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 방법, 표, 주장 P1-P8, 판본(v1, v2, ICML 카메라 레디) |
| `analysis/02_prior_work.md` | 계보, 이웃 분석과의 관계, 자료 표 |
| `analysis/03_analysis.md` | 분모 366, 표 2·3 재계산, 바닥과 군집, 판정자 J 역산, 모듈 선택, 비용 산술, 카메라 레디 부록 |
| `analysis/04_code_verification.md` | 주장 검증 C1-C10, 논문 대 코드 D1-D8 |
| `analysis/extract_labels.py`, `devai_labels.json` | 공식 저장소의 판정 파일을 요구 사항 단위 표(366행)로 묶는 스크립트와 결과 |
| `analysis/recompute_tables.py`, `recompute_results.json` | 재계산 스크립트와 결과 (1초, 메모리 15 MB 이내) |
| `analysis/plot_figures.py`, `report/figures/` | 그래프와 논문 그림 |

## 재실행

```bash
git clone --depth 1 https://github.com/metauto-ai/agent-as-a-judge.git repo   # 25 MB, 커밋 43c2fa7에서 만든 결과
OMP_NUM_THREADS=1 python3 -I analysis/extract_labels.py repo analysis/devai_labels.json   # 이미 들어 있음, 다시 만들 때만
OMP_NUM_THREADS=1 python3 -I analysis/recompute_tables.py
python3 -I analysis/plot_figures.py
```

표 2·3과 부록의 인쇄 수치는 스크립트 안의 상수입니다(논문에서 옮김). 분석은 arXiv v2 기준이고, ICML 카메라 레디판(PMLR 267:80569)의 부록 P, N, O는 본문을 읽고 `03` §8에 반영했습니다(PDF는 넣지 않음).

## 출처와 라이선스

논문은 CC BY 4.0, 공식 저장소와 DevAI는 MIT입니다. `devai_labels.json`은 저장소의 판정 파일에서 요구 사항 번호, 선행 관계, 범주, 판정 값만 뽑은 것입니다(요구 사항 문구와 질의 본문은 넣지 않았습니다).
