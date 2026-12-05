# Validation Evidence in LLM Repair Agents (arXiv:2607.28871) 분석 노트

*Validation Evidence in LLM Repair Agents*(Xu & Wu, arXiv v1)의 공개 롤아웃·과제 데이터(Zenodo 10.5281/zenodo.21642576, CC BY 4.0)로 표 4와 확증 추정량, 복제 표 6을 다시 계산하고, 증거 부적합 종결(EIC)과 공식 해결의 교차표, 리마인더 몫의 구간, RQ2 근사 점검을 더한 자료입니다. 저자 코드는 비공개이고 이벤트 파일(89.4 MB)은 받지 않아 표 3의 이벤트 수준 역할은 합계만 점검했습니다. 논문 그림은 넣지 않았고 그래프는 모두 우리가 다시 그렸습니다. 원문은 arxiv.org/abs/2607.28871에서 받을 수 있습니다.

## 구현 가능성 (요약)

- **모델 호출, 실행, 설치는 하지 않았습니다.** 입력은 Zenodo의 `rollouts.jsonl`(1.2 MB)과 `tasks.jsonl`(0.18 MB)이고 스크립트는 수 초 안에 돕니다(numpy, SciPy, scikit-learn, 그래프는 matplotlib).
- **재현하려면** gpt-5.6-sol 모델 접근, 과제 컨테이너, 실시간 B 재생 하네스가 필요합니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법(BSG-VA), 설계, 결과, 한계, 주장 목록 |
| `analysis/02_prior_work.md` | 계보, 관련 연구, 자료 표 |
| `analysis/03_analysis.md` | 합계·표 4·7·6 재계산, 리마인더 몫, EIC와 해결, RQ2 근사, 방법 타당성 |
| `analysis/04_claim_verification.md` | 주장 검증 C1-C9, 공개 데이터 대조, 논문 내부 불일치 |
| `analysis/recount.py`, `rq2_check.py`와 `*_results.json` | 재계산 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 세 장 |

## 재실행

```bash
mkdir -p data
curl -sL https://zenodo.org/api/records/21642576/files/rollouts.jsonl/content -o data/rollouts.jsonl
curl -sL https://zenodo.org/api/records/21642576/files/tasks.jsonl/content -o data/tasks.jsonl
cd analysis
python3 -I recount.py && python3 -I rq2_check.py && python3 -I plot_figures.py
```

받은 파일의 md5는 rollouts 45be6ced2ddfe02ef34aa45801c11ed0, tasks d30cb53e2cd01559843ca6de2e5e06ec입니다.

## 출처와 라이선스

논문은 arXiv 비독점 배포 라이선스(CC BY 아님)라 이 폴더에는 논문 그림을 넣지 않았고 우리가 다시 그린 그래프와 재계산 결과만 넣었습니다. 저자 데이터는 CC BY 4.0이며 이 폴더에는 데이터 파일을 복사하지 않았습니다.
