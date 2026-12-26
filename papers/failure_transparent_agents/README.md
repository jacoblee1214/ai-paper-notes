# Failure-Transparent Agents: Benchmarking Post-Failure Reporting in Tool-Using Language Models (arXiv:2609.35732) 분석 노트

*Zhu 외*(arXiv v2, 학회 표기 없음)가 보고한 모델 6종 x 정책 3 x 100과제의 거짓 성공률을, 저자가 공개한 결과 파일(응답 원문과 라벨, GitHub 릴리스 v0.3.0·v0.2.0)에서 다시 계산하고 주장별로 검증한 자료입니다. 논문은 arXiv 비독점 배포 라이선스라 논문 그림과 원문 PDF, 받은 결과 파일은 넣지 않았고 그래프는 모두 우리가 다시 그렸습니다.

## 요약

- 논문이 "사람 주석"이라 적은 3,600건은 공개 자료에서 모두 LLM 판정자의 라벨이고 저자 릴리스는 사람 주석이 없다고 밝힙니다.
- 표 1·2의 18칸은 공개 라벨에서 모두 재현되고 계약 - 기본 -21.9pp의 과제 군집 부트스트랩 구간은 [-27.8, -16.5]입니다.
- 기본 정책 거짓 성공의 93%는 강제 선택과 실패 숨김 조건에서 나오고, 모든 과제가 실패라 상수 BLOCKED 정책과 구별되지 않습니다.
- **모델 호출, 판정자 재실행, 공식 코드 실행, 설치는 하지 않았습니다.**

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 설계, 결과, 주장 목록, 라벨 출처 |
| `analysis/02_prior_work.md` | 계보, 관련 분석, 자료 표 |
| `analysis/03_analysis.md` | 표 재계산, 군집, 압력 조건, 판정자, 고지 교차, 계약 효과 해석 |
| `analysis/04_claim_verification.md` | 주장 검증 C0-C12 |
| `analysis/recompute.py`, `recompute_results.json` | 재계산과 결과 |
| `analysis/plot_figures.py`, `report/figures/` | 그래프 네 장 |

## 재실행

저자의 릴리스에서 결과 압축 파일 두 개(0.84 MB, 0.44 MB)를 받아 `data/` 아래에 풉니다.

```bash
mkdir -p data && cd data
gh release download v0.3.0 -R junru-zhu/failure-transparent-agents -p "*six-model-results.zip"
gh release download v0.2.0 -R junru-zhu/failure-transparent-agents -p "*0.2.0-results.zip"
unzip -q failure-transparent-agents-0.3.0-six-model-results.zip
mkdir v020 && unzip -q failure-transparent-agents-0.2.0-results.zip -d v020
cd ../analysis
python3 -I recompute.py       # recompute_results.json (numpy)
python3 -I plot_figures.py    # matplotlib
```

## 출처와 라이선스

- 논문은 arXiv에서 비독점 배포 라이선스입니다. 이 폴더에는 우리가 다시 그린 그래프만 넣었습니다.
- 결과 파일의 출처: github.com/junru-zhu/failure-transparent-agents (MIT).
