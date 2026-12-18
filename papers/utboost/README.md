# UTBoost (arXiv:2506.09289) 분석 노트

*UTBoost: Rigorous Evaluation of Coding Agents on SWE-Bench*(Yu, Zhu, He, Kang, ACL 2025)의 부록 리더보드 표와 본문 수치를 다시 계산하고, 공식 저장소(CUHK-Shenzhen-SE/UTBoost, MIT)의 보강 테스트·수정 주석 파일과 SWE-bench/experiments의 에이전트별 해결 목록으로 원래 리더보드의 순위 구분 가능성을 짝지어 검정한 자료입니다. **패치 실행, SWE-bench 하네스·도커, 생성 테스트 실행, 모델 호출은 하지 않았습니다.** 논문 PDF에 ACL 저작권 고지가 있어 논문 그림은 넣지 않았고 그래프는 모두 우리가 그렸습니다. 원문은 aclanthology.org/2025.acl-long.189 또는 arxiv.org/abs/2506.09289에서 받을 수 있습니다.

| 경로 | 내용 |
|---|---|
| `report/report_public.html` | 통합 리포트 (게시용) |
| `analysis/01_paper_analysis.md` | 문제, 방법, 결과, 한계, 판본 비교 |
| `analysis/02_prior_work.md` | 계보, 이웃 연구, 자료 표 |
| `analysis/03_analysis.md` | 표 재계산, 분모 점검, 순위 구분 가능성, 보강 인스턴스·후보 점검, 파서 주장 |
| `analysis/04_code_verification.md` | 논문 대 공식 코드 대조와 주장 검증 |
| `analysis/recompute.py`, `paired_ranks.py`, `plot_figures.py` | 재계산 스크립트(표준 라이브러리, numpy, matplotlib)와 결과 JSON |

## 재실행

```bash
git clone --depth 1 https://github.com/CUHK-Shenzhen-SE/UTBoost repo   # 커밋 4f32782517f23940d3ede8cd1f250667873cc0c6
mkdir -p data/gen && unzip -q repo/assets/useful_scripts/dir_generated_test_cases.zip -x '__MACOSX/*' '*.DS_Store' -d data/gen
pdftotext -layout paper.pdf paper/paper.txt   # paper.pdf: https://aclanthology.org/2025.acl-long.189.pdf, 이 폴더에는 넣지 않음. paper/ 폴더를 만들어 둘 것
python3 - <<'PY' | while read s d; do mkdir -p data/exp/$s; curl -s -o data/exp/$s/$d.json "https://raw.githubusercontent.com/SWE-bench/experiments/main/evaluation/$s/$d/results/results.json"; done
import json
for s, m in json.load(open("analysis/experiments_map.json")).items():
    for v in m.values():
        print(s, v["folder"])
PY
python3 -I analysis/recompute.py && python3 -I analysis/paired_ranks.py && python3 -I analysis/plot_figures.py
```

## 출처와 라이선스

논문 PDF에 "©2025 Association for Computational Linguistics" 고지가 있어 논문 그림은 싣지 않았습니다. 공식 코드는 MIT입니다. 이 폴더에는 코드와 데이터 파일을 복사하지 않고 계산 결과만 넣었습니다.
