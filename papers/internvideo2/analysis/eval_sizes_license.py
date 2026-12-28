"""R7: (1) 평가 표본 수 중 데이터셋 문서·공식 주석으로 확인된 것과 아직 기억 기반인 것을 구분하고, (2) OpenGVLab의 InternVideo2 가중치 저장소 22개의 라이선스 표기를 정리한다.
확인 근거: ESC-50 README(2,000), NExT-QA 공식 `dataset/nextqa/val.csv`(gh api로 읽어 행 수 세기), CLIP4Clip README(LSMDC 시험 1,000 클립), VideoPrism 논문 표 3·18(MSR-VTT 1K-A 1,000, full 2,990),
Kinetics-700 논문(검증 클래스당 50). 라이선스: Hugging Face API 목록(.scratch/hf_models.json, 2026-12-28 조회). 가중치 라이선스 태그는 저장소 메타데이터이고 학습 자료(YouTube 영상 등)의 이용 조건은 따로다.
결과: eval_sizes_license_results.json
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
hf = json.loads((HERE.parent / ".scratch" / "hf_models.json").read_text())
sizes = {
    "ESC-50 전체": {"claimed_in_03": 2000, "checked": 2000, "source": "ESC-50 저장소 README(2000 recordings)", "status": "확인"},
    "NExT-QA 검증": {"claimed_in_03": 5000, "checked": 4996, "source": "doc-doc/NExT-QA dataset/nextqa/val.csv 행 수(570 영상)", "status": "정정: 4,996문항"},
    "LSMDC 시험": {"claimed_in_03": 1000, "checked": 1000, "source": "CLIP4Clip README(1000 test clips)", "status": "확인"},
    "MSR-VTT 1K-A": {"claimed_in_03": 1000, "checked": 1000, "source": "VideoPrism 논문 표 3 캡션", "status": "확인"},
    "MSR-VTT full 시험": {"claimed_in_03": None, "checked": 2990, "source": "VideoPrism 논문 표 18 캡션", "status": "확인(MC 2,990은 같은 수이나 별개 과제로 보임, 미확인)"},
    "SSv2 검증": {"claimed_in_03": 24777, "checked": None, "source": None, "status": "기억 기반(문서 미확인)"},
    "MSVD 시험": {"claimed_in_03": 670, "checked": None, "source": None, "status": "기억 기반"},
    "DiDeMo 시험": {"claimed_in_03": 1004, "checked": None, "source": None, "status": "기억 기반"},
    "ActivityNet val 검색": {"claimed_in_03": 4917, "checked": None, "source": None, "status": "기억 기반"},
    "VATEX 시험": {"claimed_in_03": 1500, "checked": None, "source": None, "status": "기억 기반"},
}
lic = {}
for r in hf:
    k = r["license_tag"][0].split(":", 1)[1] if r["license_tag"] else "표기 없음"
    lic.setdefault(k, []).append({"repo": r["id"].split("/", 1)[1], "gated": r["gated"]})
res = {"sizes": sizes, "n_confirmed": sum(1 for v in sizes.values() if v["status"].startswith(("확인", "정정"))), "n_still_memory_based": sum(1 for v in sizes.values() if v["status"].startswith("기억")),
       "license_tags_by_repo": lic, "n_repos": len(hf), "n_gated_auto": sum(1 for r in hf if r["gated"] == "auto"),
       "code_license": "저장소 LICENSE는 Apache-2.0(공식 코드 repo/LICENSE)",
       "note": "가중치 라이선스는 Hugging Face 저장소의 메타데이터 기준이다. Stage2-1B·CLIP-1B·Stage1·Chat-8B 일부는 자동 승인 게이트(접근 신청)가 걸려 있다. 학습 자료의 이용 조건은 확인하지 않았다."}
(HERE / "eval_sizes_license_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
print(json.dumps({k: res[k] for k in ("n_confirmed", "n_still_memory_based", "n_repos", "n_gated_auto")}), {k: [x["repo"] for x in v] for k, v in lic.items()})
