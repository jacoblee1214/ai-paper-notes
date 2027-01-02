"""후속 계산(R1, R2)의 빠른 점검. 실행: pytest -q latent_diffusion/analysis"""
import json
import math
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import minimal_impl as M  # noqa: E402
import r1_scale_audit as r1  # noqa: E402
import r2_mac_breakdown as r2  # noqa: E402


@pytest.mark.parametrize("f", [1, 4, 8, 32])
def test_unet_breakdown_sums_to_closed_form(f):
    cfg = M.TABLE13[f]
    h, _, c = M.latent_shape(256, 256, f, cfg["c"])
    spec = M.UNetSpec(c, c, cfg["mc"], cfg["mult"], 2, M.attn_levels(h, cfg["ca_res"]), ctx_dim=512, ctx_len=1, depth=1)
    assert sum(r2.unet_breakdown(spec, h).values()) == pytest.approx(M.unet_cost(spec, h)["macs"], rel=1e-12)


def test_sd1_shape_breakdown_and_cross_attention_share():
    sd1 = M.UNetSpec(4, 4, 320, (1, 2, 4, 4), 2, (1, 2, 4), ctx_dim=768, ctx_len=77, depth=1)
    b = r2.unet_breakdown(sd1, 64)
    assert sum(b.values()) == pytest.approx(M.unet_cost(sd1, 64)["macs"], rel=1e-12)
    assert (b["ca_lin"] + b["ca_kv"] + b["ca_attn"]) / sum(b.values()) < 0.05      # 교차 어텐션은 MAC의 5% 미만


def test_decoder_attention_split():
    for f, (spec, side) in r2.DEC.items():
        d = r2.decoder_breakdown(spec, side)
        import dataclasses
        no_res_attn = M.decoder_cost(dataclasses.replace(spec, attn_res=()), side)["macs"]
        mid = 4 * (spec.ch * spec.mult[-1]) ** 2 * side ** 2 + 2 * side ** 4 * spec.ch * spec.mult[-1]
        assert d["total"] - no_res_attn == pytest.approx(d["attn"] - mid, rel=1e-12)


def test_decoder_share_formula_and_monotonicity():
    R = json.load(open(HERE / "r2_mac_breakdown_results.json"))["decoder_share"]["table13_f8_256px"]
    u_over_d = 1 / R["decoder_over_unet_macs"]
    assert R["50"]["no_cfg"] == pytest.approx(1 / (50 * u_over_d + 1), rel=1e-9)
    assert R["50"]["cfg"] < R["50"]["no_cfg"] < R["20"]["no_cfg"]
    assert R["nfe_for_50pct_no_cfg"] == pytest.approx(R["decoder_over_unet_macs"], rel=1e-12)


def test_scale_audit_derived_values():
    rows = {r["name"]: r for r in (r1.derive(x) for x in r1.ROWS)}
    assert rows["Stable Diffusion v1"]["implied_std"] == pytest.approx(5.4900, abs=1e-3)
    assert rows["SDXL base"]["implied_std"] == pytest.approx(7.678, abs=1e-3)
    assert rows["SD3 (16채널)"]["shift_in_std_units"] == pytest.approx(0.0609 * 1.5305)
    assert rows["Stable Diffusion v1"]["snr_gain_db_without_scale"] == pytest.approx(20 * math.log10(1 / 0.18215))
    assert min(r1.WAN_STD) == 1.1253 and len(r1.WAN_MEAN) == len(r1.WAN_STD) == 16
