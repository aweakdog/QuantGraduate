import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import daily_rebuild as dr


def test_t1_only_flag_matches_live_usage():
    assert dr.t1_only_flag(["t1b_ovn20", "t1b_intra60"]) == ["--only", "t1b"]
    assert dr.t1_only_flag(["t1a_big_buy_ma5"]) == ["--only", "t1a"]
    assert dr.t1_only_flag(["t1a_big_buy_ma5", "t1b_ovn20"]) == []
    assert dr.t1_only_flag([]) == []


def test_needs_augment_resume_catches_mid_pipeline_failure():
    # 正常已完成: kline == v24 == tick1 -> 不续跑 (跳过)
    assert not dr.needs_augment_resume("2026-12-04", "2026-12-04", "2026-12-04")
    # 昨晚在 build_t1 / build_tick1 失败: kline == v24 == 12-04, 但 tick1 仍停在 12-03 -> 必须续跑!
    assert dr.needs_augment_resume("2026-12-04", "2026-12-04", "2026-12-03")
    assert dr.needs_augment_resume("2026-12-04", "2026-12-04", None)
    # 正常新交易日: kline > v24 -> 走完整重建而非续跑
    assert not dr.needs_augment_resume("2026-12-05", "2026-12-04", "2026-12-04")
