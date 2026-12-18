"""Round 3 회귀 테스트 — 감사에서 확인된 15개 실버그를 먼저 결정적으로 재현한 뒤 최소 수정으로 해결한다."""
from contextlib import ExitStack
import threading
from datetime import date, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest

import api
import config
from api import account as api_account
from api import orders as api_orders
from brokers import toss_api
from core import utils
from modules import (
    backtest,
    holiday_calendar_update,
    paper_broker,
    paper_report,
    scheduler as scheduler_mod,
    telegram_notify,
    trading,
)
from modules.auto_trade import AutoTrader
from modules.auto_trade.buying import TraderBuyingMixin
from modules.auto_trade.engine import OrderManager, OrderOutcomeUnclear, RiskManager
from modules.auto_trade.loop import TraderLoopMixin


# =========================================================================
# 1. holiday_calendar_update.calendar_snapshot: 다년 범위 중간 연도 누락
# =========================================================================

def test_calendar_snapshot_includes_intermediate_year_across_horizon():
    """horizon_days=400이 2개 연도 경계(2026-12-18 -> 2028-01-22)를 넘을 때 중간 2027년이 빠져선 안 된다."""
    snap = holiday_calendar_update.calendar_snapshot(
        horizon_days=400, today=date(2026, 12, 18)
    )
    kr_dates = snap["calendars"]["KR"]
    us_dates = snap["calendars"]["US"]

    assert any(d.startswith("2027-") for d in kr_dates), (
        f"KR 달력에 2027년 공휴일이 통째로 누락됐다: {kr_dates}")
    assert any(d.startswith("2027-") for d in us_dates), (
        f"US 달력에 2027년 공휴일이 통째로 누락됐다: {us_dates}")


# =========================================================================
# 2. auto_trade/buying._execute_buy_orders: send_order 예외 시 포트폴리오 히트 누수
# =========================================================================

class _DummyBuyer(TraderBuyingMixin):
    def __init__(self):
        self.is_running = True
        self._lock = threading.RLock()
        self.portfolio_heat_amt = 0.0
        self.portfolio_heat_unknown = False
        self.current_total_asset = 10_000_000
        self.initial_asset = 10_000_000
        self.risk_scale = 1.0
        self.risk_scale_by_market = {}
        self.trailing_stop_cache = {}
        self.half_tp_cache = set()
        self.trade_records = []
        self.risk_manager = RiskManager(self)
        self.order_manager = SimpleNamespace()
        self.logs = []

    def log(self, msg):
        self.logs.append(msg)

    def _get_stock_market_type(self, code):
        return "KOSPI"

    def _clamp_order_price(self, code, price):
        return price


def test_execute_buy_orders_releases_heat_on_non_unclear_exception(monkeypatch):
    """선점 이후 send_order가 OrderOutcomeUnclear 외 예외(치명 오류 등)로 실패하면 선점 히트를 반납해야 한다."""
    buyer = _DummyBuyer()
    monkeypatch.setattr(config, "SYSTEM_MAX_PORTFOLIO_RISK", 10.0, raising=False)
    monkeypatch.setattr(config, "SYSTEM_RISK_PER_TRADE", 4.0, raising=False)
    monkeypatch.setattr(config, "SLIPPAGE_RATE", 0.0, raising=False)
    monkeypatch.setattr("modules.auto_trade.buying.contaminated_chart_reason", lambda *a, **k: None)
    monkeypatch.setattr("modules.auto_trade.buying.api.is_domestic_etf_etn", lambda *a, **k: False)
    monkeypatch.setattr("modules.auto_trade.buying.api.fetch_buyable_quantity", lambda *a, **k: 100)
    monkeypatch.setattr("modules.auto_trade.buying.utils.adjust_to_tick", lambda p, **k: int(p))
    monkeypatch.setattr("modules.auto_trade.buying.db_manager.db.delete_trailing_stop", lambda *a, **k: True)
    monkeypatch.setattr("modules.auto_trade.buying.db_manager.db.delete_half_tp", lambda *a, **k: True)
    monkeypatch.setattr("modules.auto_trade.buying.db_manager.db.add_signal_ledger_account_blocks", lambda *a, **k: None)

    def boom(*a, **k):
        raise RuntimeError("주문 시스템 치명적 오류: EGW00201")

    buyer.order_manager.send_order = boom
    cand = {
        "code": "005930", "name": "삼성전자", "price": 50000, "atr": 1000,
        "rsi": 55.0, "adx": 25.0, "score": 8.5, "state": "매수",
        "price_is_realtime": True,
    }

    with pytest.raises(RuntimeError, match="EGW00201"):
        buyer._execute_buy_orders([cand], avail_cash=5_000_000, invest_ratio=0.25,
                                  current_holdings_count=0, max_holdings=4)

    assert buyer.portfolio_heat_amt == pytest.approx(0.0), (
        f"send_order 예외 후 portfolio_heat_amt={buyer.portfolio_heat_amt}가 반납되지 않고 누수됐다")


def test_execute_buy_orders_keeps_heat_on_outcome_unclear(monkeypatch):
    """대조군: OrderOutcomeUnclear 는 접수 여부가 불명이므로 선점 히트를 유지하고 루프를 중단한다."""
    buyer = _DummyBuyer()
    monkeypatch.setattr(config, "SYSTEM_MAX_PORTFOLIO_RISK", 10.0, raising=False)
    monkeypatch.setattr(config, "SYSTEM_RISK_PER_TRADE", 4.0, raising=False)
    monkeypatch.setattr(config, "SLIPPAGE_RATE", 0.0, raising=False)
    monkeypatch.setattr("modules.auto_trade.buying.contaminated_chart_reason", lambda *a, **k: None)
    monkeypatch.setattr("modules.auto_trade.buying.api.is_domestic_etf_etn", lambda *a, **k: False)
    monkeypatch.setattr("modules.auto_trade.buying.api.fetch_buyable_quantity", lambda *a, **k: 100)
    monkeypatch.setattr("modules.auto_trade.buying.utils.adjust_to_tick", lambda p, **k: int(p))
    monkeypatch.setattr("modules.auto_trade.buying.db_manager.db.delete_trailing_stop", lambda *a, **k: True)
    monkeypatch.setattr("modules.auto_trade.buying.db_manager.db.delete_half_tp", lambda *a, **k: True)
    monkeypatch.setattr("modules.auto_trade.buying.db_manager.db.add_signal_ledger_account_blocks", lambda *a, **k: None)

    def unclear(*a, **k):
        raise OrderOutcomeUnclear("ReadTimeout")

    buyer.order_manager.send_order = unclear
    cand = {
        "code": "005930", "name": "삼성전자", "price": 50000, "atr": 1000,
        "rsi": 55.0, "adx": 25.0, "score": 8.5, "state": "매수",
        "price_is_realtime": True,
    }
    buyer._execute_buy_orders([cand], avail_cash=5_000_000, invest_ratio=0.25,
                              current_holdings_count=0, max_holdings=4)
    assert buyer.portfolio_heat_amt > 0.0


# =========================================================================
# 3. auto_trade/engine.OrderManager.send_order: TS 캐시 하향 덮어쓰기 + None 현재가 TypeError
# =========================================================================

def _make_order_manager(monkeypatch, initial_ts=None):
    fake_trader = SimpleNamespace(
        _lock=threading.RLock(),
        trailing_stop_cache=dict(initial_ts or {}),
        trade_history=[],
        log=lambda *a, **k: None,
    )
    om = OrderManager(fake_trader)
    monkeypatch.setattr("modules.auto_trade.engine.utils.system_trading_account", lambda: ("12345678", "01"))
    monkeypatch.setattr("modules.auto_trade.engine.api.place_order",
                        lambda *a, **k: {"rt_cd": "0", "output": {"ODNO": "OD123"}})
    monkeypatch.setattr("modules.auto_trade.engine.register_system_odno", lambda *a, **k: None)
    monkeypatch.setattr("modules.auto_trade.engine.api.send_telegram_message", lambda *a, **k: None)
    monkeypatch.setattr("modules.auto_trade.engine.analysis.get_snapshot", lambda *a, **k: None)
    monkeypatch.setattr("modules.auto_trade.engine.db_manager.db.insert_trade", lambda *a, **k: True)
    monkeypatch.setattr("modules.auto_trade.engine.db_manager.db.update_highest_price", lambda *a, **k: True)
    monkeypatch.setattr("modules.auto_trade.engine.time.sleep", lambda *a, **k: None)
    monkeypatch.setattr("modules.auto_trade.ConclusionMonitor",
                        lambda: SimpleNamespace(check_now=lambda: None))
    return om, fake_trader


def test_order_manager_send_order_preserves_higher_trailing_stop_cache(monkeypatch):
    """피라미딩 등 추가 매수 시 trailing_stop_cache가 기존 고점(85000)을 더 낮은 단가(70000)로 덮어써선 안 된다."""
    om, fake_trader = _make_order_manager(monkeypatch, initial_ts={"005930": 85000.0})
    odno = om.send_order("005930", 5, "buy", name="삼성전자", price=70000)
    assert odno == "OD123"
    assert fake_trader.trailing_stop_cache["005930"] == 85000.0


def test_order_manager_send_order_market_buy_none_price_still_returns_odno(monkeypatch):
    """시장가 매수(price=0) 후 get_current_price가 None을 반환해도 이미 접수된 ODNO를 정상 반환해야 한다."""
    om, _ = _make_order_manager(monkeypatch)
    monkeypatch.setattr("modules.auto_trade.engine.api.get_current_price", lambda *a, **k: None)
    alerts = []
    monkeypatch.setattr("modules.auto_trade.engine.api.send_telegram_message",
                        lambda msg, *a, **k: alerts.append(msg))

    odno = om.send_order("005930", 5, "buy", name="삼성전자", price=0)
    assert odno == "OD123", "place_order 성공 뒤 None 현재가 TypeError로 ODNO 반환이 깨졌다"
    assert not any("에러" in a or "실패" in a for a in alerts), f"거짓 에러 알림 발송: {alerts}"


# =========================================================================
# 4. modules/trading.send_order: 수동 매수 시 TS 캐시 하향 덮어쓰기
# =========================================================================

def test_manual_send_order_preserves_higher_trailing_stop_cache(monkeypatch):
    """수동 추가 매수 시에도 trader.trailing_stop_cache의 기존 고점을 낮은 주문가로 덮어쓰지 않아야 한다."""
    trader = AutoTrader()
    orig_cache = dict(trader.trailing_stop_cache)
    trader.trailing_stop_cache["005930"] = 85000.0
    try:
        with ExitStack() as stack:
            for target, ret in [
                ("modules.trading.select_account", ("12345678", "01", "실전")),
                ("modules.trading.utils.show_menu", "5"),
                ("modules.trading.api.get_stock_name_by_code", "삼성전자"),
                ("modules.trading.utils.validate_and_confirm_stock", True),
                ("modules.trading.api.get_current_price", 70000),
                ("modules.trading.api.fetch_buyable_quantity", 10),
                ("modules.trading.api.domestic_break_window", False),
                ("modules.trading.api.domestic_etf_untraded_window", False),
                ("modules.trading.api.is_domestic_etf_etn", False),
                ("modules.trading.utils.adjust_to_tick", 70000),
                ("modules.trading.api.get_chart_data", pd.DataFrame()),
                ("modules.trading.auto_trade.current_holding_qty", 10),
                ("modules.trading.api.place_order", {"rt_cd": "0", "output": {"ODNO": "MAN1"}}),
                ("modules.trading.analysis.get_snapshot", None),
                ("modules.trading.db_manager.db.cancel_reserved_buy_orders", 0),
            ]:
                stack.enter_context(patch(target, return_value=ret))
            stack.enter_context(patch("modules.trading.Prompt.ask", side_effect=["005930", "1", "70000", "y"]))
            for target in [
                "modules.trading.db_manager.db.insert_trade",
                "modules.trading.db_manager.db.update_highest_price",
                "modules.trading.auto_trade.add_restricted_stock",
                "modules.trading.auto_trade.schedule_buy_restriction_cleanup",
                "modules.trading.auto_trade.ConclusionMonitor",
                "modules.trading.api.send_telegram_message",
                "config.console.print",
            ]:
                stack.enter_context(patch(target))
            trading.send_order("buy")

        assert trader.trailing_stop_cache["005930"] == 85000.0
    finally:
        with trader._lock:
            trader.trailing_stop_cache.clear()
            trader.trailing_stop_cache.update(orig_cache)


# =========================================================================
# 5. modules/trading.send_order: 해외 매수 가능수량 0일 때 원화 예수금으로 수량 오계산
# =========================================================================

def test_manual_send_order_overseas_skips_krw_deposit_fallback():
    """해외 매수에서 fetch_overseas_buyable_quantity==0일 때 원화 예수금을 USD 단가로 나눠 엉뚱한 기본수량을 제시해선 안 된다."""
    captured_defaults = []

    def fake_ask(prompt_text, **kwargs):
        if "수량" in prompt_text:
            captured_defaults.append(kwargs.get("default"))
            return "q"
        if "종목코드" in prompt_text:
            return "AAPL"
        if "거래소" in prompt_text:
            return "NAS"
        return "q"

    with patch("modules.trading.select_account", return_value=("12345678", "01", "실전")), \
         patch("modules.trading.utils.show_menu", return_value="5"), \
         patch("modules.trading.Prompt.ask", side_effect=fake_ask), \
         patch("modules.trading.api.get_stock_name_by_code", return_value="Apple"), \
         patch("modules.trading.utils.validate_and_confirm_stock", return_value=True), \
         patch("modules.trading.api.find_best_exchange_code", return_value="NAS"), \
         patch("modules.trading.api.get_current_price", return_value=200.0), \
         patch("modules.trading.api.fetch_overseas_buyable_quantity", return_value=0), \
         patch("modules.trading.api.get_deposit_balance",
               return_value={"order_possible": 10_000_000, "d2_deposit": 10_000_000}), \
         patch("config.console.print"):
        trading.send_order("buy")

    assert captured_defaults == ["1"], (
        f"원화 1000만원을 USD 200으로 나눈 기본 수량이 잡혔다: {captured_defaults}")


# =========================================================================
# 6. modules/auto_trade/loop: 자정 날짜 변경 시 당일 입출금 상태 초기화 누락
# =========================================================================

class _DummyLooper(TraderLoopMixin):
    def __init__(self, initial_date):
        self.is_running = True
        self.thread = threading.current_thread()
        self.last_cycle_at = None
        self._first_loop_flag = False
        self.was_market_open = False
        self.last_log_date = initial_date
        self.initial_asset = 10_000_000
        self.baseline_principal = 10_000_000
        self.net_transfer_today = 5_000_000
        self._net_transfer_saved = 5_000_000
        self._pending_transfer_amt = 5_000_000
        self._pending_transfer_count = 2
        self.buy_halted = False
        self.last_session_phase = "closed"
        self.last_market_open_log = False
        self.consecutive_errors = 0
        self.risk_manager = RiskManager(self)
        self.logs = []

    def log(self, msg):
        self.logs.append(msg)

    def is_market_open(self):
        return False

    def resume_buys(self, reason=""):
        self.buy_halted = False


def test_loop_midnight_rollover_resets_transfer_tracking(monkeypatch):
    """자정이 지나 날짜가 바뀌면 전날 net_transfer_today/보류 카운터도 함께 0으로 초기화돼야 한다."""
    day1 = date(2026, 12, 18)
    day2 = date(2026, 12, 19)
    looper = _DummyLooper(day1)

    class _FakeDT(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(day2.year, day2.month, day2.day, 0, 1, 0)

    monkeypatch.setattr("modules.auto_trade.loop.datetime", _FakeDT)
    monkeypatch.setattr("modules.auto_trade.ConclusionMonitor",
                        lambda: SimpleNamespace(is_healthy=lambda: True))
    monkeypatch.setattr("modules.auto_trade.loop.db_manager.db.backup", lambda: "bk.db")
    monkeypatch.setattr("modules.auto_trade.loop.account.get_asset_status_data",
                        lambda *a, **k: {"tot_asset": 15_000_000, "degraded": []})
    monkeypatch.setattr("modules.auto_trade.loop.is_plausible_baseline", lambda *a, **k: True)
    monkeypatch.setattr("modules.auto_trade.loop.save_daily_initial_asset", lambda *a, **k: True)
    monkeypatch.setattr("modules.auto_trade.loop.db_manager.db.save_daily_asset", lambda *a, **k: True)
    monkeypatch.setattr("modules.auto_trade.session_phase_key", lambda p: "closed")
    monkeypatch.setattr("modules.auto_trade.loop.api.domestic_session_phase", lambda: "closed")

    def stop_on_record(*_a, **_k):
        looper.is_running = False

    looper._scan_after_hours_sell_signals = lambda *_a, **_k: None
    looper._snapshot_paper_closing_equity = lambda *_a, **_k: None
    looper._record_cycle_duration = stop_on_record
    monkeypatch.setattr("modules.auto_trade.loop.api.is_holiday_today", lambda: False)

    looper._run_loop()

    assert looper.net_transfer_today == 0
    assert looper._net_transfer_saved == 0
    assert looper._pending_transfer_amt == 0
    assert looper._pending_transfer_count == 0
    assert looper.risk_manager._equity_baseline() == 15_000_000.0


# =========================================================================
# 7. modules/telegram_notify: 마크다운 링크 중첩 <a> 태그 + >4000자 분할 실패
# =========================================================================

def test_telegram_markdown_link_with_stock_code_no_nested_anchor(monkeypatch):
    """[삼성전자(005930)](https://example.com?a=1&b=2) 전송 시 중첩 <a href><a> 태그를 만들면 안 된다."""
    monkeypatch.setattr(config, "TELEGRAM_BOT_TOKEN", "tok", raising=False)
    monkeypatch.setattr(config, "TELEGRAM_CHAT_ID", "123", raising=False)
    monkeypatch.setattr(config.session, "exchange_cache", {}, raising=False)
    monkeypatch.setattr("modules.telegram_notify._get_telegram_footer", lambda: "footer")

    payloads = []

    def fake_post(url, data=None, timeout=None):
        payloads.append(data["text"])
        return SimpleNamespace(status_code=200, text="ok")

    monkeypatch.setattr("modules.telegram_notify.requests.post", fake_post)

    ok = telegram_notify.send_telegram_message(
        "[삼성전자(005930)](https://example.com/q?a=1&b=2)", sync=True
    )
    assert ok is True
    text = payloads[0]
    assert text.count("<a ") == 1 and text.count("</a>") == 1, (
        f"중첩 <a> 태그가 생성돼 Telegram HTTP 400 유발: {text}")
    assert "&amp;" in text


def test_telegram_long_single_line_after_short_line_respects_max_len(monkeypatch):
    """짧은 줄 뒤에 4000자 넘는 긴 줄이 오거나 8000자를 넘어도 모든 청크가 4000자 이하이어야 한다."""
    monkeypatch.setattr(config, "TELEGRAM_BOT_TOKEN", "tok", raising=False)
    monkeypatch.setattr(config, "TELEGRAM_CHAT_ID", "123", raising=False)
    monkeypatch.setattr("modules.telegram_notify._get_telegram_footer", lambda: "footer")

    chunks = []

    def fake_post(url, data=None, timeout=None):
        chunks.append(data["text"])
        return SimpleNamespace(status_code=200, text="ok")

    monkeypatch.setattr("modules.telegram_notify.requests.post", fake_post)

    long_msg = "헤더 한 줄\n" + ("A" * 8500)
    ok = telegram_notify.send_telegram_message(long_msg, sync=True)
    assert ok is True
    assert len(chunks) >= 3
    assert all(len(c) <= 4000 for c in chunks), (
        f"4000자 초과 청크 전송: {[len(c) for c in chunks]}")


# =========================================================================
# 8. api/toss: _toss_today_closed_orders / _toss_today_history API 오류를 빈 성공으로 위장
# =========================================================================

def test_toss_today_history_returns_error_and_skips_cache_on_api_failure(monkeypatch):
    """토스 당일 체결 조회가 모두 실패하면 rt_cd='0' 빈 목록을 반환·캐시하지 말고 오류('1')를 반환해야 한다."""
    orig_toss = config.session.is_toss
    config.session.is_toss = True
    api._MICRO_CACHE.clear()
    try:
        def always_fail(**kw):
            raise toss_api.TossApiError("server-error", "503", status=503)

        with patch("brokers.toss_api.get_orders", side_effect=always_fail):
            res_kr = api.get_today_history()
            res_us = api.get_overseas_today_history()

        assert res_kr["rt_cd"] != "0", f"API 실패를 정상 빈 목록으로 속였다: {res_kr}"
        assert res_us["rt_cd"] != "0", f"API 실패를 정상 빈 목록으로 속였다: {res_us}"
        assert api._get_micro_cache("toss_closed_today", ttl=2.0) is None

        # 복구 후에는 캐시에 굳지 않았으므로 즉시 성공 결과를 돌려줘야 한다
        with patch("brokers.toss_api.get_orders", return_value={"orders": [], "hasNext": False}):
            res_ok = api.get_today_history()
        assert res_ok["rt_cd"] == "0"
    finally:
        config.session.is_toss = orig_toss
        api._MICRO_CACHE.clear()


# =========================================================================
# 9. core/utils: KRX 영숫자 6자리 종목코드(0080G0) 해외/USD 오판
# =========================================================================

@pytest.mark.parametrize("code", ["0080G0", "0101N0", "005930"])
def test_krx_alphanumeric_codes_classified_domestic_and_krw(code):
    """KRX 신규 영숫자 6자리 ETF/ETN 코드도 국내(KRW)로 판별해야 한다."""
    assert utils.is_overseas_code(code) is False
    assert utils.is_usd_quoted(code) is False


def test_utils_direct_input_krx_alphanumeric_code_not_overseas(monkeypatch):
    """utils.select_stock_for_chart 직접 입력 경로에서도 KRX 영숫자 코드가 해외로 분기되면 안 된다."""
    seen = {}

    monkeypatch.setattr(utils, "show_menu", lambda *a, **k: "5")
    monkeypatch.setattr(utils, "print_breadcrumb", lambda *a, **k: None)
    monkeypatch.setattr("core.utils.Prompt.ask", lambda *a, **k: "0080G0")
    monkeypatch.setattr("config.console.print", lambda *a, **k: None)

    def fake_name(code, is_overseas=False):
        seen["code"] = code
        seen["is_overseas"] = is_overseas
        return "KODEX K방산TOP10"

    monkeypatch.setattr(api, "get_stock_name_by_code", fake_name)
    monkeypatch.setattr(utils, "validate_and_confirm_stock", lambda *a, **k: True)

    # 첫 글자가 '1' 같은 비-'0' 영숫자 KRX 코드도 검증하기 위해 '1001A0'도 함께 테스트
    code, name, is_ov = utils.select_stock_for_chart()
    assert (code, is_ov) == ("0080G0", False)
    assert seen["is_overseas"] is False

    monkeypatch.setattr("core.utils.Prompt.ask", lambda *a, **k: "1001A0")
    code2, _name2, is_ov2 = utils.select_stock_for_chart()
    assert (code2, is_ov2) == ("1001A0", False)


# =========================================================================
# 10. modules/backtest.simulate_strategy: 해외 신규·피라미딩 매수 시 국내 수수료율 사용
# =========================================================================

def _make_backtest_df(closes):
    rows = []
    for i, c in enumerate(closes):
        rows.append({
            "date": f"202601{i + 1:02d}",
            "open": c * 0.99,
            "high": c * 1.01,
            "low": c * 0.98,
            "close": float(c),
            "volume": 100000,
            "EMA5": c * 0.98,
            "EMA20": c * 0.95,
            "EMA60": c * 0.90,
            "EMA120": c * 0.85,
            "SAR": c * 0.90,
            "RSI": 55.0,
            "ADX": 25.0,
            "CCI": 50.0,
            "OBV": 1000.0 + i * 100.0,
            "OBV_MA": 900.0,
            "ATR": 0.0,
            "MACD": 1.0,
            "MACD_Signal": 0.5,
            "MACD_Hist": 0.5,
            "PLUS_DI": 30.0,
            "MINUS_DI": 10.0,
            "w52_pos": 80.0,
            "MOM_RET": 10.0,
            "MOM_RET_1M": 5.0,
            "MOM_RET_3M": 8.0,
            "TREND_PERSIST": 90.0,
            "VOL_SPIKE": False,
            "VOL_TREND": True,
            "smart_money": True,
        })
    return pd.DataFrame(rows)


def test_backtest_overseas_buy_and_pyramid_never_go_negative_balance(monkeypatch):
    """해외 백테스트 매수·피라미딩 시 OVERSEAS_BUY_FEE_RATE로 수량을 계산해 잔고가 음수가 되지 않아야 한다."""
    monkeypatch.setattr(config, "SLIPPAGE_RATE", 0.0, raising=False)
    monkeypatch.setattr(config, "BUY_FEE_RATE", 0.00015, raising=False)
    monkeypatch.setattr(config, "OVERSEAS_BUY_FEE_RATE", 0.0025, raising=False)
    monkeypatch.setattr(config, "SYSTEM_RISK_PER_TRADE", 0.0, raising=False)
    monkeypatch.setattr(config, "USE_VOLATILITY_TARGETING", False, raising=False)
    monkeypatch.setitem(config.ANALYSIS_THRESHOLDS, "PYRAMIDING_USE", True)
    monkeypatch.setitem(config.ANALYSIS_THRESHOLDS, "PYRAMIDING_PROFIT_TRIGGER", 10.0)
    monkeypatch.setitem(config.ANALYSIS_THRESHOLDS, "PYRAMIDING_RATIO", 1.0)
    monkeypatch.setitem(config.ANALYSIS_THRESHOLDS, "PYRAMIDING_MAX_COUNT", 3)
    monkeypatch.setitem(config.ANALYSIS_THRESHOLDS, "PYRAMIDING_REQUIRE_HEALTHY_MARKET", False)
    monkeypatch.setattr(backtest, "_MARKET_FILTER_STATE", {"key": None, "dates": None, "desc": ""})

    # 1) 초기 매수: 100주 * $100 = $10,000 + 국내 수수료(0.015%)만 간신히 덮는 시드($10,002.50)
    #    국내 요율로 계산하면 100주를 사서 해외 수수료($25) 차감 후 잔고가 -$22.50 음수가 된다!
    df1 = _make_backtest_df([100.0, 100.0])
    res1 = backtest.simulate_strategy(
        df1, None, initial_capital=10002.50,
        buy_score_limit=0.0, buy_rsi_limit=80.0, is_overseas=True,
        stop_loss_rate=-20.0, take_profit_rate=100.0,
        use_atr_stop_limit=False, time_stop_days_limit=0, pyramiding_max_count_limit=0,
    )
    buy_trades1 = [t for t in res1["trades"] if "매수" in t["type"]]
    assert buy_trades1 and buy_trades1[0]["balance"] >= 0.0, (
        f"해외 신규 매수 잔고가 음수로 내려갔다: {buy_trades1[0]['balance']}")

    # 2) 피라미딩 매수: day1 20% 투자한도로 일부만 매수하고, day2 +100% 상승 시 남은 현금을
    #    전액 피라미딩할 때 해외 수수료(0.25%)가 반영되지 않으면 잔고가 음수로 내려간다.
    monkeypatch.setitem(config.ANALYSIS_THRESHOLDS, "PYRAMIDING_RATIO", 10.0)
    monkeypatch.setattr(config, "SYSTEM_RISK_PER_TRADE", 2.0, raising=False)
    monkeypatch.setitem(config.RISK_SCALING_PARAMS, "GAP_RISK_BUFFER", 1.0)
    # stop_loss_rate=-10%, SYSTEM_RISK_PER_TRADE=2.0% -> max invest = 20% of capital.
    # 초기자본 $12,500 -> day1 투자한도 20% = $2,500 -> 24주*$100=$2,400 + fee $6.00 = $2,406, 남은 현금 $10,094.
    # day2 가격 $200(+100%), max_add = 24*10 = 240주, 잔고 한도: $10,094.
    # 원하는 잔고: 50주*$200*(1+0.00015)+$1 = $10,002.50 -> day1 지출 $2,406을 더해 cap = $12,408.50
    # Wait: if cap=$12,408.50, 20% = $2,481.70 -> 24주 ($2,406.00) -> 잔고 $10,002.50!
    res2 = backtest.simulate_strategy(
        _make_backtest_df([100.0, 200.0]), None, initial_capital=12408.50,
        buy_score_limit=0.0, buy_rsi_limit=80.0, is_overseas=True,
        stop_loss_rate=-10.0, take_profit_rate=200.0,
        use_atr_stop_limit=False, time_stop_days_limit=0, pyramiding_max_count_limit=3,
    )
    pyr_trades = [t for t in res2["trades"] if "피라미딩" in t["type"]]
    assert pyr_trades and pyr_trades[0]["balance"] >= 0.0, (
        f"해외 피라미딩 매수 잔고가 음수로 내려갔다: {pyr_trades[0]['balance']}")


# =========================================================================
# 11. api/orders.get_deposit_balance: 명시적 nrcvb_buy_amt='0'을 d2_real로 덮어씀
# =========================================================================

def test_get_deposit_balance_respects_explicit_zero_nrcvb_over_d2_real(monkeypatch):
    """get_deposit이 nrcvb_buy_amt='0'(현금·미수없는금액 0)을 명시 반환하면 get_domestic_balance의 d2_real로 덮어쓰면 안 된다."""
    monkeypatch.setattr(config.session, "is_toss", False, raising=False)
    monkeypatch.setattr(config.session, "is_paper", False, raising=False)
    monkeypatch.setattr(api_orders, "get_deposit", lambda *a, **k: {
        "rt_cd": "0",
        "output": {"nrcvb_buy_amt": "0", "ord_psbl_amt": "9000000", "ord_psbl_cash": "0"},
    })
    monkeypatch.setattr(api, "get_domestic_balance", lambda *a, **k: (
        [], [{"dnca_tot_amt": "3000000", "prvs_rcdl_excc_amt": "3000000"}],
    ))
    monkeypatch.setattr(api_orders, "get_foreign_deposit", lambda *a, **k: {"rt_cd": "1"})

    res = api_orders.get_deposit_balance("11111111", "01")
    assert res["order_possible"] == 0, (
        f"nrcvb_buy_amt='0' 이 d2_real({res['d2_real']:,})로 덮어써졌다: {res}")
    assert res["withdraw"] == 0, (
        f"ord_psbl_cash='0' 이 dnca_tot_amt({res['deposit']:,})로 덮어써졌다: {res}")


# =========================================================================
# 12. brokers/toss_api._request: HTTP 429 X-RateLimit-Reset Unix epoch을 초로 오인
# =========================================================================

def test_toss_429_epoch_reset_header_does_not_sleep_for_decades(monkeypatch):
    """429 응답에 Unix epoch X-RateLimit-Reset이 오면 상대 대기초로 환산·상한 제한해 수십 년 sleep하지 않아야 한다."""
    monkeypatch.setattr(toss_api, "get_access_token", lambda *a, **k: "tok")
    toss_api._group_cooldown.clear()
    toss_api._group_hist["MARKET_DATA"].clear()

    sleeps = []
    monkeypatch.setattr(toss_api.time, "sleep", lambda s: sleeps.append(s))
    now_epoch = 1_766_000_000.0
    monkeypatch.setattr(toss_api.time, "time", lambda: now_epoch)
    monkeypatch.setattr(toss_api, "_throttle", lambda _group: None)

    for reset_val in (str(int(now_epoch + 2)), str(int((now_epoch + 2) * 1000))):
        sleeps.clear()
        calls = {"n": 0}

        def fake_req(*a, **k):
            calls["n"] += 1
            if calls["n"] == 1:
                return SimpleNamespace(
                    status_code=429,
                    headers={"X-RateLimit-Reset": reset_val},
                    text="rate limited",
                )
            return SimpleNamespace(
                status_code=200,
                headers={},
                json=lambda: {"result": {"ok": True}},
                text='{"result":{"ok":true}}',
            )

        monkeypatch.setattr(toss_api.requests, "get", fake_req)
        res = toss_api._request("GET", "/api/v1/test", group="MARKET_DATA", account=False, retries=1)
        assert res == {"ok": True}
        assert len(sleeps) == 1 and 0.0 <= sleeps[0] <= 5.0, (
            f"Unix epoch X-RateLimit-Reset({reset_val})을 그대로 sleep했다: {sleeps}")
        assert toss_api._group_cooldown["MARKET_DATA"] <= now_epoch + 60.0


# =========================================================================
# 13. api/account._replay_entry_date: 기간 내 체결이 0건인 장기 보유 종목 None 조기 반환
# =========================================================================

def test_replay_entry_date_returns_window_start_when_rows_empty_and_held():
    """조회 기간(12개월) 내 체결이 전혀 없어도 현재 보유수량>0이고 window_start가 있으면 하한(window_start)을 반환해야 한다."""
    assert api_account._replay_entry_date([], current_qty=15, window_start="20251218") == "20251218"
    assert api_account._replay_entry_date([], current_qty=15, window_start=None) is None
    assert api_account._replay_entry_date([], current_qty=0, window_start="20251218") is None


# =========================================================================
# 14. modules/scheduler: 자정 걸침 알림 시간대 판정 실패
# =========================================================================

def test_scheduler_late_night_windows_handle_midnight_rollover(monkeypatch):
    """21:01 이후 캘린더(+3h) 및 23:01 이후 브리핑(+1h) 시간창이 자정을 넘겨도 정상 동작해야 한다."""
    s = scheduler_mod.SystemScheduler()
    s.last_calendar_alert_date = None
    s.last_briefing_date = None
    s._calendar_worker_running = False
    s._last_calendar_attempt = None
    s._last_briefing_attempt = None

    monkeypatch.setattr(config.settings, "AUTO_CALENDAR_ALERT_TIME", "2200", raising=False)
    monkeypatch.setattr(config, "AUTO_MORNING_BRIEFING_TIME", "2330", raising=False)
    monkeypatch.setattr(scheduler_mod, "alert_delivered", lambda msg: True)

    # 금요일 23:45 — 캘린더 창(22:00~01:00) 및 브리핑 창(23:30~00:30) 모두 안에 있어야 함
    late_friday = datetime(2026, 12, 18, 23, 45, 0)

    class _LateDT(datetime):
        @classmethod
        def now(cls, tz=None):
            return late_friday

    monkeypatch.setattr(scheduler_mod, "datetime", _LateDT)

    started_threads = []
    monkeypatch.setattr(
        scheduler_mod.threading, "Thread",
        lambda **kw: SimpleNamespace(start=lambda: started_threads.append(kw.get("name")))
    )

    s._check_calendar_alerts()
    s._check_morning_briefing()

    assert "CalendarAlert" in started_threads, "자정 넘김 캘린더 알림 창(22:00+3h)이 무시됐다"
    assert "MorningBriefing" in started_threads, "자정 넘김 브리핑 창(23:30+1h)이 무시됐다"


# =========================================================================
# 15. modules/paper_report._show_equity_curve: 40행 초과 시 고점·전일대비·보유수 왜곡
# =========================================================================

def test_paper_equity_curve_preserves_prior_peak_and_holdings_beyond_40_rows(capsys, monkeypatch):
    """스냅샷이 40행 초과일 때 최근 40행 앞 구간의 고점(MDD)·전일값·보유수량이 유지돼야 한다."""
    from rich.console import Console

    # Day 1..42 (42 rows -> slice [-40:] drops Day 1 & Day 2).
    # Day 2 hits peak 2000; Day 3 has 1000 (should show -50.00% from Day 2 peak 2000, NOT 0.00%!).
    # Ledger shows 2 holdings bought on Day 1 and held into Day 3.
    base = datetime(2026, 1, 1)
    curve = []
    for i in range(42):
        d = (base + timedelta(days=i)).strftime("%Y-%m-%d")
        tot = 2_000_000 if i == 1 else 1_000_000
        curve.append({
            "date": d, "cash": tot, "stock_value": 0, "total": tot, "seed": 1_000_000,
        })
    ledger = {
        "2026-01-01": {"holdings": 2, "realized": 0.0, "events": ["+삼성전자"]},
    }

    with patch.object(config, "console", Console(width=200)), \
         patch.object(paper_broker, "get_equity_curve", return_value=curve), \
         patch.object(paper_broker, "daily_ledger", return_value=ledger), \
         patch.object(paper_broker, "get_seed", return_value=1_000_000), \
         patch.object(paper_report.utils, "pause", lambda: None):
        monkeypatch.setattr(config, "SYSTEM_MAX_HOLDINGS", 4, raising=False)
        paper_report._show_equity_curve()

    out = capsys.readouterr().out
    first_displayed_line = next(line for line in out.splitlines() if "2026-01-03" in line)
    assert "-50.00%" in first_displayed_line, (
        f"40행 절단 전 고점(Day 2=2,000,000)이 누락됐다: {first_displayed_line}")
    assert "2/4" in first_displayed_line, (
        f"40행 절단 전 보유수(2/4)가 0/4로 초기화됐다: {first_displayed_line}")
