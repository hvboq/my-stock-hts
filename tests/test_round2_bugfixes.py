"""Round 2 회귀 테스트 — 각 결함을 먼저 결정적으로 재현한 뒤 수정한다."""
import asyncio
import sqlite3
import time
from datetime import datetime
from unittest.mock import MagicMock

import pandas as pd
import pytest

import api
import config
from brokers import realtime as rt
from core import context, trading_cost
from modules import account, analysis, db_manager, paper_broker
from modules.auto_trade import AutoTrader, ConclusionMonitor, OrderStatus
from modules.auto_trade import common as at_common
from modules.reserved_order_monitor import ReservedOrderMonitor


# =========================================================================
# 1. ConclusionMonitor: globals().get('AutoTrader') 패키지 분해 후 영구 None
# =========================================================================

def test_conclusion_run_loop_checks_offhours_pending_orders(monkeypatch):
    """장 마감 후에도 AutoTrader.order_manager.pending_orders 가 있으면 감시를 쉬지 않는다."""
    mon = ConclusionMonitor()
    mon.initialized = True
    mon.is_running = True
    mon.active_interval = 0
    mon.idle_interval = 1

    trader = AutoTrader()
    with trader.order_manager._lock:
        trader.order_manager.pending_orders["AAPL"] = {"US001": OrderStatus.ORDER_SENT}

    monkeypatch.setattr(mon, "_is_market_open", lambda: False)
    monkeypatch.setattr("modules.auto_trade.conclusion.time.sleep", lambda *_a, **_k: None)

    checked = []

    def fake_check(initial=False):
        checked.append(initial)
        mon.is_running = False
        return False, False

    def fail_if_idle_sleep(timeout=None):
        if timeout == 60:
            mon.is_running = False
            return False
        return True

    monkeypatch.setattr(mon, "_check_conclusions", fake_check)
    monkeypatch.setattr(mon.event, "wait", fail_if_idle_sleep)
    monkeypatch.setattr(mon.event, "is_set", lambda: False)
    mon.thread = __import__("threading").current_thread()

    mon._run_loop()

    assert checked == [False], (
        "미체결 주문이 있는데도 ConclusionMonitor._run_loop 이 장외 60초 대기로 빠져 "
        "_check_conclusions 를 건너뛰었다 (globals().get('AutoTrader') == None)")


def test_conclusion_sell_alert_uses_in_memory_trade_records(monkeypatch):
    """매도 체결 알림은 DB 조회 전 AutoTrader.trade_records 메모리 기록을 먼저 찾는다."""
    mon = ConclusionMonitor()
    trader = AutoTrader()
    trader.trade_records = [{
        "type": "sell", "code": "005930", "name": "삼성전자", "qty": 10,
        "price": 75000.0, "profit_amt": 55000, "profit_rate": 5.5,
        "reason": "트레일링 스탑", "odno": "9001",
    }]

    today_ymd = datetime.now().strftime("%Y%m%d")
    fill_item = {
        "odno": "9001", "pdno": "005930", "prdt_name": "삼성전자",
        "ord_qty": "10", "tot_ccld_qty": "10", "cncl_cfrm_qty": "0",
        "rmn_qty": "0", "avg_prvs": "75000", "sll_buy_dvsn_cd_name": "매도",
        "ord_dt": today_ymd, "ord_tmd": "100000",
    }
    monkeypatch.setattr(api, "get_today_history",
                        lambda *a, **k: {"rt_cd": "0", "output1": [fill_item]})
    monkeypatch.setattr(api, "get_overseas_today_history",
                        lambda *a, **k: {"rt_cd": "0", "output": []})
    monkeypatch.setattr(api, "get_current_price_data",
                        lambda *a, **k: {"rt_cd": "1", "output": {}})
    monkeypatch.setattr(db_manager.db, "get_trade_by_odno", lambda *a, **k: None)
    monkeypatch.setattr(db_manager.db, "get_reserved_order_by_odno", lambda *a, **k: None)
    monkeypatch.setattr(db_manager.db, "get_trades", lambda *a, **k: [])
    monkeypatch.setattr(db_manager.db, "check_trade_exists", lambda *a, **k: True)
    monkeypatch.setattr(db_manager.db, "update_trade", lambda *a, **k: True)
    monkeypatch.setattr("modules.auto_trade.conclusion._ledger_buy_price", lambda *a, **k: 0.0)

    sent = []
    monkeypatch.setattr(api, "send_telegram_message", lambda msg, *a, **k: sent.append(msg))
    monkeypatch.setattr("modules.auto_trade.conclusion.threading.Thread",
                        lambda *a, **k: MagicMock(start=lambda: None))

    mon._check_conclusions(initial=False)

    assert sent, "체결 알림이 전송되지 않았다"
    assert "+55,000원" in sent[0] and "트레일링 스탑" in sent[0], (
        f"AutoTrader.trade_records 메모리 기록을 찾지 못했다: {sent[0]}")


# =========================================================================
# 2. ConclusionMonitor: 해외 체결 알림에서 국내 현재가를 중복·오호출
# =========================================================================

def test_conclusion_overseas_fill_does_not_call_domestic_quote(monkeypatch):
    """해외 체결 시 get_current_price_data(..., is_overseas=False) 를 중복 호출하지 않는다."""
    mon = ConclusionMonitor()
    today_ymd = datetime.now().strftime("%Y%m%d")
    ovrs_item = {
        "odno": "US8801", "pdno": "AAPL", "ovrs_item_name": "애플",
        "ft_ord_qty": "2", "ft_ccld_qty": "2", "nccs_qty": "0",
        "cncl_cfrm_qty": "0", "ft_ccld_unpr3": "200.00",
        "sll_buy_dvsn_cd": "02", "sll_buy_dvsn_cd_name": "매수",
        "ord_dt": today_ymd, "ord_tmd": "230000",
    }
    monkeypatch.setattr(api, "get_today_history",
                        lambda *a, **k: {"rt_cd": "0", "output1": []})
    monkeypatch.setattr(api, "get_overseas_today_history",
                        lambda *a, **k: {"rt_cd": "0", "output": [ovrs_item]})
    monkeypatch.setattr(db_manager.db, "get_trade_by_odno", lambda *a, **k: None)
    monkeypatch.setattr(db_manager.db, "get_reserved_order_by_odno", lambda *a, **k: None)
    monkeypatch.setattr(db_manager.db, "check_trade_exists", lambda *a, **k: True)
    monkeypatch.setattr(db_manager.db, "update_trade", lambda *a, **k: True)
    monkeypatch.setattr(api, "get_chart_data", lambda *a, **k: pd.DataFrame())
    monkeypatch.setattr("modules.auto_trade.conclusion.add_restricted_stock", lambda *a, **k: None)

    calls = []

    def fake_quote(code, is_overseas=False, **kw):
        calls.append((code, is_overseas))
        if not is_overseas:
            raise RuntimeError("국내 TR 에 해외 티커 전달")
        return {"rt_cd": "0", "output": {"last": "201.50", "rate": "1.25"}}

    monkeypatch.setattr(api, "get_current_price_data", fake_quote)
    sent = []
    monkeypatch.setattr(api, "send_telegram_message", lambda msg, *a, **k: sent.append(msg))

    mon._check_conclusions(initial=False)

    assert calls == [("AAPL", True)], f"불필요한 국내 현재가 호출이 발생했다: {calls}"
    assert sent and "$201.50" in sent[0], f"해외 현재가 정보가 알림에서 누락됐다: {sent}"


# =========================================================================
# 3. _handle_simulation_fill: DB 오류 시 FILLED 오확정·재시도 불가 + 알림 손익 불일치
# =========================================================================

def test_simulation_fill_db_error_retries_and_does_not_mark_filled(monkeypatch):
    """check_trade_exists 실패 시 주문을 FILLED 로 닫지 않고 다음 주기에 재시도해야 한다."""
    mon = ConclusionMonitor()
    trader = AutoTrader()
    with trader.order_manager._lock:
        trader.order_manager.pending_orders["005930"] = {"P_RETRY_1": OrderStatus.ORDER_SENT}

    trade = {
        "type": "buy(AUTO)", "code": "005930", "name": "삼성전자",
        "qty": 10, "price": 70000, "odno": "P_RETRY_1",
        "profit_amt": 0, "profit_rate": 0.0, "reason": "조건 만족",
    }

    attempts = {"n": 0}

    def flaky_exists(*a, **k):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("sqlite busy")
        return False

    inserted = []
    monkeypatch.setattr(db_manager.db, "check_trade_exists", flaky_exists)
    monkeypatch.setattr(db_manager.db, "insert_trade",
                        lambda *a, **k: inserted.append((a, k)) or True)
    monkeypatch.setattr(db_manager.db, "update_trade", lambda *a, **k: True)
    monkeypatch.setattr(api, "get_current_price_data", lambda *a, **k: {"rt_cd": "1", "output": {}})
    monkeypatch.setattr(api, "send_telegram_message", lambda *a, **k: None)

    # 1회차: DB 조회 예외 → FILLED 로 닫으면 안 되고, processed_sim_fills 에서도 빠져야 한다
    mon._handle_simulation_fill(
        trader, trade, "P_RETRY_1", "005930", 10, "가상 체결 원장 확인",
        confirmed_fill={"price": 70500.0, "qty": 10},
    )
    assert trader.order_manager.is_pending("005930"), (
        "DB 조회 실패인데도 pending 주문이 FILLED 로 닫혔다")
    assert not inserted
    assert "P_RETRY_1" not in mon.processed_sim_fills, (
        "실패한 주문이 processed_sim_fills 에 굳어 다음 주기 재시도가 막혔다")

    # 2회차: DB 복구 → 정상 적재 후 FILLED
    mon._handle_simulation_fill(
        trader, trade, "P_RETRY_1", "005930", 10, "가상 체결 원장 확인",
        confirmed_fill={"price": 70500.0, "qty": 10},
    )
    assert len(inserted) == 1, "재시도 시 체결 행이 DB 에 기록되지 않았다"
    assert not trader.order_manager.is_pending("005930")


def test_simulation_fill_sell_alert_uses_recalculated_profit(monkeypatch):
    """가상/모의 매도 체결 알림은 접수 시점 추정 손익이 아니라 체결가로 재계산한 손익을 알린다."""
    mon = ConclusionMonitor()
    trader = AutoTrader()
    monkeypatch.setattr(config.session, "is_paper", True, raising=False)

    trade = {
        "type": "sell(AUTO)", "code": "005930", "name": "삼성전자",
        "qty": 10, "price": 71000, "buy_price": 70000.0, "odno": "P_SELL_1",
        "profit_amt": 8000, "profit_rate": 1.14, "reason": "트레일링 스탑",
    }
    monkeypatch.setattr(db_manager.db, "check_trade_exists", lambda *a, **k: False)
    monkeypatch.setattr(db_manager.db, "insert_trade", lambda *a, **k: True)
    monkeypatch.setattr(db_manager.db, "update_trade", lambda *a, **k: True)
    monkeypatch.setattr(api, "get_current_price_data", lambda *a, **k: {"rt_cd": "1", "output": {}})

    sent = []
    monkeypatch.setattr(api, "send_telegram_message", lambda msg, *a, **k: sent.append(msg))

    actual_price = 75000.0
    exp_amt, exp_rate, _ = trading_cost.realized_profit(70000.0, actual_price, 10, False)

    mon._handle_simulation_fill(
        trader, trade, "P_SELL_1", "005930", 10, "가상 체결 원장 확인",
        confirmed_fill={"price": actual_price, "qty": 10},
    )

    assert sent, "체결 알림이 전송되지 않았다"
    assert f"{int(exp_amt):+,}원 ({exp_rate:+.2f}%)" in sent[0], (
        f"알림이 실제 체결가 손익({int(exp_amt):+,}원) 대신 접수 시점 추정 손익을 보냈다: {sent[0]}")


# =========================================================================
# 4. 계좌 귀속(AccountContext) 누락 + 토스 sync_today_trades 누락
# =========================================================================

def _query_trade_accounts(odno):
    c = sqlite3.connect(db_manager.db.db_path)
    try:
        return [r[0] for r in c.execute(
            "SELECT account FROM trades WHERE odno=? ORDER BY id", (odno,))]
    finally:
        c.close()


def test_conclusion_monitor_attributes_auto_account_for_history_and_insert(monkeypatch):
    """분리 계좌에서 ConclusionMonitor 는 AUTO 계좌 조회·DB 저장 모두 AccountContext(AUTO) 로 수행한다."""
    monkeypatch.setattr(config.session, "is_toss", False, raising=False)
    monkeypatch.setattr(config.session, "is_paper", False, raising=False)
    monkeypatch.setattr(config.session, "cano", "11111111", raising=False)
    monkeypatch.setattr(config.session, "acnt_prdt_cd", "01", raising=False)
    monkeypatch.setattr(config.session, "auto_cano", "99999999", raising=False)
    monkeypatch.setattr(config.session, "auto_acnt_prdt_cd", "01", raising=False)
    context.trade_context.use_auto_account = False

    today_ymd = datetime.now().strftime("%Y%m%d")
    auto_fill = {
        "odno": "AUTO_CONCL_1", "pdno": "005930", "prdt_name": "삼성전자",
        "ord_qty": "5", "tot_ccld_qty": "5", "cncl_cfrm_qty": "0",
        "rmn_qty": "0", "avg_prvs": "70000", "sll_buy_dvsn_cd_name": "매수",
        "ord_dt": today_ymd, "ord_tmd": "100500",
    }
    seen_ctx = {}

    def fake_today(cano=None, acnt=None, **kw):
        seen_ctx[cano] = getattr(context.trade_context, "use_auto_account", False)
        if cano == "99999999":
            return {"rt_cd": "0", "output1": [auto_fill]}
        return {"rt_cd": "0", "output1": []}

    monkeypatch.setattr(api, "get_today_history", fake_today)
    monkeypatch.setattr(api, "get_overseas_today_history",
                        lambda *a, **k: {"rt_cd": "0", "output": []})
    monkeypatch.setattr(api, "get_current_price_data", lambda *a, **k: {"rt_cd": "1", "output": {}})
    monkeypatch.setattr(api, "get_chart_data", lambda *a, **k: pd.DataFrame())
    monkeypatch.setattr(api, "send_telegram_message", lambda *a, **k: None)
    monkeypatch.setattr("modules.auto_trade.conclusion.add_restricted_stock", lambda *a, **k: None)

    mon = ConclusionMonitor()
    mon._check_conclusions(initial=True)

    assert seen_ctx.get("99999999") is True, (
        f"AUTO 계좌 체결 조회가 수동 앱키 컨텍스트(use_auto_account={seen_ctx.get('99999999')})로 나갔다")
    assert _query_trade_accounts("AUTO_CONCL_1") == ["99999999-01"], (
        f"AUTO 계좌 체결이 수동 계좌로 저장됐다: {_query_trade_accounts('AUTO_CONCL_1')}")


def test_sync_today_trades_attributes_auto_account_and_supports_toss(monkeypatch):
    """sync_today_trades 는 AUTO 계좌 체결을 AUTO 계좌로 기록하고, 토스(acnt='') 모드도 동기화한다."""
    today_ymd = datetime.now().strftime("%Y%m%d")

    # (a) 분리 계좌 AUTO 귀속
    monkeypatch.setattr(config.session, "is_toss", False, raising=False)
    monkeypatch.setattr(config.session, "is_paper", False, raising=False)
    monkeypatch.setattr(config.session, "cano", "11111111", raising=False)
    monkeypatch.setattr(config.session, "acnt_prdt_cd", "01", raising=False)
    monkeypatch.setattr(config.session, "auto_cano", "99999999", raising=False)
    monkeypatch.setattr(config.session, "auto_acnt_prdt_cd", "01", raising=False)
    context.trade_context.use_auto_account = False

    auto_item = {
        "odno": "AUTO_SYNC_1", "pdno": "000660", "prdt_name": "SK하이닉스",
        "tot_ccld_qty": "3", "avg_prvs": "200000", "sll_buy_dvsn_cd": "02",
        "sll_buy_dvsn_cd_name": "매수", "ord_dt": today_ymd, "ord_tmd": "101000",
    }
    monkeypatch.setattr(api, "get_today_history",
                        lambda cano=None, acnt=None, **k: {
                            "rt_cd": "0",
                            "output1": [auto_item] if cano == "99999999" else [],
                        })
    monkeypatch.setattr(api, "get_overseas_today_history",
                        lambda *a, **k: {"rt_cd": "0", "output": []})

    cnt = account.sync_today_trades()
    assert cnt == 1
    assert _query_trade_accounts("AUTO_SYNC_1") == ["99999999-01"], (
        f"sync_today_trades 의 AUTO 체결이 수동 계좌로 저장됐다: {_query_trade_accounts('AUTO_SYNC_1')}")

    # (b) 토스 모드 (acnt_prdt_cd == "")
    monkeypatch.setattr(config.session, "is_toss", True, raising=False)
    monkeypatch.setattr(config.session, "cano", "33334444", raising=False)
    monkeypatch.setattr(config.session, "acnt_prdt_cd", "", raising=False)
    monkeypatch.setattr(config.session, "auto_cano", "33334444", raising=False)
    monkeypatch.setattr(config.session, "auto_acnt_prdt_cd", "", raising=False)

    toss_item = {
        "odno": "TOSS_SYNC_1", "pdno": "005930", "prdt_name": "삼성전자",
        "tot_ccld_qty": "1", "avg_prvs": "70000", "sll_buy_dvsn_cd": "02",
        "sll_buy_dvsn_cd_name": "매수", "ord_dt": today_ymd, "ord_tmd": "101500",
    }
    monkeypatch.setattr(api, "get_today_history",
                        lambda *a, **k: {"rt_cd": "0", "output1": [toss_item]})
    cnt_toss = account.sync_today_trades()
    assert cnt_toss == 1, "토스 모드(acnt_prdt_cd='')에서 sync_today_trades 가 아예 건너뛰어졌다"
    assert _query_trade_accounts("TOSS_SYNC_1") == ["33334444-"]


def test_reserved_order_monitor_attributes_auto_account_on_insert(monkeypatch):
    """자동매매 계좌에 걸린 예약 주문 발동 시 trades.account 도 AUTO 계좌로 기록된다."""
    monkeypatch.setattr(config.session, "is_toss", False, raising=False)
    monkeypatch.setattr(config.session, "is_paper", False, raising=False)
    monkeypatch.setattr(config.session, "cano", "11111111", raising=False)
    monkeypatch.setattr(config.session, "acnt_prdt_cd", "01", raising=False)
    monkeypatch.setattr(config.session, "auto_cano", "99999999", raising=False)
    monkeypatch.setattr(config.session, "auto_acnt_prdt_cd", "01", raising=False)
    context.trade_context.use_auto_account = False

    mon = ReservedOrderMonitor()
    order = {
        "id": 9001, "cano": "99999999", "acnt": "01", "code": "005930",
        "name": "삼성전자", "market": "KR", "order_type": "buy", "qty": 2,
        "order_price": 70000, "condition_type": "BREAKOUT", "target_price": 70000,
    }
    monkeypatch.setattr(api, "place_order",
                        lambda *a, **k: {"rt_cd": "0", "output": {"ODNO": "RES_AUTO_1"}})
    monkeypatch.setattr(api, "send_telegram_message", lambda *a, **k: None)
    monkeypatch.setattr(analysis, "get_snapshot", lambda *a, **k: {})
    monkeypatch.setattr(db_manager.db, "update_reserved_order_status", lambda *a, **k: True)
    monkeypatch.setattr(db_manager.db, "cancel_other_reserved_orders", lambda *a, **k: [])
    monkeypatch.setattr(ConclusionMonitor, "check_now", lambda self: None)

    mon._execute_order(order, "상향 돌파")

    assert _query_trade_accounts("RES_AUTO_1") == ["99999999-01"], (
        f"AUTO 계좌 예약 발동 거래가 수동 계좌로 기록됐다: {_query_trade_accounts('RES_AUTO_1')}")


# =========================================================================
# 5. 전량 매도 sell_cleanup_odnos 등록 경합(빠른 체결 시 앵커·반익절 누수)
# =========================================================================

def test_full_sell_cleanup_handles_fill_before_defer_registration(monkeypatch):
    """send_order 반환 전에 체결(FILLED)이 먼저 확정돼도 앵커·반익절이 정리되고 누수가 없다."""
    trader = AutoTrader()
    trader.is_running = True
    code = "005930"
    db_manager.db.update_highest_price(code, 95000.0)
    db_manager.db.insert_half_tp(code)
    trader.trailing_stop_cache[code] = 95000.0
    trader.half_tp_cache.add(code)
    trader.half_tp_cache_loaded = True

    def fast_send_order(c, qty, side, **kw):
        odno = "SELL_FAST_1"
        with trader.order_manager._lock:
            trader.order_manager.pending_orders.setdefault(c, {})[odno] = OrderStatus.ORDER_SENT
        # 체결 감시 스레드가 send_order 반환(0.5s 대기 중) 전에 FILLED 를 확정하는 경합 재현
        trader.order_manager.update_order_status(c, odno, OrderStatus.FILLED)
        return odno

    monkeypatch.setattr(trader.order_manager, "send_order", fast_send_order)
    monkeypatch.setattr(api, "prefetch_multiple_current_prices", lambda *a, **k: None)
    monkeypatch.setattr(api, "nxt_order_window", lambda *a, **k: False)
    monkeypatch.setattr(api, "domestic_etf_untraded_window", lambda *a, **k: False)
    monkeypatch.setattr(api, "is_domestic_etf_etn", lambda *a, **k: False)
    monkeypatch.setattr(api, "get_chart_data", lambda *a, **k: pd.DataFrame({
        "date": ["20260101"], "open": [70000.0], "high": [72000.0],
        "low": [69000.0], "close": [70000.0], "volume": [1000.0],
    }))
    monkeypatch.setattr(api, "fetch_sellable_quantity", lambda *a, **k: 10)
    monkeypatch.setattr(api, "send_telegram_message", lambda *a, **k: None)
    monkeypatch.setattr(trader, "_clamp_order_price", lambda c, p: p)
    monkeypatch.setattr(trader, "_get_stock_market_type", lambda c: "KOSPI")
    monkeypatch.setattr(trader.strategy, "analyze_sell", lambda *a, **k: {
        "action": "sell", "reason": "트레일링 스탑", "score": 3.0,
        "state": "매도", "sell_ratio": 1.0, "ind": {"rsi": 40.0, "adx": 20.0, "cci": -50.0, "atr": 1000.0},
    })
    monkeypatch.setattr(trader, "log_current_holdings", lambda *a, **k: None)
    monkeypatch.setattr("modules.auto_trade.engine.time.sleep", lambda *a, **k: None)

    holdings = [{
        "pdno": code, "prdt_name": "삼성전자", "hldg_qty": "10", "ord_psbl_qty": "10",
        "pchs_avg_pric": "70000", "pchs_amt": "700000", "prpr": "80000",
        "evlu_amt": "800000", "evlu_pfls_amt": "100000", "evlu_pfls_rt": "14.29",
    }]
    trader._check_sell_conditions(holdings, is_market_open=True, rules_map={}, restricted_stocks=set())

    assert code not in trader.trailing_stop_cache, "전량 매도 후 trailing_stop_cache 가 남았다"
    assert code not in trader.half_tp_cache, "전량 매도 후 half_tp_cache 가 남았다"
    assert db_manager.db.get_highest_price(code) is None, "전량 매도 후 DB trailing_stops 가 남았다"
    assert "SELL_FAST_1" not in trader.order_manager.sell_cleanup_odnos, (
        "이미 체결된 주문번호가 sell_cleanup_odnos 에 영구 누수됐다")


# =========================================================================
# 6. paper_broker.reset(): paper_orders 미삭제 결함
# =========================================================================

def test_paper_broker_reset_clears_paper_orders(tmp_path, monkeypatch):
    """가상 계좌 초기화(reset) 후 이전 시험 모델 미체결 주문(paper_orders)이 남아 있으면 안 된다."""
    path = str(tmp_path / "paper_reset_orders.db")
    orig = db_manager.db.db_path
    monkeypatch.setattr(config, "PAPER_DB_FILE_PATH", path, raising=False)
    monkeypatch.setattr(config, "PAPER_SEED_CAPITAL", 5_000_000, raising=False)
    monkeypatch.setattr(config, "PAPER_FAULT_MODEL", {
        "ENABLED": True, "SEED": 1, "REJECT_PROB": 0.0,
        "DELAY_PROB": 1.0, "DELAY_SECONDS": 600,
        "PARTIAL_PROB": 0.0, "CANCEL_RACE_PROB": 0.0,
    }, raising=False)
    monkeypatch.setattr(config.session, "is_paper", True, raising=False)
    monkeypatch.setattr(paper_broker, "_current_price", lambda c, fallback=0.0: 70000.0)
    monkeypatch.setattr(paper_broker, "_now", lambda: datetime(2026, 10, 16, 10, 0, 0))

    db_manager.db.switch_path(path)
    try:
        paper_broker.init_tables()
        res = paper_broker.place_order("buy", "005930", 10, 70000, name="삼성전자")
        assert res["rt_cd"] == "0"
        assert len(paper_broker.open_orders()) == 1

        paper_broker.reset(seed=5_000_000)

        assert paper_broker.open_orders() == [], (
            "reset() 이후에도 이전 paper_orders 미체결 주문이 남아 있다")
        dep = paper_broker.get_deposit_balance()
        assert dep["order_possible"] == 5_000_000, (
            f"reset() 후에도 옛 미체결이 주문가능금액을 묶고 있다: {dep}")
    finally:
        db_manager.db.close_all_connections()
        db_manager.db.switch_path(orig)


# =========================================================================
# 7. KisRealtimeFeed: 연결 끊김 시 캐시 미초기화 + backoff 무시 + bytes 프레임 오류
# =========================================================================

def test_kis_realtime_feed_clears_cache_on_disconnect_and_decodes_bytes(monkeypatch):
    """KIS WS 끊김 시 낡은 시세/호가 캐시를 비우고, bytes 프레임도 정상 파싱해야 한다."""
    feed = rt.KisRealtimeFeed()
    now = time.time()
    feed._price["005930"] = {"price": 70000.0, "change_rate": 1.0, "volume": 100.0, "vol_strength": 110.0, "ts": now}
    feed._ask["005930"] = {"total_ask": 500.0, "total_bid": 800.0, "ts": now}
    feed._subscribed = {(rt.TR_PRICE, "005930")}
    feed._exec_subscribed = True

    monkeypatch.setattr(config, "USE_WEBSOCKET", True, raising=False)
    monkeypatch.setattr(config, "WS_RECONNECT_BACKOFF_SEC", 5, raising=False)
    monkeypatch.setattr(feed, "_fetch_approval_key", lambda: "DUMMY_KEY")

    sleeps = []

    async def fake_sleep(sec):
        sleeps.append(sec)
        feed._stop.set()

    class _FailConnect:
        async def __aenter__(self):
            raise ConnectionError("ws dropped")
        async def __aexit__(self, *a):
            return False

    fake_ws_mod = MagicMock(connect=lambda *a, **k: _FailConnect())
    monkeypatch.setitem(__import__("sys").modules, "websockets", fake_ws_mod)
    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    loop = asyncio.new_event_loop()
    feed._loop = loop
    try:
        loop.run_until_complete(feed._run())
    finally:
        loop.close()

    assert feed.get_price("005930") is None, "연결 종료 후에도 낡은 현재가 캐시가 남았다"
    assert feed.get_orderbook("005930") is None, "연결 종료 후에도 낡은 호가 캐시가 남았다"
    assert feed._subscribed == set() and feed._exec_subscribed is False
    assert sleeps and sleeps[0] == 5, f"연결 오류 재시도 시 backoff(5s) 대신 {sleeps}초 대기했다"

    # bytes 프레임 파싱
    fields = ["0"] * 46
    fields[0], fields[2], fields[5], fields[13], fields[18] = "005930", "71200", "2.0", "5000", "130.0"
    raw = ("0|H0STCNT0|1|" + "^".join(fields)).encode("utf-8")
    feed._on_message(raw, None, "DUMMY_KEY")
    assert feed.get_price("005930") == 71200.0, "bytes 프레임이 TypeError 로 유실됐다"


# =========================================================================
# 8. pandas 3 int64 OHLC(V) 컬럼에 float 현재가 덮어쓰기 TypeError 회귀
# =========================================================================

def test_pandas3_int64_float_overlay_in_reserved_and_analysis():
    """int64 OHLC 일봉에 float 현재가를 덮어써도 pandas 3 TypeError 가 나지 않아야 한다."""
    df_int = pd.DataFrame({
        "date": ["20260101", "20260102"],
        "open": [70000, 71000],
        "high": [72000, 72000],
        "low": [69000, 70000],
        "close": [71000, 71500],
        "volume": [1000, 1200],
    })
    assert pd.api.types.is_integer_dtype(df_int["close"].dtype)

    # (a) ReservedOrderMonitor._get_indicators_for
    mon = ReservedOrderMonitor()
    mon.chart_cache["AAPL"] = {"df": df_int.copy(), "time": time.time()}
    out_df, ind = mon._get_indicators_for("AAPL", 71500.5)
    assert out_df is not None and float(out_df["close"].iloc[-1]) == pytest.approx(71500.5)

    # (b) analysis._overlay_gold_quote
    gold_df = analysis._overlay_gold_quote(
        df_int.copy(), {"date": "20260102", "close": 72500.5}
    )
    assert float(gold_df["close"].iloc[-1]) == pytest.approx(72500.5)
    assert float(gold_df["high"].iloc[-1]) == pytest.approx(72500.5)


def test_pandas3_int64_float_overlay_in_chart_cache(monkeypatch):
    """api.chart_cache 당일 봉 패치 시 int64 컬럼에 float 현재가를 넣어도 TypeError 가 나지 않는다."""
    from api import chart_cache

    df_int = pd.DataFrame({
        "date": ["20260101", "20260102"],
        "open": [100, 101],
        "high": [105, 106],
        "low": [98, 99],
        "close": [102, 103],
        "volume": [1000, 1200],
    })
    assert pd.api.types.is_integer_dtype(df_int["close"].dtype)

    now = datetime.now()
    cache_key = chart_cache._chart_cache_key("AAPL", True, False)
    monkeypatch.setitem(chart_cache._CHART_CACHE, cache_key, {
        "df": df_int.copy(), "timestamp": now, "date": now.strftime("%Y-%m-%d"),
    })
    monkeypatch.setattr(api, "_us_close_passed_at", lambda *a, **k: None)
    monkeypatch.setattr(api, "chart_overlay_enabled", lambda *a, **k: True)
    monkeypatch.setattr(api, "market_today", lambda *a, **k: "20260102")
    monkeypatch.setattr(api, "get_current_price_data", lambda *a, **k: {
        "rt_cd": "0",
        "output": {
            "last": "104.5", "open": "101.2", "high": "107.3", "low": "98.5", "tvol": "1500.5",
        },
    })

    res = chart_cache._get_cached_chart("AAPL", True, False, lambda: df_int, realtime_overlay=True)
    assert float(res["close"].iloc[-1]) == pytest.approx(104.5)
    assert float(res["high"].iloc[-1]) == pytest.approx(107.3)


# =========================================================================
# 9. format_holdings_block: 0% BEP 손절선 누락
# =========================================================================

def test_format_holdings_block_displays_zero_bep_stop():
    """0% BEP 손절(applied_sl_rate=0.0, is_bep_applied=True)도 보유 현황 블록에 표시돼야 한다."""
    holdings = [{
        "pdno": "005930", "prdt_name": "삼성전자", "hldg_qty": "10",
        "prpr": "72000", "pchs_avg_pric": "70000", "evlu_amt": "720000",
        "evlu_pfls_amt": "20000", "evlu_pfls_rt": "2.86",
    }]
    analysis_results = {
        "005930": {
            "state": "보유", "action": "hold", "score": 6.0,
            "applied_sl_rate": 0.0, "is_bep_applied": True, "is_atr_stop": False,
        }
    }
    block = at_common.format_holdings_block(holdings, analysis_results=analysis_results)
    assert "BEP:" in block and "70,000" in block, (
        f"0% BEP 손절선이 format_holdings_block 에서 누락됐다:\n{block}")


# =========================================================================
# 10. _try_pyramid_buy: send_order 예외 시 선점한 portfolio_heat_amt 누수
# =========================================================================

def test_pyramid_buy_returns_reserved_heat_on_send_exception(monkeypatch):
    """피라미딩 send_order 가 일반 예외를 던지면 선점한 portfolio_heat_amt 를 반드시 반납한다."""
    trader = AutoTrader()
    trader.is_running = True
    trader.buy_halted = False
    trader.pending_restore_ok = True
    trader.initial_asset = 10_000_000
    trader.current_total_asset = 10_000_000
    trader.portfolio_heat_amt = 100_000.0
    trader.portfolio_heat_unknown = False
    trader.market_index_status = {"KOSPI": {"is_healthy": True}}

    monkeypatch.setattr(config, "SYSTEM_MAX_PORTFOLIO_RISK", 10.0, raising=False)
    monkeypatch.setattr("modules.auto_trade.buying.contaminated_chart_reason", lambda c: None)
    monkeypatch.setattr("modules.auto_trade.buying.entry_open_delay_remaining", lambda: 0)
    monkeypatch.setattr(db_manager.db, "get_pyramid_count", lambda c: 0)
    monkeypatch.setattr(db_manager.db, "bump_pyramid_count", lambda c, n: True)
    monkeypatch.setattr(trader.strategy, "analyze_pyramid", lambda *a, **k: (True, "피라미딩 1차"))
    monkeypatch.setattr(trader, "_get_stock_market_type", lambda c: "KOSPI")
    monkeypatch.setattr(trader, "_clamp_order_price", lambda c, p: p)
    monkeypatch.setattr(api, "is_domestic_etf_etn", lambda *a, **k: False)
    monkeypatch.setattr(api, "fetch_buyable_quantity", lambda *a, **k: 100)
    monkeypatch.setattr(trader.order_manager, "send_order",
                        MagicMock(side_effect=RuntimeError("OPSQ2000")))

    trader._try_pyramid_buy(
        "005930", "삼성전자", held_qty=10, current_price=70000, profit_rate=12.0,
        result={"state": "강매수", "score": 8.0, "ind": {"atr": 2000.0}},
        last_buy=None, is_market_open=True, rule=None,
    )

    assert trader.portfolio_heat_amt == pytest.approx(100_000.0), (
        f"send_order 예외 후 선점한 히트가 반납되지 않았다: {trader.portfolio_heat_amt}")
