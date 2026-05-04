"""
Trading Routes - RL paper trading validation and simulation endpoints.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException

from src.api.dependencies import get_orchestrator, get_task_manager
from src.api.schemas import ExecuteTradeRequest, PaperTradeRequestBody
from src.data.schemas import Recommendation
from src.rl.paper_portfolio import get_paper_portfolio, save_paper_portfolio

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post(
    "/validate",
    summary="Run RL paper trading validation",
)
async def run_validation(body: PaperTradeRequestBody):
    """Run RL paper trading validation for a given ticker and recommendation."""
    ticker = body.ticker.upper().strip()

    try:
        rec = Recommendation(body.recommendation.upper())
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid recommendation: {body.recommendation}. Use BUY, HOLD, or SELL.",
        )

    orchestrator = get_orchestrator()

    try:
        result = await orchestrator.rl_validator.validate(
            ticker=ticker,
            recommendation=rec,
            confidence=body.confidence,
        )
        return result.model_dump(mode="json")
    except Exception as e:
        logger.error(f"Validation failed for {ticker}: {e}")
        from src.core.error_sanitizer import sanitize_error_message
        raise HTTPException(status_code=500, detail=f"Validation failed: {sanitize_error_message(str(e))}")


@router.get(
    "/validate/{task_id}/trades",
    summary="Get RL trade log from analysis",
)
async def get_trade_log(task_id: str, limit: int = 100, offset: int = 0):
    """Get the RL paper trading trade log from a completed analysis."""
    task_manager = get_task_manager()
    task = await task_manager.get_task(task_id)

    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
    if not task.result:
        raise HTTPException(status_code=400, detail="Analysis not yet completed")
    if not task.result.rl_validation:
        raise HTTPException(status_code=400, detail="No RL validation available")

    limit = min(max(limit, 1), 500)
    offset = max(offset, 0)

    validation = task.result.rl_validation
    all_trades = [t.model_dump(mode="json") for t in validation.trade_log]
    paginated = all_trades[offset : offset + limit]
    return {
        "ticker": validation.ticker,
        "recommendation": validation.recommendation.value,
        "validation_passed": validation.validation_passed,
        "agreement_score": validation.agreement_score,
        "rl_total_return": validation.rl_total_return,
        "rl_sharpe_ratio": validation.rl_sharpe_ratio,
        "rl_max_drawdown": validation.rl_max_drawdown,
        "num_trades": len(validation.trade_log),
        "total_trades": len(all_trades),
        "offset": offset,
        "limit": limit,
        "trade_log": paginated,
    }


@router.post(
    "/paper-trade/simulate",
    summary="Run custom paper trading simulation",
)
async def simulate_paper_trade(body: PaperTradeRequestBody):
    """
    Run a standalone paper trading simulation with custom parameters.
    This is the same as validation but exposed separately for the simulator UI.
    """
    ticker = body.ticker.upper().strip()

    try:
        rec = Recommendation(body.recommendation.upper())
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid recommendation: {body.recommendation}. Use BUY, HOLD, or SELL.",
        )

    orchestrator = get_orchestrator()

    try:
        result = await orchestrator.rl_validator.validate(
            ticker=ticker,
            recommendation=rec,
            confidence=body.confidence,
        )

        # Return enriched response for the simulator
        return {
            "ticker": ticker,
            "recommendation": rec.value,
            "validation_passed": result.validation_passed,
            "agreement_score": result.agreement_score,
            "performance": {
                "total_return": result.rl_total_return,
                "sharpe_ratio": result.rl_sharpe_ratio,
                "max_drawdown": result.rl_max_drawdown,
                "avg_position": result.rl_avg_position,
            },
            "trade_log": [t.model_dump(mode="json") for t in result.trade_log],
            "num_trades": len(result.trade_log),
            "reason": result.reason,
        }
    except Exception as e:
        logger.error(f"Paper trade simulation failed: {e}")
        from src.core.error_sanitizer import sanitize_error_message
        raise HTTPException(status_code=500, detail=f"Simulation failed: {sanitize_error_message(str(e))}")


@router.get(
    "/paper-trade/predict/{ticker}",
    summary="Get RL agent's current recommendation for a ticker",
)
async def get_rl_prediction(ticker: str):
    """
    Single-step RL inference on today's market state.

    Loads the pre-trained PPO model, builds the current market observation
    from recent OHLCV data plus the user's existing paper portfolio state,
    and returns the agent's suggested direction, action strength, confidence,
    and a suggested share count.  The suggested share count is only a starting
    point — the user chooses the actual quantity before executing.
    """
    ticker = ticker.upper().strip()
    if not ticker or len(ticker) > 10:
        raise HTTPException(status_code=400, detail="Invalid ticker symbol")

    orchestrator = get_orchestrator()
    try:
        prediction = await orchestrator.rl_validator.get_current_prediction(ticker)
        return prediction
    except Exception as e:
        logger.error(f"RL prediction failed for {ticker}: {e}")
        from src.core.error_sanitizer import sanitize_error_message
        raise HTTPException(status_code=500, detail=f"Prediction failed: {sanitize_error_message(str(e))}")


@router.post(
    "/paper-trade/execute",
    summary="Execute a manual paper trade and record it in the portfolio ledger",
)
async def execute_paper_trade(body: ExecuteTradeRequest):
    """
    Record a manual paper trade in the persistent portfolio ledger.

    The user specifies their chosen direction and quantity.  If price is
    omitted the most recent close price is fetched live.  The trade is
    applied to the shared paper portfolio — cash is deducted for BUY,
    cash is returned for SELL.
    """
    ticker = body.ticker.upper().strip()
    direction = body.direction.upper()

    if direction not in ("BUY", "SELL", "HOLD"):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid direction: {direction}. Use BUY, SELL, or HOLD.",
        )

    # Fetch live price if not provided
    price = body.price
    if price is None:
        import asyncio
        from src.core.market_data_cache import cached_yf_history
        loop = asyncio.get_running_loop()
        data = await loop.run_in_executor(None, lambda: cached_yf_history(ticker, period="5d"))
        if data.empty:
            raise HTTPException(status_code=400, detail=f"Could not fetch current price for {ticker}")
        price = float(data["Close"].iloc[-1])

    portfolio = get_paper_portfolio()
    try:
        summary = portfolio.execute_trade(ticker, direction, body.quantity, price)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Trade execution failed for {ticker}: {e}")
        from src.core.error_sanitizer import sanitize_error_message
        raise HTTPException(status_code=500, detail=f"Trade failed: {sanitize_error_message(str(e))}")

    save_paper_portfolio(portfolio)

    return {
        "trade_recorded": True,
        "ticker": ticker,
        "direction": direction,
        "quantity": body.quantity,
        "price": round(price, 2),
        "total_cost": round(body.quantity * price * (1 + portfolio.commission_rate + portfolio.slippage_rate), 2) if direction == "BUY" else None,
        "portfolio": summary,
    }


@router.get(
    "/paper-trade/portfolio/detail",
    summary="Get full portfolio with open/closed positions and live P&L",
)
async def get_portfolio_detail():
    """
    Returns all open positions with current live prices and unrealized P&L,
    plus all closed positions with realized P&L.
    """
    import asyncio
    from src.core.market_data_cache import cached_yf_history

    portfolio = get_paper_portfolio()

    # Fetch current prices for all open positions in parallel via executor
    open_tickers = list({p.ticker for p in portfolio.positions if p.is_open})

    loop = asyncio.get_running_loop()

    async def _fetch_price(t: str) -> tuple[str, float]:
        data = await loop.run_in_executor(None, lambda: cached_yf_history(t, period="5d"))
        price = float(data["Close"].iloc[-1]) if not data.empty else 0.0
        return t, price

    prices_list = await asyncio.gather(*[_fetch_price(t) for t in open_tickers], return_exceptions=True)
    current_prices: dict[str, float] = {}
    for item in prices_list:
        if isinstance(item, tuple):
            current_prices[item[0]] = item[1]

    return portfolio.get_positions_detail(current_prices)


@router.get(
    "/paper-trade/position/{ticker}/chart",
    summary="Get price history for an open position from entry date to today",
)
async def get_position_chart(ticker: str):
    """
    Fetches actual historical prices from the position's entry date to today
    so the user can see their unrealized gain/loss on a chart.
    """
    import asyncio
    import yfinance as yf
    from datetime import datetime, timezone

    ticker = ticker.upper().strip()
    portfolio = get_paper_portfolio()

    position = next(
        (p for p in portfolio.positions if p.ticker == ticker and p.is_open),
        None,
    )
    if position is None:
        raise HTTPException(status_code=404, detail=f"No open position for {ticker}")

    start_str = position.entry_date.strftime("%Y-%m-%d")
    end_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    loop = asyncio.get_running_loop()

    def _fetch():
        hist = yf.Ticker(ticker).history(start=start_str, end=end_str)
        return hist

    try:
        hist = await loop.run_in_executor(None, _fetch)
    except Exception as e:
        logger.error(f"Price history fetch failed for {ticker}: {e}")
        raise HTTPException(status_code=500, detail=f"Could not fetch price history for {ticker}")

    if hist.empty:
        raise HTTPException(status_code=404, detail=f"No price data available for {ticker} from {start_str}")

    current_price = float(hist["Close"].iloc[-1])
    entry_price = position.entry_price
    quantity = position.quantity

    return {
        "ticker": ticker,
        "entry_price": round(entry_price, 2),
        "entry_date": position.entry_date.isoformat(),
        "quantity": round(quantity, 6),
        "dates": hist.index.strftime("%Y-%m-%d").tolist(),
        "prices": [round(float(p), 2) for p in hist["Close"].tolist()],
        "current_price": round(current_price, 2),
        "unrealized_pnl_pct": round((current_price / entry_price - 1) * 100, 2),
        "unrealized_pnl_dollar": round((current_price - entry_price) * quantity, 2),
    }
