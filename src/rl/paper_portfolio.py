"""
Paper Portfolio - Persistent paper trading portfolio.

Tracks virtual positions, P&L, and history across sessions.
The PaperTradingValidator uses this to maintain continuity
between analyses rather than resetting each time.
"""

from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class Position(BaseModel):
    """A single paper trading position."""

    ticker: str
    direction: str  # LONG or SHORT
    entry_price: float
    entry_date: datetime
    quantity: float = 1.0
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None

    # Closed position fields
    exit_price: Optional[float] = None
    exit_date: Optional[datetime] = None
    pnl_pct: Optional[float] = None
    exit_reason: Optional[str] = None  # signal, stop_loss, take_profit, timeout

    @property
    def is_open(self) -> bool:
        return self.exit_price is None

    def close(self, price: float, reason: str = "signal"):
        self.exit_price = price
        self.exit_date = datetime.now(timezone.utc)
        self.exit_reason = reason
        if self.direction == "LONG":
            self.pnl_pct = ((price - self.entry_price) / self.entry_price) * 100
        else:
            self.pnl_pct = ((self.entry_price - price) / self.entry_price) * 100


class PaperPortfolio(BaseModel):
    """
    Persistent paper trading portfolio state.
    Includes realistic transaction costs and slippage.
    """

    initial_balance: float = 100_000.0
    cash: float = 100_000.0
    positions: List[Position] = Field(default_factory=list)
    closed_positions: List[Position] = Field(default_factory=list)

    # Transaction cost parameters
    commission_rate: float = 0.001  # 0.1% per trade (each way)
    slippage_rate: float = 0.0005  # 0.05% slippage per trade
    total_fees_paid: float = 0.0

    # Performance tracking
    total_trades: int = 0
    winning_trades: int = 0
    total_pnl_pct: float = 0.0
    max_drawdown_pct: float = 0.0
    peak_value: float = 100_000.0

    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    def portfolio_value_mtm(self, current_prices: Optional[Dict[str, float]] = None) -> float:
        """Mark-to-market portfolio value using current prices when available."""
        position_value = 0.0
        for p in self.positions:
            if not p.is_open:
                continue
            current = (current_prices or {}).get(p.ticker)
            if current is not None:
                if p.direction == "LONG":
                    position_value += current * p.quantity
                else:  # SHORT
                    position_value += (2 * p.entry_price - current) * p.quantity
            else:
                # Fallback to entry price (cost basis) when no current price
                position_value += p.entry_price * p.quantity
        return self.cash + position_value

    @property
    def portfolio_value(self) -> float:
        # Approximate: cash + position values at entry price
        # For accurate MtM, use portfolio_value_mtm(current_prices)
        return self.cash + sum(
            p.entry_price * p.quantity for p in self.positions if p.is_open
        )

    @property
    def win_rate(self) -> float:
        if self.total_trades == 0:
            return 0.0
        return self.winning_trades / self.total_trades

    @property
    def total_return_pct(self) -> float:
        return ((self.portfolio_value - self.initial_balance) / self.initial_balance) * 100

    def open_position(
        self,
        ticker: str,
        direction: str,
        price: float,
        allocation_pct: float = 0.1,
        stop_loss_pct: Optional[float] = 0.05,
        take_profit_pct: Optional[float] = 0.15,
    ) -> Optional[Position]:
        """
        Open a new paper position.

        Args:
            ticker: Stock ticker
            direction: LONG or SHORT
            price: Entry price
            allocation_pct: Fraction of portfolio to allocate
            stop_loss_pct: Stop loss percentage (None to disable)
            take_profit_pct: Take profit percentage (None to disable)
        """
        # Check if already have a position in this ticker
        existing = [p for p in self.positions if p.ticker == ticker and p.is_open]
        if existing:
            logger.info(f"Already have open position in {ticker}, skipping")
            return None

        allocation = self.cash * allocation_pct
        quantity = allocation / max(price, 0.01)

        if allocation > self.cash:
            logger.warning(f"Insufficient cash for {ticker} position")
            return None

        # Apply transaction costs: commission + slippage on entry
        entry_cost = allocation * (self.commission_rate + self.slippage_rate)
        effective_allocation = allocation + entry_cost

        if effective_allocation > self.cash:
            # Reduce quantity to accommodate fees
            allocation = self.cash / (1 + self.commission_rate + self.slippage_rate)
            quantity = allocation / max(price, 0.01)
            entry_cost = allocation * (self.commission_rate + self.slippage_rate)
            effective_allocation = allocation + entry_cost

        # Set stop-loss and take-profit based on direction
        if direction == "SHORT":
            # SHORT: stop-loss ABOVE entry, take-profit BELOW entry
            stop_loss_price = price * (1 + stop_loss_pct) if stop_loss_pct else None
            take_profit_price = price * (1 - take_profit_pct) if take_profit_pct else None
        else:
            # LONG: stop-loss BELOW entry, take-profit ABOVE entry
            stop_loss_price = price * (1 - stop_loss_pct) if stop_loss_pct else None
            take_profit_price = price * (1 + take_profit_pct) if take_profit_pct else None

        pos = Position(
            ticker=ticker,
            direction=direction,
            entry_price=price,
            entry_date=datetime.now(timezone.utc),
            quantity=quantity,
            stop_loss=stop_loss_price,
            take_profit=take_profit_price,
        )

        self.positions.append(pos)
        self.cash -= effective_allocation
        self.total_fees_paid += entry_cost
        self.updated_at = datetime.now(timezone.utc)

        logger.info(
            f"Opened {direction} position in {ticker} at ${price:.2f} "
            f"(qty: {quantity:.4f}, alloc: ${allocation:.2f}, fees: ${entry_cost:.2f})"
        )
        return pos

    def close_position(
        self, ticker: str, price: float, reason: str = "signal",
    ) -> Optional[Position]:
        """Close an open position, deducting exit fees."""
        for pos in self.positions:
            if pos.ticker == ticker and pos.is_open:
                pos.close(price, reason)
                self.closed_positions.append(pos)
                self.positions.remove(pos)

                # Calculate gross proceeds
                if pos.direction == "LONG":
                    gross_proceeds = price * pos.quantity
                else:
                    pnl = (pos.entry_price - price) * pos.quantity
                    gross_proceeds = pos.entry_price * pos.quantity + pnl

                # Deduct exit fees (commission + slippage)
                exit_cost = gross_proceeds * (self.commission_rate + self.slippage_rate)
                net_proceeds = gross_proceeds - exit_cost
                self.total_fees_paid += exit_cost

                # Update cash with net proceeds
                self.cash += net_proceeds

                # Update stats
                self.total_trades += 1
                if pos.pnl_pct and pos.pnl_pct > 0:
                    self.winning_trades += 1
                self.total_pnl_pct += pos.pnl_pct or 0

                # Track drawdown
                current_value = self.portfolio_value
                if current_value > self.peak_value:
                    self.peak_value = current_value
                dd = ((self.peak_value - current_value) / self.peak_value) * 100
                self.max_drawdown_pct = max(self.max_drawdown_pct, dd)

                self.updated_at = datetime.now(timezone.utc)

                logger.info(
                    f"Closed {pos.direction} {ticker} at ${price:.2f} "
                    f"(P&L: {pos.pnl_pct:+.2f}%, exit fees: ${exit_cost:.2f}, reason: {reason})"
                )
                return pos
        return None

    def get_summary(self) -> Dict[str, Any]:
        """Get portfolio summary statistics."""
        return {
            "portfolio_value": round(self.portfolio_value, 2),
            "cash": round(self.cash, 2),
            "total_return_pct": round(self.total_return_pct, 2),
            "open_positions": len([p for p in self.positions if p.is_open]),
            "total_trades": self.total_trades,
            "winning_trades": self.winning_trades,
            "win_rate": round(self.win_rate, 3),
            "avg_pnl_pct": round(
                self.total_pnl_pct / max(self.total_trades, 1), 2
            ),
            "max_drawdown_pct": round(self.max_drawdown_pct, 2),
            "total_fees_paid": round(self.total_fees_paid, 2),
            "commission_rate": self.commission_rate,
            "slippage_rate": self.slippage_rate,
        }


class PaperPortfolioStore:
    """Thread-safe persistent store for paper portfolios."""

    _instance: Optional["PaperPortfolioStore"] = None
    _instance_lock = threading.Lock()

    def __init__(self, data_dir: Optional[Path] = None):
        self._dir = data_dir or Path("data/paper_portfolios")
        self._dir.mkdir(parents=True, exist_ok=True)
        self._cache: Dict[str, PaperPortfolio] = {}
        self._lock = threading.Lock()

    @classmethod
    def get_instance(cls, data_dir: Optional[Path] = None) -> "PaperPortfolioStore":
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = PaperPortfolioStore(data_dir)
            return cls._instance

    def get(self, portfolio_name: str = "default") -> PaperPortfolio:
        """Get or create a portfolio."""
        with self._lock:
            if portfolio_name in self._cache:
                return self._cache[portfolio_name]

        # Try load from disk
        path = self._dir / f"{portfolio_name}.json"
        if path.exists():
            try:
                data = json.loads(path.read_text())
                portfolio = PaperPortfolio(**data)
            except Exception as e:
                logger.warning(f"Failed to load portfolio {portfolio_name}: {e}")
                portfolio = PaperPortfolio()
        else:
            portfolio = PaperPortfolio()

        with self._lock:
            self._cache[portfolio_name] = portfolio
        return portfolio

    def save(self, portfolio: PaperPortfolio, name: str = "default"):
        """Persist portfolio to disk (atomic)."""
        import os
        import tempfile

        with self._lock:
            self._cache[name] = portfolio

        path = self._dir / f"{name}.json"
        try:
            fd, tmp_path = tempfile.mkstemp(dir=str(self._dir), suffix=".tmp")
            with os.fdopen(fd, "w") as f:
                f.write(portfolio.model_dump_json(indent=2))
            os.replace(tmp_path, str(path))
        except Exception as e:
            logger.error(f"Failed to save portfolio {name}: {e}")
            try:
                os.unlink(tmp_path)
            except Exception:
                pass


def get_paper_portfolio(name: str = "default") -> PaperPortfolio:
    """Get the default paper portfolio."""
    return PaperPortfolioStore.get_instance().get(name)


def save_paper_portfolio(portfolio: PaperPortfolio, name: str = "default"):
    """Save a paper portfolio."""
    PaperPortfolioStore.get_instance().save(portfolio, name)
