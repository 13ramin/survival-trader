"""Trading Agent - The living entity that trades and evolves"""
import json
import random
import time
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from collections import deque
import logging

from survival_trader.genome import Genome, Gene
from survival_trader.config import config

logger = logging.getLogger(__name__)


@dataclass
class Position:
    """Current open position"""
    symbol: str
    quantity: int
    entry_price: float
    entry_time: datetime
    stop_price: float
    target_price: float
    trailing_stop: float
    highest_price: float
    lowest_price: float
    pnl: float = 0.0


@dataclass
class Trade:
    """Completed trade record"""
    symbol: str
    side: str
    quantity: int
    entry_price: float
    exit_price: float
    entry_time: datetime
    exit_time: datetime
    pnl: float
    pnl_pct: float
    exit_reason: str
    hold_duration_minutes: int


class TradingAgent:
    """A single trading agent with its own genome and capital"""

    def __init__(self, genome: Genome, config: Dict, market_data_provider):
        self.genome = genome
        self.config = config
        self.market_data = market_data_provider
        self.capital = genome.capital
        self.initial_capital = genome.capital
        self.peak_capital = genome.capital
        self.daily_pnl = 0.0
        self.daily_trades = 0
        self.positions: Dict[str, Position] = {}
        self.trade_history: List[Dict] = []
        self.daily_trade_log: List[Dict] = []
        self.last_trade_time = None
        self.is_active = True
        self.death_reason = None

        # Risk limits from config
        self.max_positions = config.get('trading.max_positions', 3)
        self.max_daily_trades = config.get('trading.max_daily_trades', 10)
        self.max_daily_loss = config.get('trading.max_daily_loss_pct', 3)
        self.max_position_pct = config.get('trading.max_position_pct', 20)
        self.min_hold_minutes = config.get('trading.min_hold_minutes', 15)
        self.max_hold_hours = config.get('trading.max_hold_hours', 6)

        # Trading state
        self.last_signal_time = {}
        self.signal_cooldown = 300  # 5 minutes between same signal

    def reset_daily(self):
        """Reset daily counters"""
        self.daily_pnl = 0.0
        self.daily_trades = 0
        self.daily_trade_log = []

    def can_trade(self) -> bool:
        """Check if agent can place new trades"""
        if not self.genome.alive:
            return False
        if self.daily_trades >= self.max_daily_trades:
            return False
        if len(self.positions) >= self.max_positions:
            return False
        if self.daily_pnl <= -self.initial_capital * (self.max_daily_loss / 100):
            return False
        return True

    def evaluate_entry_signals(self, symbol: str, market_data: Dict) -> float:
        """Evaluate combined entry signal strength (0-1)"""
        signal_score = 0.0

        # Get current indicators
        rsi = market_data.get('rsi', 50)
        macd = market_data.get('macd', 0)
        macd_signal = market_data.get('macd_signal', 0)
        bb_upper = market_data.get('bb_upper', 0)
        bb_lower = market_data.get('bb_lower', 0)
        bb_middle = market_data.get('bb_middle', 0)
        volume = market_data.get('volume', 0)
        avg_volume = market_data.get('avg_volume', 1)
        close = market_data.get('close', 0)
        vwap = market_data.get('vwap', close)
        momentum = market_data.get('momentum', 0)

        for gene in self.genome.entry_signals:
            weight = gene.weight
            params = gene.params

            if gene.name == 'rsi_oversold':
                threshold = params.get('threshold', 35)
                if rsi < threshold:
                    signal_score += weight * (1 - rsi / threshold)

            elif gene.name == 'macd_crossover':
                if macd > macd_signal and macd > 0:
                    signal_score += weight

            elif gene.name == 'bollinger_squeeze':
                period = params.get('period', 20)
                std = params.get('std', 2)
                bb_width = (bb_upper - bb_lower) / bb_middle if bb_middle > 0 else 0
                if bb_width < 0.1:  # Squeeze detected
                    signal_score += weight

            elif gene.name == 'volume_breakout':
                multiplier = params.get('multiplier', 2)
                if volume > avg_volume * multiplier:
                    signal_score += weight

            elif gene.name == 'momentum':
                threshold = params.get('threshold', 1.5)
                if momentum > threshold:
                    signal_score += weight * min(1.0, momentum / threshold)

            elif gene.name == 'vwap_reclaim':
                lookback = params.get('lookback', 5)
                if close > vwap:
                    signal_score += weight

        return min(1.0, signal_score)

    def evaluate_exit_signals(self, position: Position, market_data: Dict) -> Optional[str]:
        """Evaluate exit signals, return exit reason if triggered"""
        close = market_data.get('close', 0)
        rsi = market_data.get('rsi', 50)

        # Update trailing stop
        if close > position.highest_price:
            position.highest_price = close
            trailing_pct = self._get_risk_param('trailing_stop', 'pct', 1.0)
            position.trailing_stop = close * (1 - trailing_pct / 100)

        if close < position.lowest_price:
            position.lowest_price = close

        for gene in self.genome.exit_signals:
            weight = gene.weight
            params = gene.params

            if gene.name == 'stop_loss':
                if close <= position.stop_price:
                    return 'stop_loss'

            elif gene.name == 'take_profit':
                if close >= position.target_price:
                    return 'take_profit'

            elif gene.name == 'trailing_stop':
                if close <= position.trailing_stop:
                    return 'trailing_stop'

            elif gene.name == 'time_exit':
                max_hours = params.get('max_hours', 6)
                hold_hours = (datetime.now() - position.entry_time).total_seconds() / 3600
                if hold_hours >= max_hours:
                    return 'time_exit'

        return None

    def _get_risk_param(self, gene_name: str, param: str, default: float) -> float:
        """Get parameter from risk genes"""
        for gene in self.genome.risk_genes:
            if gene.name == gene_name:
                return gene.params.get(param, default)
        return default

    def calculate_position_size(self, entry_price: float, stop_price: float) -> int:
        """Calculate position size based on risk genes"""
        risk_pct = self._get_risk_param('position_sizing', 'risk_pct', 2)
        max_pos = int(self._get_risk_param('max_positions', 'max', 3))

        risk_amount = self.capital * (risk_pct / 100)
        risk_per_share = abs(entry_price - stop_price)

        if risk_per_share <= 0:
            return 0

        qty = int(risk_amount / risk_per_share)

        # Cap by max position value
        max_value = self.capital * (self.max_position_pct / 100)
        max_qty = int(max_value / entry_price) if entry_price > 0 else 0

        return min(qty, max_qty, max_pos * 100)  # rough cap

    def try_enter_position(self, symbol: str, market_data: Dict) -> bool:
        """Try to enter a new position"""
        if not self.can_trade():
            return False

        if symbol in self.positions:
            return False

        # Check cooldown
        now = time.time()
        if symbol in self.last_signal_time:
            if now - self.last_signal_time[symbol] < self.signal_cooldown:
                return False

        entry_score = self.evaluate_entry_signals(symbol, market_data)

        # Need minimum signal strength
        if entry_score < 0.3:
            return False

        close = market_data.get('close', 0)
        if close <= 0:
            return False

        # Calculate stop and target
        sl_pct = self._get_risk_param('stop_loss', 'pct', 1.5)
        target_pct = self._get_risk_param('take_profit', 'pct', 3.0)

        stop_price = round(close * (1 - sl_pct / 100), 2)
        target_price = round(close * (1 + target_pct / 100), 2)

        quantity = self.calculate_position_size(close, stop_price)
        if quantity <= 0:
            return False

        # Check position value limit
        position_value = quantity * close
        if position_value > self.capital * (self.max_position_pct / 100):
            quantity = int(self.capital * (self.max_position_pct / 100) / close)
            if quantity <= 0:
                return False

        # Create position
        position = Position(
            symbol=symbol,
            quantity=quantity,
            entry_price=close,
            entry_time=datetime.now(),
            stop_price=stop_price,
            target_price=target_price,
            trailing_stop=close * (1 - self._get_risk_param('trailing_stop', 'pct', 1.0) / 100),
            highest_price=close,
            lowest_price=close
        )

        self.positions[symbol] = position
        self.last_signal_time[symbol] = time.time()
        self.capital -= position_value  # Reserve capital

        logger.info(f"Agent {self.genome.agent_id}: ENTER {symbol} x{quantity} @ {close}, SL={stop_price}, TP={target_price}")
        return True

    def update_positions(self, market_data: Dict[str, Dict]):
        """Update all open positions"""
        for symbol, position in list(self.positions.items()):
            if symbol not in market_data:
                continue

            data = market_data[symbol]
            close = data.get('close', 0)

            # Update P&L
            position.pnl = (close - position.entry_price) * position.quantity

            # Check exit signals
            exit_reason = self.evaluate_exit_signals(position, data)

            if exit_reason:
                self.exit_position(symbol, exit_reason, close)

    def exit_position(self, symbol: str, reason: str, exit_price: float):
        """Exit a position"""
        if symbol not in self.positions:
            return

        position = self.positions.pop(symbol)
        pnl = (exit_price - position.entry_price) * position.quantity
        hold_minutes = (datetime.now() - position.entry_time).total_seconds() / 60

        trade = Trade(
            symbol=symbol,
            side='BUY',
            quantity=position.quantity,
            entry_price=position.entry_price,
            exit_price=exit_price,
            entry_time=position.entry_time,
            exit_time=datetime.now(),
            pnl=pnl,
            pnl_pct=(pnl / (position.entry_price * position.quantity)) * 100,
            exit_reason=reason,
            hold_duration_minutes=int(hold_minutes)
        )

        self.capital += exit_price * position.quantity  # Return capital + P&L
        self.daily_pnl += pnl
        self.daily_trades += 1
        self.last_trade_time = datetime.now()

        trade_dict = {
            'symbol': trade.symbol,
            'side': trade.side,
            'quantity': trade.quantity,
            'entry_price': trade.entry_price,
            'exit_price': trade.exit_price,
            'entry_time': trade.entry_time.isoformat(),
            'exit_time': trade.exit_time.isoformat(),
            'pnl': trade.pnl,
            'pnl_pct': trade.pnl_pct,
            'exit_reason': trade.exit_reason,
            'hold_duration_minutes': trade.hold_duration_minutes
        }

        self.trade_history.append(trade_dict)
        self.daily_trade_log.append(trade_dict)

        self.genome.total_pnl += pnl
        self.genome.capital = self.capital

        if self.capital > self.peak_capital:
            self.peak_capital = self.capital

        logger.info(f"Agent {self.genome.agent_id}: EXIT {symbol} @ {exit_price} ({reason}), P&L={pnl:.2f}, Capital={self.capital:.2f}")

        # Check death
        if self.capital < self.config.get('capital.min_survival', 50000):
            self.die("Capital below survival threshold")

    def die(self, reason: str):
        """Kill the agent"""
        self.genome.kill(reason)
        self.is_active = False
        self.death_reason = reason
        logger.warning(f"Agent {self.genome.agent_id} DIED: {reason} (Capital: {self.capital:.2f})")

    def square_off_all(self, market_data: Dict[str, Dict]):
        """Square off all positions at market close"""
        for symbol in list(self.positions.keys()):
            if symbol in market_data:
                self.exit_position(symbol, 'square_off', market_data[symbol].get('close', 0))
            else:
                position = self.positions[symbol]
                self.exit_position(symbol, 'square_off', position.entry_price)

    def get_fitness(self) -> float:
        """Calculate and return current fitness"""
        self.genome.calculate_fitness(self.trade_history, self.capital)
        return self.genome.fitness

    def get_state(self) -> Dict:
        """Get agent state for monitoring"""
        return {
            'agent_id': self.genome.agent_id,
            'generation': self.genome.generation,
            'alive': self.genome.alive,
            'capital': self.capital,
            'peak_capital': self.peak_capital,
            'daily_pnl': self.daily_pnl,
            'daily_trades': self.daily_trades,
            'open_positions': len(self.positions),
            'total_trades': len(self.trade_history),
            'total_pnl': sum(t.get('pnl', 0) for t in self.trade_history),
            'fitness': self.genome.fitness,
            'death_reason': self.death_reason
        }