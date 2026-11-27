"""Market Data Provider - Fetches live and historical data"""
import time
import random
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta
from collections import defaultdict
import logging
import threading

logger = logging.getLogger(__name__)


class MarketDataProvider:
    """Provides market data - can work in live, paper, or backtest mode"""

    def __init__(self, config: Dict, upstox_client=None):
        self.config = config
        self.upstox_client = upstox_client
        self.mode = config.get('app.mode', 'paper')
        self.cache = {}
        self.cache_ttl = config.get('data.cache_ttl_seconds', 60)
        self.last_update = {}

        # For paper/backtest mode - generate synthetic data
        self.symbols = self._get_symbols()
        self._init_synthetic_data()

    def _get_symbols(self) -> List[str]:
        allowed = self.config.get('trading.allowed_symbols', [])
        if allowed:
            return allowed
        return [
            'RELIANCE', 'TCS', 'HDFCBANK', 'ICICIBANK', 'INFY',
            'HINDUNILVR', 'ITC', 'SBIN', 'BHARTIARTL', 'KOTAKBANK',
            'LT', 'AXISBANK', 'ASIANPAINT', 'MARUTI', 'SUNPHARMA',
            'TITAN', 'ULTRACEMCO', 'NESTLEIND', 'POWERGRID', 'NTPC'
        ]

    def _init_synthetic_data(self):
        """Initialize synthetic price data for paper/backtest mode"""
        self.price_history = {}
        self.base_prices = {
            'RELIANCE': 2500, 'TCS': 3500, 'HDFCBANK': 1600, 'ICICIBANK': 1000,
            'INFY': 1500, 'HINDUNILVR': 2500, 'ITC': 450, 'SBIN': 750,
            'BHARTIARTL': 1200, 'KOTAKBANK': 1800, 'LT': 2200, 'AXISBANK': 1100,
            'ASIANPAINT': 3200, 'MARUTI': 11000, 'SUNPHARMA': 1200,
            'TITAN': 3200, 'ULTRACEMCO': 11000, 'NESTLEIND': 22000,
            'POWERGRID': 300, 'NTPC': 350
        }

        for symbol in self.symbols:
            base = self.base_prices.get(symbol, 1000)
            # Generate 5-min bars for lookback period
            bars = []
            price = base
            for i in range(500):  # ~42 hours of 5-min bars
                change = random.uniform(-0.005, 0.005)
                price = max(1, price * (1 + change))
                volume = random.randint(10000, 100000)
                bars.append({
                    'timestamp': datetime.now() - timedelta(minutes=5 * (500 - i)),
                    'open': price * random.uniform(0.999, 1.001),
                    'high': price * random.uniform(1.001, 1.005),
                    'low': price * random.uniform(0.995, 0.999),
                    'close': price,
                    'volume': volume
                })
            self.price_history[symbol] = bars

    def get_live_data(self, symbol: str) -> Optional[Dict]:
        """Get current live data for a symbol"""
        if self.mode == 'live' and self.upstox_client:
            return self._get_live_from_upstox(symbol)
        else:
            return self._get_synthetic_data(symbol)

    def _get_live_from_upstox(self, symbol: str) -> Optional[Dict]:
        """Get live data from Upstox API"""
        try:
            # Get LTP
            instrument_key = self.upstox_client.get_instrument_key(symbol)
            ltp = self.upstox_client.get_ltp(instrument_key)

            # Get quotes for more data
            quotes = self.upstox_client.get_quotes([instrument_key])
            quote = quotes.get(instrument_key, {})

            return {
                'symbol': symbol,
                'close': ltp,
                'ltp': ltp,
                'open': quote.get('ohlc', {}).get('open', ltp),
                'high': quote.get('ohlc', {}).get('high', ltp),
                'low': quote.get('ohlc', {}).get('low', ltp),
                'volume': quote.get('volume', 0),
                'avg_volume': quote.get('average_volume', 0),
                'vwap': quote.get('vwap', ltp),
                'rsi': self._calculate_rsi(symbol),
                'macd': self._calculate_macd(symbol),
                'macd_signal': self._calculate_macd_signal(symbol),
                'bb_upper': self._calculate_bb_upper(symbol),
                'bb_lower': self._calculate_bb_lower(symbol),
                'bb_middle': self._calculate_bb_middle(symbol),
                'momentum': self._calculate_momentum(symbol),
                'vwap': self._calculate_vwap(symbol)
            }
        except Exception as e:
            logger.error(f"Failed to get live data for {symbol}: {e}")
            return None

    def _get_synthetic_data(self, symbol: str) -> Dict:
        """Generate synthetic market data for paper/backtest mode"""
        if symbol not in self.price_history:
            return self._default_data(symbol)

        bars = self.price_history[symbol]
        current_bar = bars[-1]

        # Calculate indicators from history
        closes = [b['close'] for b in self.price_history[symbol]]
        volumes = [b['volume'] for b in self.price_history[symbol]]

        return {
            'symbol': symbol,
            'close': current_bar['close'],
            'ltp': current_bar['close'],
            'open': current_bar['open'],
            'high': current_bar['high'],
            'low': current_bar['low'],
            'volume': current_bar['volume'],
            'avg_volume': sum(volumes[-20:]) / 20 if len(volumes) >= 20 else current_bar['volume'],
            'vwap': self._calc_vwap(closes[-20:], volumes[-20:]),
            'rsi': self._calc_rsi(closes),
            'macd': self._calc_macd(closes),
            'macd_signal': self._calc_macd_signal(closes),
            'bb_upper': self._calc_bb_upper(closes),
            'bb_lower': self._calc_bb_lower(closes),
            'bb_middle': self._calc_bb_middle(closes),
            'momentum': self._calc_momentum(closes),
            'avg_volume': sum(volumes[-20:]) / 20 if len(volumes) >= 20 else volumes[-1]
        }

    def _default_data(self, symbol: str) -> Dict:
        base = 1000
        return {
            'symbol': symbol, 'close': base, 'ltp': base, 'open': base,
            'high': base * 1.01, 'low': base * 0.99, 'volume': 10000,
            'avg_volume': 10000, 'vwap': base, 'rsi': 50, 'macd': 0,
            'macd_signal': 0, 'bb_upper': base * 1.02, 'bb_lower': base * 0.98,
            'bb_middle': base, 'momentum': 0, 'avg_volume': 10000
        }

    # Indicator calculations
    def _calc_rsi(self, closes: List[float], period: int = 14) -> float:
        if len(closes) < period + 1:
            return 50
        gains = []
        losses = []
        for i in range(-period, 0):
            change = closes[i] - closes[i - 1]
            if change > 0:
                gains.append(change)
                losses.append(0)
            else:
                gains.append(0)
                losses.append(abs(change))
        avg_gain = sum(gains) / period
        avg_loss = sum(losses) / period
        if avg_loss == 0:
            return 100
        rs = avg_gain / avg_loss
        return 100 - (100 / (1 + rs))

    def _calc_macd(self, closes: List[float], fast: int = 12, slow: int = 26) -> float:
        if len(closes) < slow:
            return 0
        ema_fast = self._ema(closes, fast)
        ema_slow = self._ema(closes, slow)
        return ema_fast - ema_slow

    def _calc_macd_signal(self, closes: List[float], signal: int = 9) -> float:
        macd_vals = [self._calc_macd(closes[:i]) for i in range(len(closes))]
        return self._ema(macd_vals, signal) if len(macd_vals) >= signal else 0

    def _ema(self, values: List[float], period: int) -> float:
        if len(values) < period:
            return values[-1] if values else 0
        k = 2 / (period + 1)
        ema = values[0]
        for v in values[1:]:
            ema = v * k + ema * (1 - k)
        return ema

    def _calc_bb_upper(self, closes: List[float], period: int = 20, std: float = 2) -> float:
        if len(closes) < period:
            return closes[-1] * 1.02
        recent = closes[-period:]
        mean = sum(recent) / period
        stdev = (sum((x - mean) ** 2 for x in recent) / period) ** 0.5
        return mean + std * stdev

    def _calc_bb_lower(self, closes: List[float], period: int = 20, std: float = 2) -> float:
        if len(closes) < period:
            return closes[-1] * 0.98
        recent = closes[-period:]
        mean = sum(recent) / period
        stdev = (sum((x - mean) ** 2 for x in recent) / period) ** 0.5
        return mean - std * stdev

    def _calc_bb_middle(self, closes: List[float], period: int = 20) -> float:
        if len(closes) < period:
            return closes[-1]
        return sum(closes[-period:]) / period

    def _calc_momentum(self, closes: List[float], period: int = 10) -> float:
        if len(closes) < period:
            return 0
        return ((closes[-1] - closes[-period]) / closes[-period]) * 100

    def _calc_vwap(self, closes: List[float], volumes: List[float]) -> float:
        if len(closes) != len(volumes) or not closes:
            return closes[-1] if closes else 0
        pv = sum(c * v for c, v in zip(closes, volumes))
        total_v = sum(volumes)
        return pv / total_v if total_v > 0 else closes[-1]

    def _calc_vwap(self, closes: List[float], volumes: List[float]) -> float:
        if len(closes) != len(volumes) or not closes:
            return closes[-1] if closes else 0
        pv = sum(c * v for c, v in zip(closes, volumes))
        total_v = sum(volumes)
        return pv / total_v if total_v > 0 else closes[-1]

    def _calculate_rsi(self, symbol: str) -> float:
        # Placeholder - would need history
        return 50

    def _calculate_macd(self, symbol: str) -> float:
        return 0

    def _calculate_macd_signal(self, symbol: str) -> float:
        return 0

    def _calculate_bb_upper(self, symbol: str) -> float:
        return 0

    def _calculate_bb_lower(self, symbol: str) -> float:
        return 0

    def _calculate_bb_middle(self, symbol: str) -> float:
        return 0

    def _calculate_momentum(self, symbol: str) -> float:
        return 0

    def _calculate_vwap(self, symbol: str) -> float:
        return 0

    def update_price(self, symbol: str):
        """Simulate price movement for next tick"""
        if symbol not in self.price_history:
            return

        bars = self.price_history[symbol]
        last_bar = bars[-1]
        price = last_bar['close']

        # Random walk with slight momentum
        momentum = self._calc_momentum([b['close'] for b in self.price_history[symbol][-10:]])
        change = random.uniform(-0.003, 0.003) + momentum * 0.0001
        new_price = max(1, price * (1 + change))

        new_bar = {
            'timestamp': datetime.now(),
            'open': price * random.uniform(0.999, 1.001),
            'high': new_price * random.uniform(1.001, 1.005),
            'low': new_price * random.uniform(0.995, 0.999),
            'close': new_price,
            'volume': random.randint(10000, 100000)
        }

        bars.append(new_bar)
        if len(bars) > 1000:
            bars.pop(0)