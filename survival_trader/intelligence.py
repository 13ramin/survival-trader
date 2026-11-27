"""Market Intelligence & Research Engine - The Brain"""
import json
import random
import time
import re
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from collections import defaultdict, deque
import logging
import threading
import hashlib

logger = logging.getLogger(__name__)


@dataclass
class MarketInsight:
    """A discovered market insight/pattern"""
    insight_id: str
    pattern_type: str
    symbol: str
    confidence: float
    description: str
    evidence: Dict[str, Any]
    timeframe: str
    discovered_at: datetime
    expires_at: Optional[datetime]
    source: str
    supporting_data: Dict[str, Any]


@dataclass
class TradingStrategy:
    """A synthesized trading strategy"""
    strategy_id: str
    name: str
    description: str
    entry_rules: List[str]
    exit_rules: List[str]
    risk_rules: List[str]
    applicable_conditions: Dict[str, Any]
    confidence: float
    backtest_metrics: Dict[str, float]
    created_at: datetime
    parent_strategies: List[str] = field(default_factory=list)
    generation: int = 0
    performance: Dict[str, float] = field(default_factory=dict)


@dataclass
class MarketRegime:
    """Current market regime classification"""
    regime_type: str
    trend_strength: float
    volatility_level: str
    dominant_sector: Optional[str]
    market_breadth: float
    vix_level: float
    key_levels: Dict[str, float]


class PatternRecognizer:
    """Advanced chart pattern recognition"""

    def __init__(self):
        self.patterns = {
            'bullish': [
                'double_bottom', 'inverse_head_shoulders', 'cup_handle',
                'ascending_triangle', 'bullish_flag', 'bullish_pennant',
                'breakout_consolidation', 'vwap_reclaim', 'gap_up_hold'
            ],
            'bearish': [
                'double_top', 'head_shoulders', 'descending_triangle',
                'bearish_flag', 'bearish_pennant', 'breakdown_consolidation',
                'vwap_reject', 'gap_down_continue'
            ],
            'reversal': [
                'hammer', 'inverted_hammer', 'doji', 'engulfing',
                'morning_star', 'evening_star', 'three_white_soldiers',
                'three_black_crows', 'piercing_line', 'dark_cloud_cover'
            ],
            'continuation': [
                'rising_three_methods', 'falling_three_methods',
                'mat_hold', 'separating_lines'
            ]
        }

    def analyze_candles(self, candles: List[Dict]) -> List[Dict]:
        """Analyze candle patterns"""
        if len(candles) < 20:
            return []

        patterns_found = []
        closes = [c['close'] for c in candles]
        opens = [c['open'] for c in candles]
        highs = [c['high'] for c in candles]
        lows = [c['low'] for c in candles]
        volumes = [c['volume'] for c in candles]

        last = candles[-1]
        prev = candles[-2] if len(candles) > 1 else None

        body = abs(last['close'] - last['open'])
        lower_wick = last['open'] - last['low'] if last['close'] > last['open'] else last['close'] - last['low']
        upper_wick = last['high'] - last['close'] if last['close'] > last['open'] else last['high'] - last['open']

        if lower_wick > 2 * body and upper_wick < body * 0.5:
            patterns_found.append({
                'pattern': 'hammer',
                'type': 'bullish_reversal',
                'confidence': 0.7,
                'candle_index': -1
            })

        if upper_wick > 2 * body and lower_wick < body * 0.5:
            patterns_found.append({
                'pattern': 'inverted_hammer',
                'type': 'bearish_reversal',
                'confidence': 0.7,
                'candle_index': -1
            })

        if prev:
            prev_body = abs(prev['close'] - prev['open'])
            if (last['close'] > last['open'] and prev['close'] < prev['open'] and
                last['open'] < prev['close'] and last['close'] > prev['open']):
                patterns_found.append({
                    'pattern': 'bullish_engulfing',
                    'type': 'bullish_reversal',
                    'confidence': 0.8,
                    'candle_index': -1
                })

            if (last['close'] < last['open'] and prev['close'] > prev['open'] and
                last['open'] > prev['close'] and last['close'] < prev['open']):
                patterns_found.append({
                    'pattern': 'bearish_engulfing',
                    'type': 'bearish_reversal',
                    'confidence': 0.8,
                    'candle_index': -1
                })

        if len(candles) >= 5:
            c1, c2, c3 = candles[-3], candles[-2], candles[-1]
            if (c1['close'] < c1['open'] and
                abs(c2['close'] - c2['open']) < (c2['high'] - c2['low']) * 0.3 and
                c3['close'] > c3['open'] and c3['close'] > (c1['open'] + c1['close']) / 2):
                patterns_found.append({
                    'pattern': 'morning_star',
                    'type': 'bullish_reversal',
                    'confidence': 0.85,
                    'candle_index': -3
                })

            if (c1['close'] > c1['open'] and
                abs(c2['close'] - c2['open']) < (c2['high'] - c2['low']) * 0.3 and
                c3['close'] < c3['open'] and c3['close'] < (c1['open'] + c1['close']) / 2):
                patterns_found.append({
                    'pattern': 'evening_star',
                    'type': 'bearish_reversal',
                    'confidence': 0.85,
                    'candle_index': -3
                })

        if len(candles) >= 20:
            lows = [c['low'] for c in candles[-20:]]
            highs = [c['high'] for c in candles[-20:]]
            closes = [c['close'] for c in candles[-20:]]

            min_idx = lows.index(min(lows))
            max_idx = highs.index(max(highs))

            if min_idx > 5 and min_idx < 15:
                recent_lows = lows[min_idx+1:]
                if recent_lows:
                    second_min = min(recent_lows)
                    if abs(second_min - lows[min_idx]) / lows[min_idx] < 0.02:
                        patterns_found.append({
                            'pattern': 'double_bottom',
                            'type': 'bullish_reversal',
                            'confidence': 0.75,
                            'level': lows[min_idx]
                        })

            if max_idx > 5 and max_idx < 15:
                recent_highs = highs[max_idx+1:]
                if recent_highs:
                    second_max = max(recent_highs)
                    if abs(second_max - highs[max_idx]) / highs[max_idx] < 0.02:
                        patterns_found.append({
                            'pattern': 'double_top',
                            'type': 'bearish_reversal',
                            'confidence': 0.75,
                            'level': highs[max_idx]
                        })

        return patterns_found

    def analyze_structure(self, candles: List[Dict]) -> Dict[str, Any]:
        """Analyze market structure"""
        if len(candles) < 50:
            return {}

        closes = [c['close'] for c in candles]
        highs = [c['high'] for c in candles]
        lows = [c['low'] for c in candles]

        hh = hl = lh = ll = 0
        for i in range(2, len(highs)):
            if highs[i] > highs[i-1] and highs[i-1] > highs[i-2]:
                hh += 1
            if lows[i] > lows[i-1] and lows[i-1] > lows[i-2]:
                hl += 1
            if highs[i] < highs[i-1] and highs[i-1] < highs[i-2]:
                lh += 1
            if lows[i] < lows[i-1] and lows[i-1] < lows[i-2]:
                ll += 1

        total = len(highs) - 2
        trend = 'neutral'
        if hh > lh and hl > ll:
            trend = 'uptrend'
        elif lh > hh and ll > hl:
            trend = 'downtrend'

        recent_lows = lows[-20:]
        recent_highs = highs[-20:]

        support_levels = []
        resistance_levels = []

        for i in range(1, len(recent_lows)-1):
            if recent_lows[i] < recent_lows[i-1] and recent_lows[i] < recent_lows[i+1]:
                touches = sum(1 for l in recent_lows if abs(l - recent_lows[i]) / recent_lows[i] < 0.01)
                if touches >= 2:
                    support_levels.append({'level': recent_lows[i], 'touches': touches})

        for i in range(1, len(recent_highs)-1):
            if recent_highs[i] > recent_highs[i-1] and recent_highs[i] > recent_highs[i+1]:
                touches = sum(1 for h in recent_highs if abs(h - recent_highs[i]) / recent_highs[i] < 0.01)
                if touches >= 2:
                    resistance_levels.append({'level': recent_highs[i], 'touches': touches})

        return {
            'trend': trend,
            'trend_strength': max(hh, hl, lh, ll) / total if total > 0 else 0,
            'support_levels': sorted(support_levels, key=lambda x: x['touches'], reverse=True)[:5],
            'resistance_levels': sorted(resistance_levels, key=lambda x: x['touches'], reverse=True)[:5],
            'current_price': closes[-1],
            'distance_to_support': min([(closes[-1] - s['level']) / closes[-1] for s in support_levels], default=0) if support_levels else 0,
            'distance_to_resistance': min([(r['level'] - closes[-1]) / closes[-1] for r in resistance_levels], default=0) if resistance_levels else 0
        }


class MarketIntelligence:
    """Main intelligence engine - researches, analyzes, generates insights"""

    def __init__(self, config: Dict, market_data_provider):
        self.config = config
        self.market_data = market_data_provider
        self.pattern_recognizer = PatternRecognizer()

        self.insights: Dict[str, MarketInsight] = {}
        self.strategies: Dict[str, TradingStrategy] = {}
        self.market_regime: Optional[MarketRegime] = None
        self.symbol_analysis: Dict[str, Dict] = {}

        self.successful_patterns: Dict[str, int] = defaultdict(int)
        self.failed_patterns: Dict[str, int] = defaultdict(int)
        self.strategy_performance: Dict[str, List[float]] = defaultdict(list)

        self.insight_log: List[Dict] = []
        self.strategy_proposals: List[Dict] = []

        self.research_thread: Optional[threading.Thread] = None
        self.research_active = False
        self.research_interval = 300

    def start_continuous_research(self):
        if self.research_active:
            return
        self.research_active = True
        self.research_thread = threading.Thread(target=self._research_loop, daemon=True)
        self.research_thread.start()
        logger.info("🧠 Market intelligence research started")

    def stop_continuous_research(self):
        self.research_active = False
        if self.research_thread:
            self.research_thread.join(timeout=5)

    def _research_loop(self):
        while self.research_active:
            try:
                self.conduct_research()
            except Exception as e:
                logger.error(f"Research error: {e}")
            time.sleep(self.research_interval)

    def conduct_research(self) -> List[MarketInsight]:
        """Conduct comprehensive market research"""
        logger.info("🔍 Conducting market research...")
        new_insights = []

        self._analyze_market_regime()

        symbols = self._get_tradable_symbols()
        for symbol in symbols:
            try:
                insight = self._analyze_symbol(symbol)
                if insight and insight.confidence >= 0.7:
                    self.insights[insight.insight_id] = insight
            except Exception as e:
                logger.debug(f"Symbol analysis failed for {symbol}: {e}")

        corr_insights = self._analyze_correlations(symbols)
        for i in corr_insights:
            self.insights[i.insight_id] = i

        self._synthesize_strategies(list(self.insights.values()))

        logger.info(f"Research complete: {len(self.insights)} total insights")
        return list(self.insights.values())

    def _analyze_market_regime(self):
        symbols = self._get_tradable_symbols()[:10]
        advancing = declining = unchanged = 0

        for symbol in symbols:
            data = self.market_data.get_live_data(symbol)
            if data:
                change_pct = data.get('change_pct', 0)
                if change_pct > 0.5:
                    advancing += 1
                elif change_pct < -0.5:
                    declining += 1
                else:
                    unchanged += 1

        total = advancing + declining + unchanged
        breadth = advancing / total if total > 0 else 0.5

        if breadth > 0.7:
            regime = 'bull'
        elif breadth < 0.3:
            regime = 'bear'
        else:
            regime = 'sideways'

        self.market_regime = MarketRegime(
            regime_type=regime,
            trend_strength=abs(breadth - 0.5) * 2,
            volatility_level='medium',
            dominant_sector=None,
            market_breadth=breadth,
            vix_level=15.0,
            key_levels={}
        )

        logger.info(f"📊 Market Regime: {regime} (breadth: {breadth:.1%})")

    def _analyze_symbol(self, symbol: str) -> Optional[MarketInsight]:
        data = self.market_data.get_live_data(symbol)
        if not data:
            return None

        candles = self._get_candle_history(symbol, 100)
        if len(candles) < 20:
            return None

        patterns = self.pattern_recognizer.analyze_candles(candles)
        structure = self.pattern_recognizer.analyze_structure(candles)

        close = data.get('close', 0)
        rsi = data.get('rsi', 50)
        macd = data.get('macd', 0)
        macd_signal = data.get('macd_signal', 0)
        volume = data.get('volume', 0)
        avg_volume = data.get('avg_volume', 1)
        vwap = data.get('vwap', close)

        insights = []

        for pattern in patterns:
            if pattern['confidence'] >= 0.7:
                insight = MarketInsight(
                    insight_id=f"{symbol}_{pattern['pattern']}_{int(time.time())}",
                    pattern_type=pattern['type'],
                    symbol=symbol,
                    confidence=pattern['confidence'],
                    description=f"{pattern['pattern'].replace('_', ' ').title()} detected on {symbol}",
                    evidence={
                        'pattern': pattern['pattern'],
                        'rsi': rsi,
                        'macd': macd,
                        'volume_ratio': volume / avg_volume if avg_volume > 0 else 0,
                        'price_vs_vwap': (close - vwap) / vwap * 100 if vwap > 0 else 0,
                        'trend': structure.get('trend', 'neutral'),
                        'support_distance': structure.get('distance_to_support', 0),
                        'resistance_distance': structure.get('distance_to_resistance', 0)
                    },
                    timeframe='5min-1h',
                    discovered_at=datetime.now(),
                    expires_at=datetime.now() + timedelta(hours=4),
                    source='technical',
                    supporting_data={
                        'candle_pattern': pattern['pattern'],
                        'structure': structure
                    }
                )
                insights.append(insight)

        if volume > avg_volume * 3:
            insights.append(MarketInsight(
                insight_id=f"{symbol}_volume_spike_{int(time.time())}",
                pattern_type='volume_anomaly',
                symbol=symbol,
                confidence=0.8,
                description=f"Volume spike: {volume/avg_volume:.1f}x average on {symbol}",
                evidence={'volume_ratio': volume/avg_volume, 'price_change': data.get('change_pct', 0)},
                timeframe='intraday',
                discovered_at=datetime.now(),
                expires_at=datetime.now() + timedelta(hours=2),
                source='volume',
                supporting_data={'volume': volume, 'avg_volume': avg_volume}
            ))

        if rsi < 30 and structure.get('trend') == 'uptrend':
            insights.append(MarketInsight(
                insight_id=f"{symbol}_rsi_oversold_trend_{int(time.time())}",
                pattern_type='mean_reversion',
                symbol=symbol,
                confidence=0.75,
                description=f"RSI oversold ({rsi:.0f}) in uptrend - pullback buy opportunity",
                evidence={'rsi': rsi, 'trend': 'uptrend', 'support_distance': structure.get('distance_to_support', 0)},
                timeframe='intraday',
                discovered_at=datetime.now(),
                expires_at=datetime.now() + timedelta(hours=3),
                source='technical',
                supporting_data={}
            ))

        if rsi > 70 and structure.get('trend') == 'downtrend':
            insights.append(MarketInsight(
                insight_id=f"{symbol}_rsi_overbought_trend_{int(time.time())}",
                pattern_type='mean_reversion',
                symbol=symbol,
                confidence=0.75,
                description=f"RSI overbought ({rsi:.0f}) in downtrend - rally sell opportunity",
                evidence={'rsi': rsi, 'trend': 'downtrend', 'resistance_distance': structure.get('distance_to_resistance', 0)},
                timeframe='intraday',
                discovered_at=datetime.now(),
                expires_at=datetime.now() + timedelta(hours=3),
                source='technical',
                supporting_data={}
            ))

        if macd > macd_signal and macd > 0:
            insights.append(MarketInsight(
                insight_id=f"{symbol}_macd_bullish_{int(time.time())}",
                pattern_type='momentum',
                symbol=symbol,
                confidence=0.7,
                description=f"MACD bullish crossover on {symbol}",
                evidence={'macd': macd, 'macd_signal': macd_signal},
                timeframe='intraday',
                discovered_at=datetime.now(),
                expires_at=datetime.now() + timedelta(hours=4),
                source='technical',
                supporting_data={}
            ))

        if insights:
            best = max(insights, key=lambda x: x.confidence)
            self.symbol_analysis[symbol] = {
                'last_analysis': datetime.now().isoformat(),
                'insights': [i.insight_id for i in insights],
                'best_insight': best.insight_id,
                'structure': structure
            }
            return best

        return None

    def _analyze_correlations(self, symbols: List[str]) -> List[MarketInsight]:
        insights = []

        sector_map = {
            'RELIANCE': 'energy', 'ONGC': 'energy', 'BPCL': 'energy',
            'TCS': 'tech', 'INFY': 'tech', 'WIPRO': 'tech', 'HCLTECH': 'tech',
            'HDFCBANK': 'banking', 'ICICIBANK': 'banking', 'SBIN': 'banking', 'KOTAKBANK': 'banking', 'AXISBANK': 'banking',
            'HINDUNILVR': 'fmcg', 'ITC': 'fmcg', 'NESTLEIND': 'fmcg',
            'MARUTI': 'auto', 'TATAMOTORS': 'auto', 'M&M': 'auto',
            'SUNPHARMA': 'pharma', 'CIPLA': 'pharma', 'DRREDDY': 'pharma'
        }

        sector_changes = defaultdict(list)
        for symbol in symbols:
            data = self.market_data.get_live_data(symbol)
            if data:
                sector = sector_map.get(symbol, 'other')
                change = data.get('change_pct', 0)
                sector_changes[sector].append(change)

        for sector, changes in sector_changes.items():
            if len(changes) >= 3:
                avg_change = sum(changes) / len(changes)
                if abs(avg_change) > 1.5:
                    insights.append(MarketInsight(
                        insight_id=f"sector_{sector}_move_{int(time.time())}",
                        pattern_type='sector_rotation',
                        symbol=f"SECTOR:{sector}",
                        confidence=0.7,
                        description=f"{sector.title()} sector {'rallying' if avg_change > 0 else 'declining'} ({avg_change:.1f}% avg)",
                        evidence={'avg_change': avg_change, 'stocks': len(changes)},
                        timeframe='intraday',
                        discovered_at=datetime.now(),
                        expires_at=datetime.now() + timedelta(hours=3),
                        source='correlation',
                        supporting_data={'sector_changes': dict(sector_changes)}
                    ))

        return insights

    def _synthesize_strategies(self, insights: List[MarketInsight]):
        if len(insights) < 2:
            return

        by_type = defaultdict(list)
        for insight in insights:
            by_type[insight.pattern_type].append(insight)

        for pattern_type, type_insights in by_type.items():
            if len(type_insights) >= 2:
                symbols = [i.symbol for i in type_insights]
                avg_confidence = sum(i.confidence for i in type_insights) / len(type_insights)

                if avg_confidence >= 0.75:
                    strategy = TradingStrategy(
                        strategy_id=f"auto_{pattern_type}_{int(time.time())}",
                        name=f"Auto {pattern_type.replace('_', ' ').title()} Strategy",
                        description=f"Auto-generated from {len(type_insights)} {pattern_type} signals: {', '.join(symbols)}",
                        entry_rules=self._generate_entry_rules(pattern_type, type_insights),
                        exit_rules=self._generate_exit_rules(pattern_type, type_insights),
                        risk_rules=self._generate_risk_rules(pattern_type),
                        applicable_conditions={
                            'pattern_type': pattern_type,
                            'symbols': symbols,
                            'min_confidence': 0.75,
                            'market_regime': self.market_regime.regime_type if self.market_regime else 'any'
                        },
                        confidence=avg_confidence,
                        backtest_metrics={},
                        created_at=datetime.now(),
                        generation=0
                    )

                    self.strategies[strategy.strategy_id] = strategy
                    self._propose_strategy(strategy)

    def _generate_entry_rules(self, pattern_type: str, insights: List[MarketInsight]) -> List[str]:
        rules = []
        for insight in insights:
            if insight.pattern_type == 'bullish_reversal':
                rules.append(f"Enter long on {insight.symbol} when {insight.evidence.get('pattern', 'pattern')} confirmed with volume")
            elif insight.pattern_type == 'mean_reversion':
                rules.append(f"Enter counter-trend on {insight.symbol} at RSI {insight.evidence.get('rsi', 30):.0f} with trend filter")
            elif insight.pattern_type == 'momentum':
                rules.append(f"Enter momentum on {insight.symbol} on MACD crossover")
            elif insight.pattern_type == 'volume_anomaly':
                rules.append(f"Enter on {insight.symbol} volume breakout >{insight.evidence.get('volume_ratio', 3):.1f}x avg")
            elif insight.pattern_type == 'sector_rotation':
                rules.append(f"Enter sector {insight.symbol} momentum play")
        return rules[:5]

    def _generate_exit_rules(self, pattern_type: str, insights: List[MarketInsight]) -> List[str]:
        rules = [
            "Stop loss: 1.5% from entry",
            "Take profit: 3% from entry",
            "Trailing stop: 1% after 1% profit",
            "Time exit: 6 hours max hold"
        ]
        if pattern_type == 'momentum':
            rules.append("Exit on MACD crossover opposite direction")
        elif pattern_type == 'mean_reversion':
            rules.append("Exit at VWAP or previous resistance")
        return rules

    def _generate_risk_rules(self, pattern_type: str) -> List[str]:
        return [
            "Max position size: 20% capital",
            "Max daily loss: 3% capital",
            "Max positions: 3",
            "Risk per trade: 2% capital"
        ]

    def _propose_strategy(self, strategy: TradingStrategy):
        proposal = {
            'strategy_id': strategy.strategy_id,
            'name': strategy.name,
            'description': strategy.description,
            'confidence': strategy.confidence,
            'entry_rules': strategy.entry_rules,
            'exit_rules': strategy.exit_rules,
            'timestamp': datetime.now().isoformat(),
            'status': 'proposed'
        }
        self.strategy_proposals.append(proposal)
        logger.info(f"💡 New strategy proposed: {strategy.name} (confidence: {strategy.confidence:.1%})")

    def _log_insight(self, insight: MarketInsight):
        log_entry = {
            'insight_id': insight.insight_id,
            'symbol': insight.symbol,
            'type': insight.pattern_type,
            'confidence': insight.confidence,
            'description': insight.description,
            'timestamp': insight.discovered_at.isoformat()
        }
        self.insight_log.append(log_entry)

    def get_best_opportunities(self, min_confidence: float = 0.75, max_results: int = 5) -> List[MarketInsight]:
        all_insights = list(self.insights.values())
        active = [i for i in all_insights if i.expires_at and i.expires_at > datetime.now()]
        active.sort(key=lambda x: x.confidence, reverse=True)
        return active[:max_results]

    def get_strategy_proposals(self) -> List[Dict]:
        return [p for p in self.strategy_proposals if p['status'] == 'proposed']

    def approve_strategy(self, strategy_id: str):
        for p in self.strategy_proposals:
            if p['strategy_id'] == strategy_id:
                p['status'] = 'approved'
                logger.info(f"✅ Strategy approved: {strategy_id}")
                return True
        return False

    def get_market_summary(self) -> Dict[str, Any]:
        return {
            'regime': self.market_regime.__dict__ if self.market_regime else None,
            'active_insights': len([i for i in self.insights.values() if i.expires_at and i.expires_at > datetime.now()]),
            'total_strategies': len(self.strategies),
            'pending_proposals': len([p for p in self.strategy_proposals if p['status'] == 'proposed']),
            'top_opportunities': [
                {
                    'symbol': i.symbol,
                    'type': i.pattern_type,
                    'confidence': i.confidence,
                    'description': i.description
                }
                for i in self.get_best_opportunities(0.8, 5)
            ]
        }

    def _get_tradable_symbols(self) -> List[str]:
        allowed = self.config.get('trading.allowed_symbols', [])
        if allowed:
            return allowed
        return [
            'RELIANCE', 'TCS', 'HDFCBANK', 'ICICIBANK', 'INFY',
            'HINDUNILVR', 'ITC', 'SBIN', 'BHARTIARTL', 'KOTAKBANK',
            'LT', 'AXISBANK', 'ASIANPAINT', 'MARUTI', 'SUNPHARMA',
            'TITAN', 'ULTRACEMCO', 'NESTLEIND', 'POWERGRID', 'NTPC'
        ]

    def _get_candle_history(self, symbol: str, count: int) -> List[Dict]:
        return self.market_data.price_history.get(symbol, [])[-count:] if hasattr(self.market_data, 'price_history') else []


class StrategySynthesizer:
    """Advanced strategy synthesis from multiple sources"""

    def __init__(self, intelligence: MarketIntelligence):
        self.intelligence = intelligence
        self.strategy_templates = self._load_templates()

    def _load_templates(self) -> Dict[str, Dict]:
        return {
            'trend_following': {
                'entry': ['price > ema_20', 'ema_20 > ema_50', 'macd > signal', 'volume > avg'],
                'exit': ['price < ema_20', 'trailing_stop_2%', 'time_6h'],
                'risk': ['position_2%', 'stop_1.5%', 'max_3_positions']
            },
            'mean_reversion': {
                'entry': ['rsi < 30', 'price > ema_200', 'bb_lower_touch', 'volume_spike'],
                'exit': ['rsi > 50', 'price > vwap', 'bb_middle_touch', 'time_4h'],
                'risk': ['position_1.5%', 'stop_1%', 'max_2_positions']
            },
            'breakout': {
                'entry': ['price > 20d_high', 'volume > 2x_avg', 'close > open', 'vwap_reclaim'],
                'exit': ['trailing_1.5%', 'volume_dry_up', 'time_5h', 'support_break'],
                'risk': ['position_2.5%', 'stop_2%', 'max_2_positions']
            },
            'gap_play': {
                'entry': ['gap_up > 2%', 'volume > 3x', 'hold_vwap_15min', 'market_positive'],
                'exit': ['fill_gap', 'target_3%', 'trailing_1%', 'time_2h'],
                'risk': ['position_1%', 'stop_1%', 'max_1_position']
            }
        }

    def synthesize_from_insights(self, insights: List[MarketInsight]) -> List[TradingStrategy]:
        strategies = []
        by_type = defaultdict(list)
        for i in insights:
            by_type[i.pattern_type].append(i)

        for pattern_type, type_insights in by_type.items():
            if len(type_insights) >= 1:
                template_map = {
                    'bullish_reversal': 'trend_following',
                    'bearish_reversal': 'trend_following',
                    'mean_reversion': 'mean_reversion',
                    'momentum': 'breakout',
                    'volume_anomaly': 'breakout',
                    'sector_rotation': 'trend_following'
                }

                template_name = template_map.get(pattern_type, 'trend_following')
                template = self.strategy_templates[template_name]

                symbols = list(set(i.symbol for i in type_insights))
                avg_conf = sum(i.confidence for i in type_insights) / len(type_insights)

                strategy = TradingStrategy(
                    strategy_id=f"synth_{template_name}_{pattern_type}_{int(time.time())}",
                    name=f"Synthesized {template_name.replace('_', ' ').title()}",
                    description=f"Synthesized from {len(type_insights)} {pattern_type} insights",
                    entry_rules=template['entry'],
                    exit_rules=template['exit'],
                    risk_rules=template['risk'],
                    applicable_conditions={
                        'pattern_type': pattern_type,
                        'symbols': symbols,
                        'template': template_name
                    },
                    confidence=avg_conf,
                    backtest_metrics={},
                    created_at=datetime.now(),
                    generation=0
                )

                strategies.append(strategy)

        return strategies

    def mutate_strategy(self, strategy: TradingStrategy, mutation_rate: float = 0.2) -> TradingStrategy:
        new_strategy = TradingStrategy(
            strategy_id=f"mut_{strategy.strategy_id}_{int(time.time())}",
            name=f"Mutated {strategy.name}",
            description=f"Mutation of {strategy.strategy_id}",
            entry_rules=self._mutate_rules(strategy.entry_rules, mutation_rate),
            exit_rules=self._mutate_rules(strategy.exit_rules, mutation_rate),
            risk_rules=self._mutate_rules(strategy.risk_rules, mutation_rate),
            applicable_conditions=strategy.applicable_conditions.copy(),
            confidence=strategy.confidence * random.uniform(0.9, 1.1),
            backtest_metrics={},
            created_at=datetime.now(),
            generation=strategy.generation + 1,
            parent_strategies=[strategy.strategy_id]
        )
        return new_strategy

    def _mutate_rules(self, rules: List[str], rate: float) -> List[str]:
        mutated = []
        for rule in rules:
            if random.random() < rate:
                def mutate_numbers(match):
                    num = float(match.group())
                    return str(round(num * random.uniform(0.8, 1.2), 2))
                rule = re.sub(r'\d+\.?\d*', mutate_numbers, rule)
            mutated.append(rule)
        return mutated


class AutonomousTrader:
    """Fully autonomous trading agent with intelligence"""

    def __init__(self, agent_id: str, genome, config: Dict, market_data, intelligence: MarketIntelligence):
        self.agent_id = agent_id
        self.genome = genome
        self.config = config
        self.market_data = market_data
        self.intelligence = intelligence
        self.synthesizer = StrategySynthesizer(intelligence)

        self.capital = genome.capital
        self.initial_capital = genome.capital
        self.positions = {}
        self.trades = []
        self.daily_pnl = 0
        self.daily_trades = 0
        self.active_strategy: Optional[TradingStrategy] = None
        self.strategy_candidates: List[TradingStrategy] = []

        self.confidence_threshold = 0.75
        self.max_positions = config.get('trading.max_positions', 5)
        self.max_daily_trades = config.get('trading.max_daily_trades', 50)
        self.max_daily_loss_pct = config.get('trading.max_daily_loss_pct', 5)

        self.experience_buffer = deque(maxlen=1000)
        self.performance_history = []

        logger.info(f"🤖 Autonomous Trader {agent_id} initialized with ${self.capital:,.0f}")

    def run_autonomous_cycle(self, market_snapshot: Dict[str, Dict]):
        if not self._can_trade():
            return

        opportunities = self.intelligence.get_best_opportunities(0.75, 10)

        for opp in opportunities:
            if self._should_act_on_opportunity(opp):
                self._execute_opportunity(opp, market_snapshot)

        self._manage_positions(market_snapshot)

        if random.random() < 0.1:
            self._synthesize_new_strategy()

        if self.capital < self.initial_capital * 0.8:
            self._activate_recovery_mode()

    def _can_trade(self) -> bool:
        if self.daily_trades >= self.max_daily_trades:
            return False
        if self.daily_pnl <= -self.initial_capital * (self.max_daily_loss_pct / 100):
            return False
        if len(self.positions) >= self.max_positions:
            return False
        return True

    def _should_act_on_opportunity(self, insight: MarketInsight) -> bool:
        if insight.confidence < self.confidence_threshold:
            return False

        if insight.symbol in self.positions:
            return False

        # Map insight pattern_type to ACTUAL genome entry signal names
        pattern_to_signal = {
            'bullish_reversal': ['macd_crossover', 'momentum', 'volume_breakout', 'vwap_reclaim'],
            'bearish_reversal': ['macd_crossover', 'momentum'],  # MACD bearish, momentum negative
            'mean_reversion': ['rsi_oversold', 'bollinger_squeeze', 'vwap_reclaim'],
            'momentum': ['macd_crossover', 'momentum', 'volume_breakout'],
            'volume_anomaly': ['volume_breakout'],
            'sector_rotation': ['momentum', 'volume_breakout'],
            'breakout': ['volume_breakout', 'bollinger_squeeze', 'macd_crossover'],
        }

        signal_names = pattern_to_signal.get(insight.pattern_type, [insight.pattern_type])
        max_weight = 0.0
        for signal_name in signal_names:
            weight = self.genome.get_signal_weight('entry_signals', signal_name)
            max_weight = max(max_weight, weight)

        if max_weight < 0.05:
            return False

        risk_weight = self.genome.get_signal_weight('risk_genes', 'position_sizing')
        if risk_weight < 0.1:
            return False

        return True

    def _execute_opportunity(self, insight: MarketInsight, market_snapshot: Dict):
        symbol = insight.symbol
        data = market_snapshot.get(symbol)
        if not data:
            return

        close = data.get('close', 0)
        if close <= 0:
            return

        sl_pct = self.genome.get_signal_params('risk_genes', 'position_sizing').get('risk_pct', 2)
        stop_price = close * (1 - 1.5 / 100)
        risk_amount = self.capital * (sl_pct / 100)
        risk_per_share = close - stop_price
        qty = int(risk_amount / risk_per_share) if risk_per_share > 0 else 0

        max_val = self.capital * 0.2
        qty = min(qty, int(max_val / close))

        if qty <= 0:
            return

        stop_price = round(close * (1 - 1.5 / 100), 2)
        target_price = round(close * (1 + 3.0 / 100), 2)

        position = Position(
            symbol=symbol,
            quantity=qty,
            entry_price=close,
            entry_time=datetime.now(),
            stop_price=stop_price,
            target_price=target_price,
            trailing_stop=close * 0.99,
            highest_price=close,
            lowest_price=close
        )

        self.positions[symbol] = position
        self.capital -= qty * close
        logger.info(f"🤖 {self.agent_id}: AUTO-BUY {symbol} x{qty} @ ₹{close:.2f} (insight: {insight.pattern_type}, conf: {insight.confidence:.1%})")

    def _manage_positions(self, market_snapshot: Dict):
        for symbol, position in list(self.positions.items()):
            if symbol not in market_snapshot:
                continue

            data = market_snapshot[symbol]
            close = data.get('close', 0)

            position.pnl = (close - position.entry_price) * position.quantity
            position.highest_price = max(position.highest_price, close)
            position.lowest_price = min(position.lowest_price, close)

            trailing_pct = 1.0
            if close > position.entry_price * 1.01:
                position.trailing_stop = max(position.trailing_stop, close * (1 - trailing_pct / 100))

            exit_reason = None
            if close <= position.stop_price:
                exit_reason = 'stop_loss'
            elif close >= position.target_price:
                exit_reason = 'take_profit'
            elif close <= position.trailing_stop:
                exit_reason = 'trailing_stop'

            hold_hours = (datetime.now() - position.entry_time).total_seconds() / 3600
            if hold_hours > 6:
                exit_reason = 'time_exit'

            if exit_reason:
                self._close_position(symbol, exit_reason, close)

    def _close_position(self, symbol: str, reason: str, exit_price: float):
        position = self.positions.pop(symbol)
        pnl = (exit_price - position.entry_price) * position.quantity
        pnl_pct = (pnl / (position.entry_price * position.quantity)) * 100

        self.capital += exit_price * position.quantity
        self.daily_pnl += pnl
        self.daily_trades += 1

        trade = {
            'symbol': symbol,
            'side': 'BUY',
            'quantity': position.quantity,
            'entry_price': position.entry_price,
            'exit_price': exit_price,
            'entry_time': position.entry_time.isoformat(),
            'exit_time': datetime.now().isoformat(),
            'pnl': pnl,
            'pnl_pct': pnl_pct,
            'exit_reason': reason,
            'hold_hours': (datetime.now() - position.entry_time).total_seconds() / 3600
        }

        self.trades.append(trade)

        logger.info(f"🤖 {self.agent_id}: EXIT {symbol} @ ₹{exit_price:.2f} ({reason}) P&L: ₹{pnl:.2f} ({pnl_pct:.2f}%) Capital: ₹{self.capital:,.0f}")

        self._learn_from_trade(trade)

    def _learn_from_trade(self, trade: Dict):
        pattern_key = f"{trade['exit_reason']}_{trade['symbol']}"

        if trade['pnl'] > 0:
            self.intelligence.successful_patterns[pattern_key] += 1
        else:
            self.intelligence.failed_patterns[pattern_key] += 1

        self.genome.calculate_fitness(self.trades, self.capital)

    def _synthesize_new_strategy(self):
        opportunities = self.intelligence.get_best_opportunities(0.7, 5)
        if len(opportunities) >= 2:
            new_strategies = self.synthesizer.synthesize_from_insights(opportunities)
            for strat in new_strategies:
                self.strategy_candidates.append(strat)
                logger.info(f"🤖 {self.agent_id}: Synthesized new strategy: {strat.name}")

    def _activate_recovery_mode(self):
        loss_pct = (self.initial_capital - self.capital) / self.initial_capital * 100
        logger.warning(f"🤖 {self.agent_id}: RECOVERY MODE ACTIVATED - Down {loss_pct:.1f}%")

        self.max_positions = max(1, self.max_positions // 2)

        for pos in self.positions.values():
            pos.stop_price = max(pos.stop_price, pos.entry_price * 0.99)

        self.confidence_threshold = min(0.9, self.confidence_threshold + 0.1)

        logger.info(f"🤖 Recovery plan: Reduced positions, tightened stops, raised confidence threshold")

    def get_status(self) -> Dict[str, Any]:
        return {
            'agent_id': self.agent_id,
            'capital': self.capital,
            'initial_capital': self.initial_capital,
            'pnl': self.capital - self.initial_capital,
            'pnl_pct': (self.capital - self.initial_capital) / self.initial_capital * 100,
            'daily_pnl': self.daily_pnl,
            'daily_trades': self.daily_trades,
            'open_positions': len(self.positions),
            'total_trades': len(self.trades),
            'fitness': self.genome.fitness,
            'active_strategy': self.active_strategy.strategy_id if self.active_strategy else None,
            'strategy_candidates': len(self.strategy_candidates),
            'recovery_mode': self.capital < self.initial_capital * 0.8
        }

    def reset_daily(self):
        self.daily_pnl = 0
        self.daily_trades = 0


@dataclass
class Position:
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