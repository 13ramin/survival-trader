"""Genome/DNA representation for trading agents"""
import json
import random
import copy
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict, field
from datetime import datetime
import uuid


@dataclass
class Gene:
    """A single gene with name, weight, and parameters"""
    name: str
    weight: float
    params: Dict[str, Any]

    def mutate(self, mutation_rate: float = 0.1, param_ranges: Optional[Dict] = None):
        """Mutate this gene"""
        if random.random() < mutation_rate:
            self.weight = max(0.01, min(1.0, self.weight + random.uniform(-0.1, 0.1)))

        if random.random() < mutation_rate and self.params:
            for key, value in self.params.items():
                if isinstance(value, (int, float)):
                    if param_ranges and key in param_ranges:
                        min_val, max_val = param_ranges[key]
                        self.params[key] = max(min_val, min(max_val, value + random.uniform(-0.2 * value, 0.2 * value)))
                    else:
                        self.params[key] = max(0.01, value + random.uniform(-0.2 * value, 0.2 * value))

    def crossover(self, other: 'Gene') -> 'Gene':
        """Create offspring gene from two parents"""
        child = Gene(
            name=self.name,
            weight=(self.weight + other.weight) / 2 + random.uniform(-0.05, 0.05),
            params={}
        )
        child.weight = max(0.01, min(1.0, child.weight))

        for key in self.params:
            if key in other.params:
                v1, v2 = self.params[key], other.params[key]
                if isinstance(v1, (int, float)) and isinstance(v2, (int, float)):
                    child.params[key] = (v1 + v2) / 2
                else:
                    child.params[key] = v1
            else:
                child.params[key] = self.params[key]

        return child


@dataclass
class Genome:
    """Complete genome for a trading agent"""
    agent_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    generation: int = 0
    birth_time: str = field(default_factory=lambda: datetime.now().isoformat())

    entry_signals: List[Gene] = field(default_factory=list)
    exit_signals: List[Gene] = field(default_factory=list)
    risk_genes: List[Gene] = field(default_factory=list)

    fitness: float = 0.0
    total_pnl: float = 0.0
    total_trades: int = 0
    win_rate: float = 0.0
    max_drawdown: float = 0.0
    sharpe_ratio: float = 0.0
    last_evaluation: Optional[str] = None

    alive: bool = True
    capital: float = 100000.0
    peak_capital: float = 100000.0

    def __post_init__(self):
        self.normalize_weights()

    def normalize_weights(self):
        for signals in [self.entry_signals, self.exit_signals, self.risk_genes]:
            total = sum(g.weight for g in signals)
            if total > 0:
                for g in signals:
                    g.weight = g.weight / total

    def get_signal_weight(self, category: str, name: str) -> float:
        signals = getattr(self, category, [])
        for g in signals:
            if g.name == name:
                return g.weight
        return 0.0

    def get_signal_params(self, category: str, name: str) -> Dict:
        signals = getattr(self, category, [])
        for g in signals:
            if g.name == name:
                return g.params
        return {}

    def mutate(self, mutation_rate: float = 0.1):
        param_ranges = {
            'period': (5, 50), 'threshold': (20, 80), 'fast': (5, 20),
            'slow': (20, 50), 'signal': (5, 20), 'std': (1.5, 3),
            'multiplier': (1.5, 3), 'lookback': (3, 20), 'pct': (0.5, 5),
            'max_hours': (2, 24), 'risk_pct': (0.5, 5), 'max': (1, 5),
            'max_pct': (1, 10), 'max_corr': (0.5, 0.9)
        }

        for gene in self.entry_signals + self.exit_signals + self.risk_genes:
            gene.mutate(mutation_rate, param_ranges)

        self.normalize_weights()

    def crossover(self, other: 'Genome') -> 'Genome':
        child = Genome()
        child.generation = max(self.generation, other.generation) + 1

        for category in ['entry_signals', 'exit_signals', 'risk_genes']:
            self_genes = getattr(self, category)
            other_genes = getattr(other, category)
            child_genes = []

            for g1, g2 in zip(self_genes, other_genes):
                child_genes.append(g1.crossover(g2))

            setattr(child, category, child_genes)

        child.normalize_weights()
        child.capital = (self.capital + other.capital) / 2
        child.peak_capital = child.capital

        return child

    def calculate_fitness(self, trades: List[Dict], current_capital: float):
        if not trades or len(trades) < 5:
            self.fitness = 0
            return

        pnls = [t.get('pnl', 0) for t in trades]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p < 0]

        self.total_trades = len(trades)
        self.total_pnl = sum(pnls)
        self.win_rate = len(wins) / len(pnls) if pnls else 0

        avg_win = sum(wins) / len(wins) if wins else 0
        avg_loss = abs(sum(losses) / len(losses)) if losses else 1

        profit_factor = avg_win / avg_loss if avg_loss > 0 else 0

        equity_curve = [100000]
        for pnl in pnls:
            equity_curve.append(equity_curve[-1] + pnl)
        peak = equity_curve[0]
        max_dd = 0
        for v in equity_curve:
            if v > peak:
                peak = v
            dd = (peak - v) / peak * 100
            max_dd = max(max_dd, dd)
        self.max_drawdown = max_dd

        returns = [p / 100000 for p in pnls]
        avg_return = sum(returns) / len(returns) if returns else 0
        std_return = (sum((r - avg_return) ** 2 for r in returns) / len(returns)) ** 0.5 if returns else 1
        self.sharpe_ratio = avg_return / std_return if std_return > 0 else 0

        fitness = (
            profit_factor * 2.0 +
            self.win_rate * 1.5 +
            (100 - self.max_drawdown) * 0.5 +
            self.sharpe_ratio * 1.0
        )

        if self.total_trades < 20:
            fitness *= 0.5

        if self.max_drawdown > 20:
            fitness *= 0.3

        self.fitness = max(0, fitness)
        self.last_evaluation = datetime.now().isoformat()

    def is_alive(self, min_capital: float = 50000) -> bool:
        return self.capital >= min_capital and self.alive

    def kill(self, reason: str = "Bankrupt"):
        self.alive = False
        self.fitness = 0

    def to_dict(self) -> Dict:
        return {
            'agent_id': self.agent_id,
            'generation': self.generation,
            'birth_time': self.birth_time,
            'fitness': self.fitness,
            'total_pnl': self.total_pnl,
            'total_trades': self.total_trades,
            'win_rate': self.win_rate,
            'max_drawdown': self.max_drawdown,
            'sharpe_ratio': self.sharpe_ratio,
            'alive': self.alive,
            'capital': self.capital,
            'peak_capital': self.peak_capital,
            'entry_signals': [{'name': g.name, 'weight': g.weight, 'params': g.params} for g in self.entry_signals],
            'exit_signals': [{'name': g.name, 'weight': g.weight, 'params': g.params} for g in self.exit_signals],
            'risk_genes': [{'name': g.name, 'weight': g.weight, 'params': g.params} for g in self.risk_genes]
        }

    @classmethod
    def from_dict(cls, data: Dict) -> 'Genome':
        genome = cls()
        genome.agent_id = data.get('agent_id', str(uuid.uuid4())[:8])
        genome.generation = data.get('generation', 0)
        genome.birth_time = data.get('birth_time', datetime.now().isoformat())
        genome.fitness = data.get('fitness', 0)
        genome.total_pnl = data.get('total_pnl', 0)
        genome.total_trades = data.get('total_trades', 0)
        genome.win_rate = data.get('win_rate', 0)
        genome.max_drawdown = data.get('max_drawdown', 0)
        genome.sharpe_ratio = data.get('sharpe_ratio', 0)
        genome.alive = data.get('alive', True)
        genome.capital = data.get('capital', 100000)
        genome.peak_capital = data.get('peak_capital', 100000)

        for cat in ['entry_signals', 'exit_signals', 'risk_genes']:
            genes = []
            for g in data.get(cat, []):
                genes.append(Gene(g['name'], g['weight'], g['params']))
            setattr(genome, cat, genes)

        genome.normalize_weights()
        return genome

    def save(self, path: str):
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> 'Genome':
        with open(path, 'r') as f:
            data = json.load(f)
        return cls.from_dict(data)


def create_random_genome(config: Dict) -> Genome:
    """Create a new random genome from config"""
    genome = Genome()

    param_ranges = {
        'period': (5, 50), 'threshold': (20, 80), 'fast': (5, 20),
        'slow': (20, 50), 'signal': (5, 20), 'std': (1, 3),
        'multiplier': (1, 3), 'lookback': (3, 20), 'pct': (1, 5),
        'max_hours': (2, 24), 'risk_pct': (1, 5), 'max': (1, 5),
        'max_pct': (1, 10), 'max_corr': (5, 9)
    }

    for sig_config in config.get('genome', {}).get('entry_signals', []):
        params = {}
        for key, default in sig_config.get('params', {}).items():
            if key in param_ranges:
                min_v, max_v = param_ranges[key]
                if isinstance(default, int):
                    params[key] = random.randint(min_v, max_v)
                else:
                    params[key] = round(random.uniform(min_v, max_v), 2)
            else:
                params[key] = default

        genome.entry_signals.append(Gene(
            name=sig_config['name'],
            weight=sig_config['weight'] + random.uniform(-0.05, 0.05),
            params=params
        ))

    for sig_config in config.get('genome', {}).get('exit_signals', []):
        params = {}
        for key, default in sig_config.get('params', {}).items():
            if key in param_ranges:
                min_v, max_v = param_ranges[key]
                if isinstance(default, int):
                    params[key] = random.randint(min_v, max_v)
                else:
                    params[key] = round(random.uniform(min_v, max_v), 2)
            else:
                params[key] = default

        genome.exit_signals.append(Gene(
            name=sig_config['name'],
            weight=sig_config['weight'] + random.uniform(-0.05, 0.05),
            params=params
        ))

    for sig_config in config.get('genome', {}).get('risk_genes', []):
        params = {}
        for key, default in sig_config.get('params', {}).items():
            if key in param_ranges:
                min_v, max_v = param_ranges[key]
                if isinstance(default, int):
                    params[key] = random.randint(min_v, max_v)
                else:
                    params[key] = round(random.uniform(min_v, max_v), 2)
            else:
                params[key] = default

        genome.risk_genes.append(Gene(
            name=sig_config['name'],
            weight=sig_config['weight'] + random.uniform(-0.05, 0.05),
            params=params
        ))

    genome.normalize_weights()
    return genome