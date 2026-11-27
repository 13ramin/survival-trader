"""Population Manager - Handles evolution, selection, and lifecycle"""
import json
import random
import time
import os
import copy
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import logging

from survival_trader.genome import Genome, create_random_genome
from survival_trader.agent import TradingAgent
from survival_trader.config import config

logger = logging.getLogger(__name__)


@dataclass
class GenerationStats:
    """Statistics for a generation"""
    generation: int
    population_size: int
    alive_count: int
    dead_count: int
    avg_fitness: float
    best_fitness: float
    best_agent_id: str
    avg_capital: float
    total_pnl: float
    timestamp: str


class PopulationManager:
    """Manages population of trading agents through evolution"""

    def __init__(self, config: Dict, market_data_provider):
        self.config = config
        self.market_data = market_data_provider
        self.population: List[TradingAgent] = []
        self.generation = 0
        self.gene_pool: List[Genome] = []  # Shared profit pool
        self.generation_stats: List[GenerationStats] = []
        self.population_size = config.get('app.population_size', 20)
        self.elite_size = config.get('evolution.elite_size', 2)
        self.mutation_rate = config.get('evolution.mutation_rate', 0.1)
        self.crossover_rate = config.get('evolution.crossover_rate', 0.7)
        self.tournament_size = config.get('evolution.tournament_size', 3)
        self.min_survival_capital = config.get('capital.min_survival', 50000)
        self.profit_share = config.get('capital.profit_share', 0.2)

        # Paths
        self.save_dir = Path("survival_trader/saved_populations")
        self.save_dir.mkdir(parents=True, exist_ok=True)

    def initialize_population(self):
        """Create initial random population"""
        logger.info(f"Initializing population of {self.population_size} agents...")

        for i in range(self.population_size):
            genome = create_random_genome(self.config)
            genome.capital = self.config.get('capital.initial', 100000)
            genome.peak_capital = genome.capital

            agent = TradingAgent(genome, self.config, self.market_data)
            self.population.append(agent)

        logger.info(f"Population initialized: {len(self.population)} agents")

    def run_generation(self, market_data_stream, duration_minutes: int = 390) -> GenerationStats:
        """Run one generation of trading"""
        logger.info(f"=== Generation {self.generation} Started ===")

        # Reset daily state for all agents
        for agent in self.population:
            if agent.genome.alive:
                agent.reset_daily()

        start_time = time.time()
        end_time = start_time + (duration_minutes * 60)

        # Main trading loop
        while time.time() < end_time:
            # Get current market data for all symbols
            market_data = self._get_market_snapshot()

            # Each agent processes market data
            for agent in self.population:
                if agent.is_active and agent.genome.alive:
                    try:
                        agent.update_positions(market_data)

                        # Try new entries
                        if agent.can_trade():
                            for symbol in self._get_tradable_symbols():
                                if symbol not in agent.positions:
                                    agent.try_enter_position(symbol, market_data.get(symbol, {}))
                    except Exception as e:
                        logger.error(f"Agent {agent.genome.agent_id} error: {e}")

            # Check for dead agents
            self._check_deaths()

            # Log progress every 30 minutes
            elapsed = (time.time() - start_time) / 60
            if int(elapsed) % 30 == 0 and int(elapsed) > 0:
                self._log_progress(elapsed)

            time.sleep(60)  # Update every minute

        # Square off all positions at end of day
        self._square_off_all()

        # Evaluate fitness
        self._evaluate_generation()

        # Selection and reproduction
        self._evolve_population()

        # Collect stats
        stats = self._collect_stats()
        self.generation_stats.append(stats)

        self.generation += 1
        logger.info(f"=== Generation {self.generation - 1} Complete ===")
        return stats

    def _get_market_snapshot(self) -> Dict[str, Dict]:
        """Get current market data for all tradable symbols"""
        symbols = self._get_tradable_symbols()
        snapshot = {}

        for symbol in symbols:
            try:
                data = self.market_data.get_live_data(symbol)
                if data:
                    snapshot[symbol] = data
            except Exception as e:
                logger.debug(f"Failed to get data for {symbol}: {e}")

        return snapshot

    def _get_tradable_symbols(self) -> List[str]:
        """Get list of tradable symbols from config or universe"""
        allowed = self.config.get('trading.allowed_symbols', [])
        if allowed:
            return allowed

        # Default: liquid NSE stocks
        return [
            'RELIANCE', 'TCS', 'HDFCBANK', 'ICICIBANK', 'INFY',
            'HINDUNILVR', 'ITC', 'SBIN', 'BHARTIARTL', 'KOTAKBANK',
            'LT', 'AXISBANK', 'ASIANPAINT', 'MARUTI', 'SUNPHARMA',
            'TITAN', 'ULTRACEMCO', 'NESTLEIND', 'POWERGRID', 'NTPC'
        ]

    def _check_deaths(self):
        """Check for agents that should die"""
        for agent in self.population:
            if agent.genome.alive and not agent.genome.is_alive(self.min_survival_capital):
                agent.die("Capital below survival threshold")

    def _log_progress(self, elapsed_minutes: float):
        """Log generation progress"""
        alive = sum(1 for a in self.population if a.genome.alive)
        total_pnl = sum(a.genome.total_pnl for a in self.population)
        avg_capital = sum(a.capital for a in self.population) / len(self.population)

        logger.info(f"  {elapsed_minutes:.0f}min: {alive}/{len(self.population)} alive, "
                   f"Avg Capital: ₹{avg_capital:,.0f}, Total P&L: ₹{sum(a.genome.total_pnl for a in self.population):,.0f}")

    def _square_off_all(self):
        """Square off all positions for all agents"""
        market_data = self._get_market_snapshot()
        for agent in self.population:
            if agent.is_active:
                agent.square_off_all(market_data)

    def _evaluate_generation(self):
        """Evaluate fitness for all agents"""
        for agent in self.population:
            if agent.genome.alive:
                fitness = agent.get_fitness()
                agent.genome.capital = agent.capital

    def _evolve_population(self):
        """Evolve population through selection and reproduction"""
        # Separate alive and dead
        alive_agents = [a for a in self.population if a.genome.alive]
        dead_agents = [a for a in self.population if not a.genome.alive]

        if not alive_agents:
            logger.warning("All agents dead! Restarting with new random population.")
            self._restart_population()
            return

        # Sort by fitness
        alive_agents.sort(key=lambda a: a.genome.fitness, reverse=True)

        # Elites survive unchanged
        elites = alive_agents[:self.elite_size]
        logger.info(f"Elites: {[a.genome.agent_id for a in elites]}")

        # Collect profit share from elites
        for elite in elites:
            profit = max(0, elite.capital - self.config.get('capital.initial', 100000))
            share = profit * self.profit_share
            if share > 0:
                self.gene_pool.append(elite.genome)

        # Tournament selection for parents
        new_population = []

        # Keep elites
        for elite in elites:
            elite.reset_daily()
            new_population.append(elite)

        # Generate offspring
        while len(new_population) < self.population_size:
            parent1 = self._tournament_selection(alive_agents)
            parent2 = self._tournament_selection(alive_agents)

            if random.random() < self.crossover_rate:
                child_genome = parent1.genome.crossover(parent2.genome)
            else:
                child_genome = copy.deepcopy(parent1.genome)

            # Mutate
            child_genome.mutate(self.mutation_rate)

            # Create new agent
            child_genome.capital = self.config.get('capital.initial', 100000)
            child_genome.peak_capital = child_genome.capital
            child_genome.generation = self.generation + 1

            child_agent = TradingAgent(child_genome, self.config, self.market_data)
            new_population.append(child_agent)

        self.population = new_population[:self.population_size]
        logger.info(f"Evolved to generation {self.generation + 1}: {len(self.population)} agents")

    def _tournament_selection(self, agents: List) -> TradingAgent:
        """Tournament selection for parent"""
        tournament = random.sample(agents, min(self.config.get('evolution.tournament_size', 3), len(agents)))
        return max(tournament, key=lambda a: a.genome.fitness)

    def _restart_population(self):
        """Restart with fresh random population"""
        logger.warning("Total extinction! Restarting population...")
        self.population = []
        self.initialize_population()
        self.generation = 0

    def _collect_stats(self) -> GenerationStats:
        """Collect generation statistics"""
        alive = [a for a in self.population if a.genome.alive]
        dead = [a for a in self.population if not a.genome.alive]

        if alive:
            avg_fitness = sum(a.genome.fitness for a in alive) / len(alive)
            best = max(alive, key=lambda a: a.genome.fitness)
            best_fitness = best.genome.fitness
            best_agent_id = best.genome.agent_id
            avg_capital = sum(a.capital for a in alive) / len(alive)
        else:
            avg_fitness = 0
            best_fitness = 0
            best_agent_id = "none"
            avg_capital = 0

        total_pnl = sum(a.genome.total_pnl for a in self.population)

        return GenerationStats(
            generation=self.generation,
            population_size=len(self.population),
            alive_count=len(alive),
            dead_count=len(dead),
            avg_fitness=avg_fitness,
            best_fitness=best_fitness,
            best_agent_id=best_agent_id,
            avg_capital=avg_capital,
            total_pnl=total_pnl,
            timestamp=datetime.now().isoformat()
        )

    def save_best_genome(self, path: Optional[str] = None):
        """Save the best genome"""
        alive = [a for a in self.population if a.genome.alive]
        if not alive:
            return

        best = max(alive, key=lambda a: a.genome.fitness)
        if path is None:
            path = self.save_dir / f"best_genome_gen{self.generation}_{best.genome.agent_id}.json"

        best.genome.save(str(path))
        logger.info(f"Best genome saved: {path}")

    def save_population(self):
        """Save entire population state"""
        path = self.save_dir / f"population_gen{self.generation}.json"
        data = {
            'generation': self.generation,
            'population': [a.genome.to_dict() for a in self.population],
            'stats': [s.__dict__ for s in self.generation_stats]
        }
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
        logger.info(f"Population saved: {path}")

    def load_population(self, path: str):
        """Load population from file"""
        with open(path, 'r') as f:
            data = json.load(f)

        self.generation = data['generation']
        self.population = []

        for genome_data in data['population']:
            genome = Genome.from_dict(genome_data)
            agent = TradingAgent(genome, self.config, self.market_data)
            self.population.append(agent)

        self.generation_stats = [GenerationStats(**s) for s in data.get('stats', [])]
        logger.info(f"Population loaded from {path}: {len(self.population)} agents")