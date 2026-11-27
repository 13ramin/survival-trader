#!/usr/bin/env python3
"""
Survival Trader - Evolutionary Trading Agent System
Agents trade, evolve, and survive. Dead agents die. Survivors reproduce.
"""
import os
import sys
import logging
import argparse
import time
import random
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from survival_trader.config import config
from survival_trader.genome import Genome, create_random_genome
from survival_trader.agent import TradingAgent
from survival_trader.population import PopulationManager
from survival_trader.market_data import MarketDataProvider
from survival_trader.intelligence import MarketIntelligence, AutonomousTrader, PatternRecognizer, StrategySynthesizer


def setup_logging():
    """Configure logging"""
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)

    log_file = log_dir / "survival_trader.log"
    handlers = [
        logging.FileHandler(log_file),
        logging.StreamHandler()
    ]

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=handlers
    )
    return logging.getLogger(__name__)


def check_environment():
    """Verify environment"""
    if config.get('app.mode') == 'live':
        required = ['UPSTOX_API_KEY', 'UPSTOX_API_SECRET', 'UPSTOX_ACCESS_TOKEN']
        missing = [v for v in required if not os.environ.get(v)]
        if missing:
            print(f"❌ Missing environment variables: {missing}")
            return False
    return True


def run_evolution(args):
    """Run the evolutionary trading system"""
    logger = logging.getLogger(__name__)
    logger.info("🧬 Starting Survival Trader Evolution")

    # Initialize components
    market_data = MarketDataProvider(config.config)
    pop_manager = PopulationManager(config.config, market_data)

    # Load existing population or create new
    if args.load:
        pop_manager.load_population(args.load)
    else:
        pop_manager.initialize_population()

    # Run generations
    max_generations = args.generations or config.get('app.max_generations', 1000)
    generation_duration = args.duration or 390  # 6.5 hours (market hours)

    logger.info(f"Running {max_generations} generations, {generation_duration} min each")

    try:
        for gen in range(max_generations):
            logger.info(f"\n{'='*60}")
            logger.info(f"GENERATION {pop_manager.generation + 1}/{max_generations}")
            logger.info(f"{'='*60}")

            stats = pop_manager.run_generation(
                market_data_stream=None,
                duration_minutes=generation_duration
            )

            # Log generation stats
            logger.info(f"Stats: {stats.alive_count}/{stats.population_size} alive, "
                       f"Best: {stats.best_agent_id} (fitness: {stats.best_fitness:.2f}), "
                       f"Avg Capital: ₹{stats.avg_capital:,.0f}")

            # Save progress
            pop_manager.save_best_genome()
            pop_manager.save_population()

            # Check extinction
            if stats.alive_count == 0:
                logger.warning("EXTINCTION! All agents dead.")
                break

    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    except Exception as e:
        logger.error(f"Evolution error: {e}", exc_info=True)

    # Final save
    pop_manager.save_population()
    pop_manager.save_best_genome()
    logger.info("Evolution complete")


def run_intelligent_evolution(args):
    """Run evolution with full market intelligence"""
    logger = logging.getLogger(__name__)
    logger.info("🧠🧬 Starting INTELLIGENT Survival Trader Evolution")

    # Initialize intelligence
    market_data = MarketDataProvider(config.config)
    intelligence = MarketIntelligence(config.config, market_data)
    intelligence.start_continuous_research()

    pop_manager = PopulationManager(config.config, market_data)

    if args.load:
        pop_manager.load_population(args.load)
    else:
        pop_manager.initialize_population()

    max_generations = args.generations or config.get('app.max_generations', 1000)
    generation_duration = args.duration or 390

    logger.info(f"Running {max_generations} intelligent generations, {generation_duration} min each")

    try:
        for gen in range(max_generations):
            logger.info(f"\n{'='*60}")
            logger.info(f"INTELLIGENT GENERATION {pop_manager.generation + 1}/{max_generations}")
            logger.info(f"{'='*60}")

            # Get market intelligence before generation
            market_summary = intelligence.get_market_summary()
            logger.info(f"📊 Market: {market_summary.get('regime', {}).get('regime_type', 'unknown')} "
                       f"| Insights: {market_summary.get('active_insights', 0)} "
                       f"| Opportunities: {len(market_summary.get('top_opportunities', []))}")

            # Show top opportunities
            for opp in market_summary.get('top_opportunities', [])[:3]:
                logger.info(f"  🎯 {opp['symbol']}: {opp['type']} ({opp['confidence']:.1%}) - {opp['description']}")

            # Run generation
            stats = pop_manager.run_generation(
                market_data_stream=None,
                duration_minutes=generation_duration
            )

            # Inject intelligence into agents
            for agent in pop_manager.population:
                if agent.genome.alive and hasattr(agent, 'intelligence'):
                    agent.intelligence = intelligence  # Inject shared intelligence

            logger.info(f"Stats: {stats.alive_count}/{stats.population_size} alive, "
                       f"Best: {stats.best_agent_id} (fitness: {stats.best_fitness:.2f}), "
                       f"Avg Capital: ₹{stats.avg_capital:,.0f}")

            pop_manager.save_best_genome()
            pop_manager.save_population()

            if stats.alive_count == 0:
                logger.warning("EXTINCTION! All agents dead.")
                break

    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    except Exception as e:
        logger.error(f"Evolution error: {e}", exc_info=True)

    intelligence.stop_continuous_research()
    pop_manager.save_population()
    pop_manager.save_best_genome()
    logger.info("Intelligent evolution complete")


def run_autonomous(args):
    """Run fully autonomous trader with intelligence"""
    logger = logging.getLogger(__name__)
    logger.info("🤖 Starting FULLY AUTONOMOUS TRADER")

    # Create Upstox client for live mode
    import sys
    sys.path.insert(0, "/Users/rammanohar/Claud ai/trading_app")
    from execution.upstox_client import UpstoxClient
    upstox_client = UpstoxClient(sandbox=False)

    # Initialize
    market_data = MarketDataProvider(config.config, upstox_client=upstox_client)
    intelligence = MarketIntelligence(config.config, market_data)
    intelligence.start_continuous_research()

    # Create autonomous trader
    genome = create_random_genome(config.config)
    genome.capital = config.get('capital.initial', 100000)

    from survival_trader.intelligence import AutonomousTrader
    from survival_trader.genome import Genome

    if args.genome:
        genome = Genome.load(args.genome)

    genome.capital = config.get('capital.initial', 100000)
    market_data_for_agent = MarketDataProvider(config.config, upstox_client=upstox_client)
    autonomous = AutonomousTrader("AUTO-001", genome, config.config, market_data, intelligence)

    logger.info(f"🤖 Autonomous Trader AUTO-001 started with ₹{genome.capital:,.0f}")

    # Market data provider for autonomous (with live client)
    market_data_provider = MarketDataProvider(config.config, upstox_client=upstox_client)

    duration = args.duration or 390
    start = time.time()
    end_time = start + (duration * 60)

    try:
        cycle = 0
        while time.time() < end_time:
            cycle += 1
            logger.info(f"\n{'='*50}")
            logger.info(f"AUTONOMOUS CYCLE {cycle}")

            # Get market snapshot
            market_snapshot = {}
            for symbol in intelligence._get_tradable_symbols():
                data = market_data.get_live_data(symbol)
                if data:
                    market_snapshot[symbol] = data

            # Run autonomous cycle
            autonomous.run_autonomous_cycle(market_snapshot)

            # Log status
            status = autonomous.get_status()
            logger.info(f"💰 Capital: ₹{status['capital']:,.0f} | P&L: ₹{status['pnl']:,.0f} ({status['pnl_pct']:.2f}%) "
                       f"| Positions: {status['open_positions']} | Trades: {status['total_trades']} "
                       f"| Fitness: {status['fitness']:.2f}")

            # Show intelligence summary
            summary = intelligence.get_market_summary()
            if summary.get('top_opportunities'):
                top_opps = summary.get('top_opportunities', [])[:3]
                opp_str = ', '.join([f'{o["symbol"]}({o["confidence"]:.0%})' for o in top_opps])
                logger.info(f"🎯 Top opps: {opp_str}")

            time.sleep(60)  # 1 minute cycles

    except KeyboardInterrupt:
        logger.info("Autonomous trader stopped by user")
    except Exception as e:
        logger.error(f"Autonomous error: {e}", exc_info=True)
    finally:
        intelligence.stop_continuous_research()
        logger.info("Autonomous trader shutdown complete")


def run_single_agent(args):
    """Run a single agent for testing"""
    logger = logging.getLogger(__name__)

    if args.genome:
        genome = Genome.load(args.genome)
    else:
        genome = create_random_genome(config.config)

    genome.capital = config.get('capital.initial', 100000)

    market_data = MarketDataProvider(config.config)
    agent = TradingAgent(genome, config.config, market_data)

    logger.info(f"Running single agent: {genome.agent_id}")
    logger.info(f"Initial capital: ₹{genome.capital:,.2f}")

    duration = args.duration or 390
    market_data_provider = MarketDataProvider(config.config)

    start = time.time()
    end_time = start + (duration * 60)

    while time.time() < end_time:
        market_data = market_data_provider.get_market_snapshot() if hasattr(market_data_provider, 'get_market_snapshot') else {}
        time.sleep(60)

    state = agent.get_state()
    logger.info(f"Final state: {state}")


def test_genome(args):
    """Test a genome against historical data"""
    logger = logging.getLogger(__name__)

    if not args.genome:
        logger.error("Genome file required for testing")
        return

    genome = Genome.load(args.genome)
    logger.info(f"Testing genome: {genome.agent_id}")
    logger.info(f"Fitness: {genome.fitness}")
    logger.info(f"Trades: {genome.total_trades}")
    logger.info(f"Win Rate: {genome.win_rate:.2%}")
    logger.info(f"Max DD: {genome.max_drawdown:.2f}%")
    logger.info(f"Sharpe: {genome.sharpe_ratio:.2f}")

    print("\nEntry Signals:")
    for g in genome.entry_signals:
        print(f"  {g.name}: weight={g.weight:.3f}, params={g.params}")

    print("\nExit Signals:")
    for g in genome.exit_signals:
        print(f"  {g.name}: weight={g.weight:.3f}, params={g.params}")

    print("\nRisk Genes:")
    for g in genome.risk_genes:
        print(f"  {g.name}: weight={g.weight:.3f}, params={g.params}")


def create_random_agent(args):
    """Create and save a random genome"""
    genome = create_random_genome(config.config)
    genome.capital = config.get('capital.initial', 100000)

    path = args.output or f"random_genome_{genome.agent_id}.json"
    genome.save(path)
    print(f"Created random genome: {path}")
    print(f"Agent ID: {genome.agent_id}")


def test_intelligence(args):
    """Test the intelligence engine"""
    logger = logging.getLogger(__name__)
    logger.info("🧠 Testing Market Intelligence Engine")

    market_data = MarketDataProvider(config.config)
    intelligence = MarketIntelligence(config.config, market_data)

    logger.info("Conducting research...")
    insights = intelligence.conduct_research()

    logger.info(f"Found {len(intelligence.insights)} insights")
    for insight in intelligence.get_best_opportunities(0.7, 5):
        logger.info(f"  🎯 {insight.symbol}: {insight.pattern_type} ({insight.confidence:.1%}) - {insight.description}")

    # Show market summary
    summary = intelligence.get_market_summary()
    logger.info(f"Market Regime: {summary.get('regime', {}).get('regime_type', 'unknown')}")
    logger.info(f"Active Insights: {summary.get('active_insights', 0)}")

    proposals = intelligence.get_strategy_proposals()
    logger.info(f"Strategy Proposals: {len(proposals)}")
    for p in proposals[:3]:
        logger.info(f"  💡 {p['name']} (confidence: {p['confidence']:.1%})")


def create_random_agent(args):
    """Create and save a random genome"""
    genome = create_random_genome(config.config)
    genome.capital = config.get('capital.initial', 100000)

    path = args.output or f"random_genome_{genome.agent_id}.json"
    genome.save(path)
    print(f"Created random genome: {path}")
    print(f"Agent ID: {genome.agent_id}")


def main():
    parser = argparse.ArgumentParser(description="Survival Trader - Evolutionary Trading")
    subparsers = parser.add_subparsers(dest='command', help='Commands')

    # Evolution command
    evolve_parser = subparsers.add_parser('evolve', help='Run basic evolution')
    evolve_parser.add_argument('--generations', type=int, help='Max generations')
    evolve_parser.add_argument('--duration', type=int, help='Minutes per generation')
    evolve_parser.add_argument('--load', help='Load population from file')

    # Intelligent evolution
    smart_parser = subparsers.add_parser('smart-evolve', help='Run intelligent evolution with market research')
    smart_parser.add_argument('--generations', type=int, help='Max generations')
    smart_parser.add_argument('--duration', type=int, help='Minutes per generation')
    smart_parser.add_argument('--load', help='Load population from file')

    # Autonomous trader
    auto_parser = subparsers.add_parser('autonomous', help='Run fully autonomous trader')
    auto_parser.add_argument('--duration', type=int, help='Duration in minutes')
    auto_parser.add_argument('--genome', help='Genome file to load')

    # Single agent
    single_parser = subparsers.add_parser('single', help='Run single agent')
    single_parser.add_argument('--genome', help='Genome file to load')
    single_parser.add_argument('--duration', type=int, help='Duration in minutes')

    # Test genome
    test_parser = subparsers.add_parser('test', help='Test genome')
    test_parser.add_argument('--genome', required=True, help='Genome file to test')

    # Create random genome
    create_parser = subparsers.add_parser('create', help='Create random genome')
    create_parser.add_argument('--output', help='Output file path')

    # Test intelligence
    intel_parser = subparsers.add_parser('test-intel', help='Test intelligence engine')

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return

    logger = setup_logging()

    if not check_environment():
        sys.exit(1)

    if args.command == 'evolve':
        run_evolution(args)
    elif args.command == 'smart-evolve':
        run_intelligent_evolution(args)
    elif args.command == 'autonomous':
        run_autonomous(args)
    elif args.command == 'single':
        run_single_agent(args)
    elif args.command == 'test':
        test_genome(args)
    elif args.command == 'create':
        create_random_agent(args)
    elif args.command == 'test-intel':
        test_intelligence(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()