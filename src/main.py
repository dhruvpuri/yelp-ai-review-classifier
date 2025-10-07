"""
Main entry point for the Yelp Review AI System.
"""
import sys
import asyncio
import argparse
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from utils.logging_setup import setup_logging, get_logger
from config.settings import config_manager
from database.db_manager import db_manager


async def run_orchestrated_experiment(args):
    """Run orchestrated experiment based on command line arguments."""
    from experiments.experiment_orchestrator import (
        run_orchestrated_experiments, 
        ExperimentType
    )
    
    logger = get_logger(__name__)
    
    try:
        # Parse experiment types
        experiment_types = args.experiment_types.split(',') if args.experiment_types else ["zero_shot"]
        
        # Validate experiment types
        valid_types = [t.value for t in ExperimentType]
        for exp_type in experiment_types:
            if exp_type not in valid_types:
                logger.error(f"Invalid experiment type: {exp_type}. Valid types: {valid_types}")
                return 1
        
        logger.info(f"Running orchestrated experiments: {experiment_types}")
        
        # Run experiments
        result = await run_orchestrated_experiments(
            experiment_name=args.experiment_name,
            experiment_types=experiment_types,
            sample_size=args.sample_size,
            full_sample_size=args.full_sample_size,
            validate_first=args.validate_first,
            run_end_to_end_test=args.run_end_to_end_test,
            generate_reports=args.generate_reports,
            output_directory=args.output_directory
        )
        
        # Log results
        logger.info(f"Orchestration completed with status: {result.status.value}")
        logger.info(f"Total execution time: {result.total_execution_time:.2f}s")
        logger.info(f"Workflow compliance: {result.workflow_compliance}")
        
        # Check for errors
        if result.error_log:
            logger.warning(f"Errors encountered: {len(result.error_log)}")
            for error in result.error_log:
                logger.warning(f"  - {error}")
        
        return 0 if result.status.value in ["completed", "completed_with_errors"] else 1
        
    except Exception as e:
        logger.error(f"Failed to run orchestrated experiment: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return 1


def main():
    """Main application entry point."""
    parser = argparse.ArgumentParser(description="Yelp Review AI System")
    parser.add_argument("--log-level", default="INFO", help="Logging level")
    parser.add_argument("--config-file", help="Path to configuration file")
    parser.add_argument("--validate-setup", action="store_true", help="Validate system setup")
    
    # Orchestration arguments
    parser.add_argument("--run-orchestrated", action="store_true", 
                       help="Run orchestrated experiments")
    parser.add_argument("--experiment-name", default="orchestrated_experiment",
                       help="Name for the orchestrated experiment")
    parser.add_argument("--experiment-types", default="zero_shot",
                       help="Comma-separated list of experiment types (zero_shot,few_shot,chain_of_thought,multi_objective,domain_shift,adversarial,comprehensive)")
    parser.add_argument("--sample-size", type=int, default=20,
                       help="Sample size for experiments")
    parser.add_argument("--full-sample-size", type=int, default=200,
                       help="Full sample size for experiments")
    parser.add_argument("--validate-first", action="store_true", default=True,
                       help="Run validation with small sample first")
    parser.add_argument("--run-end-to-end-test", action="store_true", default=True,
                       help="Run end-to-end test before experiments")
    parser.add_argument("--generate-reports", action="store_true", default=True,
                       help="Generate comprehensive reports")
    parser.add_argument("--output-directory", default="outputs",
                       help="Output directory for results and reports")
    
    args = parser.parse_args()
    
    # Setup logging
    logger = setup_logging(log_level=args.log_level)
    
    try:
        logger.info("Starting Yelp Review AI System")
        
        # Validate configuration
        logger.info("Validating configuration...")
        if not config_manager.api_config.gemini_api_key:
            logger.warning("GEMINI_API_KEY not configured - API calls will fail")
        else:
            logger.info("API configuration loaded successfully")
        
        # Validate database
        logger.info("Validating database...")
        if db_manager.check_table_exists("experiments"):
            logger.info("Database schema validated successfully")
        else:
            logger.error("Database schema validation failed")
            return 1
        
        # Print configuration summary
        logger.info(f"Database path: {config_manager.database_config.db_path}")
        logger.info(f"Default sample size: {config_manager.create_experiment_config().sample_size}")
        logger.info(f"Cache enabled: {config_manager.create_experiment_config().use_cache}")
        
        if args.validate_setup:
            logger.info("Setup validation completed successfully")
            return 0
        
        # Run orchestrated experiments if requested
        if args.run_orchestrated:
            logger.info("Running orchestrated experiments...")
            return asyncio.run(run_orchestrated_experiment(args))
        
        logger.info("System initialized successfully")
        logger.info("Ready for experiment execution")
        logger.info("Use --run-orchestrated to run orchestrated experiments")
        logger.info("Use --help to see all available options")
        
        return 0
        
    except Exception as e:
        logger.error(f"Failed to initialize system: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())