#!/usr/bin/env python3
"""
Standalone entry point for the Yelp Review AI System.
This script can be run directly without import issues.
"""
import sys
import os
import asyncio
import argparse
from pathlib import Path

# Add project root to Python path so we can import src modules
project_root = str(Path(__file__).parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Basic logging setup
import logging
Path('logs').mkdir(exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('logs/system.log', encoding='utf-8')
    ]
)

def get_logger(name):
    return logging.getLogger(name)

async def run_orchestrated_experiment(args):
    """Run orchestrated experiment based on command line arguments."""
    logger = get_logger(__name__)
    
    try:
        from src.experiments.experiment_orchestrator import (
            run_orchestrated_experiments, 
            ExperimentType
        )
        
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

def validate_system_setup():
    """Validate system setup."""
    logger = get_logger(__name__)
    
    try:
        # Import and validate core components
        from src.config.settings import config_manager
        from src.database.db_manager import db_manager
        
        logger.info("Validating configuration...")
        if not config_manager.api_config.gemini_api_key:
            logger.warning("GEMINI_API_KEY not configured - API calls will fail")
        else:
            logger.info("API configuration loaded successfully")
        
        logger.info("Validating database...")
        if db_manager.check_table_exists("experiments"):
            logger.info("Database schema validated successfully")
        else:
            logger.error("Database schema validation failed")
            return False
        
        # Print configuration summary
        logger.info(f"Database path: {config_manager.database_config.db_path}")
        logger.info(f"Default sample size: {config_manager.create_experiment_config().sample_size}")
        logger.info(f"Cache enabled: {config_manager.create_experiment_config().use_cache}")
        
        logger.info("System validation completed successfully")
        return True
        
    except Exception as e:
        logger.error(f"System validation failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False



def main():
    """Main application entry point."""
    parser = argparse.ArgumentParser(description="Yelp Review AI System")
    parser.add_argument("--log-level", default="INFO", help="Logging level")
    parser.add_argument("--validate-setup", action="store_true", help="Validate system setup")
    
    # Orchestration arguments
    parser.add_argument("--run-orchestrated", action="store_true", 
                       help="Run orchestrated experiments")
    parser.add_argument("--experiment-name", default="orchestrated_experiment",
                       help="Name for the orchestrated experiment")
    parser.add_argument("--experiment-types", default="zero_shot",
                       help="Comma-separated list of experiment types")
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
    
    # Setup logging level
    logging.getLogger().setLevel(getattr(logging, args.log_level.upper()))
    logger = get_logger(__name__)
    
    try:
        logger.info("Starting Yelp Review AI System")
        
        if args.validate_setup:
            success = validate_system_setup()
            return 0 if success else 1
        
        # Run orchestrated experiments if requested
        if args.run_orchestrated:
            logger.info("Running orchestrated experiments...")
            return asyncio.run(run_orchestrated_experiment(args))
        
        logger.info("System initialized successfully")
        logger.info("Ready for experiment execution")
        logger.info("Available commands:")
        logger.info("  --validate-setup: Validate system configuration")
        logger.info("  --run-orchestrated: Run orchestrated experiments")
        logger.info("  --help: Show all available options")
        
        return 0
        
    except Exception as e:
        logger.error(f"Failed to initialize system: {e}")
        return 1

if __name__ == "__main__":
    # Ensure logs directory exists
    Path("logs").mkdir(exist_ok=True)
    sys.exit(main())