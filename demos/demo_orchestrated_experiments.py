#!/usr/bin/env python3
"""
Demo script for orchestrated experiments.
Demonstrates the complete experiment orchestration workflow with validation.
"""

import asyncio
import sys
import logging
from pathlib import Path

# Add project root to path so we can import src modules
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.experiments.experiment_orchestrator import (
    ExperimentOrchestrator, 
    OrchestrationConfig, 
    ExperimentType,
    run_orchestrated_experiments
)
from src.utils.logging_setup import setup_logging, get_logger


async def demo_minimal_orchestration():
    """
    Demo minimal orchestration with end-to-end test.
    This is the "Quick Win" validation mentioned in the task.
    """
    logger = get_logger(__name__)
    logger.info("=== Demo: Minimal Orchestration with End-to-End Test ===")
    
    try:
        # Create orchestrator
        orchestrator = ExperimentOrchestrator()
        
        # Initialize components
        if not await orchestrator.initialize_components():
            logger.error("Failed to initialize orchestrator components")
            return False
        
        # Create minimal configuration for testing
        config = OrchestrationConfig(
            experiment_name="minimal_orchestration_demo",
            experiment_types=[ExperimentType.ZERO_SHOT],
            base_sample_size=5,  # Very small for quick test
            full_sample_size=10,
            validate_first=True,
            run_end_to_end_test=True,
            generate_reports=True,
            output_directory="outputs/orchestration_demo"
        )
        
        # Validate configuration
        is_valid, errors = orchestrator.validate_experiment_config(config)
        if not is_valid:
            logger.error(f"Configuration validation failed: {errors}")
            return False
        
        logger.info("Configuration validated successfully")
        
        # Run orchestrated experiments
        result = await orchestrator.run_orchestrated_experiments(config)
        
        # Log results
        logger.info(f"Orchestration completed with status: {result.status.value}")
        logger.info(f"Total execution time: {result.total_execution_time:.2f}s")
        logger.info(f"Experiments completed: {result.execution_summary['total_experiments']}")
        logger.info(f"Workflow compliance: {result.workflow_compliance}")
        
        # Check workflow compliance
        compliance_score = sum(result.workflow_compliance.values()) / len(result.workflow_compliance)
        logger.info(f"Workflow compliance score: {compliance_score:.2f}")
        
        if compliance_score >= 0.75:  # At least 75% compliance
            logger.info("✅ Workflow compliance check PASSED")
        else:
            logger.warning("⚠️ Workflow compliance check FAILED")
        
        # Check end-to-end test
        if result.validation_results.get('end_to_end_test', {}).get('overall_success', False):
            logger.info("✅ End-to-end test PASSED")
        else:
            logger.warning("⚠️ End-to-end test FAILED")
        
        return result.status.value == "completed"
        
    except Exception as e:
        logger.error(f"Demo failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False


async def demo_comprehensive_orchestration():
    """
    Demo comprehensive orchestration with multiple experiment types.
    """
    logger = get_logger(__name__)
    logger.info("=== Demo: Comprehensive Orchestration ===")
    
    try:
        # Use convenience function for comprehensive experiments
        result = await run_orchestrated_experiments(
            experiment_name="comprehensive_orchestration_demo",
            experiment_types=["zero_shot", "few_shot", "chain_of_thought"],
            sample_size=15,  # Small but comprehensive
            full_sample_size=50,
            validate_first=True,
            run_end_to_end_test=True,
            generate_reports=True,
            output_directory="outputs/comprehensive_demo"
        )
        
        # Log comprehensive results
        logger.info(f"Comprehensive orchestration completed: {result.status.value}")
        logger.info(f"Total experiments: {len(result.experiment_results)}")
        
        for exp_name, exp_result in result.experiment_results.items():
            if exp_result and hasattr(exp_result, 'evaluation_result'):
                accuracy = exp_result.evaluation_result.metrics.get('accuracy', 0)
                compliance = exp_result.evaluation_result.json_compliance.get('compliance_rate', 0)
                logger.info(f"  {exp_name}: accuracy={accuracy:.3f}, JSON compliance={compliance:.3f}")
        
        return result.status.value in ["completed", "completed_with_errors"]
        
    except Exception as e:
        logger.error(f"Comprehensive demo failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False


async def demo_workflow_validation():
    """
    Demo workflow validation and compliance checking.
    """
    logger = get_logger(__name__)
    logger.info("=== Demo: Workflow Validation ===")
    
    try:
        orchestrator = ExperimentOrchestrator()
        
        if not await orchestrator.initialize_components():
            logger.error("Failed to initialize components")
            return False
        
        # Test configuration validation
        logger.info("Testing configuration validation...")
        
        # Valid configuration
        valid_config = OrchestrationConfig(
            experiment_name="workflow_validation_test",
            experiment_types=[ExperimentType.ZERO_SHOT],
            base_sample_size=5,
            full_sample_size=10
        )
        
        is_valid, errors = orchestrator.validate_experiment_config(valid_config)
        logger.info(f"Valid config test: {'PASSED' if is_valid else 'FAILED'}")
        
        # Invalid configuration
        invalid_config = OrchestrationConfig(
            experiment_name="",  # Empty name
            experiment_types=[],  # No experiment types
            base_sample_size=0,  # Invalid sample size
            full_sample_size=-1  # Invalid sample size
        )
        
        is_valid, errors = orchestrator.validate_experiment_config(invalid_config)
        logger.info(f"Invalid config test: {'PASSED' if not is_valid else 'FAILED'}")
        logger.info(f"Validation errors: {errors}")
        
        # Test workflow compliance checking
        logger.info("Testing workflow compliance checking...")
        compliance = orchestrator._check_workflow_compliance()
        logger.info(f"Current workflow compliance: {compliance}")
        
        return True
        
    except Exception as e:
        logger.error(f"Workflow validation demo failed: {e}")
        return False


async def main():
    """Main demo function."""
    # Setup logging
    logger = setup_logging(log_level="INFO")
    logger.info("Starting Orchestrated Experiments Demo")
    
    success_count = 0
    total_tests = 3
    
    # Run minimal orchestration demo
    logger.info("\n" + "="*60)
    if await demo_minimal_orchestration():
        success_count += 1
        logger.info("✅ Minimal orchestration demo PASSED")
    else:
        logger.error("❌ Minimal orchestration demo FAILED")
    
    # Run workflow validation demo
    logger.info("\n" + "="*60)
    if await demo_workflow_validation():
        success_count += 1
        logger.info("✅ Workflow validation demo PASSED")
    else:
        logger.error("❌ Workflow validation demo FAILED")
    
    # Run comprehensive orchestration demo (optional, more intensive)
    logger.info("\n" + "="*60)
    logger.info("Running comprehensive orchestration demo (this may take longer)...")
    if await demo_comprehensive_orchestration():
        success_count += 1
        logger.info("✅ Comprehensive orchestration demo PASSED")
    else:
        logger.error("❌ Comprehensive orchestration demo FAILED")
    
    # Summary
    logger.info("\n" + "="*60)
    logger.info(f"Demo Summary: {success_count}/{total_tests} tests passed")
    
    if success_count == total_tests:
        logger.info("🎉 All orchestration demos completed successfully!")
        logger.info("The experiment orchestration system is working correctly.")
    else:
        logger.warning(f"⚠️ {total_tests - success_count} demo(s) failed.")
        logger.info("Check the logs above for details on failures.")
    
    return success_count == total_tests


if __name__ == "__main__":
    success = asyncio.run(main())
    sys.exit(0 if success else 1)