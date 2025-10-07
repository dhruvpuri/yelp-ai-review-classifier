#!/usr/bin/env python3
"""
Conservative demo script for zero-shot and few-shot classification experiments.
Uses very conservative rate limiting to avoid API limits.
"""

import asyncio
import logging
import sys
import os
from pathlib import Path

# Add project root to path so we can import src modules
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.api.gemini_client import create_gemini_client, ModelParameters
from src.experiments.experiment_controller import ClassificationExperimentController, run_classification_experiment
from src.security.credential_manager import SecurityManager

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('logs/classification_experiments.log')
    ]
)

logger = logging.getLogger(__name__)


def create_conservative_gemini_client():
    """Create Gemini client with very conservative rate limiting."""
    # Create client with conservative settings
    client = create_gemini_client(
        enable_cache=True,
        temperature=0.7,
        top_p=0.8,
        top_k=40,
        max_output_tokens=1024  # Reduced token limit
    )
    
    # Override rate limiter with very conservative settings
    from src.api.gemini_client import RateLimiter
    client.rate_limiter = RateLimiter(
        requests_per_minute=15,  # Very conservative: 15 requests per minute
        max_retries=5
    )
    
    logger.info("Created conservative Gemini client (15 RPM)")
    return client


def create_few_shot_examples():
    """Create few-shot examples covering all star ratings."""
    return [
        {
            "review": "Amazing food and incredible service! Best restaurant experience ever.",
            "stars": 5,
            "explanation": "Extremely positive review with superlatives."
        },
        {
            "review": "Food was okay, nothing special. Service was average.",
            "stars": 3,
            "explanation": "Neutral review with mixed but average sentiment."
        },
        {
            "review": "Terrible experience. Cold food, rude staff. Never coming back.",
            "stars": 1,
            "explanation": "Very negative review with multiple complaints."
        }
    ]


async def run_minimal_validation():
    """Run minimal validation with just 3 samples."""
    logger.info("=== MINIMAL VALIDATION (3 samples) ===")
    
    try:
        # Create conservative client
        gemini_client = create_conservative_gemini_client()
        
        # Test API connectivity with a simple call
        logger.info("Testing API connectivity...")
        test_response = await gemini_client.generate_response("Test message. Respond with: OK")
        logger.info(f"API test successful: {test_response.raw_response[:50]}...")
        
        # Wait a bit to respect rate limits
        await asyncio.sleep(5)
        
        # Create experiment controller
        controller = ClassificationExperimentController(gemini_client)
        
        # Show cache info
        cache_info = controller.data_manager.loader.get_cache_info()
        logger.info(f"Dataset cache info: {cache_info['total_disk_datasets']} datasets cached, "
                   f"total size: {cache_info['total_cache_size_mb']}")
        
        # Run minimal zero-shot experiment
        logger.info("Running minimal zero-shot experiment...")
        zero_shot_config = controller.create_experiment_config(
            experiment_name="minimal_zero_shot",
            prompt_type="zero_shot",
            sample_size=3,
            batch_size=1,  # Process one at a time
            max_concurrent_requests=1,  # No concurrency
            model_parameters={
                'temperature': 0.7,
                'top_p': 0.8,
                'top_k': 40,
                'max_output_tokens': 1024  # Increased token limit
            }
        )
        
        zero_shot_result = await controller.run_experiment(zero_shot_config)
        controller.log_experiment_summary(zero_shot_result)
        
        # Save results
        zero_shot_file = controller.save_experiment_results(zero_shot_result)
        logger.info(f"Results saved to: {zero_shot_file}")
        
        # Validate results
        logger.info("\n--- Validation Results ---")
        accuracy = zero_shot_result.evaluation_result.metrics['accuracy']
        compliance = zero_shot_result.evaluation_result.json_compliance['compliance_rate']
        
        logger.info(f"Accuracy: {accuracy:.4f}")
        logger.info(f"JSON Compliance: {compliance:.4f}")
        logger.info(f"Cache Hit Rate: {zero_shot_result.cache_stats['hit_rate_percent']:.1f}%")
        
        # Show sample responses
        logger.info("\n--- Sample Responses ---")
        for i, response in enumerate(zero_shot_result.responses):
            logger.info(f"Sample {i+1}:")
            logger.info(f"  Review: {response['review_text'][:80]}...")
            logger.info(f"  Ground truth: {response['ground_truth_stars']} stars")
            logger.info(f"  Predicted: {response['predicted_stars']} stars")
            logger.info(f"  Valid JSON: {response['is_valid_json']}")
            if response['error_message']:
                logger.info(f"  Error: {response['error_message']}")
        
        logger.info("=== MINIMAL VALIDATION COMPLETED ===")
        return zero_shot_result
        
    except Exception as e:
        logger.error(f"Error in minimal validation: {e}")
        raise


async def run_conservative_quick_win():
    """Run Quick Win experiments with conservative rate limiting."""
    logger.info("=== CONSERVATIVE QUICK WIN (10 samples) ===")
    
    try:
        # Create conservative client
        gemini_client = create_conservative_gemini_client()
        controller = ClassificationExperimentController(gemini_client)
        
        # Zero-shot experiment with 10 samples
        logger.info("Running conservative zero-shot experiment...")
        zero_shot_config = controller.create_experiment_config(
            experiment_name="conservative_zero_shot",
            prompt_type="zero_shot",
            sample_size=10,
            batch_size=2,  # Small batches
            max_concurrent_requests=1,  # No concurrency
            model_parameters={
                'temperature': 0.7,
                'top_p': 0.8,
                'top_k': 40,
                'max_output_tokens': 512
            }
        )
        
        zero_shot_result = await controller.run_experiment(zero_shot_config)
        controller.log_experiment_summary(zero_shot_result)
        
        # Wait between experiments to respect rate limits
        logger.info("Waiting 30 seconds before next experiment...")
        await asyncio.sleep(30)
        
        # Few-shot experiment with 10 samples
        logger.info("Running conservative few-shot experiment...")
        few_shot_examples = create_few_shot_examples()
        
        few_shot_config = controller.create_experiment_config(
            experiment_name="conservative_few_shot",
            prompt_type="few_shot",
            sample_size=10,
            batch_size=2,  # Small batches
            max_concurrent_requests=1,  # No concurrency
            few_shot_examples=few_shot_examples,
            model_parameters={
                'temperature': 0.7,
                'top_p': 0.8,
                'top_k': 40,
                'max_output_tokens': 512
            }
        )
        
        few_shot_result = await controller.run_experiment(few_shot_config)
        controller.log_experiment_summary(few_shot_result)
        
        # Save results
        zero_shot_file = controller.save_experiment_results(zero_shot_result)
        few_shot_file = controller.save_experiment_results(few_shot_result)
        
        # Compare results
        logger.info("\n=== CONSERVATIVE COMPARISON ===")
        logger.info(f"Zero-shot accuracy: {zero_shot_result.evaluation_result.metrics['accuracy']:.4f}")
        logger.info(f"Few-shot accuracy: {few_shot_result.evaluation_result.metrics['accuracy']:.4f}")
        logger.info(f"Zero-shot JSON compliance: {zero_shot_result.evaluation_result.json_compliance['compliance_rate']:.4f}")
        logger.info(f"Few-shot JSON compliance: {few_shot_result.evaluation_result.json_compliance['compliance_rate']:.4f}")
        
        logger.info("=== CONSERVATIVE QUICK WIN COMPLETED ===")
        return zero_shot_result, few_shot_result
        
    except Exception as e:
        logger.error(f"Error in conservative quick win: {e}")
        raise


async def main():
    """Main function with conservative approach."""
    logger.info("Starting Conservative Classification Experiments")
    
    # Ensure output directory exists
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    
    try:
        # Step 1: Validate credentials
        security_manager = SecurityManager()
        credentials = security_manager.load_api_credentials()
        logger.info("Credentials loaded successfully")
        
        # Step 2: Run minimal validation (3 samples)
        logger.info("Running minimal validation to test the pipeline...")
        await run_minimal_validation()
        
        print("\nMinimal validation completed successfully!")
        print("The pipeline is working correctly with conservative rate limiting.")
        
        # Step 3: Ask user if they want to continue
        user_input = input("\nRun conservative Quick Win experiments with 10 samples? (y/n): ").strip().lower()
        
        if user_input in ['y', 'yes']:
            await run_conservative_quick_win()
            logger.info("Conservative experiments completed successfully!")
        else:
            logger.info("Skipping Quick Win experiments as requested")
        
        logger.info("Demo completed successfully!")
        
    except Exception as e:
        logger.error(f"Demo failed: {e}")
        if "quota" in str(e).lower() or "rate" in str(e).lower():
            logger.error("This appears to be a rate limiting issue.")
            logger.error("Try running the script again later or with even smaller batch sizes.")
        raise


if __name__ == "__main__":
    asyncio.run(main())