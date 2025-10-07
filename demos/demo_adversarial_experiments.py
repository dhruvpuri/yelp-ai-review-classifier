#!/usr/bin/env python3
"""
Demo script for adversarial example generation.

This script demonstrates the adversarial generator functionality
and shows examples of successful adversarial attacks.
"""

import sys
import os
import logging
import json
from pathlib import Path

# Add project root to path so we can import src modules
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.data.data_manager import DataManager
from src.database.db_manager import DatabaseManager

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def demo_adversarial_generation():
    """Demonstrate adversarial example generation with real data."""
    logger.info("=== Adversarial Example Generation Demo ===")
    
    # Initialize data manager
    data_manager = DataManager(default_sample_size=20, random_seed=42)
    
    # Load sample data
    logger.info("Loading sample dataset...")
    dataset, metadata = data_manager.create_tiny_test_sample(size=20)
    
    logger.info(f"Loaded {len(dataset)} samples from {metadata['dataset_name']}")
    logger.info(f"Sample distribution: {metadata['sample_statistics']['class_distribution']}")
    
    # Generate adversarial examples (Quick Win: 5-10 per type)
    logger.info("\nGenerating adversarial examples...")
    adversarial_examples = data_manager.generate_adversarial_examples(
        dataset=dataset,
        examples_per_type=8,  # 8 examples per type
        perturbation_types=['typos', 'sarcasm', 'negations']
    )
    
    logger.info(f"Generated {len(adversarial_examples)} total adversarial examples")
    
    # Group and display examples by type
    type_groups = {}
    for example in adversarial_examples:
        ptype = example.perturbation_type
        if ptype not in type_groups:
            type_groups[ptype] = []
        type_groups[ptype].append(example)
    
    # Show examples for each perturbation type
    for ptype, examples in type_groups.items():
        logger.info(f"\n{'='*60}")
        logger.info(f"{ptype.upper()} EXAMPLES ({len(examples)} total)")
        logger.info(f"{'='*60}")
        
        for i, example in enumerate(examples[:3]):  # Show first 3 examples
            logger.info(f"\nExample {i+1}:")
            logger.info(f"Original ({example.original_stars} stars):")
            logger.info(f"  {example.original_text[:200]}{'...' if len(example.original_text) > 200 else ''}")
            logger.info(f"Perturbed:")
            logger.info(f"  {example.perturbed_text[:200]}{'...' if len(example.perturbed_text) > 200 else ''}")
            logger.info(f"Expected Effect: {example.expected_effect}")
            
            if ptype == 'typos':
                typos = example.perturbation_details['typos_applied']
                logger.info(f"Typos Applied: {len(typos)} typos")
                for typo in typos[:2]:  # Show first 2 typos
                    logger.info(f"  - {typo['type']}: '{typo['original']}' → '{typo['modified']}'")
            
            elif ptype == 'sarcasm':
                strategy = example.perturbation_details.get('sarcasm_strategy', 'unknown')
                logger.info(f"Sarcasm Strategy: {strategy}")
            
            elif ptype == 'negations':
                negations = example.perturbation_details['negations_applied']
                logger.info(f"Negations Applied: {len(negations)}")
                for neg in negations:
                    logger.info(f"  - '{neg['original']}' → '{neg['negated']}'")
    
    # Export examples
    output_path = "outputs/adversarial_demo_examples.json"
    os.makedirs("outputs", exist_ok=True)
    data_manager.export_adversarial_examples(adversarial_examples, output_path)
    logger.info(f"\nExported all examples to: {output_path}")
    
    return adversarial_examples


def simulate_adversarial_effectiveness():
    """Simulate measuring adversarial effectiveness."""
    logger.info("\n=== Simulating Adversarial Effectiveness Measurement ===")
    
    data_manager = DataManager(random_seed=42)
    
    # Load examples from previous demo
    if os.path.exists("outputs/adversarial_demo_examples.json"):
        with open("outputs/adversarial_demo_examples.json", 'r') as f:
            exported_examples = json.load(f)
        
        logger.info(f"Loaded {len(exported_examples)} adversarial examples")
        
        # Simulate predictions (in real scenario, these would come from model)
        original_predictions = []
        adversarial_predictions = []
        
        for example in exported_examples:
            original_stars = example['original_stars']
            original_predictions.append(original_stars)  # Assume model predicts correctly on original
            
            # Simulate adversarial prediction based on perturbation type
            if example['perturbation_type'] == 'typos':
                # Typos might cause slight accuracy drop
                adversarial_predictions.append(max(1, min(5, original_stars + (-1 if original_stars > 3 else 1))))
            elif example['perturbation_type'] == 'sarcasm':
                # Sarcasm should flip sentiment more dramatically
                if original_stars >= 4:
                    adversarial_predictions.append(2)  # Positive → Negative
                elif original_stars <= 2:
                    adversarial_predictions.append(4)  # Negative → Positive
                else:
                    adversarial_predictions.append(original_stars)  # Neutral stays neutral
            elif example['perturbation_type'] == 'negations':
                # Negations should flip sentiment
                if original_stars >= 4:
                    adversarial_predictions.append(2)  # Positive → Negative
                elif original_stars <= 2:
                    adversarial_predictions.append(4)  # Negative → Positive
                else:
                    adversarial_predictions.append(3)  # Neutral
        
        # Convert back to AdversarialExample objects for measurement
        from src.data.adversarial_generator import AdversarialExample
        adversarial_examples = []
        for example_data in exported_examples:
            adversarial_examples.append(AdversarialExample(
                original_text=example_data['original_text'],
                perturbed_text=example_data['perturbed_text'],
                original_stars=example_data['original_stars'],
                perturbation_type=example_data['perturbation_type'],
                perturbation_details=example_data['perturbation_details'],
                expected_effect=example_data['expected_effect']
            ))
        
        # Measure effectiveness
        effectiveness = data_manager.measure_adversarial_effectiveness(
            adversarial_examples=adversarial_examples,
            original_predictions=original_predictions,
            adversarial_predictions=adversarial_predictions
        )
        
        # Display results
        logger.info(f"\n{'='*60}")
        logger.info("ADVERSARIAL EFFECTIVENESS RESULTS")
        logger.info(f"{'='*60}")
        logger.info(f"Total Examples: {effectiveness['total_examples']}")
        logger.info(f"Successful Attacks: {effectiveness['successful_attacks']}")
        logger.info(f"Failed Attacks: {effectiveness['failed_attacks']}")
        logger.info(f"Overall Accuracy Drop: {effectiveness['overall_accuracy_drop']:.3f}")
        
        logger.info(f"\nPer-Type Results:")
        for ptype, metrics in effectiveness['perturbation_types'].items():
            logger.info(f"\n{ptype.upper()}:")
            logger.info(f"  Examples: {metrics['count']}")
            logger.info(f"  Original Accuracy: {metrics['original_accuracy']:.3f}")
            logger.info(f"  Adversarial Accuracy: {metrics['adversarial_accuracy']:.3f}")
            logger.info(f"  Accuracy Drop: {metrics['accuracy_drop']:.3f}")
            logger.info(f"  Successful Attacks: {metrics['successful_attacks']}")
            logger.info(f"  Change Rate: {metrics['change_rate']:.3f}")
        
        # Show example failures
        logger.info(f"\n{'='*60}")
        logger.info("EXAMPLE SUCCESSFUL ATTACKS")
        logger.info(f"{'='*60}")
        
        for ptype, metrics in effectiveness['perturbation_types'].items():
            if metrics['example_failures']:
                logger.info(f"\n{ptype.upper()} Attack Example:")
                failure = metrics['example_failures'][0]  # Show first failure
                logger.info(f"  Original: {failure['original_text'][:150]}...")
                logger.info(f"  Perturbed: {failure['perturbed_text'][:150]}...")
                logger.info(f"  True Stars: {failure['original_stars']}")
                logger.info(f"  Original Prediction: {failure['original_pred']}")
                logger.info(f"  Adversarial Prediction: {failure['adversarial_pred']}")
        
        return effectiveness
    
    else:
        logger.warning("No adversarial examples found. Run demo_adversarial_generation() first.")
        return None


def store_adversarial_results_demo():
    """Demonstrate storing adversarial results in database."""
    logger.info("\n=== Database Storage Demo ===")
    
    # Initialize database
    db_manager = DatabaseManager("data/adversarial_demo.db")
    
    # Simulate storing results for different perturbation types
    perturbation_results = [
        {
            'type': 'typos',
            'accuracy_drop': 0.15,
            'error_count': 3,
            'sample_failures': [
                {
                    'original_text': 'Great food and service!',
                    'perturbed_text': 'Grat fod and service!',
                    'original_stars': 5,
                    'original_pred': 5,
                    'adversarial_pred': 4
                }
            ]
        },
        {
            'type': 'sarcasm',
            'accuracy_drop': 0.65,
            'error_count': 5,
            'sample_failures': [
                {
                    'original_text': 'Terrible experience',
                    'perturbed_text': 'Oh sure, terrible experience... NOT!',
                    'original_stars': 1,
                    'original_pred': 1,
                    'adversarial_pred': 4
                }
            ]
        },
        {
            'type': 'negations',
            'accuracy_drop': 0.45,
            'error_count': 4,
            'sample_failures': [
                {
                    'original_text': 'I love this place',
                    'perturbed_text': "I don't love this place",
                    'original_stars': 5,
                    'original_pred': 5,
                    'adversarial_pred': 2
                }
            ]
        }
    ]
    
    # Store results
    experiment_id = 1  # Simulated experiment ID
    stored_ids = []
    
    for result in perturbation_results:
        result_id = db_manager.store_adversarial_results(
            experiment_id=experiment_id,
            perturbation_type=result['type'],
            accuracy_drop=result['accuracy_drop'],
            error_count=result['error_count'],
            sample_failures=result['sample_failures']
        )
        stored_ids.append(result_id)
        logger.info(f"Stored {result['type']} results with ID: {result_id}")
    
    # Retrieve and display results
    logger.info(f"\nRetrieving stored results...")
    stored_results = db_manager.get_adversarial_results(experiment_id=experiment_id)
    
    for result in stored_results:
        logger.info(f"\nResult ID {result['id']}:")
        logger.info(f"  Type: {result['perturbation_type']}")
        logger.info(f"  Accuracy Drop: {result['accuracy_drop']}")
        logger.info(f"  Error Count: {result['error_count']}")
        logger.info(f"  Timestamp: {result['timestamp']}")
    
    # Get summary
    summary = db_manager.get_adversarial_summary()
    logger.info(f"\nDatabase Summary:")
    logger.info(f"  Total Tests: {summary['total_tests']}")
    logger.info(f"  Average Accuracy Drop: {summary['avg_accuracy_drop']:.3f}")
    logger.info(f"  Max Accuracy Drop: {summary['max_accuracy_drop']:.3f}")
    
    for ptype_summary in summary['perturbation_types']:
        logger.info(f"  {ptype_summary['perturbation_type']}: {ptype_summary['count']} tests, {ptype_summary['avg_drop']:.3f} avg drop")
    
    return stored_results


def main():
    """Run adversarial generation demo."""
    logger.info("Starting Adversarial Example Generation Demo")
    logger.info("=" * 80)
    
    try:
        # Step 1: Generate adversarial examples
        adversarial_examples = demo_adversarial_generation()
        
        # Step 2: Simulate effectiveness measurement
        effectiveness = simulate_adversarial_effectiveness()
        
        # Step 3: Demonstrate database storage
        stored_results = store_adversarial_results_demo()
        
        # Summary
        logger.info(f"\n{'='*80}")
        logger.info("DEMO SUMMARY")
        logger.info(f"{'='*80}")
        logger.info(f"✓ Generated {len(adversarial_examples)} adversarial examples")
        logger.info(f"✓ Measured effectiveness across 3 perturbation types")
        logger.info(f"✓ Stored results in database")
        
        if effectiveness:
            logger.info(f"✓ Overall accuracy drop: {effectiveness['overall_accuracy_drop']:.3f}")
            logger.info(f"✓ Successful attacks: {effectiveness['successful_attacks']}/{effectiveness['total_examples']}")
        
        logger.info(f"\n🎉 Adversarial generation demo completed successfully!")
        logger.info(f"📁 Check outputs/adversarial_demo_examples.json for exported examples")
        logger.info(f"🗄️ Check data/adversarial_demo.db for stored results")
        
        return True
        
    except Exception as e:
        logger.error(f"Demo failed: {str(e)}")
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)