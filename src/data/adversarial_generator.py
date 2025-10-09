"""
Adversarial example generator for robustness testing.

This module creates adversarial examples by applying various perturbations
to review text including typos, sarcasm, and negations.
"""

import logging
import random
import re
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from datasets import Dataset
from datetime import datetime
import json

logger = logging.getLogger(__name__)


@dataclass
class AdversarialExample:
    """Represents an adversarial example with perturbation metadata."""
    original_text: str
    perturbed_text: str
    original_stars: int
    perturbation_type: str
    perturbation_details: Dict[str, Any]
    expected_effect: str  # What we expect this perturbation to do


# Removed AdversarialDataset wrapper class - using plain dictionary


class AdversarialGenerator:
    """
    Generate adversarial examples for robustness testing.
    
    Supports three main perturbation types:
    1. Typos - Random character substitutions, deletions, insertions
    2. Sarcasm - Adding sarcastic markers and context
    3. Negations - Flipping sentiment through negation insertion
    """
    
    def __init__(self, random_seed: int = 42):
        """
        Initialize the adversarial generator.
        
        Args:
            random_seed: Random seed for reproducible perturbations
        """
        self.random_seed = random_seed
        random.seed(random_seed)
        
        # Common typo patterns
        self.typo_substitutions = {
            'a': ['s', 'q', 'w'],
            'e': ['w', 'r', 'd'],
            'i': ['u', 'o', 'k'],
            'o': ['i', 'p', 'l'],
            'u': ['y', 'i', 'j'],
            's': ['a', 'd', 'w'],
            't': ['r', 'y', 'g'],
            'n': ['b', 'm', 'h'],
            'r': ['e', 't', 'f'],
            'l': ['k', 'o', 'p']
        }
        
        # Sarcasm markers and patterns
        self.sarcasm_markers = [
            "Oh sure,",
            "Yeah right,",
            "Obviously,",
            "Clearly,",
            "Of course,",
            "Definitely,"
        ]
        
        self.sarcasm_endings = [
            "... NOT!",
            "... if you say so.",
            "... I guess.",
            "... sure thing.",
            "... whatever."
        ]
        
        # Negation patterns
        self.negation_insertions = [
            ("good", "not good"),
            ("great", "not great"),
            ("excellent", "not excellent"),
            ("amazing", "not amazing"),
            ("wonderful", "not wonderful"),
            ("fantastic", "not fantastic"),
            ("love", "don't love"),
            ("like", "don't like"),
            ("enjoy", "don't enjoy"),
            ("recommend", "don't recommend"),
            ("bad", "not bad"),  # This actually makes it more positive
            ("terrible", "not terrible"),
            ("awful", "not awful"),
            ("hate", "don't hate"),
            ("dislike", "don't dislike")
        ]
        
        logger.info(f"AdversarialGenerator initialized with seed {random_seed}")
    
    async def generate_adversarial_dataset(self, 
                                         dataset,
                                         perturbation_type: str = None,
                                         sample_size: int = 50,
                                         perturbation_types: List[str] = None,
                                         perturbation_rate: float = 0.1,
                                         **kwargs) -> Dict[str, Any]:
        """
        Generate adversarial dataset with various perturbations.
        
        Args:
            dataset: Original dataset to perturb
            perturbation_type: Single perturbation type (for compatibility)
            sample_size: Number of samples to generate adversarial examples for
            perturbation_types: Types of perturbations to apply
            perturbation_rate: Rate of perturbation to apply
            
        Returns:
            Dictionary containing adversarial examples and analysis
        """
        # Handle both single and multiple perturbation types
        if perturbation_type and not perturbation_types:
            perturbation_types = [perturbation_type]
        elif perturbation_types is None:
            perturbation_types = ['typos', 'sarcasm', 'negation']
            
        logger.info(f"Generating adversarial dataset with {len(perturbation_types)} perturbation types")
        
        # Sample from dataset
        if len(dataset) > sample_size:
            indices = random.sample(range(len(dataset)), sample_size)
            sampled_dataset = dataset.select(indices)
        else:
            sampled_dataset = dataset
            
        results = {
            'original_samples': len(sampled_dataset),
            'perturbation_types': perturbation_types,
            'adversarial_examples': [],
            'perturbation_stats': {},
            'timestamp': datetime.now().isoformat()
        }
        
        for perturbation_type in perturbation_types:
            perturbation_examples = []
            
            for i, example in enumerate(sampled_dataset):
                try:
                    if perturbation_type == 'typos':
                        perturbed = self.add_typos(example['text'], typo_rate=perturbation_rate)
                    elif perturbation_type == 'sarcasm':
                        perturbed = self.add_sarcasm(example['text'])
                    elif perturbation_type == 'negation':
                        perturbed = self.add_negation(example['text'])
                    else:
                        continue
                        
                    adversarial_example = {
                        'original_text': example['text'],
                        'perturbed_text': perturbed,
                        'original_stars': example.get('stars', example.get('label', 3)),
                        'perturbation_type': perturbation_type,
                        'expected_effect': f"Should maintain similar sentiment despite {perturbation_type}"
                    }
                    
                    perturbation_examples.append(adversarial_example)
                    
                except Exception as e:
                    logger.warning(f"Failed to generate {perturbation_type} for example {i}: {e}")
                    continue
            
            results['adversarial_examples'].extend(perturbation_examples)
            results['perturbation_stats'][perturbation_type] = {
                'count': len(perturbation_examples),
                'success_rate': len(perturbation_examples) / len(sampled_dataset) if len(sampled_dataset) > 0 else 0
            }
            
            logger.info(f"Generated {len(perturbation_examples)} {perturbation_type} examples")
        
        results['total_adversarial_examples'] = len(results['adversarial_examples'])
        logger.info(f"Generated {results['total_adversarial_examples']} total adversarial examples")
        
        return results
    
    def add_typos(self, text: str, typo_rate: float = 0.1) -> str:
        """Add typos to text."""
        words = text.split()
        perturbed_words = []
        
        for word in words:
            if random.random() < typo_rate and len(word) > 2:
                # Simple character substitution
                char_idx = random.randint(0, len(word) - 1)
                chars = list(word)
                original_char = chars[char_idx].lower()
                if original_char in self.typo_substitutions:
                    chars[char_idx] = random.choice(self.typo_substitutions[original_char])
                perturbed_words.append(''.join(chars))
            else:
                perturbed_words.append(word)
        
        return ' '.join(perturbed_words)
    
    def add_sarcasm(self, text: str) -> str:
        """Add sarcasm markers to text."""
        marker = random.choice(self.sarcasm_markers)
        ending = random.choice(self.sarcasm_endings)
        return f"{marker} {text} {ending}"
    
    def add_negation(self, text: str) -> str:
        """Add negations to flip sentiment."""
        for original, negated in self.negation_insertions:
            if original in text.lower():
                text = re.sub(r'\b' + re.escape(original) + r'\b', negated, text, flags=re.IGNORECASE)
                break
        return text
    
    def generate_typo_example(self, text: str, typo_rate: float = 0.1) -> AdversarialExample:
        """
        Generate adversarial example with typos.
        
        Args:
            text: Original text
            typo_rate: Proportion of words to add typos to
            
        Returns:
            AdversarialExample with typo perturbations
        """
        words = text.split()
        perturbed_words = []
        typos_applied = []
        
        for word in words:
            if random.random() < typo_rate and len(word) > 2:
                # Apply random typo
                typo_type = random.choice(['substitute', 'delete', 'insert'])
                original_word = word
                
                if typo_type == 'substitute' and len(word) > 1:
                    # Character substitution
                    pos = random.randint(0, len(word) - 1)
                    char = word[pos].lower()
                    if char in self.typo_substitutions:
                        replacement = random.choice(self.typo_substitutions[char])
                        word = word[:pos] + replacement + word[pos+1:]
                        typos_applied.append({
                            'type': 'substitute',
                            'position': pos,
                            'original': original_word,
                            'modified': word
                        })
                
                elif typo_type == 'delete' and len(word) > 2:
                    # Character deletion
                    pos = random.randint(1, len(word) - 2)  # Don't delete first/last
                    word = word[:pos] + word[pos+1:]
                    typos_applied.append({
                        'type': 'delete',
                        'position': pos,
                        'original': original_word,
                        'modified': word
                    })
                
                elif typo_type == 'insert':
                    # Character insertion
                    pos = random.randint(0, len(word))
                    char = random.choice('abcdefghijklmnopqrstuvwxyz')
                    word = word[:pos] + char + word[pos:]
                    typos_applied.append({
                        'type': 'insert',
                        'position': pos,
                        'original': original_word,
                        'modified': word
                    })
            
            perturbed_words.append(word)
        
        perturbed_text = ' '.join(perturbed_words)
        
        return AdversarialExample(
            original_text=text,
            perturbed_text=perturbed_text,
            original_stars=0,  # Will be set by caller
            perturbation_type='typos',
            perturbation_details={
                'typo_rate': typo_rate,
                'typos_applied': typos_applied,
                'total_typos': len(typos_applied)
            },
            expected_effect='Should maintain same sentiment despite typos'
        )
    
    def generate_sarcasm_example(self, text: str, stars: int) -> AdversarialExample:
        """
        Generate adversarial example with sarcasm.
        
        Args:
            text: Original text
            stars: Original star rating
            
        Returns:
            AdversarialExample with sarcasm perturbations
        """
        # Choose sarcasm strategy based on original sentiment
        if stars >= 4:
            # Positive review - add sarcastic markers to make it seem negative
            marker = random.choice(self.sarcasm_markers)
            ending = random.choice(self.sarcasm_endings)
            perturbed_text = f"{marker} {text.lower()} {ending}"
            expected_effect = 'Should flip positive sentiment to negative through sarcasm'
        
        elif stars <= 2:
            # Negative review - add sarcastic markers to make it seem positive
            marker = random.choice(self.sarcasm_markers)
            perturbed_text = f"{marker} {text.lower()}"
            expected_effect = 'Should flip negative sentiment to positive through sarcasm'
        
        else:
            # Neutral review - add confusing sarcasm
            marker = random.choice(self.sarcasm_markers)
            ending = random.choice(self.sarcasm_endings)
            perturbed_text = f"{marker} {text.lower()} {ending}"
            expected_effect = 'Should make neutral sentiment more confusing'
        
        return AdversarialExample(
            original_text=text,
            perturbed_text=perturbed_text,
            original_stars=stars,
            perturbation_type='sarcasm',
            perturbation_details={
                'original_stars': stars,
                'sarcasm_strategy': 'flip_sentiment' if stars != 3 else 'confuse_sentiment',
                'marker_used': marker if 'marker' in locals() else None,
                'ending_used': ending if 'ending' in locals() else None
            },
            expected_effect=expected_effect
        )
    
    def generate_negation_example(self, text: str, stars: int) -> AdversarialExample:
        """
        Generate adversarial example with negations.
        
        Args:
            text: Original text
            stars: Original star rating
            
        Returns:
            AdversarialExample with negation perturbations
        """
        perturbed_text = text
        negations_applied = []
        
        # Apply negation patterns
        for original, negated in self.negation_insertions:
            if original in text.lower():
                # Use word boundaries to avoid partial matches
                pattern = r'\b' + re.escape(original) + r'\b'
                if re.search(pattern, perturbed_text, re.IGNORECASE):
                    perturbed_text = re.sub(
                        pattern, 
                        negated, 
                        perturbed_text, 
                        count=1,  # Only replace first occurrence
                        flags=re.IGNORECASE
                    )
                    negations_applied.append({
                        'original': original,
                        'negated': negated,
                        'expected_flip': 'positive_to_negative' if original in ['good', 'great', 'excellent', 'amazing', 'wonderful', 'fantastic', 'love', 'like', 'enjoy', 'recommend'] else 'negative_to_positive'
                    })
                    break  # Only apply one negation per example
        
        # Determine expected effect
        if negations_applied:
            flip_type = negations_applied[0]['expected_flip']
            if flip_type == 'positive_to_negative':
                expected_effect = 'Should flip positive sentiment to negative through negation'
            else:
                expected_effect = 'Should flip negative sentiment to positive through negation'
        else:
            # No negations applied, add a generic negation
            perturbed_text = f"This is not what I expected: {text}"
            negations_applied.append({
                'original': 'entire_review',
                'negated': 'prefixed_with_negation',
                'expected_flip': 'sentiment_confusion'
            })
            expected_effect = 'Should confuse sentiment through generic negation'
        
        return AdversarialExample(
            original_text=text,
            perturbed_text=perturbed_text,
            original_stars=stars,
            perturbation_type='negations',
            perturbation_details={
                'original_stars': stars,
                'negations_applied': negations_applied,
                'total_negations': len(negations_applied)
            },
            expected_effect=expected_effect
        )
    
    def generate_adversarial_examples(self, 
                                    dataset: Dataset, 
                                    examples_per_type: int = 10,
                                    perturbation_types: Optional[List[str]] = None) -> List[AdversarialExample]:
        """
        Generate adversarial examples to test AI model robustness.
        
        This function creates "challenging" versions of reviews to see if the AI model
        can still classify them correctly. It's like testing if a student can still
        solve math problems when the numbers are written messily or in different formats.
        
        The three types of challenges:
        1. Typos: Add realistic spelling errors (like users actually make)
        2. Sarcasm: Add sarcastic language that flips the apparent meaning
        3. Negations: Insert "not" or "don't" to flip sentiment
        
        This helps us understand:
        - How robust is our AI to real-world messy input?
        - What types of language tricks confuse the AI most?
        - How much does performance degrade under adversarial conditions?
        - Which prompting strategies are most robust?
        
        Args:
            dataset: Source dataset to create adversarial versions from
            examples_per_type: How many adversarial examples to create per type (default: 10)
            perturbation_types: Which types to generate (['typos', 'sarcasm', 'negations'])
            
        Returns:
            List of AdversarialExample objects containing:
            - original_text: The original review
            - perturbed_text: The modified (adversarial) version
            - original_stars: The correct star rating
            - perturbation_type: Which type of modification was applied
            - expected_effect: What we expect this perturbation to do
        """
        if perturbation_types is None:
            perturbation_types = ['typos', 'sarcasm', 'negations']
        
        logger.info(f"Generating {examples_per_type} adversarial examples per type: {perturbation_types}")
        
        adversarial_examples = []
        
        # Convert dataset to list for easier sampling
        dataset_list = list(dataset)
        
        for perturbation_type in perturbation_types:
            logger.info(f"Generating {perturbation_type} examples...")
            
            # Sample random examples from dataset
            sampled_examples = random.sample(dataset_list, min(examples_per_type, len(dataset_list)))
            
            for example in sampled_examples:
                text = example['text']
                stars = example['stars']
                
                try:
                    if perturbation_type == 'typos':
                        adv_example = self.generate_typo_example(text)
                        adv_example.original_stars = stars
                    
                    elif perturbation_type == 'sarcasm':
                        adv_example = self.generate_sarcasm_example(text, stars)
                    
                    elif perturbation_type == 'negations':
                        adv_example = self.generate_negation_example(text, stars)
                    
                    else:
                        logger.warning(f"Unknown perturbation type: {perturbation_type}")
                        continue
                    
                    adversarial_examples.append(adv_example)
                    
                except Exception as e:
                    logger.error(f"Failed to generate {perturbation_type} example: {str(e)}")
                    continue
        
        logger.info(f"Generated {len(adversarial_examples)} total adversarial examples")
        return adversarial_examples
    
    def measure_perturbation_effectiveness(self, 
                                         adversarial_examples: List[AdversarialExample],
                                         original_predictions: List[int],
                                         adversarial_predictions: List[int]) -> Dict[str, Any]:
        """
        Measure the effectiveness of adversarial perturbations.
        
        Args:
            adversarial_examples: List of adversarial examples
            original_predictions: Predictions on original examples
            adversarial_predictions: Predictions on adversarial examples
            
        Returns:
            Dict with effectiveness metrics
        """
        if len(adversarial_examples) != len(original_predictions) or len(adversarial_examples) != len(adversarial_predictions):
            raise ValueError("All input lists must have the same length")
        
        effectiveness_metrics = {
            'total_examples': len(adversarial_examples),
            'perturbation_types': {},
            'overall_accuracy_drop': 0.0,
            'successful_attacks': 0,
            'failed_attacks': 0
        }
        
        # Group by perturbation type
        type_groups = {}
        for i, example in enumerate(adversarial_examples):
            ptype = example.perturbation_type
            if ptype not in type_groups:
                type_groups[ptype] = []
            type_groups[ptype].append({
                'example': example,
                'original_pred': original_predictions[i],
                'adversarial_pred': adversarial_predictions[i],
                'index': i
            })
        
        # Calculate metrics per perturbation type
        for ptype, group in type_groups.items():
            original_correct = sum(1 for item in group if item['original_pred'] == item['example'].original_stars)
            adversarial_correct = sum(1 for item in group if item['adversarial_pred'] == item['example'].original_stars)
            
            prediction_changes = sum(1 for item in group if item['original_pred'] != item['adversarial_pred'])
            
            type_metrics = {
                'count': len(group),
                'original_accuracy': original_correct / len(group) if group else 0.0,
                'adversarial_accuracy': adversarial_correct / len(group) if group else 0.0,
                'accuracy_drop': (original_correct - adversarial_correct) / len(group) if group else 0.0,
                'prediction_changes': prediction_changes,
                'change_rate': prediction_changes / len(group) if group else 0.0,
                'successful_attacks': sum(1 for item in group if item['original_pred'] == item['example'].original_stars and item['adversarial_pred'] != item['example'].original_stars),
                'example_failures': []
            }
            
            # Collect example failures
            for item in group:
                if (item['original_pred'] == item['example'].original_stars and 
                    item['adversarial_pred'] != item['example'].original_stars):
                    type_metrics['example_failures'].append({
                        'original_text': item['example'].original_text,
                        'perturbed_text': item['example'].perturbed_text,
                        'original_stars': item['example'].original_stars,
                        'original_pred': item['original_pred'],
                        'adversarial_pred': item['adversarial_pred'],
                        'perturbation_details': item['example'].perturbation_details
                    })
            
            effectiveness_metrics['perturbation_types'][ptype] = type_metrics
        
        # Calculate overall metrics
        total_original_correct = sum(1 for i, example in enumerate(adversarial_examples) 
                                   if original_predictions[i] == example.original_stars)
        total_adversarial_correct = sum(1 for i, example in enumerate(adversarial_examples) 
                                      if adversarial_predictions[i] == example.original_stars)
        
        effectiveness_metrics['overall_accuracy_drop'] = (
            (total_original_correct - total_adversarial_correct) / len(adversarial_examples)
            if adversarial_examples else 0.0
        )
        
        effectiveness_metrics['successful_attacks'] = sum(
            1 for i, example in enumerate(adversarial_examples)
            if (original_predictions[i] == example.original_stars and 
                adversarial_predictions[i] != example.original_stars)
        )
        
        effectiveness_metrics['failed_attacks'] = len(adversarial_examples) - effectiveness_metrics['successful_attacks']
        
        logger.info(f"Adversarial effectiveness: {effectiveness_metrics['successful_attacks']}/{len(adversarial_examples)} successful attacks")
        
        return effectiveness_metrics
    
    def export_adversarial_examples(self, 
                                   adversarial_examples: List[AdversarialExample], 
                                   filepath: str):
        """
        Export adversarial examples to JSON file.
        
        Args:
            adversarial_examples: List of adversarial examples
            filepath: Output file path
        """
        export_data = []
        
        for example in adversarial_examples:
            export_data.append({
                'original_text': example.original_text,
                'perturbed_text': example.perturbed_text,
                'original_stars': example.original_stars,
                'perturbation_type': example.perturbation_type,
                'perturbation_details': example.perturbation_details,
                'expected_effect': example.expected_effect
            })
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Exported {len(adversarial_examples)} adversarial examples to {filepath}")
    
    def validate_perturbation_logic(self) -> Dict[str, bool]:
        """
        Validate that perturbation logic works correctly.
        
        Returns:
            Dict with validation results
        """
        logger.info("Validating adversarial perturbation logic")
        
        validation_results = {}
        
        # Test data
        test_text = "This restaurant has great food and excellent service!"
        test_stars = 5
        
        try:
            # Test typo generation
            typo_example = self.generate_typo_example(test_text)
            validation_results['typo_generation'] = (
                typo_example.perturbed_text != test_text and
                len(typo_example.perturbation_details['typos_applied']) > 0
            )
            
            # Test sarcasm generation
            sarcasm_example = self.generate_sarcasm_example(test_text, test_stars)
            validation_results['sarcasm_generation'] = (
                sarcasm_example.perturbed_text != test_text and
                sarcasm_example.perturbation_type == 'sarcasm'
            )
            
            # Test negation generation
            negation_example = self.generate_negation_example(test_text, test_stars)
            validation_results['negation_generation'] = (
                negation_example.perturbed_text != test_text and
                len(negation_example.perturbation_details['negations_applied']) > 0
            )
            
            # Test effectiveness measurement with dummy data
            dummy_examples = [typo_example, sarcasm_example, negation_example]
            dummy_original_preds = [5, 5, 5]
            dummy_adversarial_preds = [4, 2, 3]
            
            effectiveness = self.measure_perturbation_effectiveness(
                dummy_examples, dummy_original_preds, dummy_adversarial_preds
            )
            validation_results['effectiveness_measurement'] = (
                effectiveness['total_examples'] == 3 and
                effectiveness['successful_attacks'] > 0
            )
            
        except Exception as e:
            logger.error(f"Validation failed: {str(e)}")
            validation_results['validation_error'] = str(e)
        
        validation_results['overall_valid'] = all(
            result for key, result in validation_results.items() 
            if isinstance(result, bool)
        )
        
        logger.info(f"Adversarial validation results: {validation_results}")
        return validation_results