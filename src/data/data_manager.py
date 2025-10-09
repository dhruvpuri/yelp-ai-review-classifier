"""
Main DataManager class that integrates all data management components
"""

import logging
from typing import Dict, List, Optional, Any, Tuple
from datasets import Dataset

from .dataset_loader import DatasetLoader
from .preprocessor import DataPreprocessor
from .sampler import Sampler
from .provenance_tracker import DataProvenanceTracker
from .adversarial_generator import AdversarialGenerator, AdversarialExample

logger = logging.getLogger(__name__)


class DataManager:
    """
    Main data management class that coordinates dataset loading, preprocessing,
    sampling, and provenance tracking.
    """
    
    def __init__(self, 
                 default_sample_size: int = 200,
                 random_seed: int = 42,
                 preprocessing_config: Optional[Dict[str, Any]] = None):
        """
        Initialize the DataManager.
        
        Args:
            default_sample_size: Default size for subsampling
            random_seed: Random seed for reproducibility
            preprocessing_config: Configuration for preprocessing
        """
        self.default_sample_size = default_sample_size
        self.random_seed = random_seed
        
        # Initialize components
        self.loader = DatasetLoader()
        self.preprocessor = DataPreprocessor(**(preprocessing_config or {}))
        self.sampler = Sampler(default_size=default_sample_size, random_seed=random_seed)
        self.provenance_tracker = DataProvenanceTracker()
        self.adversarial_generator = AdversarialGenerator(random_seed=random_seed)
        
        logger.info(f"DataManager initialized (sample_size: {default_sample_size}, seed: {random_seed})")
    
    def load_and_prepare_dataset(self,
                                dataset_name: str,
                                split: str = 'test',
                                sample_size: Optional[int] = None,
                                preprocess: bool = True,
                                filter_by_length: bool = True,
                                stratified_sampling: bool = True,
                                create_provenance: bool = True) -> Tuple[Dataset, Dict[str, Any]]:
        """
        Complete data pipeline: load, clean, sample, and track dataset for experiments.
        
        This is the main function that prepares data for experiments. It handles the complete
        workflow from raw dataset to experiment-ready data with full audit trail.
        
        The pipeline steps:
        1. Load dataset from HuggingFace (Yelp, Amazon, IMDB)
        2. Preprocess text (clean, normalize, validate)
        3. Filter out problematic reviews (too short/long, invalid format)
        4. Sample the requested number of reviews (stratified to maintain class balance)
        5. Create provenance record with SHA256 hash for reproducibility
        6. Return ready-to-use dataset with complete metadata
        
        Args:
            dataset_name: Which dataset to load ('yelp_review_full', 'amazon_polarity', 'imdb')
            split: Which part of dataset ('train', 'test') - usually 'test' for experiments
            sample_size: How many reviews to use (None = use default from config)
            preprocess: Whether to clean and normalize text (recommended: True)
            filter_by_length: Whether to remove very short/long reviews (recommended: True)
            stratified_sampling: Whether to maintain class balance when sampling (recommended: True)
            create_provenance: Whether to create audit trail with hash (recommended: True)
            
        Returns:
            Tuple containing:
            - Dataset: Ready-to-use dataset with 'text' and 'stars' columns
            - Dict: Metadata with provenance, statistics, and processing info
        """
        logger.info(f"Loading and preparing dataset: {dataset_name} ({split})")
        
        # Step 1: Load dataset
        dataset = self.loader.load_dataset(dataset_name, split)
        original_size = len(dataset)
        
        processing_steps = []
        
        # Step 2: Preprocess if requested
        if preprocess:
            dataset = self.preprocessor.preprocess_dataset(dataset)
            processing_steps.append("text_preprocessing")
            
            if filter_by_length:
                dataset = self.preprocessor.filter_by_length(dataset)
                processing_steps.append("length_filtering")
        
        # Step 3: Sample if requested
        sampling_info = None
        if sample_size is not None or sample_size != len(dataset):
            if sample_size is None:
                sample_size = self.default_sample_size
            
            if sample_size < len(dataset):
                dataset = self.sampler.create_subsample(
                    dataset, 
                    size=sample_size, 
                    stratified=stratified_sampling
                )
                processing_steps.append("subsampling")
                
                sampling_info = {
                    'sample_size': sample_size,
                    'original_size': original_size,
                    'stratified': stratified_sampling,
                    'seed': self.random_seed
                }
        
        # Step 4: Create provenance record
        provenance_record = None
        if create_provenance:
            provenance_record = self.provenance_tracker.create_provenance_record(
                dataset=dataset,
                dataset_name=dataset_name,
                split=split,
                preprocessing_steps=processing_steps,
                sampling_info=sampling_info
            )
        
        # Step 5: Validate dataset format
        validation_results = self.preprocessor.validate_dataset_format(dataset)
        
        # Compile metadata
        metadata = {
            'dataset_name': dataset_name,
            'split': split,
            'original_size': original_size,
            'final_size': len(dataset),
            'processing_steps': processing_steps,
            'sampling_info': sampling_info,
            'provenance_record': provenance_record,
            'validation_results': validation_results,
            'text_statistics': self.preprocessor.get_text_statistics(dataset),
            'sample_statistics': self.sampler.get_sample_statistics(dataset)
        }
        
        logger.info(f"Dataset preparation complete: {len(dataset)} samples ready")
        
        if not validation_results['is_valid']:
            logger.warning(f"Dataset validation issues: {validation_results['errors']}")
        
        return dataset, metadata
    
    def create_tiny_test_sample(self, 
                               dataset_name: str = 'yelp_review_full',
                               split: str = 'test',
                               size: int = 10) -> Tuple[Dataset, Dict[str, Any]]:
        """
        Create a tiny sample for testing the pipeline (Quick Win implementation).
        
        Args:
            dataset_name: Dataset to sample from
            split: Dataset split
            size: Sample size
            
        Returns:
            Tuple[Dataset, Dict]: Tiny sample and metadata
        """
        logger.info(f"Creating tiny test sample: {size} samples from {dataset_name}")
        
        return self.load_and_prepare_dataset(
            dataset_name=dataset_name,
            split=split,
            sample_size=size,
            preprocess=True,
            filter_by_length=True,
            stratified_sampling=True,
            create_provenance=True
        )
    
    def validate_pipeline(self) -> Dict[str, bool]:
        """
        Validate the entire data management pipeline.
        
        Returns:
            Dict[str, bool]: Validation results for each component
        """
        logger.info("Validating data management pipeline")
        
        validation_results = {}
        
        try:
            # Test with tiny sample
            test_dataset, test_metadata = self.create_tiny_test_sample(size=5)
            
            # Test dataset loading
            validation_results['dataset_loading'] = len(test_dataset) > 0
            
            # Test hash computation consistency
            validation_results['hash_consistency'] = (
                self.provenance_tracker.validate_hash_consistency(test_dataset)
            )
            
            # Test sampling reproducibility
            validation_results['sampling_reproducibility'] = (
                self.sampler.validate_sample_reproducibility(test_dataset, size=3)
            )
            
            # Test dataset format validation
            format_validation = self.preprocessor.validate_dataset_format(test_dataset)
            validation_results['format_validation'] = format_validation['is_valid']
            
            # Test provenance tracking
            validation_results['provenance_tracking'] = (
                test_metadata['provenance_record'] is not None
            )
            
        except Exception as e:
            logger.error(f"Pipeline validation failed: {str(e)}")
            validation_results['pipeline_error'] = str(e)
        
        # Overall validation
        validation_results['overall_valid'] = all(
            result for key, result in validation_results.items() 
            if isinstance(result, bool)
        )
        
        logger.info(f"Pipeline validation results: {validation_results}")
        return validation_results
    
    def get_supported_datasets(self) -> List[str]:
        """Get list of supported datasets."""
        return self.loader.list_supported_datasets()
    
    def get_dataset_info(self, dataset_name: str) -> Dict[str, Any]:
        """Get information about a dataset."""
        return self.loader.get_dataset_info(dataset_name)
    
    def export_provenance_records(self, filepath: str):
        """Export provenance records to file."""
        self.provenance_tracker.export_provenance_records(filepath)
    
    def import_provenance_records(self, filepath: str):
        """Import provenance records from file."""
        self.provenance_tracker.import_provenance_records(filepath)
    
    def generate_adversarial_examples(self, 
                                    dataset: Dataset,
                                    examples_per_type: int = 10,
                                    perturbation_types: Optional[List[str]] = None) -> List[AdversarialExample]:
        """
        Generate adversarial examples for robustness testing.
        
        Args:
            dataset: Source dataset
            examples_per_type: Number of examples per perturbation type
            perturbation_types: Types of perturbations to apply
            
        Returns:
            List of AdversarialExample objects
        """
        logger.info(f"Generating adversarial examples: {examples_per_type} per type")
        
        return self.adversarial_generator.generate_adversarial_examples(
            dataset=dataset,
            examples_per_type=examples_per_type,
            perturbation_types=perturbation_types
        )
    
    def measure_adversarial_effectiveness(self,
                                        adversarial_examples: List[AdversarialExample],
                                        original_predictions: List[int],
                                        adversarial_predictions: List[int]) -> Dict[str, Any]:
        """
        Measure effectiveness of adversarial perturbations.
        
        Args:
            adversarial_examples: List of adversarial examples
            original_predictions: Predictions on original examples
            adversarial_predictions: Predictions on adversarial examples
            
        Returns:
            Dict with effectiveness metrics
        """
        return self.adversarial_generator.measure_perturbation_effectiveness(
            adversarial_examples=adversarial_examples,
            original_predictions=original_predictions,
            adversarial_predictions=adversarial_predictions
        )
    
    def export_adversarial_examples(self,
                                   adversarial_examples: List[AdversarialExample],
                                   filepath: str):
        """Export adversarial examples to file."""
        self.adversarial_generator.export_adversarial_examples(
            adversarial_examples, filepath
        )
    
    def validate_adversarial_logic(self) -> Dict[str, bool]:
        """Validate adversarial generation logic."""
        return self.adversarial_generator.validate_perturbation_logic()