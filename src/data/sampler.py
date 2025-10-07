"""
Sampler class for consistent subsampling with configurable size
"""

import logging
import random
from typing import List, Dict, Any, Optional
from datasets import Dataset
import numpy as np

logger = logging.getLogger(__name__)


class Sampler:
    """Handles consistent subsampling of datasets with reproducible results."""
    
    def __init__(self, default_size: int = 200, random_seed: int = 42):
        """
        Initialize the Sampler.
        
        Args:
            default_size: Default sample size
            random_seed: Random seed for reproducibility
        """
        self.default_size = default_size
        self.random_seed = random_seed
        self._set_seeds(random_seed)
    
    def _set_seeds(self, seed: int):
        """Set random seeds for reproducibility."""
        random.seed(seed)
        np.random.seed(seed)
    
    def create_subsample(self, 
                        dataset: Dataset, 
                        size: Optional[int] = None, 
                        seed: Optional[int] = None,
                        stratified: bool = True) -> Dataset:
        """
        Create a subsample from the dataset.
        
        Args:
            dataset: Dataset to sample from
            size: Sample size (uses default_size if None)
            seed: Random seed (uses instance seed if None)
            stratified: Whether to maintain class distribution
            
        Returns:
            Dataset: Subsampled dataset
        """
        if size is None:
            size = self.default_size
        
        if seed is None:
            seed = self.random_seed
        
        # Set seeds for this sampling operation
        self._set_seeds(seed)
        
        dataset_size = len(dataset)
        
        if size >= dataset_size:
            logger.warning(f"Requested sample size ({size}) >= dataset size ({dataset_size}). "
                          f"Returning full dataset.")
            return dataset
        
        logger.info(f"Creating subsample: {size} samples from {dataset_size} "
                   f"(stratified: {stratified}, seed: {seed})")
        
        if stratified and 'stars' in dataset.column_names:
            return self._stratified_sample(dataset, size, seed)
        else:
            return self._random_sample(dataset, size, seed)
    
    def _random_sample(self, dataset: Dataset, size: int, seed: int) -> Dataset:
        """Create a random sample from the dataset."""
        self._set_seeds(seed)
        
        # Generate random indices
        indices = list(range(len(dataset)))
        sampled_indices = random.sample(indices, size)
        sampled_indices.sort()  # Sort for consistent ordering
        
        # Create subsample
        subsample = dataset.select(sampled_indices)
        
        logger.info(f"Random sampling complete: {len(subsample)} samples selected")
        return subsample
    
    def _stratified_sample(self, dataset: Dataset, size: int, seed: int) -> Dataset:
        """Create a stratified sample maintaining class distribution."""
        self._set_seeds(seed)
        
        # Get class distribution
        stars_list = dataset['stars']
        class_counts = {}
        for star in stars_list:
            class_counts[star] = class_counts.get(star, 0) + 1
        
        total_samples = len(dataset)
        
        # Calculate samples per class
        samples_per_class = {}
        remaining_samples = size
        
        # Sort classes by count for consistent allocation
        sorted_classes = sorted(class_counts.keys())
        
        for i, star_rating in enumerate(sorted_classes):
            class_proportion = class_counts[star_rating] / total_samples
            
            if i == len(sorted_classes) - 1:
                # Last class gets remaining samples
                samples_per_class[star_rating] = remaining_samples
            else:
                class_samples = max(1, int(size * class_proportion))
                samples_per_class[star_rating] = min(class_samples, 
                                                   class_counts[star_rating],
                                                   remaining_samples)
                remaining_samples -= samples_per_class[star_rating]
        
        # Sample from each class
        sampled_indices = []
        
        for star_rating in sorted_classes:
            # Get indices for this class
            class_indices = [i for i, star in enumerate(stars_list) 
                           if star == star_rating]
            
            # Sample from this class
            class_sample_size = samples_per_class[star_rating]
            if class_sample_size > 0:
                if class_sample_size >= len(class_indices):
                    # Take all samples from this class
                    sampled_class_indices = class_indices
                else:
                    # Random sample from this class
                    sampled_class_indices = random.sample(class_indices, class_sample_size)
                
                sampled_indices.extend(sampled_class_indices)
        
        # Sort indices for consistent ordering
        sampled_indices.sort()
        
        # Create subsample
        subsample = dataset.select(sampled_indices)
        
        # Log sampling statistics
        subsample_class_counts = {}
        for star in subsample['stars']:
            subsample_class_counts[star] = subsample_class_counts.get(star, 0) + 1
        
        logger.info(f"Stratified sampling complete: {len(subsample)} samples selected")
        logger.info(f"Original distribution: {class_counts}")
        logger.info(f"Sample distribution: {subsample_class_counts}")
        
        return subsample
    
    def create_multiple_subsamples(self, 
                                  dataset: Dataset,
                                  num_samples: int,
                                  size: Optional[int] = None,
                                  base_seed: Optional[int] = None,
                                  stratified: bool = True) -> List[Dataset]:
        """
        Create multiple independent subsamples.
        
        Args:
            dataset: Dataset to sample from
            num_samples: Number of subsamples to create
            size: Size of each subsample
            base_seed: Base seed for reproducibility
            stratified: Whether to use stratified sampling
            
        Returns:
            List[Dataset]: List of subsampled datasets
        """
        if size is None:
            size = self.default_size
        
        if base_seed is None:
            base_seed = self.random_seed
        
        subsamples = []
        
        for i in range(num_samples):
            # Use different seed for each subsample
            sample_seed = base_seed + i * 1000
            subsample = self.create_subsample(
                dataset=dataset,
                size=size,
                seed=sample_seed,
                stratified=stratified
            )
            subsamples.append(subsample)
        
        logger.info(f"Created {num_samples} subsamples of size {size}")
        return subsamples
    
    def get_sample_statistics(self, dataset: Dataset) -> Dict[str, Any]:
        """
        Get statistics about the dataset for sampling decisions.
        
        Args:
            dataset: Dataset to analyze
            
        Returns:
            Dict: Sample statistics
        """
        stats = {
            'total_samples': len(dataset),
            'columns': dataset.column_names
        }
        
        # Class distribution if stars column exists
        if 'stars' in dataset.column_names:
            stars_list = dataset['stars']
            class_counts = {}
            for star in stars_list:
                class_counts[star] = class_counts.get(star, 0) + 1
            
            stats['class_distribution'] = class_counts
            stats['num_classes'] = len(class_counts)
            stats['min_class_size'] = min(class_counts.values())
            stats['max_class_size'] = max(class_counts.values())
            
            # Calculate balance ratio (min/max class size)
            stats['balance_ratio'] = stats['min_class_size'] / stats['max_class_size']
        
        return stats
    
    def validate_sample_reproducibility(self, 
                                      dataset: Dataset, 
                                      size: int = 10, 
                                      seed: int = 42,
                                      num_trials: int = 3) -> bool:
        """
        Validate that sampling is reproducible with the same seed.
        
        Args:
            dataset: Dataset to test
            size: Sample size for testing
            seed: Seed to use for testing
            num_trials: Number of trials to run
            
        Returns:
            bool: True if sampling is reproducible
        """
        logger.info(f"Testing sample reproducibility with {num_trials} trials")
        
        # Create multiple samples with the same seed
        samples = []
        for i in range(num_trials):
            sample = self.create_subsample(dataset, size=size, seed=seed, stratified=False)
            # Convert to list of indices for comparison
            sample_texts = [sample[j]['text'] for j in range(len(sample))]
            samples.append(sample_texts)
        
        # Check if all samples are identical
        first_sample = samples[0]
        is_reproducible = all(sample == first_sample for sample in samples[1:])
        
        if is_reproducible:
            logger.info("Sample reproducibility test PASSED")
        else:
            logger.error("Sample reproducibility test FAILED")
        
        return is_reproducible