"""
DatasetLoader for loading HuggingFace datasets (yelp_review_full, amazon_polarity, imdb)
"""

import os
import logging
from typing import Dict, List, Optional, Tuple, Any
from datasets import load_dataset, Dataset
import pandas as pd

logger = logging.getLogger(__name__)


class DatasetLoader:
    """Handles loading of HuggingFace datasets for review analysis experiments."""
    
    SUPPORTED_DATASETS = {
        'yelp_review_full': {
            'name': 'yelp_review_full',
            'splits': ['train', 'test'],
            'text_column': 'text',
            'label_column': 'label',
            'label_mapping': {0: 1, 1: 2, 2: 3, 3: 4, 4: 5}  # 0-4 to 1-5 stars
        },
        'amazon_polarity': {
            'name': 'amazon_polarity',
            'splits': ['train', 'test'],
            'text_column': 'content',
            'label_column': 'label',
            'label_mapping': {0: 1, 1: 5}  # negative=1 star, positive=5 stars
        },
        'imdb': {
            'name': 'imdb',
            'splits': ['train', 'test'],
            'text_column': 'text',
            'label_column': 'label',
            'label_mapping': {0: 1, 1: 5}  # negative=1 star, positive=5 stars
        }
    }
    
    def __init__(self, cache_dir: str = "data_cache"):
        """
        Initialize the DatasetLoader with disk caching.
        
        Args:
            cache_dir: Directory to cache downloaded datasets
        """
        self._loaded_datasets = {}
        self.cache_dir = cache_dir
        
        # Create cache directory if it doesn't exist
        import os
        os.makedirs(cache_dir, exist_ok=True)
        
        logger.info(f"DatasetLoader initialized with cache directory: {cache_dir}")
    
    def load_dataset(self, dataset_name: str, split: str = 'test') -> Dataset:
        """
        Load a HuggingFace dataset.
        
        Args:
            dataset_name: Name of the dataset ('yelp_review_full', 'amazon_polarity', 'imdb')
            split: Dataset split to load ('train', 'test')
            
        Returns:
            Dataset: Loaded and standardized dataset
            
        Raises:
            ValueError: If dataset_name or split is not supported
            RuntimeError: If dataset loading fails
        """
        if dataset_name not in self.SUPPORTED_DATASETS:
            raise ValueError(f"Unsupported dataset: {dataset_name}. "
                           f"Supported: {list(self.SUPPORTED_DATASETS.keys())}")
        
        dataset_config = self.SUPPORTED_DATASETS[dataset_name]
        
        if split not in dataset_config['splits']:
            raise ValueError(f"Unsupported split '{split}' for dataset '{dataset_name}'. "
                           f"Supported: {dataset_config['splits']}")
        
        cache_key = f"{dataset_name}_{split}"
        
        # Return cached dataset if already loaded in memory
        if cache_key in self._loaded_datasets:
            logger.info(f"Returning memory-cached dataset: {cache_key}")
            return self._loaded_datasets[cache_key]
        
        # Check for disk cache
        cache_file = os.path.join(self.cache_dir, f"{cache_key}.parquet")
        if os.path.exists(cache_file):
            logger.info(f"Loading dataset from disk cache: {cache_file}")
            try:
                import pandas as pd
                df = pd.read_parquet(cache_file)
                standardized_dataset = Dataset.from_pandas(df)
                
                # Cache in memory too
                self._loaded_datasets[cache_key] = standardized_dataset
                logger.info(f"Successfully loaded {len(standardized_dataset)} samples from disk cache")
                return standardized_dataset
            except Exception as e:
                logger.warning(f"Failed to load from disk cache: {e}. Will re-download.")
        
        try:
            logger.info(f"Downloading dataset: {dataset_name}, split: {split}")
            
            # Load the dataset from HuggingFace
            dataset = load_dataset(dataset_config['name'], split=split)
            
            # Standardize the dataset format
            standardized_dataset = self._standardize_dataset(dataset, dataset_config)
            
            # Cache in memory
            self._loaded_datasets[cache_key] = standardized_dataset
            
            # Cache to disk
            try:
                df = standardized_dataset.to_pandas()
                df.to_parquet(cache_file, index=False)
                logger.info(f"Saved dataset to disk cache: {cache_file}")
            except Exception as e:
                logger.warning(f"Failed to save to disk cache: {e}")
            
            logger.info(f"Successfully loaded {len(standardized_dataset)} samples from {cache_key}")
            return standardized_dataset
            
        except Exception as e:
            error_msg = f"Failed to load dataset {dataset_name} (split: {split}): {str(e)}"
            logger.error(error_msg)
            raise RuntimeError(error_msg) from e
    
    def _standardize_dataset(self, dataset: Dataset, config: Dict) -> Dataset:
        """
        Standardize dataset to common format with 'text' and 'stars' columns.
        
        Args:
            dataset: Raw HuggingFace dataset
            config: Dataset configuration
            
        Returns:
            Dataset: Standardized dataset
        """
        def standardize_sample(sample):
            # Extract text and label using config
            text = sample[config['text_column']]
            label = sample[config['label_column']]
            
            # Map label to star rating
            stars = config['label_mapping'][label]
            
            return {
                'text': text,
                'stars': stars,
                'original_label': label
            }
        
        # Apply standardization
        standardized = dataset.map(standardize_sample)
        
        # Remove original columns to keep only standardized ones
        columns_to_remove = [col for col in standardized.column_names 
                           if col not in ['text', 'stars', 'original_label']]
        if columns_to_remove:
            standardized = standardized.remove_columns(columns_to_remove)
        
        return standardized
    
    def get_dataset_info(self, dataset_name: str) -> Dict:
        """
        Get information about a supported dataset.
        
        Args:
            dataset_name: Name of the dataset
            
        Returns:
            Dict: Dataset configuration information
        """
        if dataset_name not in self.SUPPORTED_DATASETS:
            raise ValueError(f"Unsupported dataset: {dataset_name}")
        
        return self.SUPPORTED_DATASETS[dataset_name].copy()
    
    def list_supported_datasets(self) -> List[str]:
        """
        Get list of supported dataset names.
        
        Returns:
            List[str]: List of supported dataset names
        """
        return list(self.SUPPORTED_DATASETS.keys())
    
    def clear_cache(self, dataset_name: str = None, split: str = None) -> None:
        """
        Clear cached datasets from memory and/or disk.
        
        Args:
            dataset_name: Specific dataset to clear (clears all if None)
            split: Specific split to clear (clears all splits if None)
        """
        import os
        import glob
        
        if dataset_name and split:
            # Clear specific dataset and split
            cache_key = f"{dataset_name}_{split}"
            if cache_key in self._loaded_datasets:
                del self._loaded_datasets[cache_key]
                logger.info(f"Cleared memory cache for: {cache_key}")
            
            cache_file = os.path.join(self.cache_dir, f"{cache_key}.parquet")
            if os.path.exists(cache_file):
                os.remove(cache_file)
                logger.info(f"Cleared disk cache for: {cache_key}")
        
        elif dataset_name:
            # Clear all splits for specific dataset
            keys_to_remove = [k for k in self._loaded_datasets.keys() if k.startswith(f"{dataset_name}_")]
            for key in keys_to_remove:
                del self._loaded_datasets[key]
                logger.info(f"Cleared memory cache for: {key}")
            
            cache_pattern = os.path.join(self.cache_dir, f"{dataset_name}_*.parquet")
            for cache_file in glob.glob(cache_pattern):
                os.remove(cache_file)
                logger.info(f"Cleared disk cache: {cache_file}")
        
        else:
            # Clear all caches
            self._loaded_datasets.clear()
            logger.info("Cleared all memory caches")
            
            cache_pattern = os.path.join(self.cache_dir, "*.parquet")
            for cache_file in glob.glob(cache_pattern):
                os.remove(cache_file)
                logger.info(f"Cleared disk cache: {cache_file}")
    
    def get_cache_info(self) -> Dict[str, Any]:
        """
        Get information about current cache status.
        
        Returns:
            Dictionary with cache information
        """
        import os
        import glob
        
        memory_cached = list(self._loaded_datasets.keys())
        
        cache_pattern = os.path.join(self.cache_dir, "*.parquet")
        disk_cached = [os.path.basename(f).replace('.parquet', '') for f in glob.glob(cache_pattern)]
        
        cache_sizes = {}
        total_size_mb = 0
        for cache_file in glob.glob(cache_pattern):
            size_mb = os.path.getsize(cache_file) / (1024 * 1024)
            cache_sizes[os.path.basename(cache_file)] = f"{size_mb:.1f} MB"
            total_size_mb += size_mb
        
        return {
            'cache_directory': self.cache_dir,
            'memory_cached_datasets': memory_cached,
            'disk_cached_datasets': disk_cached,
            'cache_file_sizes': cache_sizes,
            'total_memory_datasets': len(memory_cached),
            'total_disk_datasets': len(disk_cached),
            'total_cache_size_mb': f"{total_size_mb:.1f} MB"
        }