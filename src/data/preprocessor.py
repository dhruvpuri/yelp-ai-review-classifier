"""
DataPreprocessor for text cleaning and standardization
"""

import logging
import re
from typing import List, Dict, Any
from datasets import Dataset

logger = logging.getLogger(__name__)


class DataPreprocessor:
    """Handles text cleaning and standardization for review data."""
    
    def __init__(self, 
                 remove_html: bool = True,
                 normalize_whitespace: bool = True,
                 remove_extra_newlines: bool = True,
                 min_length: int = 10,
                 max_length: int = 5000):
        """
        Initialize the DataPreprocessor.
        
        Args:
            remove_html: Whether to remove HTML tags
            normalize_whitespace: Whether to normalize whitespace
            remove_extra_newlines: Whether to remove extra newlines
            min_length: Minimum text length (characters)
            max_length: Maximum text length (characters)
        """
        self.remove_html = remove_html
        self.normalize_whitespace = normalize_whitespace
        self.remove_extra_newlines = remove_extra_newlines
        self.min_length = min_length
        self.max_length = max_length
        
        # Compile regex patterns for efficiency
        self.html_pattern = re.compile(r'<[^>]+>')
        self.whitespace_pattern = re.compile(r'\s+')
        self.newline_pattern = re.compile(r'\n\s*\n')
    
    def clean_text(self, text: str) -> str:
        """
        Clean and standardize a single text string.
        
        Args:
            text: Raw text to clean
            
        Returns:
            str: Cleaned text
        """
        if not isinstance(text, str):
            return str(text) if text is not None else ""
        
        cleaned = text
        
        # Remove HTML tags
        if self.remove_html:
            cleaned = self.html_pattern.sub(' ', cleaned)
        
        # Remove extra newlines
        if self.remove_extra_newlines:
            cleaned = self.newline_pattern.sub('\n', cleaned)
        
        # Normalize whitespace
        if self.normalize_whitespace:
            cleaned = self.whitespace_pattern.sub(' ', cleaned)
        
        # Strip leading/trailing whitespace
        cleaned = cleaned.strip()
        
        return cleaned
    
    def preprocess_dataset(self, dataset: Dataset) -> Dataset:
        """
        Preprocess an entire dataset.
        
        Args:
            dataset: Dataset to preprocess
            
        Returns:
            Dataset: Preprocessed dataset
        """
        logger.info(f"Preprocessing dataset with {len(dataset)} samples")
        
        def preprocess_sample(sample):
            # Clean the text
            cleaned_text = self.clean_text(sample['text'])
            
            # Add metadata about preprocessing
            sample_processed = sample.copy()
            sample_processed['text'] = cleaned_text
            sample_processed['text_length'] = len(cleaned_text)
            sample_processed['is_valid_length'] = (
                self.min_length <= len(cleaned_text) <= self.max_length
            )
            
            return sample_processed
        
        # Apply preprocessing
        processed_dataset = dataset.map(preprocess_sample)
        
        # Log preprocessing statistics
        original_count = len(dataset)
        valid_length_count = sum(processed_dataset['is_valid_length'])
        
        logger.info(f"Preprocessing complete: {original_count} samples processed")
        logger.info(f"Valid length samples: {valid_length_count}/{original_count} "
                   f"({valid_length_count/original_count*100:.1f}%)")
        
        return processed_dataset
    
    def filter_by_length(self, dataset: Dataset) -> Dataset:
        """
        Filter dataset to keep only samples with valid text length.
        
        Args:
            dataset: Dataset to filter
            
        Returns:
            Dataset: Filtered dataset
        """
        if 'is_valid_length' not in dataset.column_names:
            # If not preprocessed yet, preprocess first
            dataset = self.preprocess_dataset(dataset)
        
        original_count = len(dataset)
        filtered_dataset = dataset.filter(lambda x: x['is_valid_length'])
        filtered_count = len(filtered_dataset)
        
        logger.info(f"Length filtering: kept {filtered_count}/{original_count} samples "
                   f"({filtered_count/original_count*100:.1f}%)")
        
        return filtered_dataset
    
    def get_text_statistics(self, dataset: Dataset) -> Dict[str, Any]:
        """
        Get statistics about text lengths in the dataset.
        
        Args:
            dataset: Dataset to analyze
            
        Returns:
            Dict: Text statistics
        """
        if 'text_length' not in dataset.column_names:
            # Calculate lengths if not available
            lengths = [len(sample['text']) for sample in dataset]
        else:
            lengths = dataset['text_length']
        
        if not lengths:
            return {'count': 0}
        
        lengths_sorted = sorted(lengths)
        n = len(lengths_sorted)
        
        stats = {
            'count': n,
            'min_length': min(lengths_sorted),
            'max_length': max(lengths_sorted),
            'mean_length': sum(lengths_sorted) / n,
            'median_length': lengths_sorted[n // 2],
            'q25_length': lengths_sorted[n // 4],
            'q75_length': lengths_sorted[3 * n // 4],
            'valid_length_count': sum(1 for l in lengths_sorted 
                                    if self.min_length <= l <= self.max_length),
        }
        
        stats['valid_length_percentage'] = (
            stats['valid_length_count'] / stats['count'] * 100
        )
        
        return stats
    
    def validate_dataset_format(self, dataset: Dataset) -> Dict[str, Any]:
        """
        Validate that dataset has the expected format and content.
        
        Args:
            dataset: Dataset to validate
            
        Returns:
            Dict: Validation results
        """
        validation_results = {
            'is_valid': True,
            'errors': [],
            'warnings': [],
            'sample_count': len(dataset),
            'columns': dataset.column_names
        }
        
        # Check required columns
        required_columns = ['text', 'stars']
        missing_columns = [col for col in required_columns 
                          if col not in dataset.column_names]
        
        if missing_columns:
            validation_results['is_valid'] = False
            validation_results['errors'].append(
                f"Missing required columns: {missing_columns}"
            )
        
        if validation_results['is_valid']:
            # Check data types and ranges
            try:
                # Sample a few records for validation
                sample_size = min(100, len(dataset))
                sample_indices = list(range(0, len(dataset), len(dataset) // sample_size))[:sample_size]
                
                for idx in sample_indices:
                    sample = dataset[idx]
                    
                    # Validate text field
                    if not isinstance(sample['text'], str):
                        validation_results['warnings'].append(
                            f"Non-string text at index {idx}: {type(sample['text'])}"
                        )
                    
                    # Validate stars field
                    if not isinstance(sample['stars'], int) or not (1 <= sample['stars'] <= 5):
                        validation_results['errors'].append(
                            f"Invalid stars value at index {idx}: {sample['stars']}"
                        )
                        validation_results['is_valid'] = False
                        
            except Exception as e:
                validation_results['is_valid'] = False
                validation_results['errors'].append(f"Validation error: {str(e)}")
        
        return validation_results