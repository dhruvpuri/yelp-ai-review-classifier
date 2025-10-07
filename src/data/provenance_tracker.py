"""
DataProvenanceTracker with SHA256 hashing for dataset integrity
"""

import hashlib
import json
import logging
from typing import Dict, Any, List, Optional
from datasets import Dataset
from datetime import datetime

logger = logging.getLogger(__name__)


class DataProvenanceTracker:
    """Tracks dataset provenance and integrity using SHA256 hashing."""
    
    def __init__(self):
        """Initialize the DataProvenanceTracker."""
        self.provenance_records = {}
    
    def compute_dataset_hash(self, dataset: Dataset, include_metadata: bool = True) -> str:
        """
        Compute SHA256 hash of a dataset for integrity verification.
        
        Args:
            dataset: Dataset to hash
            include_metadata: Whether to include metadata in hash
            
        Returns:
            str: SHA256 hash of the dataset
        """
        logger.info(f"Computing hash for dataset with {len(dataset)} samples")
        
        # Create a deterministic representation of the dataset
        hash_data = []
        
        # Sort column names for consistent ordering
        columns = sorted(dataset.column_names)
        
        # Add each sample to hash data
        for i in range(len(dataset)):
            sample = dataset[i]
            # Create ordered sample data
            sample_data = {}
            for col in columns:
                value = sample[col]
                # Convert to string for consistent hashing
                if isinstance(value, (int, float, bool)):
                    sample_data[col] = str(value)
                elif isinstance(value, str):
                    sample_data[col] = value
                else:
                    sample_data[col] = str(value)
            
            hash_data.append(sample_data)
        
        # Add metadata if requested
        if include_metadata:
            metadata = {
                'num_samples': len(dataset),
                'columns': columns,
                'dataset_features': str(dataset.features) if hasattr(dataset, 'features') else None
            }
            hash_data.append({'_metadata': metadata})
        
        # Convert to JSON string with sorted keys for deterministic output
        json_str = json.dumps(hash_data, sort_keys=True, separators=(',', ':'))
        
        # Compute SHA256 hash
        hash_obj = hashlib.sha256(json_str.encode('utf-8'))
        dataset_hash = hash_obj.hexdigest()
        
        logger.info(f"Dataset hash computed: {dataset_hash[:16]}...")
        return dataset_hash
    
    def verify_dataset_integrity(self, dataset: Dataset, expected_hash: str) -> bool:
        """
        Verify dataset integrity against expected hash.
        
        Args:
            dataset: Dataset to verify
            expected_hash: Expected SHA256 hash
            
        Returns:
            bool: True if integrity check passes
        """
        logger.info(f"Verifying dataset integrity against hash: {expected_hash[:16]}...")
        
        try:
            current_hash = self.compute_dataset_hash(dataset)
            is_valid = current_hash == expected_hash
            
            if is_valid:
                logger.info("Dataset integrity verification PASSED")
            else:
                logger.error(f"Dataset integrity verification FAILED")
                logger.error(f"Expected: {expected_hash}")
                logger.error(f"Actual:   {current_hash}")
            
            return is_valid
            
        except Exception as e:
            logger.error(f"Error during integrity verification: {str(e)}")
            return False
    
    def create_provenance_record(self, 
                                dataset: Dataset,
                                dataset_name: str,
                                split: str,
                                preprocessing_steps: Optional[List[str]] = None,
                                sampling_info: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Create a comprehensive provenance record for a dataset.
        
        Args:
            dataset: Dataset to create record for
            dataset_name: Name of the source dataset
            split: Dataset split (train/test)
            preprocessing_steps: List of preprocessing steps applied
            sampling_info: Information about sampling if applied
            
        Returns:
            Dict: Provenance record
        """
        logger.info(f"Creating provenance record for {dataset_name} ({split})")
        
        # Compute dataset hash
        dataset_hash = self.compute_dataset_hash(dataset)
        
        # Create provenance record
        record = {
            'dataset_name': dataset_name,
            'split': split,
            'hash': dataset_hash,
            'timestamp': datetime.now().isoformat(),
            'num_samples': len(dataset),
            'columns': dataset.column_names,
            'preprocessing_steps': preprocessing_steps or [],
            'sampling_info': sampling_info,
            'features': str(dataset.features) if hasattr(dataset, 'features') else None
        }
        
        # Add class distribution if stars column exists
        if 'stars' in dataset.column_names:
            stars_list = dataset['stars']
            class_counts = {}
            for star in stars_list:
                class_counts[star] = class_counts.get(star, 0) + 1
            record['class_distribution'] = class_counts
        
        # Store the record
        record_key = f"{dataset_name}_{split}_{dataset_hash[:8]}"
        self.provenance_records[record_key] = record
        
        logger.info(f"Provenance record created: {record_key}")
        return record
    
    def get_provenance_record(self, record_key: str) -> Optional[Dict[str, Any]]:
        """
        Get a provenance record by key.
        
        Args:
            record_key: Key of the provenance record
            
        Returns:
            Dict or None: Provenance record if found
        """
        return self.provenance_records.get(record_key)
    
    def list_provenance_records(self) -> List[str]:
        """
        List all provenance record keys.
        
        Returns:
            List[str]: List of record keys
        """
        return list(self.provenance_records.keys())
    
    def export_provenance_records(self, filepath: str):
        """
        Export all provenance records to a JSON file.
        
        Args:
            filepath: Path to save the records
        """
        try:
            with open(filepath, 'w') as f:
                json.dump(self.provenance_records, f, indent=2, sort_keys=True)
            logger.info(f"Provenance records exported to {filepath}")
        except Exception as e:
            logger.error(f"Failed to export provenance records: {str(e)}")
            raise
    
    def import_provenance_records(self, filepath: str):
        """
        Import provenance records from a JSON file.
        
        Args:
            filepath: Path to load the records from
        """
        try:
            with open(filepath, 'r') as f:
                imported_records = json.load(f)
            
            self.provenance_records.update(imported_records)
            logger.info(f"Imported {len(imported_records)} provenance records from {filepath}")
        except Exception as e:
            logger.error(f"Failed to import provenance records: {str(e)}")
            raise
    
    def validate_hash_consistency(self, dataset: Dataset, num_trials: int = 3) -> bool:
        """
        Validate that hash computation is consistent across multiple runs.
        
        Args:
            dataset: Dataset to test
            num_trials: Number of trials to run
            
        Returns:
            bool: True if hash computation is consistent
        """
        logger.info(f"Testing hash consistency with {num_trials} trials")
        
        hashes = []
        for i in range(num_trials):
            hash_value = self.compute_dataset_hash(dataset)
            hashes.append(hash_value)
        
        # Check if all hashes are identical
        first_hash = hashes[0]
        is_consistent = all(h == first_hash for h in hashes[1:])
        
        if is_consistent:
            logger.info("Hash consistency test PASSED")
        else:
            logger.error("Hash consistency test FAILED")
            logger.error(f"Hashes: {hashes}")
        
        return is_consistent
    
    def compare_datasets(self, dataset1: Dataset, dataset2: Dataset) -> Dict[str, Any]:
        """
        Compare two datasets and return detailed comparison.
        
        Args:
            dataset1: First dataset
            dataset2: Second dataset
            
        Returns:
            Dict: Comparison results
        """
        logger.info("Comparing two datasets")
        
        hash1 = self.compute_dataset_hash(dataset1)
        hash2 = self.compute_dataset_hash(dataset2)
        
        comparison = {
            'are_identical': hash1 == hash2,
            'hash1': hash1,
            'hash2': hash2,
            'size1': len(dataset1),
            'size2': len(dataset2),
            'columns1': dataset1.column_names,
            'columns2': dataset2.column_names,
            'same_size': len(dataset1) == len(dataset2),
            'same_columns': dataset1.column_names == dataset2.column_names
        }
        
        # Add class distribution comparison if both have stars
        if 'stars' in dataset1.column_names and 'stars' in dataset2.column_names:
            def get_class_dist(dataset):
                stars_list = dataset['stars']
                class_counts = {}
                for star in stars_list:
                    class_counts[star] = class_counts.get(star, 0) + 1
                return class_counts
            
            dist1 = get_class_dist(dataset1)
            dist2 = get_class_dist(dataset2)
            
            comparison['class_distribution1'] = dist1
            comparison['class_distribution2'] = dist2
            comparison['same_class_distribution'] = dist1 == dist2
        
        return comparison