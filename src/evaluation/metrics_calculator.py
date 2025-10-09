"""
Metrics Calculator for evaluation of model predictions.
Implements accuracy and macro-F1 computation for multi-class classification.
"""

import numpy as np
from typing import List, Dict, Any, Optional
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
import logging

logger = logging.getLogger(__name__)


class MetricsCalculator:
    """Calculate various metrics for model evaluation."""
    
    def __init__(self):
        """Initialize the metrics calculator."""
        self.supported_metrics = ['accuracy', 'macro_f1', 'confusion_matrix', 'classification_report']
    
    def compute_accuracy(self, predictions: List[int], labels: List[int]) -> float:
        """
        Compute accuracy score by comparing AI predictions to human labels.
        
        Accuracy = (Number of Correct Predictions) / (Total Number of Predictions)
        
        For example:
        - AI predicts: [5, 4, 3, 2, 1] 
        - Humans said: [5, 4, 2, 2, 1]
        - Correct: [✓, ✓, ✗, ✓, ✓] = 4 out of 5 = 80% accuracy
        
        This is the most important metric - it tells us how often the AI gets the right answer.
        
        Args:
            predictions: List of AI-predicted star ratings (1-5) 
            labels: List of human-labeled star ratings (1-5) from the dataset
            
        Returns:
            Accuracy score as float between 0.0 (0% correct) and 1.0 (100% correct)
            
        Raises:
            ValueError: If predictions and labels have different lengths or are empty
        """
        if len(predictions) != len(labels):
            raise ValueError(f"Predictions ({len(predictions)}) and labels ({len(labels)}) must have same length")
        
        if not predictions or not labels:
            raise ValueError("Predictions and labels cannot be empty")
        
        # Validate star ratings are in valid range
        valid_ratings = set(range(1, 6))
        for pred in predictions:
            if pred not in valid_ratings:
                logger.warning(f"Invalid prediction value: {pred}. Expected 1-5.")
        
        for label in labels:
            if label not in valid_ratings:
                logger.warning(f"Invalid label value: {label}. Expected 1-5.")
        
        accuracy = accuracy_score(labels, predictions)
        logger.info(f"Computed accuracy: {accuracy:.4f}")
        return accuracy
    
    def compute_macro_f1(self, predictions: List[int], labels: List[int]) -> float:
        """
        Compute macro-averaged F1 score for balanced evaluation across all star ratings.
        
        F1 score balances precision and recall. Macro-averaging means we calculate F1 for each 
        star rating (1-star, 2-star, etc.) separately, then average them. This prevents the 
        model from just getting good at predicting common ratings (like 4-5 stars) while 
        ignoring rare ones (like 1-2 stars).
        
        This is important because:
        - Simple accuracy can be misleading if dataset is imbalanced
        - We want the AI to be good at recognizing ALL types of reviews
        - Business needs to catch negative reviews (1-2 stars) just as well as positive ones
        
        Args:
            predictions: List of AI-predicted star ratings (1-5)
            labels: List of ground truth star ratings (1-5)
            
        Returns:
            Macro F1 score as float between 0 and 1
        """
        if len(predictions) != len(labels):
            raise ValueError(f"Predictions ({len(predictions)}) and labels ({len(labels)}) must have same length")
        
        if not predictions or not labels:
            raise ValueError("Predictions and labels cannot be empty")
        
        # Use labels parameter to specify all possible classes (1-5 stars)
        macro_f1 = f1_score(labels, predictions, average='macro', labels=[1, 2, 3, 4, 5], zero_division=0)
        logger.info(f"Computed macro F1: {macro_f1:.4f}")
        return macro_f1
    
    def compute_confusion_matrix(self, predictions: List[int], labels: List[int]) -> np.ndarray:
        """
        Compute confusion matrix for star ratings.
        
        Args:
            predictions: List of predicted star ratings (1-5)
            labels: List of ground truth star ratings (1-5)
            
        Returns:
            5x5 confusion matrix as numpy array
        """
        if len(predictions) != len(labels):
            raise ValueError(f"Predictions ({len(predictions)}) and labels ({len(labels)}) must have same length")
        
        # Ensure we get a 5x5 matrix for all star ratings
        cm = confusion_matrix(labels, predictions, labels=[1, 2, 3, 4, 5])
        logger.info(f"Computed confusion matrix shape: {cm.shape}")
        return cm
    
    def compute_classification_report(self, predictions: List[int], labels: List[int]) -> Dict[str, Any]:
        """
        Compute detailed classification report.
        
        Args:
            predictions: List of predicted star ratings (1-5)
            labels: List of ground truth star ratings (1-5)
            
        Returns:
            Classification report as dictionary
        """
        if len(predictions) != len(labels):
            raise ValueError(f"Predictions ({len(predictions)}) and labels ({len(labels)}) must have same length")
        
        report = classification_report(
            labels, predictions, 
            labels=[1, 2, 3, 4, 5],
            target_names=['1-star', '2-star', '3-star', '4-star', '5-star'],
            output_dict=True,
            zero_division=0
        )
        logger.info("Computed detailed classification report")
        return report
    
    def compute_all_metrics(self, predictions: List[int], labels: List[int]) -> Dict[str, Any]:
        """
        Compute all available metrics.
        
        Args:
            predictions: List of predicted star ratings (1-5)
            labels: List of ground truth star ratings (1-5)
            
        Returns:
            Dictionary containing all computed metrics
        """
        metrics = {}
        
        try:
            metrics['accuracy'] = self.compute_accuracy(predictions, labels)
            metrics['macro_f1'] = self.compute_macro_f1(predictions, labels)
            metrics['confusion_matrix'] = self.compute_confusion_matrix(predictions, labels).tolist()
            metrics['classification_report'] = self.compute_classification_report(predictions, labels)
            
            logger.info("Successfully computed all metrics")
            
        except Exception as e:
            logger.error(f"Error computing metrics: {e}")
            raise
        
        return metrics
    
    def evaluate_json_compliance(self, responses: List[str]) -> Dict[str, Any]:
        """
        Evaluate JSON compliance rate of model responses.
        
        Args:
            responses: List of raw model response strings
            
        Returns:
            Dictionary with compliance metrics
        """
        from ..prompts.response_parser import ResponseParser
        
        parser = ResponseParser()
        total_responses = len(responses)
        valid_json_count = 0
        parsing_errors = []
        
        for i, response in enumerate(responses):
            # Use our response parser that handles markdown code blocks
            result = parser.parse_response_comprehensive(response, "zero_shot")
            
            if result.is_valid_json:
                valid_json_count += 1
            else:
                parsing_errors.append({
                    'index': i,
                    'response': response[:100] + '...' if len(response) > 100 else response,
                    'error': result.error_message,
                    'error_category': result.error_category.value if result.error_category else 'unknown'
                })
        
        compliance_rate = valid_json_count / total_responses if total_responses > 0 else 0
        
        compliance_metrics = {
            'total_responses': total_responses,
            'valid_json_count': valid_json_count,
            'compliance_rate': compliance_rate,
            'parsing_errors': parsing_errors[:5],  # Keep only first 5 errors for logging
            'error_count': len(parsing_errors)
        }
        
        logger.info(f"JSON compliance rate: {compliance_rate:.4f} ({valid_json_count}/{total_responses})")
        
        return compliance_metrics