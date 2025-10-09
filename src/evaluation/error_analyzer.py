"""
Error Analyzer for categorizing and analyzing failure patterns in model predictions.
Analyzes JSON parsing errors, prediction errors, and reasoning consistency issues.
"""

import json
import re
import logging
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
from collections import Counter, defaultdict

logger = logging.getLogger(__name__)


@dataclass
class ErrorPattern:
    """Represents an identified error pattern."""
    category: str
    subcategory: str
    description: str
    count: int
    examples: List[str]
    severity: str  # 'low', 'medium', 'high'
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            'category': self.category,
            'subcategory': self.subcategory,
            'description': self.description,
            'count': self.count,
            'examples': self.examples,
            'severity': self.severity
        }


@dataclass
class PredictionError:
    """Represents a prediction error with context."""
    predicted: int
    actual: int
    review_text: str
    explanation: str
    error_magnitude: int
    error_type: str  # 'underestimate', 'overestimate'
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            'predicted': self.predicted,
            'actual': self.actual,
            'review_text': self.review_text,
            'explanation': self.explanation,
            'error_magnitude': self.error_magnitude,
            'error_type': self.error_type
        }


class ErrorAnalyzer:
    """Analyze and categorize various types of errors in model predictions."""
    
    def __init__(self):
        """Initialize the error analyzer."""
        self.json_error_patterns = {
            'missing_braces': r'missing.*[\{\}]',
            'missing_quotes': r'missing.*["\']',
            'trailing_comma': r'trailing comma',
            'invalid_escape': r'invalid.*escape',
            'unexpected_token': r'unexpected.*token',
            'incomplete_json': r'incomplete|truncated',
        }
        
        self.reasoning_patterns = {
            'contradiction': ['but', 'however', 'although', 'despite'],
            'uncertainty': ['maybe', 'perhaps', 'might', 'could be'],
            'strong_positive': ['excellent', 'amazing', 'fantastic', 'outstanding'],
            'strong_negative': ['terrible', 'awful', 'horrible', 'worst']
        }
    
    def analyze_json_errors(self, responses: List[str]) -> Dict[str, Any]:
        """
        Analyze JSON parsing errors in model responses.
        
        Args:
            responses: List of raw model response strings
            
        Returns:
            Dictionary with error analysis results
        """
        error_analysis = {
            'total_responses': len(responses),
            'valid_json': 0,
            'invalid_json': 0,
            'error_patterns': defaultdict(list),
            'error_categories': Counter(),
            'sample_errors': []
        }
        
        for i, response in enumerate(responses):
            try:
                # Use the same JSON extraction logic as the response parser
                from ..prompts.response_parser import ResponseParser
                parser = ResponseParser()
                extracted_json = parser.extract_json_from_response(response)
                if extracted_json:
                    json.loads(extracted_json)
                    error_analysis['valid_json'] += 1
                else:
                    raise json.JSONDecodeError("No JSON found", response, 0)
            except json.JSONDecodeError as e:
                error_analysis['invalid_json'] += 1
                
                # Categorize the error
                error_msg = str(e).lower()
                category = self._categorize_json_error(error_msg)
                error_analysis['error_categories'][category] += 1
                
                # Store sample errors
                if len(error_analysis['sample_errors']) < 10:
                    error_analysis['sample_errors'].append({
                        'index': i,
                        'error': str(e),
                        'category': category,
                        'response_preview': response[:200] + '...' if len(response) > 200 else response
                    })
                
                # Store examples for each pattern
                error_analysis['error_patterns'][category].append({
                    'index': i,
                    'error': str(e),
                    'response': response[:100] + '...' if len(response) > 100 else response
                })
        
        # Calculate error rates
        total = error_analysis['total_responses']
        error_analysis['compliance_rate'] = error_analysis['valid_json'] / total if total > 0 else 0
        error_analysis['json_compliance_rate'] = error_analysis['compliance_rate']  # Alias for consistency
        error_analysis['error_rate'] = error_analysis['invalid_json'] / total if total > 0 else 0
        
        logger.info(f"JSON error analysis: {error_analysis['invalid_json']}/{total} errors "
                   f"({error_analysis['error_rate']:.2%} error rate)")
        
        return dict(error_analysis)
    
    def analyze_prediction_errors(self, predictions: List[int], labels: List[int], 
                                review_texts: List[str], explanations: List[str] = None) -> Dict[str, Any]:
        """
        Analyze prediction errors and identify patterns.
        
        Args:
            predictions: List of predicted star ratings
            labels: List of ground truth star ratings
            review_texts: List of review texts
            explanations: Optional list of model explanations
            
        Returns:
            Dictionary with prediction error analysis
        """
        if explanations is None:
            explanations = [''] * len(predictions)
        
        prediction_errors = []
        error_magnitudes = []
        error_types = Counter()
        
        for i, (pred, actual) in enumerate(zip(predictions, labels)):
            if pred != actual:
                error_magnitude = abs(pred - actual)
                error_type = 'overestimate' if pred > actual else 'underestimate'
                
                error = PredictionError(
                    predicted=pred,
                    actual=actual,
                    review_text=review_texts[i] if i < len(review_texts) else '',
                    explanation=explanations[i] if i < len(explanations) else '',
                    error_magnitude=error_magnitude,
                    error_type=error_type
                )
                
                prediction_errors.append(error)
                error_magnitudes.append(error_magnitude)
                error_types[error_type] += 1
        
        # Analyze error patterns
        analysis = {
            'total_predictions': len(predictions),
            'correct_predictions': len(predictions) - len(prediction_errors),
            'incorrect_predictions': len(prediction_errors),
            'accuracy': (len(predictions) - len(prediction_errors)) / len(predictions) if predictions else 0,
            'error_types': dict(error_types),
            'error_magnitudes': {
                'mean': sum(error_magnitudes) / len(error_magnitudes) if error_magnitudes else 0,
                'max': max(error_magnitudes) if error_magnitudes else 0,
                'distribution': Counter(error_magnitudes)
            },
            'severe_errors': [e.to_dict() for e in prediction_errors if e.error_magnitude >= 3],
            'sample_errors': [e.to_dict() for e in prediction_errors[:10]]  # First 10 errors as samples
        }
        
        # Analyze error patterns by star rating
        analysis['errors_by_true_rating'] = self._analyze_errors_by_rating(prediction_errors, 'actual')
        analysis['errors_by_predicted_rating'] = self._analyze_errors_by_rating(prediction_errors, 'predicted')
        
        logger.info(f"Prediction error analysis: {len(prediction_errors)}/{len(predictions)} errors "
                   f"({len(prediction_errors)/len(predictions):.2%} error rate)")
        
        return analysis
    
    def analyze_reasoning_consistency(self, responses: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Analyze consistency between reasoning and final predictions in chain-of-thought responses.
        
        Args:
            responses: List of parsed response dictionaries with 'reasoning', 'stars', 'explanation'
            
        Returns:
            Dictionary with reasoning consistency analysis
        """
        consistency_analysis = {
            'total_responses': len(responses),
            'responses_with_reasoning': 0,
            'consistent_responses': 0,
            'inconsistent_responses': 0,
            'consistency_rate': 0.0,
            'inconsistency_patterns': [],
            'sample_inconsistencies': []
        }
        
        for i, response in enumerate(responses):
            reasoning = response.get('reasoning', '')
            stars = response.get('stars', 0)
            explanation = response.get('explanation', '')
            
            if not reasoning:
                continue
                
            consistency_analysis['responses_with_reasoning'] += 1
            
            # Check for reasoning-prediction consistency
            is_consistent, inconsistency_type = self._check_reasoning_consistency(reasoning, stars)
            
            if is_consistent:
                consistency_analysis['consistent_responses'] += 1
            else:
                consistency_analysis['inconsistent_responses'] += 1
                
                # Store sample inconsistencies
                if len(consistency_analysis['sample_inconsistencies']) < 10:
                    consistency_analysis['sample_inconsistencies'].append({
                        'index': i,
                        'reasoning': reasoning[:200] + '...' if len(reasoning) > 200 else reasoning,
                        'predicted_stars': stars,
                        'inconsistency_type': inconsistency_type,
                        'explanation': explanation[:100] + '...' if len(explanation) > 100 else explanation
                    })
        
        # Calculate consistency rate
        if consistency_analysis['responses_with_reasoning'] > 0:
            consistency_analysis['consistency_rate'] = (
                consistency_analysis['consistent_responses'] / 
                consistency_analysis['responses_with_reasoning']
            )
        
        logger.info(f"Reasoning consistency: {consistency_analysis['consistent_responses']}/"
                   f"{consistency_analysis['responses_with_reasoning']} consistent "
                   f"({consistency_analysis['consistency_rate']:.2%})")
        
        return consistency_analysis
    
    def generate_error_report(self, json_errors: Dict, prediction_errors: Dict, 
                            reasoning_errors: Dict = None) -> Dict[str, Any]:
        """
        Generate comprehensive error analysis report.
        
        Args:
            json_errors: Results from analyze_json_errors
            prediction_errors: Results from analyze_prediction_errors
            reasoning_errors: Optional results from analyze_reasoning_consistency
            
        Returns:
            Comprehensive error report
        """
        report = {
            'summary': {
                'total_responses': json_errors.get('total_responses', 0),
                'json_compliance_rate': json_errors.get('json_compliance_rate', 0),
                'prediction_accuracy': prediction_errors.get('accuracy', 0),
                'reasoning_consistency_rate': reasoning_errors.get('consistency_rate', 0) if reasoning_errors else None
            },
            'json_errors': json_errors,
            'prediction_errors': prediction_errors,
            'reasoning_errors': reasoning_errors,
            'recommendations': self._generate_recommendations(json_errors, prediction_errors, reasoning_errors)
        }
        
        logger.info("Generated comprehensive error analysis report")
        return report
    
    def _categorize_json_error(self, error_msg: str) -> str:
        """Categorize JSON error based on error message."""
        for pattern_name, pattern in self.json_error_patterns.items():
            if re.search(pattern, error_msg):
                return pattern_name
        return 'other'
    
    def _analyze_errors_by_rating(self, errors: List[PredictionError], rating_type: str) -> Dict[int, int]:
        """Analyze error distribution by star rating."""
        rating_errors = Counter()
        for error in errors:
            rating = getattr(error, rating_type)
            rating_errors[rating] += 1
        return dict(rating_errors)
    
    def _check_reasoning_consistency(self, reasoning: str, predicted_stars: int) -> Tuple[bool, str]:
        """
        Check if reasoning is consistent with predicted star rating.
        
        Returns:
            Tuple of (is_consistent, inconsistency_type)
        """
        reasoning_lower = reasoning.lower()
        
        # Check for contradictory language
        if predicted_stars >= 4:  # Positive prediction
            negative_indicators = ['bad', 'terrible', 'awful', 'horrible', 'worst', 'hate', 'disappointed']
            if any(indicator in reasoning_lower for indicator in negative_indicators):
                return False, 'positive_prediction_negative_reasoning'
        
        elif predicted_stars <= 2:  # Negative prediction
            positive_indicators = ['good', 'great', 'excellent', 'amazing', 'love', 'fantastic', 'wonderful']
            if any(indicator in reasoning_lower for indicator in positive_indicators):
                return False, 'negative_prediction_positive_reasoning'
        
        # Check for explicit contradictions
        contradiction_patterns = [
            (r'positive.*but.*negative', 'explicit_contradiction'),
            (r'good.*however.*bad', 'explicit_contradiction'),
            (r'excellent.*although.*poor', 'explicit_contradiction')
        ]
        
        for pattern, inconsistency_type in contradiction_patterns:
            if re.search(pattern, reasoning_lower):
                return False, inconsistency_type
        
        return True, 'consistent'
    
    def _generate_recommendations(self, json_errors: Dict, prediction_errors: Dict, 
                                reasoning_errors: Dict = None) -> List[str]:
        """Generate recommendations based on error analysis."""
        recommendations = []
        
        # JSON error recommendations
        if json_errors.get('error_rate', 0) > 0.1:  # More than 10% JSON errors
            recommendations.append("High JSON error rate detected. Consider improving prompt clarity and examples.")
            
            top_json_error = max(json_errors.get('error_categories', {}), 
                               key=json_errors.get('error_categories', {}).get, default=None)
            if top_json_error:
                recommendations.append(f"Most common JSON error: {top_json_error}. Focus on addressing this pattern.")
        
        # Prediction error recommendations
        if prediction_errors.get('accuracy', 1) < 0.7:  # Less than 70% accuracy
            recommendations.append("Low prediction accuracy detected. Consider few-shot prompting or prompt refinement.")
        
        error_types = prediction_errors.get('error_types', {})
        if error_types.get('overestimate', 0) > error_types.get('underestimate', 0) * 2:
            recommendations.append("Model tends to overestimate ratings. Consider adjusting prompt to be more critical.")
        elif error_types.get('underestimate', 0) > error_types.get('overestimate', 0) * 2:
            recommendations.append("Model tends to underestimate ratings. Consider adjusting prompt to be more positive.")
        
        # Reasoning consistency recommendations
        if reasoning_errors and reasoning_errors.get('consistency_rate', 1) < 0.8:
            recommendations.append("Low reasoning consistency detected. Consider improving chain-of-thought prompts.")
        
        return recommendations