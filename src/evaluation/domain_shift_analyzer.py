"""
Domain Shift Analyzer for testing model performance across different domains.
Evaluates cross-domain performance degradation and provides mitigation strategies.
"""

import logging
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime
import json

from ..data.data_manager import DataManager
from ..experiments.experiment_controller import ClassificationExperimentController, ExperimentConfig
from .evaluation_engine import EvaluationEngine, EvaluationResult

logger = logging.getLogger(__name__)


@dataclass
class DomainShiftResult:
    """Results from domain shift testing."""
    source_domain: str
    target_domain: str
    source_performance: Dict[str, float]
    target_performance: Dict[str, float]
    performance_degradation: Dict[str, float]
    degradation_analysis: Dict[str, Any]
    failure_examples: List[Dict[str, Any]]
    mitigation_suggestions: List[str]
    timestamp: datetime


# Removed DomainShiftSummary wrapper class - using ExperimentResult instead


class DomainShiftAnalyzer:
    """
    Analyzer for testing model robustness across different domains.
    Tests performance degradation when applying models trained on one domain to another.
    """
    
    def __init__(self, 
                 experiment_controller: ClassificationExperimentController,
                 data_manager: Optional[DataManager] = None,
                 evaluation_engine: Optional[EvaluationEngine] = None):
        """
        Initialize domain shift analyzer.
        
        Args:
            experiment_controller: Controller for running experiments
            data_manager: Data management component
            evaluation_engine: Evaluation component
        """
        self.experiment_controller = experiment_controller
        self.data_manager = data_manager or DataManager()
        self.evaluation_engine = evaluation_engine or EvaluationEngine()
        
        # Domain mappings for cross-domain testing
        self.domain_mappings = {
            'yelp_review_full': {
                'name': 'Yelp Reviews',
                'type': 'restaurant_reviews',
                'star_range': (1, 5)
            },
            'amazon_polarity': {
                'name': 'Amazon Reviews',
                'type': 'product_reviews',
                'star_range': (1, 5)  # Mapped from binary to 1/5 stars
            },
            'imdb': {
                'name': 'IMDB Reviews',
                'type': 'movie_reviews',
                'star_range': (1, 5)  # Mapped from binary to 1/5 stars
            }
        }
        
        logger.info("Domain shift analyzer initialized")
    
    async def run_domain_shift_analysis(self, 
                                      source_domain: str = 'yelp',
                                      target_domains: List[str] = None,
                                      sample_size: int = 50,
                                      prompt_type: str = 'zero_shot',
                                      source_dataset: str = None,
                                      target_datasets: List[str] = None,
                                      **kwargs) -> Dict[str, Any]:
        """
        Run domain shift analysis comparing performance across domains.
        Returns a single dictionary with all results for orchestrator compatibility.
        """
        # Handle both parameter naming conventions
        if source_dataset:
            source_domain = source_dataset.replace('_review_full', '').replace('_', '')
        if target_datasets:
            target_domains = target_datasets
        if target_domains is None:
            target_domains = ['amazon_polarity', 'imdb']
            
        # Get the list results from cross-domain evaluation
        results_list = await self.run_cross_domain_evaluation(
            source_domain=f"{source_domain}_review_full" if source_domain == 'yelp' else source_domain,
            target_domains=target_domains,
            prompt_type=prompt_type,
            sample_size=sample_size
        )
        
        # Convert list to dictionary format for orchestrator
        domain_shift_summary = {
            'source_domain': source_domain,
            'target_domains': target_domains,
            'sample_size': sample_size,
            'prompt_type': prompt_type,
            'results': {},
            'summary': {
                'total_domains_tested': len(target_domains),
                'successful_domains': len(results_list),
                'average_accuracy_drop': 0.0,
                'average_f1_drop': 0.0
            },
            'timestamp': datetime.now().isoformat()
        }
        
        # Process results if any
        if results_list:
            accuracy_drops = []
            f1_drops = []
            
            for result in results_list:
                if hasattr(result, 'target_domain'):
                    domain_name = result.target_domain
                    domain_shift_summary['results'][domain_name] = {
                        'accuracy_drop': result.performance_degradation.get('accuracy_drop', 0.0),
                        'f1_drop': result.performance_degradation.get('f1_drop', 0.0),
                        'target_accuracy': result.target_performance.get('accuracy', 0.0),
                        'source_accuracy': result.source_performance.get('accuracy', 0.0)
                    }
                    accuracy_drops.append(result.performance_degradation.get('accuracy_drop', 0.0))
                    f1_drops.append(result.performance_degradation.get('f1_drop', 0.0))
            
            if accuracy_drops:
                domain_shift_summary['summary']['average_accuracy_drop'] = sum(accuracy_drops) / len(accuracy_drops)
                domain_shift_summary['summary']['average_f1_drop'] = sum(f1_drops) / len(f1_drops)
        
        # Return the dictionary directly - orchestrator will handle serialization
        return domain_shift_summary
    
    async def run_cross_domain_evaluation(self,
                                        source_domain: str,
                                        target_domains: List[str],
                                        prompt_type: str = "zero_shot",
                                        sample_size: int = 25,
                                        **experiment_kwargs) -> List[DomainShiftResult]:
        """
        Run cross-domain evaluation testing.
        
        Args:
            source_domain: Source domain dataset name (e.g., 'yelp_review_full')
            target_domains: List of target domain dataset names
            prompt_type: Type of prompting to use
            sample_size: Number of samples per domain
            **experiment_kwargs: Additional experiment configuration
            
        Returns:
            List of DomainShiftResult objects for each target domain
        """
        logger.info(f"Starting cross-domain evaluation from {source_domain} to {target_domains}")
        
        results = []
        
        # First, establish baseline performance on source domain
        logger.info(f"Establishing baseline performance on source domain: {source_domain}")
        
        # Import here to avoid circular imports
        from ..experiments.experiment_controller import ExperimentConfig
        
        source_config = ExperimentConfig(
            experiment_name=f"domain_shift_baseline_{source_domain}",
            dataset_name=source_domain,
            sample_size=sample_size,
            prompt_type=prompt_type
        )
        
        source_result = await self._run_domain_experiment(source_config)
        source_performance = self._extract_performance_metrics(source_result.evaluation_result)
        
        logger.info(f"Source domain performance: accuracy={source_performance['accuracy']:.4f}")
        
        # Test on each target domain
        for target_domain in target_domains:
            logger.info(f"Testing on target domain: {target_domain}")
            
            target_config = ExperimentConfig(
                experiment_name=f"domain_shift_{source_domain}_to_{target_domain}",
                dataset_name=target_domain,
                sample_size=sample_size,
                prompt_type=prompt_type
            )
            
            target_result = await self._run_domain_experiment(target_config)
            target_performance = self._extract_performance_metrics(target_result.evaluation_result)
            
            # Calculate performance degradation
            degradation = self._calculate_performance_degradation(
                source_performance, target_performance
            )
            
            # Analyze degradation causes
            degradation_analysis = self._analyze_degradation_causes(
                source_domain, target_domain, source_result, target_result
            )
            
            # Extract failure examples
            failure_examples = self._extract_failure_examples(target_result, max_examples=5)
            
            # Generate mitigation suggestions
            mitigation_suggestions = self._generate_mitigation_suggestions(
                source_domain, target_domain, degradation, degradation_analysis
            )
            
            # Create domain shift result
            domain_shift_result = DomainShiftResult(
                source_domain=source_domain,
                target_domain=target_domain,
                source_performance=source_performance,
                target_performance=target_performance,
                performance_degradation=degradation,
                degradation_analysis=degradation_analysis,
                failure_examples=failure_examples,
                mitigation_suggestions=mitigation_suggestions,
                timestamp=datetime.now()
            )
            
            results.append(domain_shift_result)
            
            logger.info(f"Domain shift {source_domain} -> {target_domain}: "
                       f"accuracy drop = {degradation['accuracy_drop']:.4f}")
        
        logger.info(f"Completed cross-domain evaluation for {len(target_domains)} target domains")
        return results
    
    async def _run_domain_experiment(self, config: ExperimentConfig) -> Any:
        """Run experiment for a specific domain."""
        return await self.experiment_controller.run_experiment(config)
    
    def _extract_performance_metrics(self, evaluation_result: EvaluationResult) -> Dict[str, float]:
        """Extract key performance metrics from evaluation result."""
        return {
            'accuracy': evaluation_result.metrics.get('accuracy', 0.0),
            'macro_f1': evaluation_result.metrics.get('macro_f1', 0.0),
            'json_compliance_rate': evaluation_result.json_compliance.get('compliance_rate', 0.0),
            'total_samples': evaluation_result.metrics.get('total_samples', 0),
            'correct_predictions': evaluation_result.metrics.get('correct_predictions', 0)
        }
    
    def _calculate_performance_degradation(self, 
                                         source_performance: Dict[str, float],
                                         target_performance: Dict[str, float]) -> Dict[str, float]:
        """Calculate performance degradation metrics."""
        degradation = {}
        
        for metric in ['accuracy', 'macro_f1', 'json_compliance_rate']:
            source_value = source_performance.get(metric, 0.0)
            target_value = target_performance.get(metric, 0.0)
            
            # Absolute drop
            degradation[f'{metric}_drop'] = source_value - target_value
            
            # Relative drop (percentage)
            if source_value > 0:
                degradation[f'{metric}_relative_drop'] = (source_value - target_value) / source_value
            else:
                degradation[f'{metric}_relative_drop'] = 0.0
        
        # Overall degradation severity
        accuracy_drop = degradation.get('accuracy_drop', 0.0)
        if accuracy_drop > 0.3:
            degradation['severity'] = 'severe'
        elif accuracy_drop > 0.15:
            degradation['severity'] = 'moderate'
        elif accuracy_drop > 0.05:
            degradation['severity'] = 'mild'
        else:
            degradation['severity'] = 'minimal'
        
        return degradation
    
    def _analyze_degradation_causes(self,
                                  source_domain: str,
                                  target_domain: str,
                                  source_result: Any,
                                  target_result: Any) -> Dict[str, Any]:
        """Analyze potential causes of performance degradation."""
        analysis = {
            'domain_characteristics': {},
            'error_pattern_differences': {},
            'potential_causes': [],
            'confidence_analysis': {}
        }
        
        # Domain characteristics comparison
        source_info = self.domain_mappings.get(source_domain, {})
        target_info = self.domain_mappings.get(target_domain, {})
        
        analysis['domain_characteristics'] = {
            'source_domain_type': source_info.get('type', 'unknown'),
            'target_domain_type': target_info.get('type', 'unknown'),
            'domain_similarity': self._assess_domain_similarity(source_domain, target_domain)
        }
        
        # Error pattern analysis
        source_errors = source_result.evaluation_result.error_analysis
        target_errors = target_result.evaluation_result.error_analysis
        
        analysis['error_pattern_differences'] = {
            'json_error_increase': (
                target_errors.get('json_errors', {}).get('total_errors', 0) -
                source_errors.get('json_errors', {}).get('total_errors', 0)
            ),
            'prediction_error_patterns': self._compare_error_patterns(source_errors, target_errors)
        }
        
        # Identify potential causes
        potential_causes = []
        
        if analysis['domain_characteristics']['domain_similarity'] < 0.5:
            potential_causes.append("Low domain similarity - different review types and vocabulary")
        
        if analysis['error_pattern_differences']['json_error_increase'] > 2:
            potential_causes.append("Increased JSON formatting errors in target domain")
        
        if target_info.get('type') != source_info.get('type'):
            potential_causes.append(f"Domain type mismatch: {source_info.get('type')} vs {target_info.get('type')}")
        
        analysis['potential_causes'] = potential_causes
        
        return analysis
    
    def _assess_domain_similarity(self, source_domain: str, target_domain: str) -> float:
        """Assess similarity between domains (simplified heuristic)."""
        source_info = self.domain_mappings.get(source_domain, {})
        target_info = self.domain_mappings.get(target_domain, {})
        
        # Simple similarity based on domain type
        if source_info.get('type') == target_info.get('type'):
            return 1.0
        elif 'reviews' in source_info.get('type', '') and 'reviews' in target_info.get('type', ''):
            return 0.7  # Both are review domains
        else:
            return 0.3  # Different types
    
    def _compare_error_patterns(self, source_errors: Dict, target_errors: Dict) -> Dict[str, Any]:
        """Compare error patterns between domains."""
        comparison = {}
        
        # Compare prediction error categories
        source_pred_errors = source_errors.get('prediction_errors', {})
        target_pred_errors = target_errors.get('prediction_errors', {})
        
        comparison['error_category_changes'] = {}
        for category in ['off_by_one', 'extreme_misprediction', 'moderate_error']:
            source_count = source_pred_errors.get('error_categories', {}).get(category, 0)
            target_count = target_pred_errors.get('error_categories', {}).get(category, 0)
            comparison['error_category_changes'][category] = target_count - source_count
        
        return comparison
    
    def _extract_failure_examples(self, experiment_result: Any, max_examples: int = 5) -> List[Dict[str, Any]]:
        """Extract examples of prediction failures for analysis."""
        failure_examples = []
        
        for response in experiment_result.responses[:max_examples * 2]:  # Get more to filter
            if (response.get('predicted_stars') != response.get('ground_truth_stars') and
                response.get('is_valid_json', False)):
                
                example = {
                    'review_text': response.get('review_text', '')[:200] + '...',  # Truncate for readability
                    'ground_truth': response.get('ground_truth_stars'),
                    'predicted': response.get('predicted_stars'),
                    'error_magnitude': abs(response.get('predicted_stars', 0) - response.get('ground_truth_stars', 0)),
                    'explanation': response.get('explanation', ''),
                    'raw_response': response.get('raw_response', '')[:100] + '...'
                }
                
                failure_examples.append(example)
                
                if len(failure_examples) >= max_examples:
                    break
        
        return failure_examples
    
    def _generate_mitigation_suggestions(self,
                                       source_domain: str,
                                       target_domain: str,
                                       degradation: Dict[str, float],
                                       analysis: Dict[str, Any]) -> List[str]:
        """Generate mitigation strategy suggestions based on analysis."""
        suggestions = []
        
        severity = degradation.get('severity', 'minimal')
        accuracy_drop = degradation.get('accuracy_drop', 0.0)
        
        if severity in ['severe', 'moderate']:
            suggestions.append(
                f"Consider domain adaptation techniques due to {severity} performance drop ({accuracy_drop:.3f})"
            )
        
        if analysis['domain_characteristics']['domain_similarity'] < 0.5:
            suggestions.append(
                "Implement domain-specific prompt engineering with target domain examples"
            )
        
        if analysis['error_pattern_differences']['json_error_increase'] > 2:
            suggestions.append(
                "Add domain-specific JSON formatting examples to reduce parsing errors"
            )
        
        # Domain-specific suggestions
        source_type = analysis['domain_characteristics']['source_domain_type']
        target_type = analysis['domain_characteristics']['target_domain_type']
        
        if source_type == 'restaurant_reviews' and target_type == 'product_reviews':
            suggestions.append(
                "Add product-specific vocabulary and rating context to prompts"
            )
        elif source_type == 'restaurant_reviews' and target_type == 'movie_reviews':
            suggestions.append(
                "Adapt prompts to handle narrative and artistic evaluation criteria"
            )
        
        if accuracy_drop > 0.2:
            suggestions.append(
                "Consider few-shot prompting with target domain examples"
            )
            suggestions.append(
                "Implement ensemble methods combining domain-specific models"
            )
        
        if not suggestions:
            suggestions.append("Performance degradation is minimal - current approach is robust")
        
        return suggestions
    
    def generate_domain_shift_report(self, results: List[DomainShiftResult]) -> Dict[str, Any]:
        """Generate comprehensive domain shift analysis report."""
        if not results:
            return {'error': 'No domain shift results to analyze'}
        
        report = {
            'summary': {},
            'detailed_results': [],
            'overall_findings': [],
            'recommendations': [],
            'timestamp': datetime.now().isoformat()
        }
        
        # Summary statistics
        total_domains = len(results)
        severe_degradations = sum(1 for r in results if r.performance_degradation.get('severity') == 'severe')
        avg_accuracy_drop = sum(r.performance_degradation.get('accuracy_drop', 0) for r in results) / total_domains
        
        report['summary'] = {
            'source_domain': results[0].source_domain,
            'target_domains_tested': total_domains,
            'severe_degradations': severe_degradations,
            'average_accuracy_drop': avg_accuracy_drop,
            'worst_performing_domain': max(results, key=lambda r: r.performance_degradation.get('accuracy_drop', 0)).target_domain
        }
        
        # Detailed results for each domain
        for result in results:
            detailed_result = {
                'target_domain': result.target_domain,
                'performance_metrics': {
                    'source_accuracy': result.source_performance['accuracy'],
                    'target_accuracy': result.target_performance['accuracy'],
                    'accuracy_drop': result.performance_degradation['accuracy_drop'],
                    'degradation_severity': result.performance_degradation['severity']
                },
                'key_causes': result.degradation_analysis.get('potential_causes', []),
                'mitigation_suggestions': result.mitigation_suggestions,
                'failure_examples_count': len(result.failure_examples)
            }
            report['detailed_results'].append(detailed_result)
        
        # Overall findings
        if avg_accuracy_drop > 0.2:
            report['overall_findings'].append(
                f"Significant cross-domain performance degradation detected (avg drop: {avg_accuracy_drop:.3f})"
            )
        
        if severe_degradations > 0:
            report['overall_findings'].append(
                f"{severe_degradations} out of {total_domains} domains show severe degradation"
            )
        
        # Collect all unique recommendations
        all_recommendations = set()
        for result in results:
            all_recommendations.update(result.mitigation_suggestions)
        
        report['recommendations'] = list(all_recommendations)
        
        return report
    
    def save_domain_shift_results(self, results: List[DomainShiftResult], filepath: str) -> None:
        """Save domain shift results to file."""
        serializable_results = []
        
        for result in results:
            serializable_result = {
                'source_domain': result.source_domain,
                'target_domain': result.target_domain,
                'source_performance': result.source_performance,
                'target_performance': result.target_performance,
                'performance_degradation': result.performance_degradation,
                'degradation_analysis': result.degradation_analysis,
                'failure_examples': result.failure_examples,
                'mitigation_suggestions': result.mitigation_suggestions,
                'timestamp': result.timestamp.isoformat()
            }
            serializable_results.append(serializable_result)
        
        with open(filepath, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        logger.info(f"Saved domain shift results to {filepath}")