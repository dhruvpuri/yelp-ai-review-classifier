"""
Main Evaluation Engine that coordinates all evaluation components.
Provides a unified interface for computing metrics, analyzing errors, and generating reports.
"""

import logging
from typing import Dict, List, Any, Optional
from dataclasses import dataclass

from .metrics_calculator import MetricsCalculator
from .llm_judge import LLMJudge, JudgmentResult
from .error_analyzer import ErrorAnalyzer

logger = logging.getLogger(__name__)


@dataclass
class EvaluationResult:
    """Complete evaluation result containing all metrics and analyses."""
    metrics: Dict[str, Any]
    json_compliance: Dict[str, Any]
    error_analysis: Dict[str, Any]
    llm_judgments: Optional[List[JudgmentResult]] = None
    reasoning_consistency: Optional[Dict[str, Any]] = None
    aggregate_judgment_scores: Optional[Dict[str, float]] = None


class EvaluationEngine:
    """Main evaluation engine coordinating all evaluation components."""
    
    def __init__(self, gemini_client=None):
        """
        Initialize the evaluation engine.
        
        Args:
            gemini_client: Optional AI client for LLM judge evaluation
        """
        self.metrics_calculator = MetricsCalculator()
        self.llm_judge = LLMJudge(gemini_client)
        self.error_analyzer = ErrorAnalyzer()
        
        logger.info("Evaluation engine initialized")
    
    def evaluate_classification_results(self, predictions: List[int], labels: List[int], 
                                      raw_responses: List[str], review_texts: List[str] = None,
                                      explanations: List[str] = None) -> EvaluationResult:
        """
        Comprehensive evaluation of AI classification results with detailed analysis.
        
        This is the main evaluation function that takes AI predictions and compares them
        to human labels to determine how well the AI performed. It goes beyond simple
        accuracy to provide detailed analysis for system improvement.
        
        The evaluation process:
        1. Calculate core metrics (accuracy, F1 score, confusion matrix)
        2. Analyze JSON compliance (did AI follow the required format?)
        3. Categorize prediction errors (which types of reviews are hardest?)
        4. Analyze JSON parsing errors (formatting issues, missing fields)
        5. Generate comprehensive error report with recommendations
        6. Return structured results for reporting and analysis
        
        This helps answer questions like:
        - How accurate is the AI overall?
        - Which star ratings are hardest to predict?
        - What types of reviews cause the most errors?
        - Are there systematic issues with AI responses?
        
        Args:
            predictions: List of AI-predicted star ratings (1-5)
            labels: List of human-labeled star ratings (1-5) from dataset
            raw_responses: List of raw AI response strings for format analysis
            review_texts: Optional list of original review texts for error pattern analysis
            explanations: Optional list of AI explanations for reasoning analysis
            
        Returns:
            EvaluationResult containing:
            - metrics: Accuracy, F1, confusion matrix, classification report
            - json_compliance: Format compliance rate and error details
            - error_analysis: Categorized errors with examples and recommendations
        """
        logger.info(f"Starting comprehensive evaluation of {len(predictions)} predictions")
        
        # Compute basic metrics
        metrics = self.metrics_calculator.compute_all_metrics(predictions, labels)
        logger.info(f"Computed basic metrics: accuracy={metrics['accuracy']:.4f}, "
                   f"macro_f1={metrics['macro_f1']:.4f}")
        
        # Analyze JSON compliance
        json_compliance = self.metrics_calculator.evaluate_json_compliance(raw_responses)
        logger.info(f"JSON compliance rate: {json_compliance['compliance_rate']:.4f}")
        
        # Analyze prediction errors
        if review_texts is None:
            review_texts = [''] * len(predictions)
        if explanations is None:
            explanations = [''] * len(predictions)
            
        prediction_error_analysis = self.error_analyzer.analyze_prediction_errors(
            predictions, labels, review_texts, explanations
        )
        
        # Analyze JSON errors
        json_error_analysis = self.error_analyzer.analyze_json_errors(raw_responses)
        
        # Generate comprehensive error report
        error_analysis = self.error_analyzer.generate_error_report(
            json_error_analysis, prediction_error_analysis
        )
        
        result = EvaluationResult(
            metrics=metrics,
            json_compliance=json_compliance,
            error_analysis=error_analysis
        )
        
        logger.info("Completed comprehensive classification evaluation")
        return result
    
    async def evaluate_multi_objective_results(self, responses: List[Dict[str, Any]], 
                                       review_texts: List[str],
                                       raw_responses: List[str] = None) -> EvaluationResult:
        """
        Evaluate multi-objective business assistant results.
        
        Args:
            responses: List of parsed response dictionaries
            review_texts: List of original review texts
            
        Returns:
            EvaluationResult with LLM judge evaluations
        """
        logger.info(f"Starting multi-objective evaluation of {len(responses)} responses")
        
        # Prepare data for LLM judge evaluation
        evaluations = []
        for response, review_text in zip(responses, review_texts):
            evaluations.append({
                'review_text': review_text,
                'business_response': response.get('business_response', ''),
                'key_point': response.get('key_point', '')
            })
        
        # Perform LLM judge evaluation
        llm_judgments = await self.llm_judge.evaluate_batch_responses(evaluations)
        aggregate_scores = self.llm_judge.compute_aggregate_scores(llm_judgments)
        
        logger.info(f"Completed LLM judge evaluation. Average overall score: "
                   f"{aggregate_scores.get('avg_overall', 0):.2f}")
        
        # Create basic metrics for multi-objective (no ground truth comparison)
        if raw_responses is None:
            raw_responses = [str(response) for response in responses]
        json_compliance = self.metrics_calculator.evaluate_json_compliance(raw_responses)
        
        # Analyze JSON errors
        json_error_analysis = self.error_analyzer.analyze_json_errors(raw_responses)
        
        result = EvaluationResult(
            metrics={'llm_judge_scores': aggregate_scores},
            json_compliance=json_compliance,
            error_analysis={'json_errors': json_error_analysis},
            llm_judgments=llm_judgments,
            aggregate_judgment_scores=aggregate_scores
        )
        
        logger.info("Completed multi-objective evaluation")
        return result
    
    def evaluate_reasoning_consistency(self, responses: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Evaluate reasoning consistency in chain-of-thought responses.
        
        Args:
            responses: List of parsed response dictionaries with reasoning
            
        Returns:
            Dictionary with reasoning consistency analysis
        """
        logger.info(f"Analyzing reasoning consistency for {len(responses)} responses")
        
        consistency_analysis = self.error_analyzer.analyze_reasoning_consistency(responses)
        
        logger.info(f"Reasoning consistency rate: {consistency_analysis['consistency_rate']:.4f}")
        return consistency_analysis
    
    def evaluate_chain_of_thought_results(self, predictions: List[int], labels: List[int],
                                        raw_responses: List[str], parsed_responses: List[Dict[str, Any]],
                                        review_texts: List[str] = None) -> EvaluationResult:
        """
        Comprehensive evaluation of chain-of-thought results including reasoning consistency.
        
        Args:
            predictions: List of predicted star ratings
            labels: List of ground truth star ratings
            raw_responses: List of raw model response strings
            parsed_responses: List of parsed response dictionaries
            review_texts: Optional list of review texts
            
        Returns:
            EvaluationResult with reasoning consistency analysis
        """
        logger.info(f"Starting chain-of-thought evaluation of {len(predictions)} predictions")
        
        # Get basic classification evaluation
        basic_result = self.evaluate_classification_results(
            predictions, labels, raw_responses, review_texts
        )
        
        # Add reasoning consistency analysis
        reasoning_consistency = self.evaluate_reasoning_consistency(parsed_responses)
        
        # Update error analysis to include reasoning errors
        reasoning_error_analysis = self.error_analyzer.generate_error_report(
            basic_result.error_analysis['json_errors'],
            basic_result.error_analysis['prediction_errors'],
            reasoning_consistency
        )
        
        result = EvaluationResult(
            metrics=basic_result.metrics,
            json_compliance=basic_result.json_compliance,
            error_analysis=reasoning_error_analysis,
            reasoning_consistency=reasoning_consistency
        )
        
        logger.info("Completed chain-of-thought evaluation")
        return result
    
    def generate_evaluation_summary(self, result: EvaluationResult) -> Dict[str, Any]:
        """
        Generate a summary of evaluation results.
        
        Args:
            result: EvaluationResult to summarize
            
        Returns:
            Dictionary with evaluation summary
        """
        summary = {
            'overall_performance': {},
            'key_findings': [],
            'recommendations': []
        }
        
        # Basic metrics summary
        if 'accuracy' in result.metrics:
            summary['overall_performance']['accuracy'] = result.metrics['accuracy']
            summary['overall_performance']['macro_f1'] = result.metrics['macro_f1']
        
        # JSON compliance
        summary['overall_performance']['json_compliance_rate'] = result.json_compliance['compliance_rate']
        
        # LLM judge scores if available
        if result.aggregate_judgment_scores:
            summary['overall_performance']['avg_llm_judge_score'] = result.aggregate_judgment_scores.get('avg_overall', 0)
        
        # Reasoning consistency if available
        if result.reasoning_consistency:
            summary['overall_performance']['reasoning_consistency_rate'] = result.reasoning_consistency['consistency_rate']
        
        # Key findings
        if result.metrics.get('accuracy', 1) < 0.7:
            summary['key_findings'].append("Low classification accuracy detected")
        
        if result.json_compliance['compliance_rate'] < 0.9:
            summary['key_findings'].append("JSON compliance issues detected")
        
        if result.reasoning_consistency and result.reasoning_consistency['consistency_rate'] < 0.8:
            summary['key_findings'].append("Reasoning consistency issues detected")
        
        # Add recommendations from error analysis
        if 'recommendations' in result.error_analysis:
            summary['recommendations'].extend(result.error_analysis['recommendations'])
        
        logger.info("Generated evaluation summary")
        return summary