"""
Experiment Controller for Zero-Shot and Few-Shot Classification Experiments.
Manages experiment configuration, execution, and result storage with complete provenance tracking.
"""

import asyncio
import json
import logging
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from datasets import Dataset

from ..api.gemini_client import create_gemini_client, APIResponse, ModelParameters
from ..prompts.prompt_templates import PromptManager, PromptTemplate
from ..prompts.response_parser import ResponseParser, ParseResult
from ..data.data_manager import DataManager
from ..evaluation.evaluation_engine import EvaluationEngine, EvaluationResult
from ..database.db_manager import db_manager

logger = logging.getLogger(__name__)


@dataclass
class ExperimentConfig:
    """Configuration for classification experiments."""
    experiment_name: str
    dataset_name: str = "yelp_review_full"
    dataset_split: str = "test"
    sample_size: int = 200
    prompt_type: str = "zero_shot"  # "zero_shot" or "few_shot"
    prompt_version: str = "1.0"
    model_name: str = "qwen3-8b-optimized"
    model_parameters: Dict[str, Any] = None
    batch_size: int = 10
    max_concurrent_requests: int = 5
    random_seed: int = 42
    use_cache: bool = True
    few_shot_examples: Optional[List[Dict[str, Any]]] = None
    
    def __post_init__(self):
        """Initialize default model parameters if not provided."""
        if self.model_parameters is None:
            self.model_parameters = {
                'temperature': 0.7,
                'top_p': 0.8,
                'top_k': 40,
                'max_output_tokens': 2048
            }
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for storage."""
        return asdict(self)


@dataclass
class ExperimentResult:
    """Complete experiment result with all metadata and provenance."""
    config: ExperimentConfig
    experiment_id: int
    dataset_metadata: Dict[str, Any]
    model_info: Dict[str, Any]
    responses: List[Dict[str, Any]]  # Combined API and parse results
    evaluation_result: EvaluationResult
    cache_stats: Dict[str, Any]
    execution_time: float
    timestamp: datetime
    
    def serialize_to_json(self) -> str:
        """Serialize results for storage."""
        # Convert datetime objects to strings
        serializable_data = {
            'config': self.config.to_dict(),
            'experiment_id': self.experiment_id,
            'dataset_metadata': self.dataset_metadata,
            'model_info': self.model_info,
            'responses': self.responses,
            'evaluation_metrics': self.evaluation_result.metrics,
            'json_compliance': self.evaluation_result.json_compliance,
            'error_analysis': self.evaluation_result.error_analysis,
            'cache_stats': self.cache_stats,
            'execution_time': self.execution_time,
            'timestamp': self.timestamp.isoformat()
        }
        return json.dumps(serializable_data, indent=2)
    
    def export_to_csv(self, filepath: str) -> None:
        """Export key results to CSV format."""
        import pandas as pd
        
        # Prepare data for CSV
        csv_data = []
        for i, response in enumerate(self.responses):
            row = {
                'experiment_id': self.experiment_id,
                'experiment_name': self.config.experiment_name,
                'prompt_type': self.config.prompt_type,
                'sample_index': i,
                'review_text': response.get('review_text', ''),
                'ground_truth_stars': response.get('ground_truth_stars'),
                'predicted_stars': response.get('predicted_stars'),
                'is_valid_json': response.get('is_valid_json', False),
                'is_valid_format': response.get('is_valid_format', False),
                'error_category': response.get('error_category'),
                'processing_time': response.get('processing_time', 0),
                'from_cache': response.get('from_cache', False)
            }
            csv_data.append(row)
        
        df = pd.DataFrame(csv_data)
        df.to_csv(filepath, index=False)
        logger.info(f"Exported experiment results to {filepath}")


class ClassificationExperimentController:
    """
    Controller for zero-shot and few-shot classification experiments.
    Handles complete experiment lifecycle with provenance tracking.
    """
    
    def __init__(self, 
                 gemini_client,
                 data_manager: Optional[DataManager] = None,
                 evaluation_engine: Optional[EvaluationEngine] = None):
        """
        Initialize experiment controller.
        
        Args:
            gemini_client: Configured AI API client
            data_manager: Data management component (creates default if None)
            evaluation_engine: Evaluation component (creates default if None)
        """
        self.gemini_client = gemini_client
        self.data_manager = data_manager or DataManager()
        self.evaluation_engine = evaluation_engine or EvaluationEngine(gemini_client)
        
        self.prompt_manager = PromptManager()
        self.response_parser = ResponseParser()
        
        logger.info("Classification experiment controller initialized")
    
    def create_experiment_config(self,
                                experiment_name: str,
                                prompt_type: str = "zero_shot",
                                sample_size: int = 20,
                                **kwargs) -> ExperimentConfig:
        """
        Create experiment configuration with validation.
        
        Args:
            experiment_name: Name for the experiment
            prompt_type: Type of prompt ("zero_shot", "few_shot", "chain_of_thought", or "multi_objective")
            sample_size: Number of samples to process
            **kwargs: Additional configuration parameters
            
        Returns:
            Validated ExperimentConfig
        """
        if prompt_type not in ["zero_shot", "few_shot", "chain_of_thought", "multi_objective"]:
            raise ValueError(f"Invalid prompt_type: {prompt_type}. Must be 'zero_shot', 'few_shot', 'chain_of_thought', or 'multi_objective'")
        
        config = ExperimentConfig(
            experiment_name=experiment_name,
            prompt_type=prompt_type,
            sample_size=sample_size,
            **kwargs
        )
        
        logger.info(f"Created experiment config: {experiment_name} ({prompt_type}, {sample_size} samples)")
        return config
    
    def store_experiment_config(self, config: ExperimentConfig) -> int:
        """
        Store experiment configuration in database.
        
        Args:
            config: Experiment configuration
            
        Returns:
            Experiment ID
        """
        # Get model info
        model_info = self.gemini_client.get_model_info()
        
        # Compute dataset hash (will be updated after data loading)
        dataset_hash = "pending"
        
        experiment_id = db_manager.execute_insert(
            """INSERT INTO experiments (name, config, model_info, dataset_hash)
               VALUES (?, ?, ?, ?)""",
            (config.experiment_name, 
             json.dumps(config.to_dict()),
             json.dumps(model_info),
             dataset_hash)
        )
        
        logger.info(f"Stored experiment config with ID: {experiment_id}")
        return experiment_id
    
    async def run_zero_shot_experiment(self, config: ExperimentConfig) -> ExperimentResult:
        """
        Run zero-shot classification experiment (AI classifies reviews without examples).
        
        This function orchestrates the complete experiment workflow:
        1. Store experiment configuration in database for audit trail
        2. Load dataset (Yelp reviews) and sample the requested number of reviews
        3. Generate zero-shot prompts (no examples, just "classify this review")
        4. Send all prompts to AI in batches with rate limiting
        5. Parse AI responses and extract star ratings
        6. Calculate accuracy by comparing AI predictions to human labels
        7. Store all results in database and return comprehensive results
        
        Args:
            config: ExperimentConfig containing all experiment settings (sample size, model, etc.)
            
        Returns:
            ExperimentResult with accuracy metrics, individual responses, timing, and metadata
        """
        logger.info(f"Starting zero-shot experiment: {config.experiment_name}")
        start_time = datetime.now()
        
        # Store experiment configuration
        experiment_id = self.store_experiment_config(config)
        
        # Load and prepare dataset
        dataset, dataset_metadata = self.data_manager.load_and_prepare_dataset(
            dataset_name=config.dataset_name,
            split=config.dataset_split,
            sample_size=config.sample_size
        )
        
        # Update dataset hash in experiment record
        dataset_hash = dataset_metadata['provenance_record']['hash']
        db_manager.execute_update(
            "UPDATE experiments SET dataset_hash = ? WHERE id = ?",
            (dataset_hash, experiment_id)
        )
        
        # Set model parameters
        self.gemini_client.set_parameters(**config.model_parameters)
        
        # Generate prompts
        prompts = []
        reviews = []
        labels = []
        
        for sample in dataset:
            review_text = sample['text']
            label = sample['stars']
            
            # Generate zero-shot prompt
            prompt, template = self.prompt_manager.generate_prompt("zero_shot", review_text)
            
            prompts.append(prompt)
            reviews.append(review_text)
            labels.append(label)
            
            # Log prompt execution
            if template:
                template.log_execution(prompt, experiment_id)
        
        logger.info(f"Generated {len(prompts)} zero-shot prompts")
        
        # Execute batch API calls
        api_responses = await self.gemini_client.batch_generate(
            prompts=prompts,
            batch_size=config.batch_size,
            max_concurrent=config.max_concurrent_requests,
            use_cache=config.use_cache
        )
        
        # Parse and validate responses
        parsed_responses = []
        predictions = []
        raw_responses = []
        
        for i, (api_response, review_text, label) in enumerate(zip(api_responses, reviews, labels)):
            # Parse response
            parse_result = self.response_parser.parse_response_comprehensive(
                api_response.raw_response, "zero_shot"
            )
            
            # Store response in database
            response_id = db_manager.execute_insert(
                """INSERT INTO responses 
                   (experiment_id, review_text, ground_truth_stars, predicted_stars, 
                    raw_response, is_valid_json, processing_time)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (experiment_id, review_text, label, parse_result.stars,
                 api_response.raw_response, parse_result.is_valid_json, api_response.processing_time)
            )
            
            # Combine API and parse results
            combined_response = {
                'response_id': response_id,
                'review_text': review_text,
                'ground_truth_stars': label,
                'predicted_stars': parse_result.stars,
                'raw_response': api_response.raw_response,
                'parsed_json': parse_result.parsed_json,
                'is_valid_json': parse_result.is_valid_json,
                'is_valid_format': parse_result.is_valid_format,
                'error_category': parse_result.error_category.value if parse_result.error_category else None,
                'error_message': parse_result.error_message,
                'processing_time': api_response.processing_time,
                'from_cache': api_response.from_cache,
                'explanation': parse_result.explanation
            }
            
            parsed_responses.append(combined_response)
            predictions.append(parse_result.stars if parse_result.stars else 0)
            raw_responses.append(api_response.raw_response)
        
        # Evaluate results
        evaluation_result = self.evaluation_engine.evaluate_classification_results(
            predictions=predictions,
            labels=labels,
            raw_responses=raw_responses,
            review_texts=reviews,
            explanations=[r.get('explanation', '') for r in parsed_responses]
        )
        
        # Store metrics
        for metric_name, metric_value in evaluation_result.metrics.items():
            if isinstance(metric_value, (int, float)):
                db_manager.execute_insert(
                    "INSERT INTO metrics (experiment_id, metric_name, metric_value) VALUES (?, ?, ?)",
                    (experiment_id, metric_name, float(metric_value))
                )
        
        # Calculate execution time
        execution_time = (datetime.now() - start_time).total_seconds()
        
        # Create result object
        result = ExperimentResult(
            config=config,
            experiment_id=experiment_id,
            dataset_metadata=dataset_metadata,
            model_info=self.gemini_client.get_model_info(),
            responses=parsed_responses,
            evaluation_result=evaluation_result,
            cache_stats=self.gemini_client.get_cache_stats(),
            execution_time=execution_time,
            timestamp=start_time
        )
        
        logger.info(f"Completed zero-shot experiment in {execution_time:.2f}s")
        logger.info(f"Results: accuracy={evaluation_result.metrics['accuracy']:.4f}, "
                   f"JSON compliance={evaluation_result.json_compliance['compliance_rate']:.4f}")
        
        return result
    
    async def run_few_shot_experiment(self, config: ExperimentConfig) -> ExperimentResult:
        """
        Run few-shot classification experiment.
        
        Args:
            config: Experiment configuration
            
        Returns:
            Complete experiment results
        """
        logger.info(f"Starting few-shot experiment: {config.experiment_name}")
        start_time = datetime.now()
        
        # Store experiment configuration
        experiment_id = self.store_experiment_config(config)
        
        # Load and prepare dataset
        dataset, dataset_metadata = self.data_manager.load_and_prepare_dataset(
            dataset_name=config.dataset_name,
            split=config.dataset_split,
            sample_size=config.sample_size
        )
        
        # Update dataset hash in experiment record
        dataset_hash = dataset_metadata['provenance_record']['hash']
        db_manager.execute_update(
            "UPDATE experiments SET dataset_hash = ? WHERE id = ?",
            (dataset_hash, experiment_id)
        )
        
        # Set model parameters
        self.gemini_client.set_parameters(**config.model_parameters)
        
        # Generate prompts
        prompts = []
        reviews = []
        labels = []
        
        for sample in dataset:
            review_text = sample['text']
            label = sample['stars']
            
            # Generate few-shot prompt
            prompt, template = self.prompt_manager.generate_prompt(
                "few_shot", 
                review_text, 
                examples=config.few_shot_examples
            )
            
            prompts.append(prompt)
            reviews.append(review_text)
            labels.append(label)
            
            # Log prompt execution
            if template:
                template.log_execution(prompt, experiment_id)
        
        logger.info(f"Generated {len(prompts)} few-shot prompts")
        
        # Execute batch API calls
        api_responses = await self.gemini_client.batch_generate(
            prompts=prompts,
            batch_size=config.batch_size,
            max_concurrent=config.max_concurrent_requests,
            use_cache=config.use_cache
        )
        
        # Parse and validate responses
        parsed_responses = []
        predictions = []
        raw_responses = []
        
        for i, (api_response, review_text, label) in enumerate(zip(api_responses, reviews, labels)):
            # Parse response
            parse_result = self.response_parser.parse_response_comprehensive(
                api_response.raw_response, "zero_shot"  # Few-shot uses same format as zero-shot
            )
            
            # Store response in database
            response_id = db_manager.execute_insert(
                """INSERT INTO responses 
                   (experiment_id, review_text, ground_truth_stars, predicted_stars, 
                    raw_response, is_valid_json, processing_time)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (experiment_id, review_text, label, parse_result.stars,
                 api_response.raw_response, parse_result.is_valid_json, api_response.processing_time)
            )
            
            # Combine API and parse results
            combined_response = {
                'response_id': response_id,
                'review_text': review_text,
                'ground_truth_stars': label,
                'predicted_stars': parse_result.stars,
                'raw_response': api_response.raw_response,
                'parsed_json': parse_result.parsed_json,
                'is_valid_json': parse_result.is_valid_json,
                'is_valid_format': parse_result.is_valid_format,
                'error_category': parse_result.error_category.value if parse_result.error_category else None,
                'error_message': parse_result.error_message,
                'processing_time': api_response.processing_time,
                'from_cache': api_response.from_cache,
                'explanation': parse_result.explanation
            }
            
            parsed_responses.append(combined_response)
            predictions.append(parse_result.stars if parse_result.stars else 0)
            raw_responses.append(api_response.raw_response)
        
        # Evaluate results
        evaluation_result = self.evaluation_engine.evaluate_classification_results(
            predictions=predictions,
            labels=labels,
            raw_responses=raw_responses,
            review_texts=reviews,
            explanations=[r.get('explanation', '') for r in parsed_responses]
        )
        
        # Store metrics
        for metric_name, metric_value in evaluation_result.metrics.items():
            if isinstance(metric_value, (int, float)):
                db_manager.execute_insert(
                    "INSERT INTO metrics (experiment_id, metric_name, metric_value) VALUES (?, ?, ?)",
                    (experiment_id, metric_name, float(metric_value))
                )
        
        # Calculate execution time
        execution_time = (datetime.now() - start_time).total_seconds()
        
        # Create result object
        result = ExperimentResult(
            config=config,
            experiment_id=experiment_id,
            dataset_metadata=dataset_metadata,
            model_info=self.gemini_client.get_model_info(),
            responses=parsed_responses,
            evaluation_result=evaluation_result,
            cache_stats=self.gemini_client.get_cache_stats(),
            execution_time=execution_time,
            timestamp=start_time
        )
        
        logger.info(f"Completed few-shot experiment in {execution_time:.2f}s")
        logger.info(f"Results: accuracy={evaluation_result.metrics['accuracy']:.4f}, "
                   f"JSON compliance={evaluation_result.json_compliance['compliance_rate']:.4f}")
        
        return result
    
    async def run_chain_of_thought_experiment(self, config: ExperimentConfig) -> ExperimentResult:
        """
        Run chain-of-thought classification experiment with reasoning consistency analysis.
        
        Args:
            config: Experiment configuration
            
        Returns:
            Complete experiment results with reasoning analysis
        """
        logger.info(f"Starting chain-of-thought experiment: {config.experiment_name}")
        start_time = datetime.now()
        
        # Store experiment configuration
        experiment_id = self.store_experiment_config(config)
        
        # Load and prepare dataset
        dataset, dataset_metadata = self.data_manager.load_and_prepare_dataset(
            dataset_name=config.dataset_name,
            split=config.dataset_split,
            sample_size=config.sample_size
        )
        
        # Update dataset hash in experiment record
        dataset_hash = dataset_metadata['provenance_record']['hash']
        db_manager.execute_update(
            "UPDATE experiments SET dataset_hash = ? WHERE id = ?",
            (dataset_hash, experiment_id)
        )
        
        # Set model parameters
        self.gemini_client.set_parameters(**config.model_parameters)
        
        # Generate prompts
        prompts = []
        reviews = []
        labels = []
        
        for sample in dataset:
            review_text = sample['text']
            label = sample['stars']
            
            # Generate chain-of-thought prompt
            prompt, template = self.prompt_manager.generate_prompt("chain_of_thought", review_text)
            
            prompts.append(prompt)
            reviews.append(review_text)
            labels.append(label)
            
            # Log prompt execution
            if template:
                template.log_execution(prompt, experiment_id)
        
        logger.info(f"Generated {len(prompts)} chain-of-thought prompts")
        
        # Execute batch API calls
        api_responses = await self.gemini_client.batch_generate(
            prompts=prompts,
            batch_size=config.batch_size,
            max_concurrent=config.max_concurrent_requests,
            use_cache=config.use_cache
        )
        
        # Parse and validate responses
        parsed_responses = []
        predictions = []
        raw_responses = []
        
        for i, (api_response, review_text, label) in enumerate(zip(api_responses, reviews, labels)):
            # Parse response
            parse_result = self.response_parser.parse_response_comprehensive(
                api_response.raw_response, "chain_of_thought"
            )
            
            # Store response in database
            response_id = db_manager.execute_insert(
                """INSERT INTO responses 
                   (experiment_id, review_text, ground_truth_stars, predicted_stars, 
                    raw_response, is_valid_json, processing_time)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (experiment_id, review_text, label, parse_result.stars,
                 api_response.raw_response, parse_result.is_valid_json, api_response.processing_time)
            )
            
            # Combine API and parse results
            combined_response = {
                'response_id': response_id,
                'review_text': review_text,
                'ground_truth_stars': label,
                'predicted_stars': parse_result.stars,
                'raw_response': api_response.raw_response,
                'parsed_json': parse_result.parsed_json,
                'is_valid_json': parse_result.is_valid_json,
                'is_valid_format': parse_result.is_valid_format,
                'error_category': parse_result.error_category.value if parse_result.error_category else None,
                'error_message': parse_result.error_message,
                'processing_time': api_response.processing_time,
                'from_cache': api_response.from_cache,
                'reasoning': parse_result.reasoning,
                'explanation': parse_result.explanation
            }
            
            parsed_responses.append(combined_response)
            predictions.append(parse_result.stars if parse_result.stars else 0)
            raw_responses.append(api_response.raw_response)
        
        # Evaluate results with chain-of-thought analysis
        evaluation_result = self.evaluation_engine.evaluate_chain_of_thought_results(
            predictions=predictions,
            labels=labels,
            raw_responses=raw_responses,
            parsed_responses=parsed_responses,
            review_texts=reviews
        )
        
        # Store metrics
        for metric_name, metric_value in evaluation_result.metrics.items():
            if isinstance(metric_value, (int, float)):
                db_manager.execute_insert(
                    "INSERT INTO metrics (experiment_id, metric_name, metric_value) VALUES (?, ?, ?)",
                    (experiment_id, metric_name, float(metric_value))
                )
        
        # Calculate execution time
        execution_time = (datetime.now() - start_time).total_seconds()
        
        # Create result object
        result = ExperimentResult(
            config=config,
            experiment_id=experiment_id,
            dataset_metadata=dataset_metadata,
            model_info=self.gemini_client.get_model_info(),
            responses=parsed_responses,
            evaluation_result=evaluation_result,
            cache_stats=self.gemini_client.get_cache_stats(),
            execution_time=execution_time,
            timestamp=start_time
        )
        
        logger.info(f"Completed chain-of-thought experiment in {execution_time:.2f}s")
        logger.info(f"Results: accuracy={evaluation_result.metrics['accuracy']:.4f}, "
                   f"JSON compliance={evaluation_result.json_compliance['compliance_rate']:.4f}, "
                   f"reasoning consistency={evaluation_result.reasoning_consistency['consistency_rate']:.4f}")
        
        return result
    
    async def run_multi_objective_experiment(self, config: ExperimentConfig) -> ExperimentResult:
        """
        Run multi-objective business assistant experiment.
        
        Args:
            config: Experiment configuration
            
        Returns:
            Complete experiment results with LLM judge evaluation
        """
        logger.info(f"Starting multi-objective experiment: {config.experiment_name}")
        start_time = datetime.now()
        
        # Store experiment configuration
        experiment_id = self.store_experiment_config(config)
        
        # Load and prepare dataset
        dataset, dataset_metadata = self.data_manager.load_and_prepare_dataset(
            dataset_name=config.dataset_name,
            split=config.dataset_split,
            sample_size=config.sample_size
        )
        
        # Update dataset hash in experiment record
        dataset_hash = dataset_metadata['provenance_record']['hash']
        db_manager.execute_update(
            "UPDATE experiments SET dataset_hash = ? WHERE id = ?",
            (dataset_hash, experiment_id)
        )
        
        # Set model parameters
        self.gemini_client.set_parameters(**config.model_parameters)
        
        # Generate prompts
        prompts = []
        reviews = []
        labels = []
        
        for sample in dataset:
            review_text = sample['text']
            label = sample['stars']
            
            # Generate multi-objective prompt
            prompt, template = self.prompt_manager.generate_prompt("multi_objective", review_text)
            
            prompts.append(prompt)
            reviews.append(review_text)
            labels.append(label)
            
            # Log prompt execution
            if template:
                template.log_execution(prompt, experiment_id)
        
        logger.info(f"Generated {len(prompts)} multi-objective prompts")
        
        # Execute batch API calls
        api_responses = await self.gemini_client.batch_generate(
            prompts=prompts,
            batch_size=config.batch_size,
            max_concurrent=config.max_concurrent_requests,
            use_cache=config.use_cache
        )
        
        # Parse and validate responses
        parsed_responses = []
        predictions = []
        raw_responses = []
        
        for i, (api_response, review_text, label) in enumerate(zip(api_responses, reviews, labels)):
            # Parse response
            parse_result = self.response_parser.parse_response_comprehensive(
                api_response.raw_response, "multi_objective"
            )
            
            # Store response in database
            response_id = db_manager.execute_insert(
                """INSERT INTO responses 
                   (experiment_id, review_text, ground_truth_stars, predicted_stars, 
                    raw_response, is_valid_json, processing_time)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (experiment_id, review_text, label, parse_result.stars,
                 api_response.raw_response, parse_result.is_valid_json, api_response.processing_time)
            )
            
            # Combine API and parse results
            combined_response = {
                'response_id': response_id,
                'review_text': review_text,
                'ground_truth_stars': label,
                'predicted_stars': parse_result.stars,
                'raw_response': api_response.raw_response,
                'parsed_json': parse_result.parsed_json,
                'is_valid_json': parse_result.is_valid_json,
                'is_valid_format': parse_result.is_valid_format,
                'error_category': parse_result.error_category.value if parse_result.error_category else None,
                'error_message': parse_result.error_message,
                'processing_time': api_response.processing_time,
                'from_cache': api_response.from_cache,
                'key_point': parse_result.key_point,
                'business_response': parse_result.business_response
            }
            
            parsed_responses.append(combined_response)
            predictions.append(parse_result.stars if parse_result.stars else 0)
            raw_responses.append(api_response.raw_response)
        
        # Evaluate results with LLM judge
        evaluation_result = await self.evaluation_engine.evaluate_multi_objective_results(
            responses=[r['parsed_json'] for r in parsed_responses if r['parsed_json']],
            review_texts=reviews,
            raw_responses=raw_responses
        )
        
        # Store LLM judge metrics
        if evaluation_result.aggregate_judgment_scores:
            for metric_name, metric_value in evaluation_result.aggregate_judgment_scores.items():
                if isinstance(metric_value, (int, float)):
                    db_manager.execute_insert(
                        "INSERT INTO metrics (experiment_id, metric_name, metric_value) VALUES (?, ?, ?)",
                        (experiment_id, f"llm_judge_{metric_name}", float(metric_value))
                    )
        
        # Calculate execution time
        execution_time = (datetime.now() - start_time).total_seconds()
        
        # Create result object
        result = ExperimentResult(
            config=config,
            experiment_id=experiment_id,
            dataset_metadata=dataset_metadata,
            model_info=self.gemini_client.get_model_info(),
            responses=parsed_responses,
            evaluation_result=evaluation_result,
            cache_stats=self.gemini_client.get_cache_stats(),
            execution_time=execution_time,
            timestamp=start_time
        )
        
        logger.info(f"Completed multi-objective experiment in {execution_time:.2f}s")
        logger.info(f"Results: JSON compliance={evaluation_result.json_compliance['compliance_rate']:.4f}")
        if evaluation_result.aggregate_judgment_scores:
            logger.info(f"LLM Judge Score: {evaluation_result.aggregate_judgment_scores.get('avg_overall', 0):.2f}")
        
        return result
    
    async def run_experiment(self, config: ExperimentConfig) -> ExperimentResult:
        """
        Run experiment based on configuration.
        
        Args:
            config: Experiment configuration
            
        Returns:
            Complete experiment results
        """
        if config.prompt_type == "zero_shot":
            return await self.run_zero_shot_experiment(config)
        elif config.prompt_type == "few_shot":
            return await self.run_few_shot_experiment(config)
        elif config.prompt_type == "chain_of_thought":
            return await self.run_chain_of_thought_experiment(config)
        elif config.prompt_type == "multi_objective":
            return await self.run_multi_objective_experiment(config)
        else:
            raise ValueError(f"Unsupported prompt type: {config.prompt_type}")
    
    def save_experiment_results(self, result: ExperimentResult, output_dir: str = "outputs") -> str:
        """
        Save experiment results to file.
        
        Args:
            result: Experiment results to save
            output_dir: Output directory
            
        Returns:
            Path to saved file
        """
        import os
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Create filename with timestamp
        timestamp = result.timestamp.strftime("%Y%m%d_%H%M%S")
        filename = f"{result.config.experiment_name}_{timestamp}.json"
        filepath = os.path.join(output_dir, filename)
        
        # Save JSON
        with open(filepath, 'w') as f:
            f.write(result.serialize_to_json())
        
        # Also save CSV
        csv_filepath = filepath.replace('.json', '.csv')
        result.export_to_csv(csv_filepath)
        
        logger.info(f"Saved experiment results to {filepath} and {csv_filepath}")
        return filepath
    
    def log_experiment_summary(self, result: ExperimentResult) -> None:
        """
        Log comprehensive experiment summary.
        
        Args:
            result: Experiment results to summarize
        """
        logger.info("=== EXPERIMENT SUMMARY ===")
        logger.info(f"Experiment: {result.config.experiment_name}")
        logger.info(f"Prompt Type: {result.config.prompt_type}")
        logger.info(f"Dataset: {result.config.dataset_name} ({result.config.sample_size} samples)")
        logger.info(f"Model: {result.model_info.get('model_name', 'unknown')}")
        logger.info(f"Execution Time: {result.execution_time:.2f}s")
        
        # Performance metrics
        metrics = result.evaluation_result.metrics
        logger.info(f"Accuracy: {metrics.get('accuracy', 0):.4f}")
        logger.info(f"Macro F1: {metrics.get('macro_f1', 0):.4f}")
        logger.info(f"JSON Compliance: {result.evaluation_result.json_compliance['compliance_rate']:.4f}")
        
        # Cache performance
        cache_stats = result.cache_stats
        logger.info(f"Cache Hit Rate: {cache_stats.get('hit_rate_percent', 0):.1f}%")
        
        # Error analysis
        error_analysis = result.evaluation_result.error_analysis
        if 'json_errors' in error_analysis:
            json_errors = error_analysis['json_errors']
            logger.info(f"JSON Errors: {json_errors.get('total_errors', 0)}")
        
        if 'prediction_errors' in error_analysis:
            pred_errors = error_analysis['prediction_errors']
            logger.info(f"Prediction Errors: {pred_errors.get('total_errors', 0)}")
        
        logger.info("=== END SUMMARY ===")


# Convenience function for creating and running experiments
async def run_classification_experiment(experiment_name: str,
                                      prompt_type: str = "zero_shot",
                                      sample_size: int = 20,
                                      gemini_client = None,
                                      save_results: bool = True,
                                      **kwargs) -> ExperimentResult:
    """
    Convenience function to run a complete classification experiment.
    
    Args:
        experiment_name: Name for the experiment
        prompt_type: Type of prompt ("zero_shot" or "few_shot")
        sample_size: Number of samples to process
        gemini_client: AI client (creates default if None)
        save_results: Whether to save results to file
        **kwargs: Additional configuration parameters
        
    Returns:
        Complete experiment results
    """
    # Create client if not provided
    if gemini_client is None:
        from ..api.gemini_client import create_gemini_client
        from ..config.settings import config_manager
        
        # Get model configuration from settings
        default_config = config_manager.create_experiment_config()
        gemini_client = create_gemini_client(
            model_name=default_config.model_version,
            **default_config.model_parameters
        )
    
    # Create controller
    controller = ClassificationExperimentController(gemini_client)
    
    # Create configuration
    config = controller.create_experiment_config(
        experiment_name=experiment_name,
        prompt_type=prompt_type,
        sample_size=sample_size,
        **kwargs
    )
    
    # Run experiment
    result = await controller.run_experiment(config)
    
    # Log summary
    controller.log_experiment_summary(result)
    
    # Save results if requested
    if save_results:
        controller.save_experiment_results(result)
    
    return result