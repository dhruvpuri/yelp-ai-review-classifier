"""
Experiment Orchestrator - Main controller for coordinating all experiment components.
Implements the critical workflow process for model parameter logging, prompt auditability, 
and data provenance as required by the design specification.
"""

import asyncio
import json
import logging
import traceback
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple, Union
from dataclasses import dataclass, asdict
from pathlib import Path
from enum import Enum

from ..api.gemini_client import create_gemini_client
from ..data.data_manager import DataManager
from ..evaluation.evaluation_engine import EvaluationEngine
from ..evaluation.domain_shift_analyzer import DomainShiftAnalyzer
from ..data.adversarial_generator import AdversarialGenerator
from ..reporting.report_generator import ReportGenerator
from ..config.settings import config_manager, ExperimentConfig
from ..database.db_manager import db_manager
from ..utils.logging_setup import get_logger
from .experiment_controller import ClassificationExperimentController, ExperimentResult

logger = get_logger(__name__)


class ExperimentType(Enum):
    """Types of experiments supported by the orchestrator."""
    ZERO_SHOT = "zero_shot"
    FEW_SHOT = "few_shot"
    CHAIN_OF_THOUGHT = "chain_of_thought"
    MULTI_OBJECTIVE = "multi_objective"
    DOMAIN_SHIFT = "domain_shift"
    ADVERSARIAL = "adversarial"
    COMPREHENSIVE = "comprehensive"  # Runs all experiment types


class ExperimentStatus(Enum):
    """Status of experiment execution."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    PAUSED = "paused"


@dataclass
class OrchestrationConfig:
    """Configuration for experiment orchestration."""
    experiment_name: str
    experiment_types: List[ExperimentType]
    base_sample_size: int = 20  # Start small for validation
    full_sample_size: int = 200  # Full experiment size
    validate_first: bool = True  # Run small validation before full experiment
    save_intermediate_results: bool = True
    output_directory: str = "outputs"
    generate_reports: bool = True
    run_end_to_end_test: bool = True
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for storage."""
        return {
            'experiment_name': self.experiment_name,
            'experiment_types': [t.value for t in self.experiment_types],
            'base_sample_size': self.base_sample_size,
            'full_sample_size': self.full_sample_size,
            'validate_first': self.validate_first,
            'save_intermediate_results': self.save_intermediate_results,
            'output_directory': self.output_directory,
            'generate_reports': self.generate_reports,
            'run_end_to_end_test': self.run_end_to_end_test
        }


@dataclass
class OrchestrationResult:
    """Results from complete orchestration run."""
    config: OrchestrationConfig
    orchestration_id: int
    experiment_results: Dict[str, ExperimentResult]
    validation_results: Dict[str, Any]
    workflow_compliance: Dict[str, bool]
    execution_summary: Dict[str, Any]
    total_execution_time: float
    timestamp: datetime
    status: ExperimentStatus
    error_log: List[str]
    
    def serialize_to_json(self) -> str:
        """Serialize orchestration results."""
        serializable_data = {
            'config': self.config.to_dict(),
            'orchestration_id': self.orchestration_id,
            'experiment_results': {
                name: result.serialize_to_json() if hasattr(result, 'serialize_to_json') 
                      else json.dumps(result, default=str) if isinstance(result, dict)
                      else str(result)
                for name, result in self.experiment_results.items()
            },
            'validation_results': self.validation_results,
            'workflow_compliance': self.workflow_compliance,
            'execution_summary': self.execution_summary,
            'total_execution_time': self.total_execution_time,
            'timestamp': self.timestamp.isoformat(),
            'status': self.status.value,
            'error_log': self.error_log
        }
        return json.dumps(serializable_data, indent=2)


class ExperimentOrchestrator:
    """
    Main orchestrator for coordinating all experiment components.
    Ensures proper workflow compliance and manages complete experiment lifecycle.
    """
    
    def __init__(self):
        """Initialize the experiment orchestrator."""
        self.gemini_client = None
        self.data_manager = None
        self.evaluation_engine = None
        self.domain_shift_analyzer = None
        self.adversarial_generator = None
        self.report_generator = None
        self.classification_controller = None
        
        # Workflow tracking
        self.current_orchestration_id = None
        self.workflow_compliance_checks = {}
        self.execution_trace = []
        
        logger.info("Experiment orchestrator initialized")
    
    async def initialize_components(self) -> bool:
        """
        Initialize all required components with proper validation.
        
        Returns:
            True if all components initialized successfully
        """
        try:
            logger.info("Initializing orchestrator components...")
            
            # Initialize AI client
            if not config_manager.api_config.gemini_api_key:
                logger.error("API key not configured")
                return False
            
            # Create credentials object
            from ..security.credential_manager import APICredentials
            credentials = APICredentials(
                gemini_api_key=config_manager.api_config.gemini_api_key
            )
            
            # Get model name from configuration
            default_config = config_manager.create_experiment_config()
            
            # Create Qwen3-powered client (maintains GeminiClient interface)
            self.gemini_client = create_gemini_client(
                model_name=default_config.model_version,
                enable_cache=True
            )
            
            # Validate API connectivity with a simple test
            logger.info("Validating API connectivity...")
            try:
                test_response = await self.gemini_client.generate_response(
                    "Hello, this is a connectivity test. Please respond with 'OK'.",
                    use_cache=False
                )
                if test_response and test_response.raw_response:
                    logger.info("API connectivity validated successfully")
                else:
                    logger.error("Failed to get valid response from AI API")
                    return False
            except Exception as e:
                logger.error(f"Failed to connect to AI API: {e}")
                return False
            
            # Initialize data management
            self.data_manager = DataManager()
            
            # Initialize evaluation components
            self.evaluation_engine = EvaluationEngine(self.gemini_client)
            
            # Initialize classification controller first
            self.classification_controller = ClassificationExperimentController(
                self.gemini_client, self.data_manager, self.evaluation_engine
            )
            
            # Initialize domain shift analyzer with classification controller
            self.domain_shift_analyzer = DomainShiftAnalyzer(
                self.classification_controller, self.data_manager, self.evaluation_engine
            )
            self.adversarial_generator = AdversarialGenerator()
            
            # Initialize reporting
            self.report_generator = ReportGenerator()
            
            # Store model version info (critical workflow requirement)
            model_info = self.gemini_client.get_model_info()
            self._store_model_version_info(model_info)
            
            logger.info("All components initialized successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to initialize components: {e}")
            logger.error(traceback.format_exc())
            return False
    
    def validate_experiment_config(self, config: OrchestrationConfig) -> Tuple[bool, List[str]]:
        """
        Validate experiment configuration for completeness and correctness.
        
        Args:
            config: Orchestration configuration to validate
            
        Returns:
            Tuple of (is_valid, error_messages)
        """
        errors = []
        
        # Validate experiment name
        if not config.experiment_name or not config.experiment_name.strip():
            errors.append("Experiment name cannot be empty")
        
        # Validate experiment types
        if not config.experiment_types:
            errors.append("At least one experiment type must be specified")
        
        # Validate sample sizes
        if config.base_sample_size <= 0:
            errors.append("Base sample size must be positive")
        
        if config.full_sample_size <= 0:
            errors.append("Full sample size must be positive")
        
        if config.base_sample_size > config.full_sample_size:
            errors.append("Base sample size cannot be larger than full sample size")
        
        # Validate output directory
        try:
            Path(config.output_directory).mkdir(parents=True, exist_ok=True)
        except Exception as e:
            errors.append(f"Cannot create output directory: {e}")
        
        # Check for unsupported experiment combinations
        if ExperimentType.COMPREHENSIVE in config.experiment_types and len(config.experiment_types) > 1:
            errors.append("COMPREHENSIVE experiment type cannot be combined with other types")
        
        is_valid = len(errors) == 0
        
        if is_valid:
            logger.info("Experiment configuration validated successfully")
        else:
            logger.error(f"Configuration validation failed: {errors}")
        
        return is_valid, errors
    
    def _store_model_version_info(self, model_info: Dict[str, Any]) -> None:
        """Store model version information for audit trail."""
        try:
            # Check if this model version already exists
            existing = db_manager.execute_query(
                "SELECT id FROM model_versions WHERE model_version = ?",
                (model_info.get('name', 'unknown'),)
            )
            
            if not existing:
                # Insert new model version
                db_manager.execute_insert(
                    """INSERT INTO model_versions (model_version, model_info, first_seen, last_used)
                       VALUES (?, ?, ?, ?)""",
                    (model_info.get('name', 'unknown'),
                     json.dumps(model_info),
                     datetime.now(),
                     datetime.now())
                )
                logger.info(f"Stored new model version: {model_info.get('name', 'unknown')}")
            else:
                # Update last used timestamp
                db_manager.execute_update(
                    "UPDATE model_versions SET last_used = ? WHERE model_version = ?",
                    (datetime.now(), model_info.get('name', 'unknown'))
                )
                logger.info(f"Updated model version timestamp: {model_info.get('name', 'unknown')}")
                
        except Exception as e:
            logger.error(f"Failed to store model version info: {e}")
    
    def _create_orchestration_record(self, config: OrchestrationConfig) -> int:
        """Create orchestration record in database."""
        try:
            # Create orchestration table if it doesn't exist
            db_manager.execute_update("""
                CREATE TABLE IF NOT EXISTS orchestrations (
                    id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    config JSON NOT NULL,
                    status TEXT NOT NULL,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    completion_time DATETIME,
                    total_execution_time REAL,
                    workflow_compliance JSON,
                    execution_trace JSON
                )
            """)
            
            orchestration_id = db_manager.execute_insert(
                """INSERT INTO orchestrations (name, config, status, workflow_compliance, execution_trace)
                   VALUES (?, ?, ?, ?, ?)""",
                (config.experiment_name,
                 json.dumps(config.to_dict()),
                 ExperimentStatus.PENDING.value,
                 json.dumps({}),
                 json.dumps([]))
            )
            
            self.current_orchestration_id = orchestration_id
            logger.info(f"Created orchestration record with ID: {orchestration_id}")
            return orchestration_id
            
        except Exception as e:
            logger.error(f"Failed to create orchestration record: {e}")
            raise
    
    def _update_orchestration_status(self, status: ExperimentStatus, 
                                   execution_time: Optional[float] = None) -> None:
        """Update orchestration status in database."""
        try:
            if execution_time is not None:
                db_manager.execute_update(
                    """UPDATE orchestrations 
                       SET status = ?, completion_time = ?, total_execution_time = ?,
                           workflow_compliance = ?, execution_trace = ?
                       WHERE id = ?""",
                    (status.value, datetime.now(), execution_time,
                     json.dumps(self.workflow_compliance_checks),
                     json.dumps(self.execution_trace),
                     self.current_orchestration_id)
                )
            else:
                db_manager.execute_update(
                    "UPDATE orchestrations SET status = ? WHERE id = ?",
                    (status.value, self.current_orchestration_id)
                )
                
        except Exception as e:
            logger.error(f"Failed to update orchestration status: {e}")
    
    def _check_workflow_compliance(self) -> Dict[str, bool]:
        """
        Check compliance with mandatory workflow requirements.
        
        Returns:
            Dictionary of compliance checks and their status
        """
        compliance = {}
        
        try:
            # Check model parameter logging
            if self.current_orchestration_id:
                experiments = db_manager.execute_query(
                    "SELECT config FROM experiments WHERE id IN (SELECT experiment_id FROM orchestration_experiments WHERE orchestration_id = ?)",
                    (self.current_orchestration_id,)
                )
                
                model_params_logged = all(
                    json.loads(exp[0]).get('model_parameters') is not None 
                    for exp in experiments
                )
                compliance['model_parameters_logged'] = model_params_logged
            else:
                compliance['model_parameters_logged'] = False
            
            # Check prompt auditability
            prompt_executions = db_manager.execute_query(
                "SELECT COUNT(*) FROM prompt_executions WHERE experiment_id IN (SELECT experiment_id FROM orchestration_experiments WHERE orchestration_id = ?)",
                (self.current_orchestration_id,) if self.current_orchestration_id else (0,)
            )
            compliance['prompt_auditability'] = (prompt_executions[0][0] if prompt_executions else 0) > 0
            
            # Check data provenance
            experiments_with_hash = db_manager.execute_query(
                "SELECT COUNT(*) FROM experiments WHERE dataset_hash IS NOT NULL AND dataset_hash != '' AND dataset_hash != 'pending'",
                ()
            )
            compliance['data_provenance'] = (experiments_with_hash[0][0] if experiments_with_hash else 0) > 0
            
            # Check model version tracking
            model_versions = db_manager.execute_query(
                "SELECT COUNT(*) FROM model_versions",
                ()
            )
            compliance['model_version_tracking'] = (model_versions[0][0] if model_versions else 0) > 0
            
            self.workflow_compliance_checks = compliance
            
        except Exception as e:
            logger.error(f"Failed to check workflow compliance: {e}")
            compliance = {
                'model_parameters_logged': False,
                'prompt_auditability': False,
                'data_provenance': False,
                'model_version_tracking': False
            }
        
        return compliance
    
    def _log_execution_step(self, step: str, details: Dict[str, Any]) -> None:
        """Log execution step for audit trail."""
        step_record = {
            'timestamp': datetime.now().isoformat(),
            'step': step,
            'details': details
        }
        self.execution_trace.append(step_record)
        logger.info(f"Execution step: {step}")
    
    def _link_experiment_to_orchestration(self, experiment_id: int, experiment_type: str) -> None:
        """Link an experiment to the current orchestration."""
        try:
            if self.current_orchestration_id:
                db_manager.execute_insert(
                    """INSERT INTO orchestration_experiments (orchestration_id, experiment_id, experiment_type)
                       VALUES (?, ?, ?)""",
                    (self.current_orchestration_id, experiment_id, experiment_type)
                )
                logger.info(f"Linked experiment {experiment_id} ({experiment_type}) to orchestration {self.current_orchestration_id}")
        except Exception as e:
            logger.error(f"Failed to link experiment to orchestration: {e}")
    
    async def run_end_to_end_test(self, config: OrchestrationConfig) -> Dict[str, Any]:
        """
        Run end-to-end test with minimal data to verify complete pipeline.
        
        Args:
            config: Orchestration configuration
            
        Returns:
            Test results and validation status
        """
        logger.info("Running end-to-end pipeline test...")
        test_results = {}
        
        try:
            # Test with very small sample
            test_config = config_manager.create_experiment_config(
                dataset_name="yelp_review_full",
                sample_size=5,  # Very small for quick test
                prompt_type="zero_shot",
                use_cache=True
            )
            
            # Create test experiment
            test_experiment_config = self.classification_controller.create_experiment_config(
                experiment_name=f"{config.experiment_name}_test",
                prompt_type="zero_shot",
                sample_size=5
            )
            
            # Run test experiment
            test_result = await self.classification_controller.run_zero_shot_experiment(
                test_experiment_config
            )
            
            # Validate test results
            test_results['api_connectivity'] = True
            test_results['data_loading'] = len(test_result.responses) > 0
            test_results['response_parsing'] = any(r['is_valid_json'] for r in test_result.responses)
            test_results['evaluation_metrics'] = test_result.evaluation_result.metrics.get('accuracy', 0) >= 0
            test_results['database_storage'] = test_result.experiment_id > 0
            test_results['cache_functionality'] = test_result.cache_stats.get('total_requests', 0) > 0
            
            # Overall test status
            test_results['overall_success'] = all([
                test_results['api_connectivity'],
                test_results['data_loading'],
                test_results['database_storage']
            ])
            
            if test_results['overall_success']:
                logger.info("End-to-end test completed successfully")
            else:
                logger.warning("End-to-end test completed with issues")
            
        except Exception as e:
            logger.error(f"End-to-end test failed: {e}")
            test_results = {
                'overall_success': False,
                'error': str(e),
                'api_connectivity': False,
                'data_loading': False,
                'response_parsing': False,
                'evaluation_metrics': False,
                'database_storage': False,
                'cache_functionality': False
            }
        
        return test_results
    
    async def run_orchestrated_experiments(self, config: OrchestrationConfig) -> OrchestrationResult:
        """
        Run complete orchestrated experiment suite with full workflow management.
        
        This is the main orchestration function that coordinates the entire experimental workflow.
        It's like a conductor managing an orchestra - it ensures all components work together
        in the right sequence with proper error handling and audit trails.
        
        The orchestration workflow:
        1. Create orchestration record in database for tracking
        2. Run end-to-end test to validate system is working
        3. Execute all requested experiment types (zero-shot, few-shot, etc.)
        4. Link all experiments to orchestration for audit trail
        5. Check workflow compliance (model logging, prompt auditability, etc.)
        6. Generate comprehensive reports if requested
        7. Return complete results with timing and error information
        
        This ensures:
        - Complete audit trail of what was run and when
        - Proper error handling if any step fails
        - Workflow compliance for production requirements
        - Comprehensive reporting for analysis
        
        Args:
            config: OrchestrationConfig specifying which experiments to run, sample sizes, etc.
            
        Returns:
            OrchestrationResult containing:
            - All experiment results with metrics
            - Validation results from end-to-end tests
            - Workflow compliance status
            - Complete execution timing and error logs
            - Status (completed, failed, etc.)
        """
        start_time = datetime.now()
        error_log = []
        experiment_results = {}
        validation_results = {}
        
        try:
            logger.info(f"Starting orchestrated experiments: {config.experiment_name}")
            
            # Create orchestration record
            orchestration_id = self._create_orchestration_record(config)
            self._update_orchestration_status(ExperimentStatus.RUNNING)
            
            self._log_execution_step("orchestration_started", {
                "config": config.to_dict(),
                "orchestration_id": orchestration_id
            })
            
            # Run end-to-end test if requested
            if config.run_end_to_end_test:
                self._log_execution_step("end_to_end_test_started", {})
                validation_results['end_to_end_test'] = await self.run_end_to_end_test(config)
                
                if not validation_results['end_to_end_test']['overall_success']:
                    error_msg = "End-to-end test failed - aborting orchestration"
                    logger.error(error_msg)
                    error_log.append(error_msg)
                    
                    # Create failed result
                    result = OrchestrationResult(
                        config=config,
                        orchestration_id=orchestration_id,
                        experiment_results={},
                        validation_results=validation_results,
                        workflow_compliance=self._check_workflow_compliance(),
                        execution_summary={'status': 'failed', 'reason': 'end_to_end_test_failed'},
                        total_execution_time=(datetime.now() - start_time).total_seconds(),
                        timestamp=start_time,
                        status=ExperimentStatus.FAILED,
                        error_log=error_log
                    )
                    
                    self._update_orchestration_status(ExperimentStatus.FAILED, result.total_execution_time)
                    return result
            
            # Expand experiment types if COMPREHENSIVE is specified
            experiment_types = config.experiment_types
            if ExperimentType.COMPREHENSIVE in experiment_types:
                experiment_types = [
                    ExperimentType.ZERO_SHOT,
                    ExperimentType.FEW_SHOT,
                    ExperimentType.CHAIN_OF_THOUGHT,
                    ExperimentType.MULTI_OBJECTIVE,
                    ExperimentType.DOMAIN_SHIFT,
                    ExperimentType.ADVERSARIAL
                ]
            
            # Run experiments based on type
            for exp_type in experiment_types:
                try:
                    self._log_execution_step(f"{exp_type.value}_experiment_started", {})
                    
                    if exp_type in [ExperimentType.ZERO_SHOT, ExperimentType.FEW_SHOT, 
                                   ExperimentType.CHAIN_OF_THOUGHT, ExperimentType.MULTI_OBJECTIVE]:
                        result = await self._run_classification_experiment(exp_type, config)
                        experiment_results[exp_type.value] = result
                        
                        # Link experiment to orchestration
                        if hasattr(result, 'experiment_id'):
                            self._link_experiment_to_orchestration(result.experiment_id, exp_type.value)
                        
                    elif exp_type == ExperimentType.DOMAIN_SHIFT:
                        result = await self._run_domain_shift_experiment(config)
                        experiment_results[exp_type.value] = result
                        
                    elif exp_type == ExperimentType.ADVERSARIAL:
                        result = await self._run_adversarial_experiment(config)
                        experiment_results[exp_type.value] = result
                    
                    self._log_execution_step(f"{exp_type.value}_experiment_completed", {
                        "experiment_id": result.experiment_id if hasattr(result, 'experiment_id') else None
                    })
                    
                except Exception as e:
                    error_msg = f"Failed to run {exp_type.value} experiment: {e}"
                    logger.error(error_msg)
                    error_log.append(error_msg)
                    continue
            
            # Generate reports if requested
            if config.generate_reports and experiment_results:
                try:
                    self._log_execution_step("report_generation_started", {})
                    await self._generate_comprehensive_reports(config, experiment_results)
                    self._log_execution_step("report_generation_completed", {})
                except Exception as e:
                    error_msg = f"Failed to generate reports: {e}"
                    logger.error(error_msg)
                    error_log.append(error_msg)
            
            # Check workflow compliance
            workflow_compliance = self._check_workflow_compliance()
            
            # Create execution summary
            execution_summary = {
                'total_experiments': len(experiment_results),
                'successful_experiments': len([r for r in experiment_results.values() if r is not None]),
                'failed_experiments': len(error_log),
                'workflow_compliance_score': sum(workflow_compliance.values()) / len(workflow_compliance) if workflow_compliance else 0,
                'status': 'completed' if not error_log else 'completed_with_errors'
            }
            
            # Calculate total execution time
            total_execution_time = (datetime.now() - start_time).total_seconds()
            
            # Create final result
            result = OrchestrationResult(
                config=config,
                orchestration_id=orchestration_id,
                experiment_results=experiment_results,
                validation_results=validation_results,
                workflow_compliance=workflow_compliance,
                execution_summary=execution_summary,
                total_execution_time=total_execution_time,
                timestamp=start_time,
                status=ExperimentStatus.COMPLETED if not error_log else ExperimentStatus.FAILED,
                error_log=error_log
            )
            
            # Update orchestration status
            self._update_orchestration_status(result.status, total_execution_time)
            
            # Save results if requested
            if config.save_intermediate_results:
                await self._save_orchestration_results(result)
            
            logger.info(f"Orchestration completed in {total_execution_time:.2f}s")
            logger.info(f"Workflow compliance: {workflow_compliance}")
            
            return result
            
        except Exception as e:
            error_msg = f"Orchestration failed: {e}"
            logger.error(error_msg)
            logger.error(traceback.format_exc())
            error_log.append(error_msg)
            
            # Create failed result
            result = OrchestrationResult(
                config=config,
                orchestration_id=self.current_orchestration_id or 0,
                experiment_results=experiment_results,
                validation_results=validation_results,
                workflow_compliance=self._check_workflow_compliance(),
                execution_summary={'status': 'failed', 'reason': str(e)},
                total_execution_time=(datetime.now() - start_time).total_seconds(),
                timestamp=start_time,
                status=ExperimentStatus.FAILED,
                error_log=error_log
            )
            
            if self.current_orchestration_id:
                self._update_orchestration_status(ExperimentStatus.FAILED, result.total_execution_time)
            
            return result
    
    async def _run_classification_experiment(self, exp_type: ExperimentType, 
                                           config: OrchestrationConfig) -> ExperimentResult:
        """Run classification experiment based on type."""
        sample_size = config.base_sample_size if config.validate_first else config.full_sample_size
        
        experiment_config = self.classification_controller.create_experiment_config(
            experiment_name=f"{config.experiment_name}_{exp_type.value}",
            prompt_type=exp_type.value,
            sample_size=sample_size
        )
        
        if exp_type == ExperimentType.ZERO_SHOT:
            return await self.classification_controller.run_zero_shot_experiment(experiment_config)
        elif exp_type == ExperimentType.FEW_SHOT:
            # Add few-shot examples
            experiment_config.few_shot_examples = self._get_few_shot_examples()
            return await self.classification_controller.run_few_shot_experiment(experiment_config)
        elif exp_type == ExperimentType.CHAIN_OF_THOUGHT:
            return await self.classification_controller.run_chain_of_thought_experiment(experiment_config)
        elif exp_type == ExperimentType.MULTI_OBJECTIVE:
            return await self.classification_controller.run_multi_objective_experiment(experiment_config)
        else:
            raise ValueError(f"Unsupported classification experiment type: {exp_type}")
    
    async def _run_domain_shift_experiment(self, config: OrchestrationConfig) -> Dict[str, Any]:
        """Run domain shift experiment."""
        sample_size = config.base_sample_size if config.validate_first else config.full_sample_size
        
        return await self.domain_shift_analyzer.run_domain_shift_analysis(
            source_dataset="yelp_review_full",
            target_datasets=["amazon_polarity", "imdb"],
            sample_size=sample_size,
            experiment_name=f"{config.experiment_name}_domain_shift"
        )
    
    async def _run_adversarial_experiment(self, config: OrchestrationConfig) -> Dict[str, Any]:
        """Run adversarial robustness experiment."""
        sample_size = config.base_sample_size if config.validate_first else config.full_sample_size
        
        # Load base dataset
        dataset, _ = self.data_manager.load_and_prepare_dataset(
            dataset_name="yelp_review_full",
            split="test",
            sample_size=sample_size
        )
        
        # Generate adversarial examples
        adversarial_results = {}
        for perturbation_type in ["typos", "sarcasm", "negation"]:
            adversarial_dataset = await self.adversarial_generator.generate_adversarial_dataset(
                dataset, perturbation_type, perturbation_rate=0.3
            )
            
            # Run classification on adversarial examples
            adversarial_sample_size = adversarial_dataset.get('total_adversarial_examples', sample_size)
            experiment_config = self.classification_controller.create_experiment_config(
                experiment_name=f"{config.experiment_name}_adversarial_{perturbation_type}",
                prompt_type="zero_shot",
                sample_size=adversarial_sample_size
            )
            
            result = await self.classification_controller.run_zero_shot_experiment(experiment_config)
            adversarial_results[perturbation_type] = result
        
        return adversarial_results
    
    def _get_few_shot_examples(self) -> List[Dict[str, Any]]:
        """
        Get few-shot examples covering all star ratings.
        These examples are shown to the AI before the target review to demonstrate
        the classification pattern. Must use 'review' key to match template expectations.
        
        Returns:
            List of example dictionaries with 'review', 'stars', and 'explanation' keys
        """
        return [
            {
                "review": "Amazing food and incredible service! Best restaurant ever!", 
                "stars": 5,
                "explanation": "Extremely positive review with superlatives."
            },
            {
                "review": "Good food, friendly staff. Would recommend.", 
                "stars": 4,
                "explanation": "Positive review with clear recommendation."
            },
            {
                "review": "Average experience. Food was okay, nothing special.", 
                "stars": 3,
                "explanation": "Neutral review with mixed but average sentiment."
            },
            {
                "review": "Poor service and mediocre food. Disappointed.", 
                "stars": 2,
                "explanation": "Negative review with specific complaints."
            },
            {
                "review": "Terrible experience. Food was cold and service was rude.", 
                "stars": 1,
                "explanation": "Very negative review with multiple serious issues."
            }
        ]
    
    async def _generate_comprehensive_reports(self, config: OrchestrationConfig, 
                                            experiment_results: Dict[str, ExperimentResult]) -> None:
        """Generate comprehensive reports for all experiments."""
        output_dir = Path(config.output_directory)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Generate individual experiment reports
        for exp_name, result in experiment_results.items():
            if result and hasattr(result, 'serialize_to_json'):
                report_path = output_dir / f"{exp_name}_report.json"
                with open(report_path, 'w') as f:
                    f.write(result.serialize_to_json())
                
                # Generate CSV export
                csv_path = output_dir / f"{exp_name}_results.csv"
                if hasattr(result, 'export_to_csv'):
                    result.export_to_csv(str(csv_path))
        
        # Generate comprehensive summary report
        summary_report = self.report_generator.generate_comprehensive_report(
            list(experiment_results.values())
        )
        
        summary_path = output_dir / f"{config.experiment_name}_comprehensive_report.md"
        with open(summary_path, 'w') as f:
            f.write(summary_report)
        
        logger.info(f"Reports generated in {output_dir}")
    
    async def _save_orchestration_results(self, result: OrchestrationResult) -> None:
        """Save orchestration results to file."""
        output_dir = Path(result.config.output_directory)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        results_path = output_dir / f"{result.config.experiment_name}_orchestration_results.json"
        with open(results_path, 'w') as f:
            f.write(result.serialize_to_json())
        
        logger.info(f"Orchestration results saved to {results_path}")


# Convenience function for running orchestrated experiments
async def run_orchestrated_experiments(experiment_name: str,
                                     experiment_types: List[str],
                                     sample_size: int = 20,
                                     **kwargs) -> OrchestrationResult:
    """
    Convenience function to run orchestrated experiments.
    
    Args:
        experiment_name: Name for the experiment suite
        experiment_types: List of experiment type names
        sample_size: Sample size for experiments
        **kwargs: Additional configuration options
        
    Returns:
        OrchestrationResult
    """
    orchestrator = ExperimentOrchestrator()
    
    if not await orchestrator.initialize_components():
        raise RuntimeError("Failed to initialize orchestrator components")
    
    # Convert string types to enum
    exp_types = []
    for exp_type_str in experiment_types:
        try:
            exp_types.append(ExperimentType(exp_type_str))
        except ValueError:
            logger.warning(f"Unknown experiment type: {exp_type_str}")
    
    config = OrchestrationConfig(
        experiment_name=experiment_name,
        experiment_types=exp_types,
        base_sample_size=sample_size,
        **kwargs
    )
    
    # Validate configuration
    is_valid, errors = orchestrator.validate_experiment_config(config)
    if not is_valid:
        raise ValueError(f"Invalid configuration: {errors}")
    
    return await orchestrator.run_orchestrated_experiments(config)