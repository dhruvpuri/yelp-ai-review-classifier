"""
Comprehensive reporting system for experiment results.
"""

import json
import logging
from datetime import datetime
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class ReportSection:
    """Individual section of a report."""
    title: str
    content: str
    subsections: Optional[List['ReportSection']] = None
    
    def to_markdown(self, level: int = 1) -> str:
        """Convert section to markdown format."""
        header = "#" * level + " " + self.title + "\n\n"
        content = self.content + "\n\n"
        
        subsection_content = ""
        if self.subsections:
            for subsection in self.subsections:
                subsection_content += subsection.to_markdown(level + 1)
        
        return header + content + subsection_content


@dataclass
class ExperimentSummary:
    """Summary statistics for an experiment."""
    experiment_name: str
    prompt_type: str
    sample_size: int
    accuracy: float
    macro_f1: float
    json_compliance_rate: float
    execution_time: float
    cache_hit_rate: float
    error_categories: Dict[str, int]
    
    @classmethod
    def from_experiment_result(cls, result) -> 'ExperimentSummary':
        """Create summary from experiment result."""
        # Handle both object and dictionary formats
        if isinstance(result, dict):
            config = result.get('config', {})
            evaluation_result = result.get('evaluation_result', {})
            return cls(
                experiment_name=config.get('experiment_name', 'unknown'),
                prompt_type=config.get('prompt_type', 'unknown'),
                sample_size=config.get('sample_size', 0),
                accuracy=evaluation_result.get('metrics', {}).get('accuracy', 0.0),
                macro_f1=evaluation_result.get('metrics', {}).get('macro_f1', 0.0),
                json_compliance_rate=evaluation_result.get('json_compliance', {}).get('compliance_rate', 0.0),
                execution_time=result.get('execution_time', 0.0),
                cache_hit_rate=result.get('cache_stats', {}).get('hit_rate', 0.0),
                error_categories=evaluation_result.get('error_analysis', {}).get('prediction_errors', {}).get('error_categories', {})
            )
        else:
            # Handle object format
            return cls(
                experiment_name=result.config.experiment_name,
                prompt_type=result.config.prompt_type,
                sample_size=result.config.sample_size,
                accuracy=result.evaluation_result.metrics.get('accuracy', 0.0),
                macro_f1=result.evaluation_result.metrics.get('macro_f1', 0.0),
                json_compliance_rate=result.evaluation_result.json_compliance.get('compliance_rate', 0.0),
                execution_time=result.execution_time,
                cache_hit_rate=result.cache_stats.get('hit_rate', 0.0),
                error_categories=result.evaluation_result.error_analysis.get('prediction_errors', {}).get('error_categories', {})
            )


class ReportGenerator:
    """Generates comprehensive reports from experiment results."""
    
    def __init__(self):
        """Initialize report generator."""
        self.experiments = []
        self.summaries = []
        logger.info("Report generator initialized")
    
    def add_experiment(self, result) -> None:
        """Add experiment result to report."""
        self.experiments.append(result)
        summary = ExperimentSummary.from_experiment_result(result)
        self.summaries.append(summary)
        
        # Handle both object and dictionary formats for logging
        if isinstance(result, dict):
            experiment_name = result.get('config', {}).get('experiment_name', 'unknown')
        else:
            experiment_name = result.config.experiment_name
        
        logger.info(f"Added experiment to report: {experiment_name}")
    
    def generate_summary_table(self) -> pd.DataFrame:
        """
        Generate summary table comparing all experiments for easy analysis.
        
        Creates a pandas DataFrame with key metrics from all experiments, making it easy
        to compare different prompting strategies, see which performed best, and identify
        patterns. This table is used in reports and can be exported to CSV.
        
        Returns:
            DataFrame with columns for experiment name, accuracy, F1, compliance, timing, etc.
        """
        if not self.summaries:
            return pd.DataFrame()
        
        data = []
        for summary in self.summaries:
            row = {
                'Experiment': summary.experiment_name,
                'Prompt Type': summary.prompt_type,
                'Sample Size': summary.sample_size,
                'Accuracy': f"{summary.accuracy:.4f}",
                'Macro F1': f"{summary.macro_f1:.4f}",
                'JSON Compliance': f"{summary.json_compliance_rate:.4f}",
                'Execution Time (s)': f"{summary.execution_time:.2f}",
                'Cache Hit Rate': f"{summary.cache_hit_rate:.4f}"
            }
            data.append(row)
        
        return pd.DataFrame(data)
    
    def generate_comprehensive_report(self, experiment_results: List) -> str:
        """
        Generate comprehensive markdown report from experiment results.
        
        Args:
            experiment_results: List of ExperimentResult objects
            
        Returns:
            Markdown formatted comprehensive report
        """
        # Add experiments to internal list
        for result in experiment_results:
            if result:
                self.add_experiment(result)
        
        content = f"# Comprehensive Experiment Results Report\n\n"
        content += f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        
        if not self.experiments:
            content += "No experiments to report.\n"
            return content
        
        # Add summary table
        try:
            summary_df = self.generate_summary_table()
            content += "## Executive Summary\n\n"
            content += summary_df.to_markdown(index=False)
            content += "\n\n"
        except Exception as e:
            logger.warning(f"Failed to generate summary table: {e}")
            content += "## Executive Summary\n\nSummary table generation failed.\n\n"
        
        # Add detailed results for each experiment
        content += "## Detailed Results\n\n"
        for experiment in self.experiments:
            try:
                # Handle both object and dictionary formats
                if isinstance(experiment, dict):
                    config = experiment.get('config', {})
                    evaluation_result = experiment.get('evaluation_result', {})
                    experiment_name = config.get('experiment_name', 'unknown')
                    prompt_type = config.get('prompt_type', 'unknown')
                    sample_size = config.get('sample_size', 0)
                    accuracy = evaluation_result.get('metrics', {}).get('accuracy', 0)
                    macro_f1 = evaluation_result.get('metrics', {}).get('macro_f1', 0)
                    json_compliance = evaluation_result.get('json_compliance', {}).get('compliance_rate', 0)
                    execution_time = experiment.get('execution_time', 0)
                    cache_hit_rate = experiment.get('cache_stats', {}).get('hit_rate', 0)
                else:
                    # Object format
                    experiment_name = experiment.config.experiment_name
                    prompt_type = experiment.config.prompt_type
                    sample_size = experiment.config.sample_size
                    accuracy = experiment.evaluation_result.metrics.get('accuracy', 0)
                    macro_f1 = experiment.evaluation_result.metrics.get('macro_f1', 0)
                    json_compliance = experiment.evaluation_result.json_compliance.get('compliance_rate', 0)
                    execution_time = experiment.execution_time
                    cache_hit_rate = experiment.cache_stats.get('hit_rate', 0)
                
                content += f"### {experiment_name}\n\n"
                content += f"- **Prompt Type**: {prompt_type}\n"
                content += f"- **Sample Size**: {sample_size}\n"
                content += f"- **Accuracy**: {accuracy:.4f}\n"
                content += f"- **Macro F1**: {macro_f1:.4f}\n"
                content += f"- **JSON Compliance**: {json_compliance:.4f}\n"
                content += f"- **Execution Time**: {execution_time:.2f}s\n"
                content += f"- **Cache Hit Rate**: {cache_hit_rate:.4f}\n\n"
            except Exception as e:
                experiment_name = "unknown"
                if isinstance(experiment, dict):
                    experiment_name = experiment.get('config', {}).get('experiment_name', 'unknown')
                elif hasattr(experiment, 'config'):
                    experiment_name = experiment.config.experiment_name
                logger.warning(f"Failed to add details for experiment {experiment_name}: {e}")
                content += f"### {experiment_name}\n\nDetails unavailable due to error.\n\n"
        
        return content
    
    def export_to_markdown(self, filepath: str) -> None:
        """Export full report to markdown file."""
        content = f"# Experiment Results Report\n\n"
        content += f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        
        # Add summary table
        content += "## Summary Table\n\n"
        summary_df = self.generate_summary_table()
        if not summary_df.empty:
            content += summary_df.to_markdown(index=False) + "\n\n"
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(content)
        
        logger.info(f"Report exported to {filepath}")
    
    def export_to_csv(self, filepath: str) -> None:
        """Export summary table to CSV."""
        summary_df = self.generate_summary_table()
        summary_df.to_csv(filepath, index=False)
        logger.info(f"Summary table exported to {filepath}")
    
    def export_detailed_results(self, filepath: str) -> None:
        """Export detailed results to JSON."""
        detailed_data = {
            'report_metadata': {
                'generated_at': datetime.now().isoformat(),
                'total_experiments': len(self.experiments),
                'total_samples': sum(s.sample_size for s in self.summaries)
            },
            'experiment_summaries': [
                {
                    'experiment_name': s.experiment_name,
                    'prompt_type': s.prompt_type,
                    'sample_size': s.sample_size,
                    'accuracy': s.accuracy,
                    'macro_f1': s.macro_f1,
                    'json_compliance_rate': s.json_compliance_rate,
                    'execution_time': s.execution_time,
                    'cache_hit_rate': s.cache_hit_rate,
                    'error_categories': s.error_categories
                }
                for s in self.summaries
            ]
        }
        
        with open(filepath, 'w') as f:
            json.dump(detailed_data, f, indent=2)
        
        logger.info(f"Detailed results exported to {filepath}")
    
    def load_experiments_from_files(self, file_paths: List[str]) -> None:
        """Load experiment results from JSON files."""
        for file_path in file_paths:
            try:
                with open(file_path, 'r') as f:
                    data = json.load(f)
                
                mock_result = self._create_mock_result_from_data(data)
                self.add_experiment(mock_result)
                logger.info(f"Loaded experiment from {file_path}")
                
            except Exception as e:
                logger.error(f"Failed to load experiment from {file_path}: {e}")
    
    def _create_mock_result_from_data(self, data: Dict[str, Any]):
        """Create a mock ExperimentResult from loaded JSON data."""
        from ..experiments.experiment_controller import ExperimentConfig, ExperimentResult
        from ..evaluation.evaluation_engine import EvaluationResult
        
        # Create config
        config_data = data.get('config', {})
        config = ExperimentConfig(
            experiment_name=config_data.get('experiment_name', 'unknown'),
            dataset_name=config_data.get('dataset_name', 'unknown'),
            sample_size=config_data.get('sample_size', 0),
            prompt_type=config_data.get('prompt_type', 'unknown'),
            model_parameters=config_data.get('model_parameters', {})
        )
        
        # Create evaluation result
        eval_result = EvaluationResult(
            metrics=data.get('evaluation_metrics', {}),
            json_compliance=data.get('json_compliance', {}),
            error_analysis=data.get('error_analysis', {})
        )
        
        # Create experiment result
        return ExperimentResult(
            config=config,
            experiment_id=data.get('experiment_id', 0),
            dataset_metadata=data.get('dataset_metadata', {}),
            model_info=data.get('model_info', {}),
            responses=data.get('responses', []),
            evaluation_result=eval_result,
            cache_stats=data.get('cache_stats', {}),
            execution_time=data.get('execution_time', 0.0),
            timestamp=datetime.fromisoformat(data.get('timestamp', datetime.now().isoformat()))
        )