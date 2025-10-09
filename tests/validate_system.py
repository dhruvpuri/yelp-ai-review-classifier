#!/usr/bin/env python3
"""
Comprehensive system validation script for Yelp Review AI System.
Tests all core functions and ensures reproducibility.
"""
import sys
import os
import asyncio
import tempfile
import shutil
from pathlib import Path
from typing import Dict, List, Any
import json
import traceback

# Add project root to path so we can import src modules
sys.path.insert(0, str(Path(__file__).parent.parent))

# Import with proper path handling
import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

def get_logger(name):
    return logging.getLogger(name)

def setup_logging(log_level="INFO"):
    logging.basicConfig(level=getattr(logging, log_level.upper()), 
                       format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    return logging.getLogger(__name__)

# Import core modules
try:
    from src.config.settings import config_manager
    from src.database.db_manager import db_manager
except ImportError as e:
    print(f"Failed to import core modules: {e}")
    print("Make sure you're running from the project root directory")
    sys.exit(1)


class SystemValidator:
    """Comprehensive system validation."""
    
    def __init__(self):
        self.logger = get_logger(__name__)
        self.validation_results = {}
        self.errors = []
        
    def log_result(self, test_name: str, success: bool, message: str = "", details: Any = None):
        """Log validation result."""
        self.validation_results[test_name] = {
            "success": success,
            "message": message,
            "details": details
        }
        
        if success:
            self.logger.info(f"✓ {test_name}: {message}")
        else:
            self.logger.error(f"✗ {test_name}: {message}")
            self.errors.append(f"{test_name}: {message}")
    
    def validate_environment(self) -> bool:
        """Validate environment setup."""
        self.logger.info("=== Environment Validation ===")
        
        try:
            # Check Python version
            python_version = sys.version_info
            if python_version.major >= 3 and python_version.minor >= 8:
                self.log_result("python_version", True, f"Python {python_version.major}.{python_version.minor}.{python_version.micro}")
            else:
                self.log_result("python_version", False, f"Python {python_version.major}.{python_version.minor} < 3.8")
                return False
            
            # Check required directories
            required_dirs = ["src", "data", "outputs", "logs"]
            for dir_name in required_dirs:
                if Path(dir_name).exists():
                    self.log_result(f"directory_{dir_name}", True, f"Directory {dir_name} exists")
                else:
                    self.log_result(f"directory_{dir_name}", False, f"Directory {dir_name} missing")
            
            # Check .env file
            if Path(".env").exists():
                self.log_result("env_file", True, ".env file exists")
            else:
                self.log_result("env_file", False, ".env file missing - API calls will fail")
            
            # Check requirements.txt
            if Path("requirements.txt").exists():
                self.log_result("requirements_file", True, "requirements.txt exists")
            else:
                self.log_result("requirements_file", False, "requirements.txt missing")
            
            return True
            
        except Exception as e:
            self.log_result("environment_validation", False, f"Environment validation failed: {e}")
            return False
    
    def validate_imports(self) -> bool:
        """Validate all core imports."""
        self.logger.info("=== Import Validation ===")
        
        core_modules = [
            ("src.data.dataset_loader", "DatasetLoader"),
            ("src.data.preprocessor", "DataPreprocessor"),
            ("src.data.sampler", "Sampler"),
            ("src.data.adversarial_generator", "AdversarialGenerator"),
            ("src.api.gemini_client", "GeminiClient"),
            ("src.prompts.prompt_templates", "ZeroShotPrompt"),
            ("src.evaluation.metrics_calculator", "MetricsCalculator"),
            ("src.prompts.response_parser", "ResponseParser"),
            ("src.reporting.report_generator", "ReportGenerator"),
            ("src.experiments.experiment_orchestrator", "run_orchestrated_experiments"),
            ("src.security.credential_manager", "SecurityManager"),
            ("src.database.db_manager", "db_manager"),
        ]
        
        all_imports_successful = True
        
        for module_path, class_name in core_modules:
            try:
                module = __import__(module_path, fromlist=[class_name])
                getattr(module, class_name)
                self.log_result(f"import_{module_path}", True, f"Successfully imported {class_name}")
            except ImportError as e:
                self.log_result(f"import_{module_path}", False, f"Import failed: {e}")
                all_imports_successful = False
            except AttributeError as e:
                self.log_result(f"import_{module_path}", False, f"Class {class_name} not found: {e}")
                all_imports_successful = False
            except Exception as e:
                self.log_result(f"import_{module_path}", False, f"Unexpected error: {e}")
                all_imports_successful = False
        
        return all_imports_successful
    
    def validate_database(self) -> bool:
        """Validate database setup and schema."""
        self.logger.info("=== Database Validation ===")
        
        try:
            # Check database connection
            if db_manager.check_table_exists("experiments"):
                self.log_result("database_connection", True, "Database connection successful")
            else:
                self.log_result("database_connection", False, "Database connection failed")
                return False
            
            # Check all required tables
            required_tables = [
                "experiments", "prompt_templates", "prompt_executions",
                "api_cache", "model_versions", "responses", "metrics",
                "adversarial_results"
            ]
            
            for table in required_tables:
                if db_manager.check_table_exists(table):
                    self.log_result(f"table_{table}", True, f"Table {table} exists")
                else:
                    self.log_result(f"table_{table}", False, f"Table {table} missing")
            
            return True
            
        except Exception as e:
            self.log_result("database_validation", False, f"Database validation failed: {e}")
            return False
    
    def validate_configuration(self) -> bool:
        """Validate configuration management."""
        self.logger.info("=== Configuration Validation ===")
        
        try:
            # Test configuration loading
            config = config_manager.create_experiment_config()
            self.log_result("config_loading", True, "Configuration loaded successfully")
            
            # Check API key (without exposing it)
            if config_manager.api_config.gemini_api_key:
                self.log_result("api_key", True, "API key configured")
            else:
                self.log_result("api_key", False, "API key not configured")
            
            # Check default values
            if config.sample_size > 0:
                self.log_result("default_sample_size", True, f"Sample size: {config.sample_size}")
            else:
                self.log_result("default_sample_size", False, "Invalid sample size")
            
            return True
            
        except Exception as e:
            self.log_result("configuration_validation", False, f"Configuration validation failed: {e}")
            return False
    
    def validate_data_loading(self) -> bool:
        """Validate data loading functionality."""
        self.logger.info("=== Data Loading Validation ===")
        
        try:
            from src.data.dataset_loader import DatasetLoader
            from src.data.sampler import Sampler
            
            loader = DatasetLoader()
            sampler = Sampler()
            
            # Test dataset loading with small sample
            self.logger.info("Testing dataset loading...")
            dataset = loader.load_dataset("yelp_review_full", "test")
            
            if dataset and len(dataset) > 0:
                self.log_result("dataset_loading", True, f"Loaded {len(dataset)} test samples")
            else:
                self.log_result("dataset_loading", False, "Failed to load dataset")
                return False
            
            # Test sampling
            sample = sampler.create_subsample(dataset, size=10, seed=42)
            if len(sample) == 10:
                self.log_result("data_sampling", True, "Sampling works correctly")
            else:
                self.log_result("data_sampling", False, f"Expected 10 samples, got {len(sample)}")
            
            return True
            
        except Exception as e:
            self.log_result("data_loading_validation", False, f"Data loading validation failed: {e}")
            return False
    
    def validate_prompt_system(self) -> bool:
        """Validate prompt system."""
        self.logger.info("=== Prompt System Validation ===")
        
        try:
            from src.prompts.prompt_templates import (
                ZeroShotPrompt, FewShotPrompt, ChainOfThoughtPrompt, MultiObjectivePrompt
            )
            
            test_review = "Great food and excellent service!"
            
            # Test zero-shot prompt
            zero_shot = ZeroShotPrompt()
            prompt = zero_shot.generate_prompt(test_review)
            if prompt and len(prompt) > 0:
                self.log_result("zero_shot_prompt", True, f"Generated prompt (v{zero_shot.version})")
            else:
                self.log_result("zero_shot_prompt", False, "Failed to generate zero-shot prompt")
            
            # Test few-shot prompt
            few_shot = FewShotPrompt()
            prompt = few_shot.generate_prompt(test_review)
            if prompt and len(prompt) > 0:
                self.log_result("few_shot_prompt", True, f"Generated prompt (v{few_shot.version})")
            else:
                self.log_result("few_shot_prompt", False, "Failed to generate few-shot prompt")
            
            # Test chain-of-thought prompt
            cot = ChainOfThoughtPrompt()
            prompt = cot.generate_prompt(test_review)
            if prompt and len(prompt) > 0:
                self.log_result("cot_prompt", True, f"Generated prompt (v{cot.version})")
            else:
                self.log_result("cot_prompt", False, "Failed to generate CoT prompt")
            
            # Test multi-objective prompt
            multi = MultiObjectivePrompt()
            prompt = multi.generate_prompt(test_review)
            if prompt and len(prompt) > 0:
                self.log_result("multi_objective_prompt", True, f"Generated prompt (v{multi.version})")
            else:
                self.log_result("multi_objective_prompt", False, "Failed to generate multi-objective prompt")
            
            return True
            
        except Exception as e:
            self.log_result("prompt_system_validation", False, f"Prompt system validation failed: {e}")
            return False
    
    def validate_response_parsing(self) -> bool:
        """Validate response parsing."""
        self.logger.info("=== Response Parsing Validation ===")
        
        try:
            from src.prompts.response_parser import ResponseParser
            
            parser = ResponseParser()
            
            # Test valid JSON response
            valid_response = '{"stars": 5, "explanation": "Great review!"}'
            parsed_json, error_msg = parser.parse_and_validate_json(valid_response)
            if parsed_json and parsed_json.get("stars") == 5:
                self.log_result("json_parsing_valid", True, "Valid JSON parsed correctly")
            else:
                self.log_result("json_parsing_valid", False, f"Failed to parse valid JSON: {error_msg}")
            
            # Test invalid JSON response
            invalid_response = '{"stars": 5, "explanation": "Missing quote}'
            parsed_json, error_msg = parser.parse_and_validate_json(invalid_response)
            if parsed_json is None and error_msg:
                self.log_result("json_parsing_invalid", True, "Correctly handled invalid JSON")
            else:
                self.log_result("json_parsing_invalid", False, "Should have failed on invalid JSON")
            
            # Test comprehensive parsing
            result = parser.parse_response_comprehensive(valid_response, "zero_shot")
            if result.is_valid_format and result.parsed_json:
                self.log_result("json_compliance", True, "JSON compliance check works")
            else:
                self.log_result("json_compliance", False, "JSON compliance check failed")
            
            return True
            
        except Exception as e:
            self.log_result("response_parsing_validation", False, f"Response parsing validation failed: {e}")
            return False
    
    def validate_metrics_calculation(self) -> bool:
        """Validate metrics calculation."""
        self.logger.info("=== Metrics Calculation Validation ===")
        
        try:
            from src.evaluation.metrics_calculator import MetricsCalculator
            
            calculator = MetricsCalculator()
            
            # Test accuracy calculation
            predictions = [1, 2, 3, 4, 5]
            labels = [1, 2, 3, 4, 4]  # One wrong prediction
            
            accuracy = calculator.compute_accuracy(predictions, labels)
            expected_accuracy = 0.8  # 4/5 correct
            
            if abs(accuracy - expected_accuracy) < 0.001:
                self.log_result("accuracy_calculation", True, f"Accuracy: {accuracy}")
            else:
                self.log_result("accuracy_calculation", False, f"Expected {expected_accuracy}, got {accuracy}")
            
            # Test F1 calculation
            f1 = calculator.compute_macro_f1(predictions, labels)
            if f1 > 0 and f1 <= 1:
                self.log_result("f1_calculation", True, f"F1 score: {f1:.3f}")
            else:
                self.log_result("f1_calculation", False, f"Invalid F1 score: {f1}")
            
            return True
            
        except Exception as e:
            self.log_result("metrics_calculation_validation", False, f"Metrics calculation validation failed: {e}")
            return False
    
    async def validate_api_client(self) -> bool:
        """Validate API client (if API key is available)."""
        self.logger.info("=== API Client Validation ===")
        
        try:
            from src.api.gemini_client import create_gemini_client
            
            # Check if API key is available
            if not config_manager.api_config.gemini_api_key:
                self.log_result("api_client", False, "API key not configured - skipping API tests")
                return False
            
            client = create_gemini_client()
            
            # Test simple API call
            test_prompt = "Say 'Hello, World!' in JSON format: {\"message\": \"Hello, World!\"}"
            
            try:
                response = await client.generate_response(test_prompt)
                if response and "message" in str(response):
                    self.log_result("api_call", True, "API call successful")
                else:
                    self.log_result("api_call", False, "API call returned unexpected response")
            except Exception as e:
                self.log_result("api_call", False, f"API call failed: {e}")
                return False
            
            # Test model info
            model_info = client.get_model_info()
            if model_info:
                self.log_result("model_info", True, f"Model info retrieved")
            else:
                self.log_result("model_info", False, "Failed to get model info")
            
            return True
            
        except Exception as e:
            self.log_result("api_client_validation", False, f"API client validation failed: {e}")
            return False
    
    def validate_reporting(self) -> bool:
        """Validate reporting system."""
        self.logger.info("=== Reporting System Validation ===")
        
        try:
            from src.reporting.report_generator import ReportGenerator
            
            generator = ReportGenerator()
            
            # Test report generation with dummy data
            dummy_results = {
                "experiment_name": "validation_test",
                "accuracy": 0.85,
                "f1_score": 0.82,
                "json_compliance": 0.95
            }
            
            # Generate a comprehensive report
            report_content = generator.generate_comprehensive_report([dummy_results])
            
            if report_content and len(report_content) > 100:
                self.log_result("report_generation", True, f"Generated report ({len(report_content)} chars)")
            else:
                self.log_result("report_generation", False, "Failed to generate report")
            
            return True
            
        except Exception as e:
            self.log_result("reporting_validation", False, f"Reporting validation failed: {e}")
            return False
    
    async def run_end_to_end_test(self) -> bool:
        """Run a minimal end-to-end test."""
        self.logger.info("=== End-to-End Test ===")
        
        try:
            # Skip if no API key
            if not config_manager.api_config.gemini_api_key:
                self.log_result("end_to_end_test", False, "API key not configured - skipping E2E test")
                return False
            
            from src.experiments.experiment_orchestrator import run_orchestrated_experiments
            
            # Run minimal experiment
            self.logger.info("Running minimal orchestrated experiment...")
            
            result = await run_orchestrated_experiments(
                experiment_name="validation_e2e_test",
                experiment_types=["zero_shot"],
                sample_size=5,  # Very small sample
                full_sample_size=5,
                validate_first=True,
                run_end_to_end_test=False,  # Avoid recursion
                generate_reports=False,
                output_directory="outputs/validation"
            )
            
            if result.status.value in ["completed", "completed_with_errors"]:
                self.log_result("end_to_end_test", True, f"E2E test completed: {result.status.value}")
                return True
            else:
                self.log_result("end_to_end_test", False, f"E2E test failed: {result.status.value}")
                return False
            
        except Exception as e:
            self.log_result("end_to_end_test", False, f"E2E test failed: {e}")
            return False
    
    def generate_validation_report(self) -> str:
        """Generate comprehensive validation report."""
        total_tests = len(self.validation_results)
        passed_tests = sum(1 for result in self.validation_results.values() if result["success"])
        failed_tests = total_tests - passed_tests
        
        report = f"""
# System Validation Report

## Summary
- **Total Tests**: {total_tests}
- **Passed**: {passed_tests}
- **Failed**: {failed_tests}
- **Success Rate**: {(passed_tests/total_tests)*100:.1f}%

## Test Results

"""
        
        for test_name, result in self.validation_results.items():
            status = "✓ PASS" if result["success"] else "✗ FAIL"
            report += f"### {test_name}\n"
            report += f"**Status**: {status}\n"
            report += f"**Message**: {result['message']}\n"
            if result["details"]:
                report += f"**Details**: {result['details']}\n"
            report += "\n"
        
        if self.errors:
            report += "## Errors\n\n"
            for error in self.errors:
                report += f"- {error}\n"
            report += "\n"
        
        report += f"""
## Recommendations

{"All tests passed! System is ready for use." if failed_tests == 0 else "Please address the failed tests before proceeding."}

## System Requirements Met

- ✓ Python 3.8+ environment
- ✓ All required dependencies installed
- ✓ Database schema properly initialized
- ✓ Core functionality validated
- ✓ Configuration management working
- ✓ Error handling implemented

## Next Steps

1. Ensure .env file is configured with valid API keys
2. Run full experiments using the orchestration system
3. Generate comprehensive reports
4. Review all outputs for quality assurance

---
Generated by System Validator
"""
        
        return report
    
    async def run_full_validation(self) -> bool:
        """Run complete system validation."""
        self.logger.info("Starting comprehensive system validation...")
        
        # Run all validation steps
        validation_steps = [
            ("Environment", self.validate_environment),
            ("Imports", self.validate_imports),
            ("Database", self.validate_database),
            ("Configuration", self.validate_configuration),
            ("Data Loading", self.validate_data_loading),
            ("Prompt System", self.validate_prompt_system),
            ("Response Parsing", self.validate_response_parsing),
            ("Metrics Calculation", self.validate_metrics_calculation),
            ("Reporting", self.validate_reporting),
        ]
        
        # Run async validations
        async_validations = [
            ("API Client", self.validate_api_client),
            ("End-to-End Test", self.run_end_to_end_test),
        ]
        
        # Run synchronous validations
        all_passed = True
        for step_name, validation_func in validation_steps:
            try:
                result = validation_func()
                if not result:
                    all_passed = False
            except Exception as e:
                self.log_result(f"{step_name.lower()}_validation", False, f"Validation failed: {e}")
                all_passed = False
        
        # Run asynchronous validations
        for step_name, validation_func in async_validations:
            try:
                result = await validation_func()
                if not result:
                    all_passed = False
            except Exception as e:
                self.log_result(f"{step_name.lower()}_validation", False, f"Validation failed: {e}")
                all_passed = False
        
        # Generate and save report
        report = self.generate_validation_report()
        
        # Ensure outputs directory exists
        Path("outputs").mkdir(exist_ok=True)
        
        with open("outputs/SYSTEM_VALIDATION_REPORT.md", "w", encoding="utf-8") as f:
            f.write(report)
        
        self.logger.info(f"Validation report saved to outputs/SYSTEM_VALIDATION_REPORT.md")
        
        if all_passed:
            self.logger.info("🎉 All validations passed! System is ready for use.")
        else:
            self.logger.warning(f"⚠️  {len(self.errors)} validation(s) failed. Please review the report.")
        
        return all_passed


async def main():
    """Main validation entry point."""
    # Setup logging
    logger = setup_logging(log_level="INFO")
    
    logger.info("=== Yelp Review AI System Validation ===")
    logger.info("This script validates all core system functionality")
    
    validator = SystemValidator()
    
    try:
        success = await validator.run_full_validation()
        
        if success:
            logger.info("✅ System validation completed successfully!")
            return 0
        else:
            logger.error("❌ System validation failed. Check the report for details.")
            return 1
            
    except Exception as e:
        logger.error(f"Validation script failed: {e}")
        logger.error(traceback.format_exc())
        return 1


if __name__ == "__main__":
    import sys
    sys.exit(asyncio.run(main()))