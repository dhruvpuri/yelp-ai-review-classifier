"""
Prompt template system for Yelp Review AI System.
Implements versioned prompt templates with database storage and execution tracking.
"""

import json
import logging
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass

from ..database.db_manager import db_manager


@dataclass
class PromptExecution:
    """Container for prompt execution metadata."""
    prompt_type: str
    prompt_version: str
    full_prompt_text: str
    experiment_id: Optional[int] = None
    response_id: Optional[int] = None
    timestamp: Optional[datetime] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for storage."""
        return {
            'prompt_type': self.prompt_type,
            'prompt_version': self.prompt_version,
            'full_prompt_text': self.full_prompt_text,
            'experiment_id': self.experiment_id,
            'response_id': self.response_id,
            'timestamp': self.timestamp.isoformat() if self.timestamp else None
        }


class PromptTemplate(ABC):
    """
    Abstract base class for all prompt templates.
    Provides versioning, storage, and execution tracking.
    """
    
    def __init__(self, version: str = "1.0"):
        """
        Initialize prompt template.
        
        Args:
            version: Template version string
        """
        self.version = version
        self.prompt_type = self.__class__.__name__
        self.logger = logging.getLogger(__name__)
        
        # Store template in database
        self._store_template()
    
    @abstractmethod
    def generate_prompt(self, review_text: str, **kwargs) -> str:
        """
        Generate prompt for given review text.
        
        Args:
            review_text: The review text to classify
            **kwargs: Additional parameters for prompt generation
            
        Returns:
            Complete prompt string
        """
        pass
    
    @abstractmethod
    def get_template_content(self) -> str:
        """
        Get the template content for storage.
        
        Returns:
            Template content string
        """
        pass
    
    def _store_template(self) -> None:
        """Store template in database with versioning."""
        try:
            template_content = self.get_template_content()
            
            # Check if this version already exists
            existing = db_manager.execute_query(
                "SELECT id FROM prompt_templates WHERE prompt_type = ? AND version = ?",
                (self.prompt_type, self.version)
            )
            
            if not existing:
                # Insert new template version
                db_manager.execute_insert(
                    "INSERT INTO prompt_templates (prompt_type, version, template_content) VALUES (?, ?, ?)",
                    (self.prompt_type, self.version, template_content)
                )
                self.logger.info(f"Stored {self.prompt_type} template version {self.version}")
            
        except Exception as e:
            self.logger.error(f"Failed to store template {self.prompt_type} v{self.version}: {e}")
    
    def log_execution(self, 
                     full_prompt: str, 
                     experiment_id: Optional[int] = None,
                     response_id: Optional[int] = None) -> int:
        """
        Log prompt execution to database.
        
        Args:
            full_prompt: Complete prompt text sent to API
            experiment_id: Associated experiment ID
            response_id: Associated response ID
            
        Returns:
            Execution ID
        """
        try:
            execution_id = db_manager.execute_insert(
                """INSERT INTO prompt_executions 
                   (experiment_id, prompt_type, prompt_version, full_prompt_text, response_id)
                   VALUES (?, ?, ?, ?, ?)""",
                (experiment_id, self.prompt_type, self.version, full_prompt, response_id)
            )
            
            self.logger.debug(f"Logged execution {execution_id} for {self.prompt_type} v{self.version}")
            return execution_id
            
        except Exception as e:
            self.logger.error(f"Failed to log execution for {self.prompt_type}: {e}")
            return -1
    
    def get_execution_history(self, limit: int = 100) -> List[Dict[str, Any]]:
        """
        Get execution history for this template.
        
        Args:
            limit: Maximum number of executions to return
            
        Returns:
            List of execution records
        """
        try:
            executions = db_manager.execute_query(
                """SELECT * FROM prompt_executions 
                   WHERE prompt_type = ? AND prompt_version = ?
                   ORDER BY timestamp DESC LIMIT ?""",
                (self.prompt_type, self.version, limit)
            )
            
            return [dict(row) for row in executions]
            
        except Exception as e:
            self.logger.error(f"Failed to get execution history: {e}")
            return []


class ZeroShotPrompt(PromptTemplate):
    """
    Zero-shot prompt template for direct classification without examples.
    Goal: Get the model to classify a review without examples.
    """
    
    def __init__(self, version: str = "1.0"):
        super().__init__(version)
    
    def get_template_content(self) -> str:
        """Get template content for storage."""
        return """Classify the following Yelp review into 1–5 stars. Output in strict JSON: { "stars": X, "explanation": "..." }

Review: "{review_text}" """
    
    def generate_prompt(self, review_text: str, **kwargs) -> str:
        """
        Generate zero-shot classification prompt (no examples provided to AI).
        
        Zero-shot means the AI gets no examples - just the instruction and the review to classify.
        This tests the AI's inherent understanding of sentiment without any guidance.
        The prompt asks for strict JSON format to ensure consistent, parseable responses.
        
        Args:
            review_text: The review text to classify (e.g., "Great food but slow service")
            **kwargs: Additional parameters (unused for zero-shot, but kept for interface consistency)
            
        Returns:
            Complete prompt string ready to send to AI model
        """
        prompt = f"""Classify the following Yelp review into 1–5 stars. Output in strict JSON: {{ "stars": X, "explanation": "..." }}

Review: "{review_text}" """
        
        return prompt.strip()


class FewShotPrompt(PromptTemplate):
    """
    Few-shot prompt template with examples before the target review.
    Goal: Give the model a couple of review/classification examples before the new review.
    """
    
    def __init__(self, version: str = "1.0"):
        super().__init__(version)
        
        # Default examples covering different star ratings
        self.default_examples = [
            {
                "review": "Amazing food and incredible service! Best restaurant experience ever.",
                "stars": 5,
                "explanation": "Extremely positive review with superlatives."
            },
            {
                "review": "Food was okay, nothing special. Service was average.",
                "stars": 3,
                "explanation": "Neutral review with mixed but average sentiment."
            },
            {
                "review": "Terrible experience. Cold food, rude staff. Never coming back.",
                "stars": 1,
                "explanation": "Very negative review with multiple complaints."
            }
        ]
    
    def get_template_content(self) -> str:
        """Get template content for storage."""
        return """Classify Yelp reviews. Output must be: { "stars": X, "explanation": "..." }

{examples}

Review: "{review_text}" """
    
    def generate_prompt(self, 
                       review_text: str, 
                       examples: Optional[List[Dict[str, Any]]] = None,
                       **kwargs) -> str:
        """
        Generate few-shot classification prompt with examples.
        
        Args:
            review_text: The review text to classify
            examples: List of example reviews with ratings (uses defaults if None)
            **kwargs: Additional parameters
            
        Returns:
            Complete prompt string
        """
        # Use provided examples or defaults
        examples_to_use = examples or self.default_examples
        
        # Format examples
        example_strings = []
        for example in examples_to_use:
            example_str = f"""Review: "{example['review']}"
{{ "stars": {example['stars']}, "explanation": "{example['explanation']}" }}"""
            example_strings.append(example_str)
        
        examples_text = "\n\n".join(example_strings)
        
        prompt = f"""Classify Yelp reviews. Output must be: {{ "stars": X, "explanation": "..." }}

{examples_text}

Review: "{review_text}" """
        
        return prompt.strip()


class ChainOfThoughtPrompt(PromptTemplate):
    """
    Chain-of-thought prompt template that requests step-by-step reasoning.
    Goal: Instruct the model to reason step by step before outputting the answer.
    """
    
    def __init__(self, version: str = "1.0"):
        super().__init__(version)
    
    def get_template_content(self) -> str:
        """Get template content for storage."""
        return """Analyze the following review step by step, then provide a star rating.

Review: "{review_text}"

Please analyze step by step:
1. List positive aspects
2. List negative aspects  
3. Decide on a 1–5 stars rating and explain

Output as JSON with reasoning as a single text string: {{ "reasoning": "Step 1: Positive aspects... Step 2: Negative aspects... Step 3: Rating decision...", "stars": X, "explanation": "..." }}"""
    
    def generate_prompt(self, review_text: str, **kwargs) -> str:
        """
        Generate chain-of-thought reasoning prompt.
        
        Args:
            review_text: The review text to classify
            **kwargs: Additional parameters (unused for chain-of-thought)
            
        Returns:
            Complete prompt string
        """
        prompt = f"""Analyze the following review step by step, then provide a star rating.

Review: "{review_text}"

Please analyze step by step:
1. List positive aspects
2. List negative aspects  
3. Decide on a 1–5 stars rating and explain

Output as JSON with reasoning as a single text string: {{ "reasoning": "Step 1: Positive aspects... Step 2: Negative aspects... Step 3: Rating decision...", "stars": X, "explanation": "..." }}"""
        
        return prompt.strip()


class MultiObjectivePrompt(PromptTemplate):
    """
    Multi-objective prompt template for comprehensive business analysis.
    Goal: Get stars, key complaint/compliment, and a business response.
    """
    
    def __init__(self, version: str = "1.0"):
        super().__init__(version)
    
    def get_template_content(self) -> str:
        """Get template content for storage."""
        return """For the following review, output:
1. Star rating (1–5)
2. Main complaint or compliment (short phrase)
3. Short, polite business response

Output as JSON: {{
  "stars": X,
  "key_point": "...",
  "business_response": "..."
}}

Review: "{review_text}" """
    
    def generate_prompt(self, review_text: str, **kwargs) -> str:
        """
        Generate multi-objective analysis prompt.
        
        Args:
            review_text: The review text to classify
            **kwargs: Additional parameters (unused for multi-objective)
            
        Returns:
            Complete prompt string
        """
        prompt = f"""For the following review, output:
1. Star rating (1–5)
2. Main complaint or compliment (short phrase)
3. Short, polite business response

Output as JSON: {{
  "stars": X,
  "key_point": "...",
  "business_response": "..."
}}

Review: "{review_text}" """
        
        return prompt.strip()


class PromptManager:
    """
    Manager class for prompt templates with versioning and retrieval.
    """
    
    def __init__(self):
        """Initialize prompt manager."""
        self.logger = logging.getLogger(__name__)
        self._templates = {}
        
        # Initialize default templates
        self.register_template("zero_shot", ZeroShotPrompt())
        self.register_template("few_shot", FewShotPrompt())
        self.register_template("chain_of_thought", ChainOfThoughtPrompt())
        self.register_template("multi_objective", MultiObjectivePrompt())
    
    def register_template(self, name: str, template: PromptTemplate) -> None:
        """
        Register a prompt template.
        
        Args:
            name: Template name for retrieval
            template: PromptTemplate instance
        """
        self._templates[name] = template
        self.logger.info(f"Registered template: {name} ({template.prompt_type} v{template.version})")
    
    def get_template(self, name: str) -> Optional[PromptTemplate]:
        """
        Get prompt template by name.
        
        Args:
            name: Template name
            
        Returns:
            PromptTemplate instance or None if not found
        """
        return self._templates.get(name)
    
    def list_templates(self) -> Dict[str, str]:
        """
        List all registered templates.
        
        Returns:
            Dictionary mapping template names to their types and versions
        """
        return {
            name: f"{template.prompt_type} v{template.version}"
            for name, template in self._templates.items()
        }
    
    def get_template_versions(self, prompt_type: str) -> List[Dict[str, Any]]:
        """
        Get all versions of a specific prompt type from database.
        
        Args:
            prompt_type: Type of prompt template
            
        Returns:
            List of template version records
        """
        try:
            versions = db_manager.execute_query(
                "SELECT * FROM prompt_templates WHERE prompt_type = ? ORDER BY timestamp DESC",
                (prompt_type,)
            )
            return [dict(row) for row in versions]
            
        except Exception as e:
            self.logger.error(f"Failed to get template versions for {prompt_type}: {e}")
            return []
    
    def generate_prompt(self, 
                       template_name: str, 
                       review_text: str, 
                       **kwargs) -> Tuple[str, Optional[PromptTemplate]]:
        """
        Generate prompt using specified template.
        
        Args:
            template_name: Name of template to use
            review_text: Review text to process
            **kwargs: Additional parameters for prompt generation
            
        Returns:
            Tuple of (generated_prompt, template_instance)
        """
        template = self.get_template(template_name)
        if not template:
            self.logger.error(f"Template not found: {template_name}")
            return "", None
        
        try:
            prompt = template.generate_prompt(review_text, **kwargs)
            return prompt, template
            
        except Exception as e:
            self.logger.error(f"Failed to generate prompt with {template_name}: {e}")
            return "", template


# Global prompt manager instance
prompt_manager = PromptManager()


# Convenience functions for direct access
def create_zero_shot_prompt(review_text: str) -> Tuple[str, PromptTemplate]:
    """Create zero-shot prompt for review."""
    return prompt_manager.generate_prompt("zero_shot", review_text)


def create_few_shot_prompt(review_text: str, examples: Optional[List[Dict]] = None) -> Tuple[str, PromptTemplate]:
    """Create few-shot prompt for review."""
    return prompt_manager.generate_prompt("few_shot", review_text, examples=examples)


def create_chain_of_thought_prompt(review_text: str) -> Tuple[str, PromptTemplate]:
    """Create chain-of-thought prompt for review."""
    return prompt_manager.generate_prompt("chain_of_thought", review_text)


def create_multi_objective_prompt(review_text: str) -> Tuple[str, PromptTemplate]:
    """Create multi-objective prompt for review."""
    return prompt_manager.generate_prompt("multi_objective", review_text)