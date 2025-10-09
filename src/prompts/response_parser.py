"""
Response parser utilities for handling Gemini API responses.
Handles JSON extraction from markdown code blocks and validation.
"""

import json
import re
import logging
from typing import Dict, Any, Optional, Tuple, List
from dataclasses import dataclass, field
from collections import defaultdict
from enum import Enum


class ErrorCategory(Enum):
    """Categories for parsing and validation errors."""
    NO_JSON_FOUND = "no_json_found"
    JSON_DECODE_ERROR = "json_decode_error"
    MISSING_REQUIRED_FIELD = "missing_required_field"
    INVALID_STAR_RATING = "invalid_star_rating"
    INVALID_FIELD_TYPE = "invalid_field_type"
    EMPTY_FIELD = "empty_field"
    UNKNOWN_ERROR = "unknown_error"


@dataclass
class ParseResult:
    """Result of parsing and validation."""
    raw_response: str
    extracted_json: Optional[str] = None
    parsed_json: Optional[Dict[str, Any]] = None
    is_valid_json: bool = False
    is_valid_format: bool = False
    error_category: Optional[ErrorCategory] = None
    error_message: str = ""
    stars: Optional[int] = None
    explanation: Optional[str] = None
    business_response: Optional[str] = None
    reasoning: Optional[str] = None
    key_point: Optional[str] = None


@dataclass
class ComplianceStats:
    """Statistics for JSON compliance tracking."""
    total_responses: int = 0
    valid_json_count: int = 0
    valid_format_count: int = 0
    error_counts: Dict[ErrorCategory, int] = field(default_factory=lambda: defaultdict(int))
    error_examples: Dict[ErrorCategory, List[str]] = field(default_factory=lambda: defaultdict(list))
    
    @property
    def json_compliance_rate(self) -> float:
        """Calculate JSON compliance rate."""
        return self.valid_json_count / self.total_responses if self.total_responses > 0 else 0.0
    
    @property
    def format_compliance_rate(self) -> float:
        """Calculate format compliance rate."""
        return self.valid_format_count / self.total_responses if self.total_responses > 0 else 0.0


class ResponseParser:
    """Parser for handling and validating API responses."""
    
    def __init__(self):
        """Initialize response parser."""
        self.logger = logging.getLogger(__name__)
        self.compliance_stats = ComplianceStats()
    
    def extract_json_from_response(self, response_text: str) -> Optional[str]:
        """
        Extract JSON from response text, handling markdown code blocks.
        
        Args:
            response_text: Raw response text from API
            
        Returns:
            Extracted JSON string or None if not found
        """
        # Remove leading/trailing whitespace
        text = response_text.strip()
        
        # Pattern 1: JSON wrapped in markdown code blocks
        markdown_pattern = r'```(?:json)?\s*(\{.*?\})\s*```'
        match = re.search(markdown_pattern, text, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()
        
        # Pattern 2: Direct JSON (starts with { and ends with })
        json_pattern = r'(\{.*\})'
        match = re.search(json_pattern, text, re.DOTALL)
        if match:
            return match.group(1).strip()
        
        # Pattern 3: JSON on its own line
        lines = text.split('\n')
        for line in lines:
            line = line.strip()
            if line.startswith('{') and line.endswith('}'):
                return line
        
        return None
    
    def parse_and_validate_json(self, response_text: str) -> Tuple[Optional[Dict[str, Any]], str]:
        """
        Parse and validate JSON response.
        
        Args:
            response_text: Raw response text from API
            
        Returns:
            Tuple of (parsed_json, error_message)
        """
        # Extract JSON
        json_text = self.extract_json_from_response(response_text)
        if not json_text:
            return None, "No JSON found in response"
        
        # Parse JSON
        try:
            parsed = json.loads(json_text)
            return parsed, ""
        except json.JSONDecodeError as e:
            return None, f"JSON decode error: {e}"
    
    def parse_response_comprehensive(self, response_text: str, response_type: str = "zero_shot") -> ParseResult:
        """
        Parse and validate AI responses with comprehensive error tracking.
        
        This is the critical function that converts raw AI text into structured data.
        The AI might return responses in various formats (markdown, plain text, etc.)
        and this function extracts the JSON and validates it meets our requirements.
        
        The parsing process:
        1. Extract JSON from response (handles markdown code blocks, plain text, etc.)
        2. Parse JSON and validate syntax
        3. Check required fields exist (stars, explanation, etc.)
        4. Validate field types and ranges (stars must be 1-5 integer)
        5. Track errors for analysis and system improvement
        6. Return structured result with success/failure info
        
        Args:
            response_text: Raw text response from AI model (e.g., "```json\n{\"stars\": 4}```")
            response_type: Type of prompt used ("zero_shot", "chain_of_thought", "multi_objective")
            
        Returns:
            ParseResult containing:
            - is_valid_json: Whether JSON was successfully parsed
            - stars: Extracted star rating (1-5) or None if failed
            - parsed_json: Full parsed JSON object
            - error_category: Type of error if parsing failed
            - error_message: Detailed error description
        """
        result = ParseResult(raw_response=response_text)
        
        # Update total count
        self.compliance_stats.total_responses += 1
        
        try:
            # Step 1: Extract JSON
            result.extracted_json = self.extract_json_from_response(response_text)
            if not result.extracted_json:
                result.error_category = ErrorCategory.NO_JSON_FOUND
                result.error_message = "No JSON found in response"
                self._record_error(result.error_category, response_text[:200])
                return result
            
            # Step 2: Parse JSON
            try:
                result.parsed_json = json.loads(result.extracted_json)
                result.is_valid_json = True
                self.compliance_stats.valid_json_count += 1
            except json.JSONDecodeError as e:
                result.error_category = ErrorCategory.JSON_DECODE_ERROR
                result.error_message = f"JSON decode error: {e}"
                self._record_error(result.error_category, result.extracted_json[:200])
                return result
            
            # Step 3: Validate format based on response type
            if response_type == "zero_shot":
                is_valid, error_msg, error_cat = self._validate_zero_shot_comprehensive(result.parsed_json)
            elif response_type == "chain_of_thought":
                is_valid, error_msg, error_cat = self._validate_chain_of_thought_comprehensive(result.parsed_json)
            elif response_type == "multi_objective":
                is_valid, error_msg, error_cat = self._validate_multi_objective_comprehensive(result.parsed_json)
            else:
                is_valid, error_msg, error_cat = False, f"Unknown response type: {response_type}", ErrorCategory.UNKNOWN_ERROR
            
            result.is_valid_format = is_valid
            if not is_valid:
                result.error_category = error_cat
                result.error_message = error_msg
                self._record_error(error_cat, response_text[:200])
            else:
                self.compliance_stats.valid_format_count += 1
                # Extract fields for easy access
                self._extract_fields(result)
            
        except Exception as e:
            result.error_category = ErrorCategory.UNKNOWN_ERROR
            result.error_message = f"Unexpected error: {e}"
            self._record_error(result.error_category, response_text[:200])
            self.logger.error(f"Unexpected error in parse_response_comprehensive: {e}")
        
        return result
    
    def _validate_zero_shot_comprehensive(self, parsed_json: Dict[str, Any]) -> Tuple[bool, str, Optional[ErrorCategory]]:
        """Comprehensive validation for zero-shot responses."""
        required_fields = ["stars", "explanation"]
        
        # Check required fields
        for field in required_fields:
            if field not in parsed_json:
                return False, f"Missing required field: {field}", ErrorCategory.MISSING_REQUIRED_FIELD
        
        # Validate stars
        stars = parsed_json.get("stars")
        if not isinstance(stars, int):
            return False, f"Stars must be integer, got {type(stars).__name__}", ErrorCategory.INVALID_FIELD_TYPE
        if not (1 <= stars <= 5):
            return False, f"Invalid stars value: {stars} (must be 1-5)", ErrorCategory.INVALID_STAR_RATING
        
        # Validate explanation
        explanation = parsed_json.get("explanation")
        if not isinstance(explanation, str):
            return False, f"Explanation must be string, got {type(explanation).__name__}", ErrorCategory.INVALID_FIELD_TYPE
        if not explanation.strip():
            return False, "Explanation cannot be empty", ErrorCategory.EMPTY_FIELD
        
        return True, "", None
    
    def _validate_chain_of_thought_comprehensive(self, parsed_json: Dict[str, Any]) -> Tuple[bool, str, Optional[ErrorCategory]]:
        """Comprehensive validation for chain-of-thought responses."""
        required_fields = ["reasoning", "stars", "explanation"]
        
        # Check required fields
        for field in required_fields:
            if field not in parsed_json:
                return False, f"Missing required field: {field}", ErrorCategory.MISSING_REQUIRED_FIELD
        
        # Validate stars
        stars = parsed_json.get("stars")
        if not isinstance(stars, int):
            return False, f"Stars must be integer, got {type(stars).__name__}", ErrorCategory.INVALID_FIELD_TYPE
        if not (1 <= stars <= 5):
            return False, f"Invalid stars value: {stars} (must be 1-5)", ErrorCategory.INVALID_STAR_RATING
        
        # Validate text fields
        for field in ["reasoning", "explanation"]:
            value = parsed_json.get(field)
            if not isinstance(value, str):
                return False, f"{field} must be string, got {type(value).__name__}", ErrorCategory.INVALID_FIELD_TYPE
            if not value.strip():
                return False, f"{field} cannot be empty", ErrorCategory.EMPTY_FIELD
        
        return True, "", None
    
    def _validate_multi_objective_comprehensive(self, parsed_json: Dict[str, Any]) -> Tuple[bool, str, Optional[ErrorCategory]]:
        """Comprehensive validation for multi-objective responses."""
        required_fields = ["stars", "key_point", "business_response"]
        
        # Check required fields
        for field in required_fields:
            if field not in parsed_json:
                return False, f"Missing required field: {field}", ErrorCategory.MISSING_REQUIRED_FIELD
        
        # Validate stars
        stars = parsed_json.get("stars")
        if not isinstance(stars, int):
            return False, f"Stars must be integer, got {type(stars).__name__}", ErrorCategory.INVALID_FIELD_TYPE
        if not (1 <= stars <= 5):
            return False, f"Invalid stars value: {stars} (must be 1-5)", ErrorCategory.INVALID_STAR_RATING
        
        # Validate text fields
        for field in ["key_point", "business_response"]:
            value = parsed_json.get(field)
            if not isinstance(value, str):
                return False, f"{field} must be string, got {type(value).__name__}", ErrorCategory.INVALID_FIELD_TYPE
            if not value.strip():
                return False, f"{field} cannot be empty", ErrorCategory.EMPTY_FIELD
        
        return True, "", None
    
    def _extract_fields(self, result: ParseResult) -> None:
        """Extract common fields from parsed JSON for easy access."""
        if not result.parsed_json:
            return
        
        result.stars = result.parsed_json.get("stars")
        result.explanation = result.parsed_json.get("explanation")
        result.business_response = result.parsed_json.get("business_response")
        result.reasoning = result.parsed_json.get("reasoning")
        result.key_point = result.parsed_json.get("key_point")
    
    def _record_error(self, error_category: ErrorCategory, example: str) -> None:
        """Record error for compliance tracking."""
        self.compliance_stats.error_counts[error_category] += 1
        
        # Store up to 3 examples per error category
        if len(self.compliance_stats.error_examples[error_category]) < 3:
            self.compliance_stats.error_examples[error_category].append(example)
    
    def get_compliance_stats(self) -> ComplianceStats:
        """Get current compliance statistics."""
        return self.compliance_stats
    
    def log_compliance_report(self) -> None:
        """Log detailed compliance report."""
        stats = self.compliance_stats
        
        self.logger.info("=== RESPONSE PARSING COMPLIANCE REPORT ===")
        self.logger.info(f"Total responses processed: {stats.total_responses}")
        self.logger.info(f"JSON compliance rate: {stats.json_compliance_rate:.2%} ({stats.valid_json_count}/{stats.total_responses})")
        self.logger.info(f"Format compliance rate: {stats.format_compliance_rate:.2%} ({stats.valid_format_count}/{stats.total_responses})")
        
        if stats.error_counts:
            self.logger.info("\nError breakdown:")
            for error_cat, count in stats.error_counts.items():
                percentage = count / stats.total_responses * 100
                self.logger.info(f"  {error_cat.value}: {count} ({percentage:.1f}%)")
                
                # Show examples
                examples = stats.error_examples.get(error_cat, [])
                for i, example in enumerate(examples, 1):
                    self.logger.info(f"    Example {i}: {example}")
        
        self.logger.info("=== END COMPLIANCE REPORT ===")
    
    def reset_stats(self) -> None:
        """Reset compliance statistics."""
        self.compliance_stats = ComplianceStats()
    
    def validate_zero_shot_response(self, parsed_json: Dict[str, Any]) -> Tuple[bool, str]:
        """
        Validate zero-shot response format.
        
        Args:
            parsed_json: Parsed JSON response
            
        Returns:
            Tuple of (is_valid, error_message)
        """
        required_fields = ["stars", "explanation"]
        
        for field in required_fields:
            if field not in parsed_json:
                return False, f"Missing required field: {field}"
        
        # Validate stars range
        stars = parsed_json.get("stars")
        if not isinstance(stars, int) or not (1 <= stars <= 5):
            return False, f"Invalid stars value: {stars} (must be 1-5)"
        
        # Validate explanation
        explanation = parsed_json.get("explanation")
        if not isinstance(explanation, str) or not explanation.strip():
            return False, "Explanation must be a non-empty string"
        
        return True, ""
    
    def validate_chain_of_thought_response(self, parsed_json: Dict[str, Any]) -> Tuple[bool, str]:
        """
        Validate chain-of-thought response format.
        
        Args:
            parsed_json: Parsed JSON response
            
        Returns:
            Tuple of (is_valid, error_message)
        """
        required_fields = ["reasoning", "stars", "explanation"]
        
        for field in required_fields:
            if field not in parsed_json:
                return False, f"Missing required field: {field}"
        
        # Validate stars range
        stars = parsed_json.get("stars")
        if not isinstance(stars, int) or not (1 <= stars <= 5):
            return False, f"Invalid stars value: {stars} (must be 1-5)"
        
        # Validate reasoning and explanation
        for field in ["reasoning", "explanation"]:
            value = parsed_json.get(field)
            if not isinstance(value, str) or not value.strip():
                return False, f"{field} must be a non-empty string"
        
        return True, ""
    
    def validate_multi_objective_response(self, parsed_json: Dict[str, Any]) -> Tuple[bool, str]:
        """
        Validate multi-objective response format.
        
        Args:
            parsed_json: Parsed JSON response
            
        Returns:
            Tuple of (is_valid, error_message)
        """
        required_fields = ["stars", "key_point", "business_response"]
        
        for field in required_fields:
            if field not in parsed_json:
                return False, f"Missing required field: {field}"
        
        # Validate stars range
        stars = parsed_json.get("stars")
        if not isinstance(stars, int) or not (1 <= stars <= 5):
            return False, f"Invalid stars value: {stars} (must be 1-5)"
        
        # Validate text fields
        for field in ["key_point", "business_response"]:
            value = parsed_json.get(field)
            if not isinstance(value, str) or not value.strip():
                return False, f"{field} must be a non-empty string"
        
        return True, ""


# Global parser instance
response_parser = ResponseParser()


# Convenience functions (backward compatibility)
def parse_zero_shot_response(response_text: str) -> Tuple[Optional[Dict[str, Any]], bool, str]:
    """
    Parse and validate zero-shot response.
    
    Returns:
        Tuple of (parsed_json, is_valid, error_message)
    """
    result = response_parser.parse_response_comprehensive(response_text, "zero_shot")
    return result.parsed_json, result.is_valid_format, result.error_message


def parse_chain_of_thought_response(response_text: str) -> Tuple[Optional[Dict[str, Any]], bool, str]:
    """
    Parse and validate chain-of-thought response.
    
    Returns:
        Tuple of (parsed_json, is_valid, error_message)
    """
    result = response_parser.parse_response_comprehensive(response_text, "chain_of_thought")
    return result.parsed_json, result.is_valid_format, result.error_message


def parse_multi_objective_response(response_text: str) -> Tuple[Optional[Dict[str, Any]], bool, str]:
    """
    Parse and validate multi-objective response.
    
    Returns:
        Tuple of (parsed_json, is_valid, error_message)
    """
    result = response_parser.parse_response_comprehensive(response_text, "multi_objective")
    return result.parsed_json, result.is_valid_format, result.error_message


# New comprehensive functions
def parse_response_with_stats(response_text: str, response_type: str = "zero_shot") -> ParseResult:
    """
    Parse response with comprehensive error tracking and statistics.
    
    Args:
        response_text: Raw response text from API
        response_type: Type of response ("zero_shot", "chain_of_thought", "multi_objective")
        
    Returns:
        ParseResult with detailed parsing information
    """
    return response_parser.parse_response_comprehensive(response_text, response_type)


def get_parsing_stats() -> ComplianceStats:
    """Get current parsing compliance statistics."""
    return response_parser.get_compliance_stats()


def log_parsing_report() -> None:
    """Log detailed parsing compliance report."""
    response_parser.log_compliance_report()


def reset_parsing_stats() -> None:
    """Reset parsing statistics."""
    response_parser.reset_stats()