"""
LLM Judge for qualitative evaluation of multi-objective outputs.
Uses Google Gemini to evaluate faithfulness and actionability of business responses.
"""

import json
import logging
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class JudgmentCriteria:
    """Criteria for LLM judgment evaluation."""
    faithfulness: str
    actionability: str
    professionalism: str
    empathy: str


@dataclass
class JudgmentResult:
    """Result of LLM judgment evaluation."""
    faithfulness_score: float
    actionability_score: float
    professionalism_score: float
    empathy_score: float
    overall_score: float
    explanation: str
    raw_response: str


class LLMJudge:
    """Use LLM to evaluate qualitative aspects of multi-objective outputs."""
    
    def __init__(self, gemini_client=None):
        """
        Initialize LLM Judge.
        
        Args:
            gemini_client: Instance of GeminiClient for API calls
        """
        self.gemini_client = gemini_client
        self.criteria = JudgmentCriteria(
            faithfulness="Response accurately reflects the content and sentiment of the original review",
            actionability="Response provides specific, actionable steps the business can take",
            professionalism="Response maintains professional tone and appropriate business language",
            empathy="Response shows understanding and empathy for the customer's experience"
        )
    
    def create_judgment_prompt(self, review_text: str, business_response: str, key_point: str) -> str:
        """
        Create prompt for LLM judgment evaluation.
        
        Args:
            review_text: Original customer review
            business_response: Generated business response
            key_point: Extracted key complaint/compliment
            
        Returns:
            Formatted prompt for evaluation
        """
        prompt = f"""
You are an expert evaluator of business responses to customer reviews. Please evaluate the following business response based on the criteria below.

ORIGINAL REVIEW:
{review_text}

EXTRACTED KEY POINT:
{key_point}

BUSINESS RESPONSE:
{business_response}

EVALUATION CRITERIA:
1. Faithfulness (1-5): {self.criteria.faithfulness}
2. Actionability (1-5): {self.criteria.actionability}
3. Professionalism (1-5): {self.criteria.professionalism}
4. Empathy (1-5): {self.criteria.empathy}

Please provide scores for each criterion and an overall assessment. Output in JSON format:
{{
    "faithfulness_score": X,
    "actionability_score": X,
    "professionalism_score": X,
    "empathy_score": X,
    "overall_score": X,
    "explanation": "Detailed explanation of the evaluation..."
}}

Scores should be integers from 1-5, where:
1 = Poor, 2 = Below Average, 3 = Average, 4 = Good, 5 = Excellent
"""
        return prompt
    
    async def evaluate_business_response(self, review_text: str, business_response: str, 
                                 key_point: str) -> JudgmentResult:
        """
        Evaluate a business response using LLM judgment.
        
        Args:
            review_text: Original customer review
            business_response: Generated business response
            key_point: Extracted key complaint/compliment
            
        Returns:
            JudgmentResult with scores and explanation
        """
        if not self.gemini_client:
            logger.warning("No Gemini client provided, returning mock evaluation")
            return self._create_mock_judgment()
        
        try:
            prompt = self.create_judgment_prompt(review_text, business_response, key_point)
            
            # Get response from Gemini (await the async call)
            response = await self.gemini_client.generate_response(prompt, use_cache=True)
            raw_response = response.raw_response if hasattr(response, 'raw_response') else str(response)
            
            # Parse the JSON response (extract from markdown if needed)
            try:
                # Use the same JSON extraction logic as the response parser
                from ..prompts.response_parser import ResponseParser
                parser = ResponseParser()
                extracted_json = parser.extract_json_from_response(raw_response)
                if not extracted_json:
                    raise ValueError("No JSON found in response")
                judgment_data = json.loads(extracted_json)
                
                result = JudgmentResult(
                    faithfulness_score=float(judgment_data.get('faithfulness_score', 0)),
                    actionability_score=float(judgment_data.get('actionability_score', 0)),
                    professionalism_score=float(judgment_data.get('professionalism_score', 0)),
                    empathy_score=float(judgment_data.get('empathy_score', 0)),
                    overall_score=float(judgment_data.get('overall_score', 0)),
                    explanation=judgment_data.get('explanation', ''),
                    raw_response=raw_response
                )
                
                logger.info(f"LLM judgment completed. Overall score: {result.overall_score}")
                return result
                
            except json.JSONDecodeError as e:
                logger.error(f"Failed to parse LLM judgment response: {e}")
                logger.error(f"Raw response: {raw_response}")
                return self._create_error_judgment(raw_response)
                
        except Exception as e:
            logger.error(f"Error during LLM judgment: {e}")
            return self._create_error_judgment(str(e))
    
    async def evaluate_batch_responses(self, evaluations: List[Dict[str, str]]) -> List[JudgmentResult]:
        """
        Evaluate multiple business responses in batch.
        
        Args:
            evaluations: List of dicts with 'review_text', 'business_response', 'key_point'
            
        Returns:
            List of JudgmentResult objects
        """
        results = []
        
        for i, eval_data in enumerate(evaluations):
            logger.info(f"Evaluating business response {i+1}/{len(evaluations)}")
            
            try:
                result = await self.evaluate_business_response(
                    eval_data['review_text'],
                    eval_data['business_response'],
                    eval_data['key_point']
                )
                results.append(result)
                
            except Exception as e:
                logger.error(f"Error evaluating response {i}: {e}")
                results.append(self._create_error_judgment(str(e)))
        
        return results
    
    def compute_aggregate_scores(self, judgment_results: List[JudgmentResult]) -> Dict[str, float]:
        """
        Compute aggregate scores across multiple judgments.
        
        Args:
            judgment_results: List of JudgmentResult objects
            
        Returns:
            Dictionary with average scores
        """
        if not judgment_results:
            return {}
        
        # Filter out error results (score = 0)
        valid_results = [r for r in judgment_results if r.overall_score > 0]
        
        if not valid_results:
            logger.warning("No valid judgment results found")
            return {}
        
        aggregate = {
            'avg_faithfulness': sum(r.faithfulness_score for r in valid_results) / len(valid_results),
            'avg_actionability': sum(r.actionability_score for r in valid_results) / len(valid_results),
            'avg_professionalism': sum(r.professionalism_score for r in valid_results) / len(valid_results),
            'avg_empathy': sum(r.empathy_score for r in valid_results) / len(valid_results),
            'avg_overall': sum(r.overall_score for r in valid_results) / len(valid_results),
            'total_evaluated': len(valid_results),
            'total_attempted': len(judgment_results)
        }
        
        logger.info(f"Computed aggregate scores for {len(valid_results)} valid judgments")
        return aggregate
    
    def _create_mock_judgment(self) -> JudgmentResult:
        """Create a mock judgment result for testing."""
        return JudgmentResult(
            faithfulness_score=3.0,
            actionability_score=3.0,
            professionalism_score=3.0,
            empathy_score=3.0,
            overall_score=3.0,
            explanation="Mock evaluation - no Gemini client provided",
            raw_response="Mock response"
        )
    
    def _create_error_judgment(self, error_message: str) -> JudgmentResult:
        """Create an error judgment result."""
        return JudgmentResult(
            faithfulness_score=0.0,
            actionability_score=0.0,
            professionalism_score=0.0,
            empathy_score=0.0,
            overall_score=0.0,
            explanation=f"Error during evaluation: {error_message}",
            raw_response=error_message
        )