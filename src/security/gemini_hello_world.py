"""
Simple "hello world" test for Google Gemini API connectivity.
Validates credentials and basic API functionality.
"""

import json
import logging
from typing import Dict, Any, Optional
import google.generativeai as genai
from google.generativeai.types import HarmCategory, HarmBlockThreshold

from .credential_manager import SecurityManager, APICredentials, SecureLogger


class GeminiHelloWorldTest:
    """
    Simple test client for validating Gemini API connectivity and credentials.
    """
    
    def __init__(self, security_manager: SecurityManager):
        """
        Initialize the hello world test client.
        
        Args:
            security_manager: SecurityManager instance for credential handling
        """
        self.security_manager = security_manager
        self.logger = SecureLogger(__name__, security_manager)
        self._client: Optional[genai.GenerativeModel] = None
        self._credentials: Optional[APICredentials] = None
        
    def setup_client(self) -> bool:
        """
        Set up the Gemini API client with credentials.
        
        Returns:
            True if setup successful, False otherwise
        """
        try:
            # Load and validate credentials
            self._credentials = self.security_manager.load_api_credentials()
            
            if not self.security_manager.validate_credentials(self._credentials):
                self.logger.error("Invalid credentials format")
                return False
                
            # Configure Gemini API
            genai.configure(api_key=self._credentials.gemini_api_key)
            
            # Initialize model with basic safety settings
            self._client = genai.GenerativeModel(
                model_name='gemini-2.0-flash-exp',
                safety_settings={
                    HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
                    HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
                    HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
                    HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
                }
            )
            
            self.logger.info("Gemini API client initialized successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to setup Gemini client: {str(e)}")
            return False
            
    def test_basic_connectivity(self) -> Dict[str, Any]:
        """
        Test basic API connectivity with a simple prompt.
        
        Returns:
            Dictionary with test results and response data
        """
        if not self._client:
            return {
                'success': False,
                'error': 'Client not initialized',
                'response': None,
                'parsed_response': None
            }
            
        try:
            # Simple hello world prompt
            prompt = "Hello! Please respond with a simple greeting and confirm you can process this message."
            
            self.logger.info("Sending hello world test prompt to Gemini API")
            
            # Generate response
            response = self._client.generate_content(prompt)
            
            # Extract response text
            response_text = response.text if response.text else ""
            
            self.logger.info(f"Received response from Gemini API: {len(response_text)} characters")
            
            # Basic validation
            is_valid = len(response_text) > 0 and any(
                greeting in response_text.lower() 
                for greeting in ['hello', 'hi', 'greetings', 'welcome']
            )
            
            result = {
                'success': True,
                'response': response_text,
                'response_length': len(response_text),
                'contains_greeting': is_valid,
                'model_used': 'gemini-2.0-flash-exp',
                'credential_hash': self.security_manager.get_credential_hash()
            }
            
            self.logger.info(f"Hello world test completed successfully. Response valid: {is_valid}")
            return result
            
        except Exception as e:
            error_msg = str(e)
            self.logger.error(f"Hello world test failed: {error_msg}")
            
            return {
                'success': False,
                'error': error_msg,
                'response': None,
                'response_length': 0,
                'contains_greeting': False,
                'model_used': 'gemini-2.0-flash-exp',
                'credential_hash': self.security_manager.get_credential_hash()
            }
            
    def test_json_response(self) -> Dict[str, Any]:
        """
        Test JSON response parsing with a structured prompt.
        
        Returns:
            Dictionary with JSON parsing test results
        """
        if not self._client:
            return {
                'success': False,
                'error': 'Client not initialized',
                'json_valid': False,
                'parsed_data': None
            }
            
        try:
            # JSON format test prompt
            prompt = '''Please respond with valid JSON in exactly this format:
{
  "message": "Hello from Gemini!",
  "status": "success",
  "timestamp": "2024-01-01T00:00:00Z"
}

Only return the JSON, no additional text.'''
            
            self.logger.info("Testing JSON response format")
            
            # Generate response
            response = self._client.generate_content(prompt)
            response_text = response.text.strip() if response.text else ""
            
            # Try to parse JSON
            try:
                parsed_json = json.loads(response_text)
                json_valid = True
                self.logger.info("JSON response parsed successfully")
            except json.JSONDecodeError as json_error:
                parsed_json = None
                json_valid = False
                self.logger.warning(f"JSON parsing failed: {str(json_error)}")
                
            result = {
                'success': True,
                'response': response_text,
                'json_valid': json_valid,
                'parsed_data': parsed_json,
                'expected_keys': ['message', 'status', 'timestamp'] if parsed_json else [],
                'actual_keys': list(parsed_json.keys()) if parsed_json else []
            }
            
            return result
            
        except Exception as e:
            error_msg = str(e)
            self.logger.error(f"JSON response test failed: {error_msg}")
            
            return {
                'success': False,
                'error': error_msg,
                'json_valid': False,
                'parsed_data': None
            }
            
    def run_full_test_suite(self) -> Dict[str, Any]:
        """
        Run complete hello world test suite.
        
        Returns:
            Dictionary with all test results
        """
        self.logger.info("Starting Gemini API hello world test suite")
        
        # Setup client
        setup_success = self.setup_client()
        if not setup_success:
            return {
                'overall_success': False,
                'setup_success': False,
                'connectivity_test': None,
                'json_test': None,
                'error': 'Failed to setup API client'
            }
            
        # Run connectivity test
        connectivity_result = self.test_basic_connectivity()
        
        # Run JSON test
        json_result = self.test_json_response()
        
        # Overall success
        overall_success = (
            setup_success and 
            connectivity_result.get('success', False) and 
            connectivity_result.get('contains_greeting', False) and
            json_result.get('success', False)
        )
        
        result = {
            'overall_success': overall_success,
            'setup_success': setup_success,
            'connectivity_test': connectivity_result,
            'json_test': json_result,
            'credential_hash': self.security_manager.get_credential_hash()
        }
        
        if overall_success:
            self.logger.info("All hello world tests passed successfully!")
        else:
            self.logger.warning("Some hello world tests failed")
            
        return result


def run_hello_world_test() -> Dict[str, Any]:
    """
    Convenience function to run the hello world test.
    
    Returns:
        Dictionary with test results
    """
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Create security manager and test client
    security_manager = SecurityManager()
    test_client = GeminiHelloWorldTest(security_manager)
    
    # Run tests
    return test_client.run_full_test_suite()


if __name__ == "__main__":
    # Run hello world test when script is executed directly
    results = run_hello_world_test()
    
    print("\n" + "="*50)
    print("GEMINI API HELLO WORLD TEST RESULTS")
    print("="*50)
    
    print(f"Overall Success: {results['overall_success']}")
    print(f"Setup Success: {results['setup_success']}")
    
    if results['connectivity_test']:
        conn_test = results['connectivity_test']
        print(f"Connectivity Test: {conn_test['success']}")
        if conn_test['success']:
            print(f"  - Response Length: {conn_test['response_length']} chars")
            print(f"  - Contains Greeting: {conn_test['contains_greeting']}")
            
    if results['json_test']:
        json_test = results['json_test']
        print(f"JSON Test: {json_test['success']}")
        if json_test['success']:
            print(f"  - JSON Valid: {json_test['json_valid']}")
            if json_test['parsed_data']:
                print(f"  - Parsed Keys: {json_test['actual_keys']}")
                
    if not results['overall_success']:
        print("\nErrors encountered:")
        if 'error' in results:
            print(f"  - Setup: {results['error']}")
        if results['connectivity_test'] and 'error' in results['connectivity_test']:
            print(f"  - Connectivity: {results['connectivity_test']['error']}")
        if results['json_test'] and 'error' in results['json_test']:
            print(f"  - JSON: {results['json_test']['error']}")
            
    print("="*50)