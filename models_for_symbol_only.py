#!/usr/bin/env python3
"""
Model wrappers for Symbol-Only Pipeline
Provides text-only interfaces for Bedrock, OpenAI, and Gemini models
"""

import os
import requests
import json
from typing import Optional

# Try to import Bedrock client
try:
    from aws_model import BedrockUnifiedClient
    HAS_BEDROCK = True
except ImportError:
    HAS_BEDROCK = False
    print("Warning: BedrockUnifiedClient not available")


class BedrockTextModel:
    """Bedrock model wrapper for text-only responses"""

    def __init__(self, model_id: str = "claude-4-sonnet", temperature: float = 0.0, max_tokens: int = 500, region: str = "us-east-1"):
        if not HAS_BEDROCK:
            raise ImportError("BedrockUnifiedClient not available. Install boto3 and configure AWS credentials.")

        self.client = BedrockUnifiedClient(region_name=region)
        self.model_id = model_id
        self.temperature = temperature
        self.max_tokens = max_tokens

    def get_text_response(self, prompt: str) -> str:
        """Get text-only response from Bedrock model"""
        try:
            messages = [{"role": "user", "content": prompt}]
            response = self.client.chat_completion(
                model=self.model_id,
                messages=messages,
                max_tokens=self.max_tokens,
                temperature=self.temperature
            )
            return response["choices"][0]["message"]["content"]
        except Exception as e:
            print(f"Error calling Bedrock: {e}")
            raise


class OpenRouterTextModel:
    """OpenRouter API wrapper for text-only responses (supports OpenAI, Gemini, etc.)"""

    def __init__(self, model_name: str, api_key: Optional[str] = None, temperature: float = 0.0, max_tokens: int = 1500):
        self.model_name = model_name
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY")
        if not self.api_key:
            raise ValueError("OpenRouter API key not provided and OPENROUTER_API_KEY environment variable not set")

        self.temperature = temperature
        self.max_tokens = max_tokens
        self.api_url = "https://openrouter.ai/api/v1/chat/completions"

    def get_text_response(self, prompt: str) -> str:
        """Get text-only response from OpenRouter"""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/your-repo",
            "X-Title": "Symbol-Only Atari Agent"
        }

        payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens
        }

        try:
            response = requests.post(self.api_url, headers=headers, json=payload, timeout=60)
            response.raise_for_status()
            result = response.json()
            return result["choices"][0]["message"]["content"]
        except requests.exceptions.RequestException as e:
            print(f"Error calling OpenRouter: {e}")
            if hasattr(e.response, 'text'):
                print(f"Response: {e.response.text}")
            raise


class OpenAITextModel:
    """OpenAI API wrapper for text-only responses"""

    def __init__(self, model_name: str = "gpt-4o", api_key: Optional[str] = None, temperature: float = 0.0, max_tokens: int = 1500):
        self.model_name = model_name
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OpenAI API key not provided and OPENAI_API_KEY environment variable not set")

        self.temperature = temperature
        self.max_tokens = max_tokens
        self.api_url = "https://api.openai.com/v1/chat/completions"

    def get_text_response(self, prompt: str) -> str:
        """Get text-only response from OpenAI"""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens
        }

        try:
            response = requests.post(self.api_url, headers=headers, json=payload, timeout=60)
            response.raise_for_status()
            result = response.json()
            return result["choices"][0]["message"]["content"]
        except requests.exceptions.RequestException as e:
            print(f"Error calling OpenAI: {e}")
            if hasattr(e.response, 'text'):
                print(f"Response: {e.response.text}")
            raise


class GeminiTextModel:
    """Gemini API wrapper for text-only responses"""

    def __init__(self, model_name: str = "gemini-2.5-pro-preview", api_key: Optional[str] = None, temperature: float = 0.0, max_tokens: int = 500):
        self.model_name = model_name
        self.api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not self.api_key:
            raise ValueError("Gemini API key not provided and GEMINI_API_KEY/GOOGLE_API_KEY environment variable not set")

        self.temperature = temperature
        self.max_tokens = max_tokens
        self.api_url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={self.api_key}"

    def get_text_response(self, prompt: str) -> str:
        """Get text-only response from Gemini"""
        headers = {"Content-Type": "application/json"}

        payload = {
            "contents": [{
                "parts": [{"text": prompt}]
            }],
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": self.max_tokens
            }
        }

        try:
            response = requests.post(self.api_url, headers=headers, json=payload, timeout=60)
            response.raise_for_status()
            result = response.json()
            return result["candidates"][0]["content"]["parts"][0]["text"]
        except requests.exceptions.RequestException as e:
            print(f"Error calling Gemini: {e}")
            if hasattr(e.response, 'text'):
                print(f"Response: {e.response.text}")
            raise


def get_model(model_type: str, temperature: float = 0.0, max_tokens: int = 1500):
    """
    Factory function to create the appropriate model instance

    Args:
        model_type: 'bedrock', 'openai', 'gemini', or 'openrouter'
        temperature: Sampling temperature
        max_tokens: Maximum tokens to generate

    Returns:
        Tuple of (model_instance, model_name)
    """
    if model_type == 'bedrock':
        model = BedrockTextModel(
            model_id='claude-4-sonnet',
            temperature=temperature,
            max_tokens=max_tokens
        )
        model_name = 'bedrock_claude_4_sonnet'

    elif model_type == 'openai':
        model = OpenAITextModel(
            model_name='gpt-4o',
            temperature=temperature,
            max_tokens=max_tokens
        )
        model_name = 'openai_gpt_4o'

    elif model_type == 'gemini':
        model = GeminiTextModel(
            model_name='gemini-2.5-pro-preview',
            temperature=temperature,
            max_tokens=max_tokens
        )
        model_name = 'gemini_2_5_pro'

    elif model_type == 'openrouter':
        # Default to Claude via OpenRouter
        model = OpenRouterTextModel(
            model_name='anthropic/claude-sonnet-4',
            temperature=temperature,
            max_tokens=max_tokens
        )
        model_name = 'openrouter_claude_sonnet_4'

    elif model_type == 'openrouter-gemini':
        # Gemini 2.5 Pro via OpenRouter
        model = OpenRouterTextModel(
            model_name='google/gemini-2.5-pro-preview',
            temperature=temperature,
            max_tokens=max_tokens
        )
        model_name = 'openrouter_gemini_2_5_pro'

    elif model_type == 'openrouter-gpt4o':
        # GPT-4o via OpenRouter
        model = OpenRouterTextModel(
            model_name='openai/gpt-4o',
            temperature=temperature,
            max_tokens=max_tokens
        )
        model_name = 'openrouter_gpt_4o'

    else:
        raise ValueError(f"Unknown model type: {model_type}. Choose from: bedrock, openai, gemini, openrouter, openrouter-gemini, openrouter-gpt4o")

    return model, model_name


if __name__ == "__main__":
    # Test the models
    print("Testing model wrappers...")

    test_prompt = "What is 2+2? Answer briefly."

    # Test Bedrock
    try:
        print("\n1. Testing Bedrock...")
        bedrock_model = BedrockTextModel()
        response = bedrock_model.get_text_response(test_prompt)
        print(f"Bedrock response: {response}")
    except Exception as e:
        print(f"Bedrock test failed: {e}")

    # Test OpenAI
    try:
        print("\n2. Testing OpenAI...")
        openai_model = OpenAITextModel()
        response = openai_model.get_text_response(test_prompt)
        print(f"OpenAI response: {response}")
    except Exception as e:
        print(f"OpenAI test failed: {e}")

    # Test Gemini
    try:
        print("\n3. Testing Gemini...")
        gemini_model = GeminiTextModel()
        response = gemini_model.get_text_response(test_prompt)
        print(f"Gemini response: {response}")
    except Exception as e:
        print(f"Gemini test failed: {e}")
