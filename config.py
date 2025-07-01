"""
Configuration management for Virtual Chatbot
"""

import os
from dotenv import load_dotenv
from typing import Optional

load_dotenv()


class ChatbotConfig:
    """Configuration settings"""
    
    # LLM Settings
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "openai")
    OPENAI_API_KEY: Optional[str] = os.getenv("OPENAI_API_KEY")
    ANTHROPIC_API_KEY: Optional[str] = os.getenv("ANTHROPIC_API_KEY")
    MODEL_NAME: str = os.getenv("MODEL_NAME", "gpt-3.5-turbo")
    TEMPERATURE: float = float(os.getenv("TEMPERATURE", "0.7"))
    
    # RAG Settings
    USE_RAG: bool = os.getenv("USE_RAG", "false").lower() == "true"
    KNOWLEDGE_BASE_PATH: Optional[str] = os.getenv("KNOWLEDGE_BASE_PATH")
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "1000"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "200"))
    TOP_K_RESULTS: int = int(os.getenv("TOP_K_RESULTS", "3"))
    
    # Memory Settings
    MEMORY_TYPE: str = os.getenv("MEMORY_TYPE", "buffer")
    
    # Integrations
    SLACK_BOT_TOKEN: Optional[str] = os.getenv("SLACK_BOT_TOKEN")
    
    @classmethod
    def validate(cls) -> bool:
        """Validate required configuration"""
        if cls.LLM_PROVIDER.lower() == "openai" and not cls.OPENAI_API_KEY:
            return False
        if cls.LLM_PROVIDER.lower() == "anthropic" and not cls.ANTHROPIC_API_KEY:
            return False
        return True
