"""
Virtual Chatbot - LLM-powered conversational AI
Supports multiple LLM providers, RAG, and business automation workflows
"""

import os
import json
from typing import List, Dict, Optional, Any
from datetime import datetime
import logging

from langchain.chat_models import ChatOpenAI, ChatAnthropic
from langchain.schema import HumanMessage, SystemMessage
from langchain.memory import ConversationBufferMemory, ConversationSummaryMemory
from langchain.chains import ConversationalRetrievalChain
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import TextLoader, DirectoryLoader

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class VirtualChatbot:
    """
    Advanced chatbot with LLM integration, RAG capabilities, and business automation
    """
    
    def __init__(
        self,
        llm_provider: str = "openai",
        model_name: str = "gpt-3.5-turbo",
        temperature: float = 0.7,
        use_rag: bool = False,
        knowledge_base_path: Optional[str] = None,
        memory_type: str = "buffer"
    ):
        """
        Initialize the chatbot
        
        Args:
            llm_provider: "openai" or "anthropic"
            model_name: Model identifier (e.g., "gpt-3.5-turbo", "claude-3-opus")
            temperature: Sampling temperature (0.0 to 1.0)
            use_rag: Enable Retrieval Augmented Generation
            knowledge_base_path: Path to knowledge base documents
            memory_type: "buffer" or "summary"
        """
        self.llm_provider = llm_provider
        self.model_name = model_name
        self.temperature = temperature
        self.use_rag = use_rag
        self.knowledge_base_path = knowledge_base_path
        self.conversation_history: List[Dict] = []
        
        # Initialize LLM
        self.llm = self._initialize_llm()
        
        # Initialize memory
        self.memory = self._initialize_memory(memory_type)
        
        # Initialize RAG if enabled
        self.vector_store = None
        self.retrieval_chain = None
        if use_rag and knowledge_base_path:
            self._setup_rag()
        
        logger.info(f"Chatbot initialized with {llm_provider} ({model_name})")
    
    def _initialize_llm(self):
        """Initialize the LLM based on provider"""
        api_key = os.getenv(f"{self.llm_provider.upper()}_API_KEY")
        
        if not api_key:
            logger.warning(f"{self.llm_provider.upper()}_API_KEY not found. Using mock mode.")
            return None
        
        if self.llm_provider.lower() == "openai":
            return ChatOpenAI(
                model_name=self.model_name,
                temperature=self.temperature,
                openai_api_key=api_key
            )
        elif self.llm_provider.lower() == "anthropic":
            return ChatAnthropic(
                model=self.model_name,
                temperature=self.temperature,
                anthropic_api_key=api_key
            )
        else:
            raise ValueError(f"Unsupported LLM provider: {self.llm_provider}")
    
    def _initialize_memory(self, memory_type: str):
        """Initialize conversation memory"""
        if memory_type == "summary":
            return ConversationSummaryMemory(llm=self.llm)
        else:
            return ConversationBufferMemory(
                return_messages=True,
                memory_key="chat_history"
            )
    
    def _setup_rag(self):
        """Set up Retrieval Augmented Generation with vector database"""
        try:
            logger.info("Setting up RAG pipeline...")
            
            # Load documents
            if os.path.isdir(self.knowledge_base_path):
                loader = DirectoryLoader(self.knowledge_base_path, glob="**/*.txt")
            else:
                loader = TextLoader(self.knowledge_base_path)
            
            documents = loader.load()
            
            # Split documents into chunks
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200
            )
            chunks = text_splitter.split_documents(documents)
            
            # Create embeddings and vector store
            embeddings = OpenAIEmbeddings(openai_api_key=os.getenv("OPENAI_API_KEY"))
            self.vector_store = FAISS.from_documents(chunks, embeddings)
            
            # Create retrieval chain
            self.retrieval_chain = ConversationalRetrievalChain.from_llm(
                llm=self.llm,
                retriever=self.vector_store.as_retriever(search_kwargs={"k": 3}),
                memory=self.memory,
                return_source_documents=True
            )
            
            logger.info("RAG pipeline setup complete")
        except Exception as e:
            logger.error(f"Error setting up RAG: {e}")
            self.use_rag = False
    
    def chat(self, user_input: str, system_prompt: Optional[str] = None) -> Dict[str, Any]:
        """
        Process user input and generate response
        
        Args:
            user_input: User's message
            system_prompt: Optional system prompt to guide behavior
        
        Returns:
            Dictionary with response, metadata, and sources
        """
        if not self.llm:
            return {
                "response": "Error: LLM not initialized. Please set API key in environment variables.",
                "sources": [],
                "metadata": {"error": "LLM not initialized"}
            }
        
        try:
            # Use RAG if available
            if self.use_rag and self.retrieval_chain:
                result = self.retrieval_chain({
                    "question": user_input,
                    "chat_history": self.memory.chat_memory.messages
                })
                response = result["answer"]
                sources = [doc.metadata.get("source", "unknown") for doc in result.get("source_documents", [])]
            else:
                # Standard conversational flow
                messages = []
                
                if system_prompt:
                    messages.append(SystemMessage(content=system_prompt))
                
                # Add conversation history
                for msg in self.memory.chat_memory.messages:
                    messages.append(msg)
                
                # Add current user message
                messages.append(HumanMessage(content=user_input))
                
                # Generate response
                response_obj = self.llm(messages)
                response = response_obj.content
                sources = []
            
            # Update memory
            self.memory.chat_memory.add_user_message(user_input)
            self.memory.chat_memory.add_ai_message(response)
            
            # Store in conversation history
            self.conversation_history.append({
                "timestamp": datetime.now().isoformat(),
                "user": user_input,
                "assistant": response,
                "sources": sources
            })
            
            return {
                "response": response,
                "sources": sources,
                "metadata": {
                    "model": self.model_name,
                    "provider": self.llm_provider,
                    "rag_enabled": self.use_rag,
                    "timestamp": datetime.now().isoformat()
                }
            }
        
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            return {
                "response": f"I apologize, but I encountered an error: {str(e)}",
                "sources": [],
                "metadata": {"error": str(e)}
            }
    
    def get_conversation_history(self) -> List[Dict]:
        """Get full conversation history"""
        return self.conversation_history
    
    def clear_memory(self):
        """Clear conversation memory"""
        self.memory.clear()
        self.conversation_history = []
        logger.info("Conversation memory cleared")
    
    def save_conversation(self, filepath: str):
        """Save conversation history to JSON file"""
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.conversation_history, f, indent=2, ensure_ascii=False)
        logger.info(f"Conversation saved to {filepath}")


class BusinessChatbot(VirtualChatbot):
    """
    Specialized chatbot for business automation and workflow support
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.business_context = {
            "departments": ["Ops", "Support", "HR", "Sales", "Engineering"],
            "capabilities": [
                "task automation",
                "information retrieval",
                "workflow support",
                "data analysis",
                "documentation assistance"
            ]
        }
    
    def chat(self, user_input: str, department: Optional[str] = None) -> Dict[str, Any]:
        """Enhanced chat with business context"""
        system_prompt = self._build_business_prompt(department)
        return super().chat(user_input, system_prompt)
    
    def _build_business_prompt(self, department: Optional[str] = None) -> str:
        """Build system prompt with business context"""
        base_prompt = """You are a helpful AI assistant designed to support business operations.
        Your role is to:
        - Automate routine tasks and improve efficiency
        - Provide accurate information from knowledge bases
        - Support cross-functional teams with their workflows
        - Follow security and privacy best practices
        - Give clear, actionable responses
        
        Be professional, concise, and solution-oriented."""
        
        if department:
            base_prompt += f"\n\nYou are currently assisting the {department} department."
        
        return base_prompt


def main():
    """Example usage of the chatbot"""
    print("=" * 60)
    print("Virtual Chatbot - LLM-powered Conversational AI")
    print("=" * 60)
    print()
    
    # Initialize chatbot
    # For demo purposes, you can use without API key (will show error)
    chatbot = BusinessChatbot(
        llm_provider="openai",
        model_name="gpt-3.5-turbo",
        temperature=0.7,
        use_rag=False,  # Set to True if you have knowledge base
        memory_type="buffer"
    )
    
    print("Chatbot initialized! Type 'quit' or 'exit' to end the conversation.")
    print("Type 'clear' to clear conversation history.")
    print("Type 'history' to view conversation history.")
    print("-" * 60)
    print()
    
    while True:
        try:
            user_input = input("You: ").strip()
            
            if not user_input:
                continue
            
            if user_input.lower() in ['quit', 'exit']:
                print("\nGoodbye! Have a great day!")
                break
            
            if user_input.lower() == 'clear':
                chatbot.clear_memory()
                print("Conversation history cleared.\n")
                continue
            
            if user_input.lower() == 'history':
                history = chatbot.get_conversation_history()
                if history:
                    print("\nConversation History:")
                    for i, entry in enumerate(history, 1):
                        print(f"\n{i}. [{entry['timestamp']}]")
                        print(f"   You: {entry['user']}")
                        print(f"   Bot: {entry['assistant']}")
                else:
                    print("No conversation history yet.")
                print()
                continue
            
            # Get response
            result = chatbot.chat(user_input)
            
            print(f"\nBot: {result['response']}")
            
            if result.get('sources'):
                print(f"\nSources: {', '.join(result['sources'])}")
            
            print()
        
        except KeyboardInterrupt:
            print("\n\nGoodbye! Have a great day!")
            break
        except Exception as e:
            print(f"\nError: {e}\n")


if __name__ == "__main__":
    main()

