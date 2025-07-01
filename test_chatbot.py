"""
Test suite for Virtual Chatbot
"""

import os
from chatbot import VirtualChatbot, BusinessChatbot


def test_basic():
    """Test basic functionality"""
    print("=" * 60)
    print("Test: Basic Chatbot")
    print("=" * 60)
    
    chatbot = VirtualChatbot(llm_provider="openai", model_name="gpt-3.5-turbo")
    
    questions = ["Hello! What can you do?", "Explain chatbots in simple terms"]
    for q in questions:
        result = chatbot.chat(q)
        print(f"\nQ: {q}\nA: {result['response'][:150]}...")
    
    print(f"\n✓ History: {len(chatbot.get_conversation_history())} messages")


def test_business():
    """Test business chatbot"""
    print("\n" + "=" * 60)
    print("Test: Business Chatbot")
    print("=" * 60)
    
    chatbot = BusinessChatbot(llm_provider="openai", model_name="gpt-3.5-turbo")
    
    scenarios = [
        ("How to automate onboarding?", "HR"),
        ("What's our refund policy?", "Support")
    ]
    
    for question, dept in scenarios:
        result = chatbot.chat(question, department=dept)
        print(f"\n[{dept}] {question}\n{result['response'][:150]}...")


def test_rag():
    """Test RAG functionality"""
    print("\n" + "=" * 60)
    print("Test: RAG-Enabled Chatbot")
    print("=" * 60)
    
    if not os.path.exists("./knowledge_base"):
        print("⚠ Knowledge base not found. Skipping RAG test.")
        return
    
    chatbot = VirtualChatbot(
        llm_provider="openai",
        use_rag=True,
        knowledge_base_path="./knowledge_base"
    )
    
    questions = ["What is our remote work policy?", "How does onboarding work?"]
    for q in questions:
        result = chatbot.chat(q)
        print(f"\nQ: {q}\nA: {result['response'][:150]}...")
        if result.get('sources'):
            print(f"Sources: {result['sources']}")


def test_memory():
    """Test memory management"""
    print("\n" + "=" * 60)
    print("Test: Memory Management")
    print("=" * 60)
    
    chatbot = VirtualChatbot(llm_provider="openai", model_name="gpt-3.5-turbo")
    chatbot.chat("My name is Alice")
    chatbot.chat("What's my name?")
    
    print(f"✓ History before clear: {len(chatbot.get_conversation_history())}")
    chatbot.clear_memory()
    print(f"✓ History after clear: {len(chatbot.get_conversation_history())}")


def main():
    """Run all tests"""
    print("\nVirtual Chatbot - Test Suite\n")
    print("Note: Requires OPENAI_API_KEY in environment or .env file\n")
    
    try:
        test_basic()
        test_business()
        test_rag()
        test_memory()
        print("\n" + "=" * 60)
        print("All tests completed!")
        print("=" * 60)
    except Exception as e:
        print(f"\n✗ Error: {e}")


if __name__ == "__main__":
    main()
