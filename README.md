# Virtual Chatbot - LLM-Powered Conversational AI

A production-ready chatbot application built with LangChain, supporting multiple LLM providers, RAG (Retrieval Augmented Generation), and business automation workflows.

## Features

- **Multiple LLM Support**: OpenAI GPT and Anthropic Claude models
- **RAG Pipeline**: Vector database integration (FAISS) for knowledge retrieval
- **Conversation Memory**: Buffer or summary-based memory management
- **Business Automation**: Specialized chatbot for workflow support across departments
- **Extensible Architecture**: Ready for Slack, Teams, CRM, and custom API integrations
- **Production Ready**: Error handling, logging, and conversation tracking

## Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Setup

Create a `.env` file:
```env
OPENAI_API_KEY=your_key_here
# or
ANTHROPIC_API_KEY=your_key_here
LLM_PROVIDER=anthropic
```

### Usage

**Basic Chatbot:**
```python
from chatbot import VirtualChatbot

chatbot = VirtualChatbot(
    llm_provider="openai",
    model_name="gpt-3.5-turbo"
)

result = chatbot.chat("Hello! How can you help?")
print(result["response"])
```

**With RAG (Knowledge Base):**
```python
chatbot = VirtualChatbot(
    llm_provider="openai",
    use_rag=True,
    knowledge_base_path="./knowledge_base"
)

result = chatbot.chat("What is our remote work policy?")
print(result["response"])
print(f"Sources: {result['sources']}")
```

**Business Chatbot:**
```python
from chatbot import BusinessChatbot

chatbot = BusinessChatbot(
    llm_provider="openai",
    use_rag=True,
    knowledge_base_path="./knowledge_base"
)

result = chatbot.chat("Help automate onboarding", department="HR")
print(result["response"])
```

**Interactive CLI:**
```bash
python chatbot.py
```

## Project Structure

```
Chatbot/
├── chatbot.py              # Core chatbot implementation
├── config.py               # Configuration management
├── example_integrations.py # Business system integrations
├── test_chatbot.py         # Test suite
├── requirements.txt        # Dependencies
├── knowledge_base/         # Documents for RAG
└── .gitignore
```

## Key Technologies

- **LangChain**: LLM orchestration and RAG pipeline
- **FAISS**: Vector database for semantic search
- **OpenAI/Anthropic**: LLM providers
- **Python 3.8+**: Core language

## Configuration

Configure via `.env` or `config.py`:
- LLM provider and model selection
- RAG settings (chunk size, overlap, top-k results)
- Memory type (buffer/summary)
- Business integration settings

## Knowledge Base Setup

1. Add `.txt` files to `knowledge_base/` folder
2. Initialize chatbot with `use_rag=True`
3. Chatbot automatically loads, chunks, and indexes documents

## Integrations

See `example_integrations.py` for:
- Slack bot integration
- CRM data retrieval
- Workflow automation
- Analytics collection

## Testing

```bash
python test_chatbot.py
```

## License

Open source - available for educational and commercial use.

---

**Built with**: LangChain, OpenAI, Anthropic, FAISS, Python
