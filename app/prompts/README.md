# Prompts Module

This directory contains your prompt templates and prompt engineering experiments for use with LangChain and Ollama.

## Example Usage
- Store reusable prompt templates for LLMs (string or chat/message-based).
- Experiment with different prompt engineering strategies.

## Example: Using PromptTemplate
```python
from langchain_core.prompts import PromptTemplate
prompt = PromptTemplate.from_template("Tell me a joke about {topic}")
```

## Example: Using ChatPromptTemplate
```python
from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate
messages = [
    SystemMessagePromptTemplate.from_template("You are a helpful assistant."),
    HumanMessagePromptTemplate.from_template("{user_input}")
]
prompt = ChatPromptTemplate.from_messages(messages)
```

## About LangChain Prompts
LangChain provides flexible prompt abstractions for both string and chat-based models. See the [LangChain prompt docs](https://python.langchain.com/docs/concepts/prompt_templates/) for more info.

---

For scripts that use these prompts, see the `chats` directory.
