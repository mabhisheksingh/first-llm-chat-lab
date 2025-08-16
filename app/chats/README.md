# Chats Module

This module contains scripts for interacting with language models using LangChain and Ollama.

## Files
- `Run_models_locally.py`: Script to run language models locally with Ollama and LangChain.
- `chat.py`: Example of chat interactions with models.

## Usage
1. Ensure you have a `.env` file with `OLLAMA_MODEL_NAME` set to your preferred model.
2. Run the scripts using `python3 <script_name>.py`.

## Requirements
- Python 3.8+
- `langchain`, `langchain_ollama`, `python-dotenv`

Install dependencies:
```sh
pip install langchain langchain_ollama python-dotenv
```

## About LangChain
LangChain is a framework for developing applications powered by language models. It provides abstractions for prompts, models, chains, and agents, making it easy to build LLM-powered applications.

- [LangChain Documentation](https://python.langchain.com/docs/)
- [Ollama Documentation](https://ollama.com/)

---

For more advanced prompt engineering and chat workflows, see the `prompts` directory.
