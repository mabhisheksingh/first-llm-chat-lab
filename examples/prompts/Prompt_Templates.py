"""
LangChain Prompt Templates Example

This script demonstrates how to use both string and chat prompt templates with LangChain and Ollama.

- Prompt templates convert user input and parameters into instructions for a language model.
- ChatPromptTemplate can be built from multiple message templates (system, human, etc.).
- The resulting prompt can be passed to an LLM or ChatModel, and supports both string and message formats.

Environment:
- Requires a .env file with OLLAMA_MODEL_NAME set to your Ollama model.

References:
- https://python.langchain.com/docs/concepts/prompt_templates/#string-prompttemplates
"""

print("Starting Ollama...")
import os

from dotenv import load_dotenv
from langchain_core.prompts import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    PromptTemplate,
    SystemMessagePromptTemplate,
)
from langchain_ollama import ChatOllama

# Load environment variables from the .env file
load_dotenv()
ollama_model_name = os.getenv("OLLAMA_MODEL_NAME")
# Calling ollama
llm = ChatOllama(model=ollama_model_name)

# Example 1: Using PromptTemplate (single string prompt)
prompt = PromptTemplate.from_template("Tell me a joke about {topic}")
response = prompt.invoke({"topic": "dogs"})
print("String Prompt :", response)
llm_response = llm.invoke(response)
print("LLM Response :", llm_response)

# Example 2: Using ChatPromptTemplate (multi-message prompt)
message_template = [
    SystemMessagePromptTemplate.from_template(
        "You are a jarvis Abhishek Personal assistant. You are a helpful assistant that helps people find information. about me."
    ),
    HumanMessagePromptTemplate.from_template(
        "{name} Tell me about your objective and what you want to do"
    ),
]
prompt_chat = ChatPromptTemplate.from_messages(message_template)
chat_response = prompt_chat.invoke({"name": "Abhishek"})
print("Chat Prompt :", chat_response)

print("***Streaming ollama chat response***")
for chunk in llm.stream(chat_response):
    print(chunk, end="|", flush=True)
print("\n")
