# LLM Chat Lab

A modular, open-source chat lab for experimenting with Large Language Models (LLMs), embeddings, and vector databases. Built for rapid prototyping and research.

## Prerequisites

- **Python 3.8+**
- **Docker** (for Milvus vector DB)
- **Ollama** (for running open-source LLMs locally)
- **Git**

## Setup

1. **Clone the repository:**
   ```bash
   git clone git@github.com:mabhisheksingh/first-llm-chat-lab.git
   cd first-llm-chat-lab
   ```
2. **Install Python dependencies:**
   - With pip:
     ```bash
     pip install -r requirements.txt
     ```
   - Or with pipenv:
     ```bash
     pipenv install
     ```
3. **Configure Environment:**
   - Copy `examples.env` to `.env` and fill in your secrets/configs:
     ```bash
     cp examples.env .env
     # Edit .env as needed
     ```

4. **Start Milvus (Vector DB):**
   ```bash
   docker compose -f milvus-standalone-docker-compose.yml up -d
   ```

5. **Run Ollama:**
   - Install Ollama from https://ollama.com/
   - Pull your desired open-source model (e.g. llama3):
     ```bash
     ollama pull llama3
     ollama run llama3
     ```

6. **Run the Application:**
   ```bash
   python main.py
   # or use your preferred runner
   ```

## Project Structure

- `app/` - Main application code
- `app/chats/` - Chat logic, model runners
- `app/milvus_example/` - Milvus DB integration examples
- `app/prompts/` - Prompt templates
- `volumes/` - Docker volumes for Milvus and MinIO
- `.env` - Your local environment variables (not committed)
- `examples.env` - Example environment file (safe to share)

## Features
- Open-source LLM integration via Ollama
- Vector search with Milvus
- Easy environment/config management
- Dockerized vector DB setup

---

**Note:** Never commit secrets or credentials. Use `.env` for local secrets, and `examples.env` for sharing config structure.

---

For issues or contributions, open a PR or issue on GitHub.
