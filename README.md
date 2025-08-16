# LangChain First App

This is a starter project to help you learn LangChain.

## Structure
- `main.py`: Entry point. Runs a simple LangChain example with OpenAI.
- `app/`: Directory for your future modules and code.
- `requirements.txt`: Python dependencies.
- `README.md`: This file.

## Setup
1. (Optional) Create and activate a virtual environment:
   ```sh
   python3 -m venv .venv
   source .venv/bin/activate
   ```
2. Install dependencies:
   ```sh
   pip install -r requirements.txt
   ```
3. Set your OpenAI API key in a `.env` file or as an environment variable:
   ```sh
   echo "OPENAI_API_KEY=your-key-here" > .env
   ```
4. Run the app:
   ```sh
   python main.py
   ```

## LLM Chat Lab: Open Source Model with Ollama & Milvus

This project uses an open source LLM served via [Ollama](https://ollama.com/). Please refer to the `.env` file for model configuration and environment variables.

### Vector Database
- Uses [Milvus](https://milvus.io/) as the vector database.
- Milvus is run using Docker images (see `milvus-standalone-docker-compose.yml`).

### Quick Start
- Ensure Docker is running.
- Start Milvus with:
  ```bash
  docker compose -f milvus-standalone-docker-compose.yml up -d
  ```
- Configure your LLM and environment in `.env`.
- Start the app as per your requirements.

## Next Steps
- Try changing the prompt in `main.py`.
- Explore LangChain documentation: https://python.langchain.com/
