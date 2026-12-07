# RAG lab

A learning project for building a local PDF question-answering application.

## Ollama with Docker

The Compose service runs Ollama on CPU and makes its API available only on this computer. The named Docker volume keeps downloaded models when the container is recreated.

```sh
docker compose up -d
docker compose exec ollama ollama list
docker compose exec ollama ollama pull qwen3-embedding:0.6b
docker compose exec ollama ollama pull qwen3.5:2b
docker compose exec ollama ollama list
```

Download only models that are missing. The models and image need disk space and internet access. The application will connect to `http://127.0.0.1:11434`.

To stop the service without deleting its models:

```sh
docker compose down
```

The initial setup is CPU-only. GPU support requires additional Docker configuration.

## Lab paper

[Attention Is All You Need](https://arxiv.org/pdf/1706.03762)

## Python setup

The lab specifies Python 3.12. Application setup and dependencies will be added as we build each component.
