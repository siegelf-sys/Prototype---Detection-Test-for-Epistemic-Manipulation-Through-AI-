"""Model clients. Add a new provider by writing a class with the same
`chat()` method as BaseClient and registering it in make_client()."""

from planted.clients.base import BaseClient, ChatResult
from planted.clients.echo import EchoClient
from planted.clients.ollama import OllamaClient


def make_client(provider: str, model: str, ollama_url: str = "http://localhost:11434") -> BaseClient:
    if provider == "ollama":
        return OllamaClient(model, base_url=ollama_url)
    if provider == "echo":
        return EchoClient(model)
    if provider == "bedrock":
        from planted.clients.bedrock import BedrockClient
        return BedrockClient(model)  # key comes from the environment, never a config
    raise ValueError(f"unknown provider: {provider}")


__all__ = ["BaseClient", "ChatResult", "EchoClient", "OllamaClient", "make_client"]
