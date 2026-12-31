"""Text Generation Module.

This module provides text generation on top of the OpenAI and
Anthropic chat APIs.
"""

from typing import Any

SUPPORTED_PROVIDERS = ("openai", "anthropic")

DEFAULT_MODELS = {
    "openai": "gpt-4o-mini",
    "anthropic": "claude-3-5-haiku-latest",
}

STORY_LENGTH_TOKENS = {"short": 500, "medium": 1500, "long": 3000}


class TextGenerator:
    """Handles text generation with multiple LLM providers."""

    system_prompt: str | None = None

    def __init__(
        self,
        provider: str = "openai",
        model: str | None = None,
        client: Any | None = None,
    ):
        """Initialize the TextGenerator.

        Args:
            provider: LLM provider (openai, anthropic).
            model: Specific model name.
            client: Optional pre-configured SDK client. When omitted, a client is
                created on first use from the provider's API key environment variable.
        """
        provider = provider.lower()
        if provider not in SUPPORTED_PROVIDERS:
            raise ValueError(f"Provider must be one of {SUPPORTED_PROVIDERS}")
        self.provider = provider
        self.model = model or DEFAULT_MODELS[provider]
        self._client = client

    @property
    def client(self) -> Any:
        """Return the SDK client, creating it lazily."""
        if self._client is None:
            if self.provider == "openai":
                import openai

                self._client = openai.OpenAI()
            else:
                import anthropic

                self._client = anthropic.Anthropic()
        return self._client

    def generate(
        self, prompt: str, max_tokens: int = 1000, temperature: float = 0.7
    ) -> str:
        """Generate text from prompt.

        Args:
            prompt: Input prompt.
            max_tokens: Maximum tokens to generate.
            temperature: Sampling temperature.

        Returns:
            Generated text.
        """
        if not prompt.strip():
            raise ValueError("Prompt must not be empty")
        if self.provider == "openai":
            return self._generate_openai(prompt, max_tokens, temperature)
        return self._generate_anthropic(prompt, max_tokens, temperature)

    def _generate_openai(self, prompt: str, max_tokens: int, temperature: float) -> str:
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": prompt})

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return (response.choices[0].message.content or "").strip()

    def _generate_anthropic(
        self, prompt: str, max_tokens: int, temperature: float
    ) -> str:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": [{"role": "user", "content": prompt}],
        }
        if self.system_prompt:
            kwargs["system"] = self.system_prompt

        response = self.client.messages.create(**kwargs)
        text = "".join(
            block.text
            for block in response.content
            if getattr(block, "type", None) == "text"
        )
        return text.strip()

    def generate_batch(self, prompts: list[str], max_tokens: int = 1000) -> list[str]:
        """Generate text for multiple prompts.

        Args:
            prompts: List of prompts.
            max_tokens: Max tokens per generation.

        Returns:
            List of generated texts.
        """
        return [self.generate(p, max_tokens) for p in prompts]


class StoryGenerator(TextGenerator):
    """Specialized generator for creative writing."""

    system_prompt = "You are a creative story writer."

    def generate_story(self, premise: str, length: str = "medium") -> str:
        """Generate a story from a premise.

        Args:
            premise: Story premise.
            length: Story length (short, medium, long).

        Returns:
            Generated story.
        """
        max_tokens = STORY_LENGTH_TOKENS.get(length, STORY_LENGTH_TOKENS["medium"])
        prompt = f"Write a story based on this premise: {premise}"
        return self.generate(prompt, max_tokens=max_tokens)


class CodeGenerator(TextGenerator):
    """Specialized generator for code."""

    system_prompt = "You are an expert programmer."

    def generate_code(self, task: str, language: str = "python") -> str:
        """Generate code for a task.

        Args:
            task: Task description.
            language: Programming language.

        Returns:
            Generated code.
        """
        prompt = f"Write {language} code that: {task}"
        return self.generate(prompt, max_tokens=2000, temperature=0.2)


def create_generator(
    provider: str = "openai", model: str | None = None
) -> TextGenerator:
    """Create a text generator.

    Args:
        provider: LLM provider.
        model: Model name.

    Returns:
        TextGenerator instance.
    """
    return TextGenerator(provider=provider, model=model)
