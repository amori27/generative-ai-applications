# Generative AI Applications

Text generation helpers for the OpenAI and Anthropic chat APIs, with story and code generators built on top.

## Usage

```python
from src.text_generator import TextGenerator
generator = TextGenerator(provider="openai")
output = generator.generate("Write a short story about AI")
```

Set `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` in the environment before calling the API.

## License

MIT
