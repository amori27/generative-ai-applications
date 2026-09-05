# Generative AI Applications

Text generation pipelines with OpenAI/Anthropic, image generation with Stable Diffusion, and reusable prompt management — no heavy wrappers, direct API integration.

## Usage

```python
from src.text_generator import TextGenerator
generator = TextGenerator(provider="openai")
output = generator.generate("Write a short story about AI")
```

```python
from src.image_generator import ImageGenerator
img_gen = ImageGenerator()
img_gen.generate("A futuristic city at sunset")
```

## License

MIT
