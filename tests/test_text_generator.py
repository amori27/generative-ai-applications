from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.text_generator import (
    CodeGenerator,
    StoryGenerator,
    TextGenerator,
    create_generator,
)


def openai_client(text="hello"):
    client = MagicMock()
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=f"  {text}\n"))]
    )
    return client


def anthropic_client(text="hi"):
    client = MagicMock()
    client.messages.create.return_value = SimpleNamespace(
        content=[
            SimpleNamespace(type="text", text=text),
            SimpleNamespace(type="tool_use"),
        ]
    )
    return client


def test_default_models_and_validation():
    assert TextGenerator("openai").model == "gpt-4o-mini"
    assert TextGenerator("Anthropic").provider == "anthropic"
    assert create_generator("openai", model="gpt-4o").model == "gpt-4o"
    with pytest.raises(ValueError):
        TextGenerator("cohere")


def test_openai_generation_passes_parameters():
    client = openai_client()
    gen = TextGenerator("openai", client=client)

    assert gen.generate("Say hi", max_tokens=20, temperature=0.1) == "hello"
    kwargs = client.chat.completions.create.call_args.kwargs
    assert kwargs["model"] == "gpt-4o-mini"
    assert kwargs["max_tokens"] == 20
    assert kwargs["messages"] == [{"role": "user", "content": "Say hi"}]


def test_anthropic_generation_joins_text_blocks():
    client = anthropic_client("answer")
    gen = TextGenerator("anthropic", client=client)

    assert gen.generate("Question?") == "answer"
    kwargs = client.messages.create.call_args.kwargs
    assert "system" not in kwargs
    assert kwargs["messages"][0]["content"] == "Question?"


def test_empty_prompt_rejected():
    with pytest.raises(ValueError):
        TextGenerator(client=openai_client()).generate("   ")


def test_batch_generation():
    client = openai_client()
    assert TextGenerator(client=client).generate_batch(["a", "b", "c"]) == ["hello"] * 3
    assert client.chat.completions.create.call_count == 3


def test_story_generator_uses_system_prompt_and_length():
    client = openai_client()
    StoryGenerator(client=client).generate_story("A lost robot", length="short")

    kwargs = client.chat.completions.create.call_args.kwargs
    assert kwargs["max_tokens"] == 500
    assert kwargs["messages"][0] == {
        "role": "system",
        "content": StoryGenerator.system_prompt,
    }
    assert "A lost robot" in kwargs["messages"][1]["content"]


def test_code_generator_with_anthropic_system_prompt():
    client = anthropic_client("print('hi')")
    code = CodeGenerator("anthropic", client=client).generate_code("prints hi")

    assert code == "print('hi')"
    kwargs = client.messages.create.call_args.kwargs
    assert kwargs["system"] == CodeGenerator.system_prompt
    assert kwargs["messages"][0]["content"] == "Write python code that: prints hi"
