from types import SimpleNamespace as NS

import pytest

from llmbudget import Usage, extract_usage


def test_anthropic_shape_with_cache():
    resp = NS(
        usage=NS(
            input_tokens=100,
            output_tokens=50,
            cache_read_input_tokens=400,
            cache_creation_input_tokens=20,
        )
    )
    assert extract_usage(resp) == Usage(120, 50, 400)


def test_openai_chat_shape_dict():
    resp = {
        "usage": {
            "prompt_tokens": 500,
            "completion_tokens": 30,
            "prompt_tokens_details": {"cached_tokens": 200},
        }
    }
    assert extract_usage(resp) == Usage(300, 30, 200)


def test_openai_responses_shape():
    resp = NS(usage=NS(input_tokens=80, output_tokens=10, input_tokens_details=None))
    assert extract_usage(resp) == Usage(80, 10, 0)


def test_missing_usage():
    with pytest.raises(ValueError):
        extract_usage({})


def test_negative_usage_rejected():
    with pytest.raises(ValueError):
        Usage(-1, 0)


def test_total_tokens():
    assert Usage(1, 2, 3).total_tokens == 6
