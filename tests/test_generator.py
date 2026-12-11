from unittest.mock import MagicMock, patch

import pytest

from app.generator import (
    LLMResult,
    SQLResponse,
    build_user_prompt,
    call_llm,
    generate_sql,
    parse_sql_response,
)


def test_parse_valid_json() -> None:
    """Verify parsing clean JSON string into SQLResponse."""
    raw = (
        '{"sql": "SELECT COUNT(*) AS customer_count FROM customer LIMIT 100;", '
        '"explanation": "Counts total customers.", "needs_clarification": false}'
    )
    res = parse_sql_response(raw)
    assert isinstance(res, SQLResponse)
    assert res.sql == "SELECT COUNT(*) AS customer_count FROM customer LIMIT 100;"
    assert res.explanation == "Counts total customers."
    assert res.needs_clarification is False


def test_parse_markdown_fenced_json() -> None:
    """Verify parsing JSON wrapped in ```json code fences."""
    raw = """```json
{
  "sql": "SELECT ar.name, COUNT(al.album_id) AS albums FROM artist ar JOIN album al ON al.artist_id = ar.artist_id GROUP BY ar.name ORDER BY albums DESC LIMIT 5;",
  "explanation": "Top artists by album count.",
  "needs_clarification": false
}
```"""
    res = parse_sql_response(raw)
    assert isinstance(res, SQLResponse)
    assert "JOIN album" in res.sql
    assert res.explanation == "Top artists by album count."
    assert res.needs_clarification is False


def test_parse_json_with_surrounding_text() -> None:
    """Verify parsing JSON with extraneous explanation text outside braces."""
    raw = """Here is the SQL query you asked for:
{
  "sql": "SELECT * FROM genre LIMIT 10;",
  "explanation": "Returns genres.",
  "needs_clarification": false
}
Hope this helps!"""
    res = parse_sql_response(raw)
    assert isinstance(res, SQLResponse)
    assert res.sql == "SELECT * FROM genre LIMIT 10;"


def test_parse_invalid_json_raises_value_error() -> None:
    """Verify malformed JSON raises ValueError with informative message."""
    malformed_inputs = [
        "This is not json at all.",
        '{"sql": "SELECT 1", "unclosed": true',
    ]
    for inp in malformed_inputs:
        with pytest.raises(ValueError):
            parse_sql_response(inp)


def test_parse_non_dict_json_raises_type_error() -> None:
    """Verify valid JSON that is not a dict raises TypeError."""
    with pytest.raises(TypeError):
        parse_sql_response('["not", "a", "dict"]')


def test_build_user_prompt_includes_error_feedback() -> None:
    """Verify build_user_prompt appends error feedback when present."""
    prompt_without_feedback = build_user_prompt(
        question="How many tracks?",
        schema_prompt="Table: track",
    )
    assert "Previous attempt failed" not in prompt_without_feedback
    assert "How many tracks?" in prompt_without_feedback

    prompt_with_feedback = build_user_prompt(
        question="How many tracks?",
        schema_prompt="Table: track",
        error_feedback="relation 'tracks' does not exist",
    )
    assert "Previous attempt failed" in prompt_with_feedback
    assert "relation 'tracks' does not exist" in prompt_with_feedback


@patch("app.generator.call_llm")
def test_generate_sql_with_mocked_llm(mock_call: MagicMock) -> None:
    """Verify generate_sql properly coordinates call_llm and parses response without calling real API."""
    mock_call.return_value = """{
      "sql": "SELECT billing_country, SUM(total) AS total_sales FROM invoice GROUP BY billing_country ORDER BY total_sales DESC LIMIT 5;",
      "explanation": "Top countries by sales.",
      "needs_clarification": false
    }"""

    response = generate_sql(
        question="What are top countries by sales?",
        schema_prompt="Table: invoice ...",
    )

    assert mock_call.called
    assert isinstance(response, SQLResponse)
    assert "billing_country" in response.sql
    assert response.needs_clarification is False


@patch("app.generator.call_llm")
def test_generate_sql_passes_error_feedback(mock_call: MagicMock) -> None:
    """Verify generate_sql passes error_feedback into user message sent to LLM."""
    mock_call.return_value = '{"sql": "SELECT 1 LIMIT 1;", "explanation": "fixed", "needs_clarification": false}'

    generate_sql(
        question="Which artists?",
        schema_prompt="schema",
        error_feedback="column not found: artists",
    )

    call_args = mock_call.call_args[1]
    assert "column not found: artists" in call_args["user"]


def test_parse_strips_think_block() -> None:
    """Verify open-source reasoning <think>...</think> blocks are stripped before JSON parsing."""
    raw = """<think>
Let me inspect {track} and {artist} tables carefully.
</think>
{"sql": "SELECT name FROM artist LIMIT 10;", "explanation": "Lists artists.", "needs_clarification": false}"""
    res = parse_sql_response(raw)
    assert res.sql == "SELECT name FROM artist LIMIT 10;"
    assert res.needs_clarification is False


@patch("app.generator.httpx.post")
def test_call_llm_openai_compatible_success(
    mock_post: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify openai_compatible provider sends expected payload and extracts tokens/model."""
    from app.config import settings

    monkeypatch.setattr(settings, "LLM_PROVIDER", "openai_compatible")
    monkeypatch.setattr(settings, "LLM_BASE_URL", "https://api.groq.com/openai/v1")
    monkeypatch.setattr(settings, "LLM_MODEL", "llama-3.3-70b-versatile")
    monkeypatch.setattr(settings, "LLM_API_KEY", "gsk_test_key")

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "model": "llama-3.3-70b-versatile",
        "choices": [
            {
                "message": {
                    "content": '{"sql": "SELECT 1 LIMIT 1;", "explanation": "ok", "needs_clarification": false}'
                }
            }
        ],
        "usage": {"prompt_tokens": 120, "completion_tokens": 35},
    }
    mock_post.return_value = mock_resp

    res = call_llm(system="sys prompt", user="user prompt")

    assert isinstance(res, LLMResult)
    assert res.input_tokens == 120
    assert res.output_tokens == 35
    assert res.model == "llama-3.3-70b-versatile"
    assert "SELECT 1" in res.text

    called_url = mock_post.call_args[0][0]
    called_kwargs = mock_post.call_args[1]
    assert called_url == "https://api.groq.com/openai/v1/chat/completions"
    assert called_kwargs["headers"]["Authorization"] == "Bearer gsk_test_key"
    assert called_kwargs["json"]["temperature"] == 0.0
    assert called_kwargs["json"]["model"] == "llama-3.3-70b-versatile"


def test_call_llm_openai_compatible_missing_key_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify remote openai_compatible provider raises ValueError when API key is empty."""
    from app.config import settings

    monkeypatch.setattr(settings, "LLM_PROVIDER", "openai_compatible")
    monkeypatch.setattr(settings, "LLM_BASE_URL", "https://api.groq.com/openai/v1")
    monkeypatch.setattr(settings, "LLM_API_KEY", "")
    monkeypatch.setattr(settings, "CEREBRAS_API_KEY", "")
    monkeypatch.setattr(settings, "GROQ_API_KEY", "")

    with pytest.raises(ValueError, match="LLM_API_KEY is not set"):
        call_llm(system="sys", user="usr")


@patch("app.generator.httpx.post")
def test_call_llm_openai_compatible_local_allows_empty_key(
    mock_post: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify local Ollama base URL works without an API key."""
    from app.config import settings

    monkeypatch.setattr(settings, "LLM_PROVIDER", "openai_compatible")
    monkeypatch.setattr(settings, "LLM_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setattr(settings, "LLM_MODEL", "qwen2.5-coder:7b")
    monkeypatch.setattr(settings, "LLM_API_KEY", "")
    monkeypatch.setattr(settings, "CEREBRAS_API_KEY", "")
    monkeypatch.setattr(settings, "GROQ_API_KEY", "")

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "choices": [{"message": {"content": '{"sql": "SELECT 1 LIMIT 1;", "explanation": "ok", "needs_clarification": false}'}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }
    mock_post.return_value = mock_resp

    res = call_llm(system="sys", user="usr")
    assert res.model == "qwen2.5-coder:7b"
    assert "Authorization" not in mock_post.call_args[1]["headers"]


@patch("app.generator.httpx.post")
def test_call_llm_openai_compatible_429_raises_rate_limit_error(
    mock_post: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify HTTP 429 raises RuntimeError with '429' so eval backoff handles it."""
    from app.config import settings

    monkeypatch.setattr(settings, "LLM_PROVIDER", "openai_compatible")
    monkeypatch.setattr(settings, "LLM_BASE_URL", "https://api.groq.com/openai/v1")
    monkeypatch.setattr(settings, "LLM_API_KEY", "gsk_test_key")

    mock_resp = MagicMock()
    mock_resp.status_code = 429
    mock_resp.text = "Rate limit reached"
    mock_post.return_value = mock_resp

    with pytest.raises(RuntimeError, match="429"):
        call_llm(system="sys", user="usr")
