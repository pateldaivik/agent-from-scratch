from agent_from_scratch.config import Settings


def test_settings_defaults():
    s = Settings(openai_api_key="test")
    assert s.model == "gpt-5.4-nano" and s.max_steps == 8
