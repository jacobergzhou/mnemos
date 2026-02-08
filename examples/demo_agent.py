from __future__ import annotations

import json
import time
from typing import Dict

import mnemos


def fake_llm_response(messages: list[dict], model: str) -> Dict:
    user_prompt = " ".join(m.get("content", "") for m in messages if m.get("role") == "user")
    return {
        "text": f"[{model}] {user_prompt}".strip(),
        "choices": [{"message": {"role": "assistant", "content": f"[{model}] {user_prompt}"}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 8, "total_tokens": 18},
    }


def fake_weather_tool(city: str) -> Dict:
    return {"city": city, "forecast": "sunny", "temp_c": 21}


def main() -> None:
    mnemos.init()
    with mnemos.start_run(name="demo_agent"):
        prompt = "Plan a one-day trip in San Francisco"
        req1 = {
            "provider": "openai",
            "model": "gpt-4.1-mini",
            "endpoint": "chat.completions",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
            "top_p": 1.0,
            "max_tokens": 200,
            "other_params": {},
        }
        answer1 = mnemos.record_llm_call(
            request=req1,
            caller=fake_llm_response,
            messages=req1["messages"],
            model=req1["model"],
        )

        tool_start = int(time.time() * 1000)
        weather = fake_weather_tool("San Francisco")
        tool_end = int(time.time() * 1000)
        mnemos.record_tool_call(
            kind="function",
            request={"function_name": "fake_weather_tool", "args": {"city": "San Francisco"}},
            response_recorded={"return_value": weather},
            start_ms=tool_start,
            end_ms=tool_end,
        )

        req2 = {
            "provider": "openai",
            "model": "gpt-4.1-mini",
            "endpoint": "chat.completions",
            "messages": [
                {"role": "system", "content": "You are a travel assistant."},
                {"role": "user", "content": f"Draft a plan with weather: {json.dumps(weather)}"},
            ],
            "temperature": 0.2,
            "top_p": 1.0,
            "max_tokens": 300,
            "other_params": {},
        }
        answer2 = mnemos.record_llm_call(
            request=req2,
            caller=fake_llm_response,
            messages=req2["messages"],
            model=req2["model"],
        )
        print(answer1["text"])
        print(answer2["text"])


if __name__ == "__main__":
    main()
