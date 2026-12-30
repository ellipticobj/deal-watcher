import ollama
import json


def tokens_per_sec(count: int | None, duration_ns: int | None) -> float:
    if not count or not duration_ns:
        return 0.0

    return count / (duration_ns / 1e9)


def start_client(ip="http://localhost:11434") -> ollama.Client:
    return ollama.Client(ip)


def parse_json(s: str) -> dict | None:
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        print("could not parse llm output as json.")


def llm_stream(
    client: ollama.Client,
    user: str,
    system: str,
    schema: dict,
    model: str = "qwen3.5:9b",
    stream_thinking: bool = True,
    return_thinking: bool = False,
    think: bool = True,
    notify_user: bool = True,
) -> dict | tuple[dict, str]:
    """
    client: ollama.Client
    user: user prompt (string)
    system: system prompt (string)
    schema: schema as python dict
    model: optional, ollama model id
    stream_thinking: bool
    return_thinking: bool
    think: bool
    notify_user: bool

    streams model output

    returns: response as dict, thinking as str (if return_thinking true)
    """
    if notify_user:
        print(
            f"Querying model {model} for `{user}` with thinking `{think}` (stream on). This may take a while."
        )

    response = client.generate(
        model=model,
        think=think,
        format=schema,
        keep_alive="5m",
        system=system,
        prompt=user,
        stream=True,
        options={
            "temperature": 0.2,
            "num_ctx": 8142,
        },
    )

    is_thinking = False
    response_parts: list[str] = []
    thinking_parts: list[str] = []

    for chunk in response:
        thinking_piece = chunk.get("thinking") or ""
        response_piece = chunk.get("response") or ""

        if thinking_piece and stream_thinking:
            is_thinking = True
            print(thinking_piece, end="", flush=True)
            thinking_parts.append(thinking_piece)

        if response_piece:
            if is_thinking:
                print("\n", flush=True)
                is_thinking = False

            print(response_piece, end="", flush=True)
            response_parts.append(response_piece)

    response_json = parse_json("".join(response_parts))

    print()
    if return_thinking:
        return response_json, "".join(thinking_parts)
    return response_json


def llm_json(
    client: ollama.Client,
    user: str,
    system: str,
    schema: dict,
    model: str = "qwen3.5:9b",
    think: bool = True,
    return_thinking: bool = False,
    notify_user: bool = True,
) -> dict | tuple[dict, str] | None:
    """
    client: ollama.Client
    user: user prompt (string)
    system: system prompt (string)
    schema: schema as python dict
    model: optional, ollama model id
    return_thinking: bool
    think: bool
    notify_user: bool

    returns: response as dict, thinking as str (if return_thinking is true)
    """

    if notify_user:
        print(f"Querying model {model} for `{user}` with thinking `{think}`")

    response = client.generate(
        model=model,
        think=think,
        format=schema,
        keep_alive="5m",
        system=system,
        prompt=user,
        options={
            "temperature": 0.2,
            "num_ctx": 8142,
        },
    )
    gen_tps = tokens_per_sec(response.eval_count, response.eval_duration)
    prompt_tps = tokens_per_sec(
        response.prompt_eval_count, response.prompt_eval_duration
    )

    print(f"generated response at {gen_tps} tok/s (prompt tps {prompt_tps} tok/s)")

    response = parse_json(response.response)

    if return_thinking:
        return response, response.thinking
    return response


def main():
    client = ollama.Client("http://localhost:11434")

    response = llm_stream(
        client,
        user="what color is the sky?",
        system="answer in one word. respond only with a valid json matching this schema: {'color': 'string'}",
        schema={"color": "string"},
    )

    print(response)


if __name__ == "__main__":
    main()
