from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import shutil

import ollama


def _prompt_log_path(user: str, max_len: int = 120) -> Path:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", user).strip("._-")
    if len(cleaned) > max_len:
        digest = hashlib.sha256(user.encode("utf-8")).hexdigest()[:8]
        cleaned = f"{cleaned[:max_len].rstrip('._-')}_{digest}"
    return Path("logs") / f"{cleaned or 'prompt'}.txt"


def _log_response(
    *,
    user: str,
    model: str,
    think: bool,
    temperature: float,
    raw_response: str,
    parsed: dict | None,
    thinking: str | None = None,
    gen_tps: float | None = None,
    prompt_tps: float | None = None,
) -> Path:
    Path("logs").mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    log_path = _prompt_log_path(user)

    lines = [
        f"title: {user}",
        f"timestamp: {now.isoformat()}",
        f"model: {model}",
        f"think: {think}",
        f"temperature: {temperature}",
    ]
    if gen_tps is not None and prompt_tps is not None:
        lines.append(f"speed: {gen_tps:.2f} tok/s (prompt: {prompt_tps:.2f} tok/s)")

    parsed_text = (
        json.dumps(parsed, indent=2, ensure_ascii=False)
        if parsed is not None
        else "<failed to parse as JSON>"
    )

    sections = [
        "\n".join(lines),
        f"----- thinking -----\n{thinking or '(none)'}",
        f"----- response -----\n{raw_response or '(empty)'}",
        f"----- parsed json -----\n{parsed_text}",
    ]
    entry = "\n\n".join(sections) + "\n"
    separator = "\n" + "-" * 72 + "\n\n" if log_path.exists() else ""

    with log_path.open("a", encoding="utf-8") as f:
        f.write(separator + entry)
    print(f"Saved LLM response log to {log_path}")
    return log_path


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


def fancy_print(chunk: str, line) -> None:
    text = chunk.replace("\r", " ").replace("\t", " ").replace("\n", " ")
    if not text:
        return

    width = max(1, shutil.get_terminal_size(fallback=(80, 24)).columns - 1)

    for ch in text:
        if len(line) >= width:
            line = ""
        line += ch

        print(f"\r\033[2K{line}", end="", flush=True)


def llm_stream(
    client: ollama.Client,
    user: str,
    system: str,
    schema: dict,
    model: str = "qwen3.5:9b",
    stream_thinking: bool = True,
    return_thinking: bool = False,
    think: bool = True,
    temperature: float = 0.2,
    num_ctx: int = 8192,
    notify_user: bool = True,
    log_response: bool = False,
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
    temperature: float,
    num_ctx: int,
    notify_user: bool
    log_response: bool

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
            "temperature": temperature,
            "num_ctx": num_ctx,
        },
    )

    is_thinking = False
    response_parts: list[str] = []
    thinking_parts: list[str] = []
    line = ""
    last_chunk = None

    for chunk in response:
        last_chunk = chunk
        thinking_piece = chunk.get("thinking") or ""
        response_piece = chunk.get("response") or ""

        if thinking_piece:
            thinking_parts.append(thinking_piece)

            if stream_thinking:
                is_thinking = True

                # fancy print
                text = (
                    thinking_piece.replace("\r", "").replace("\t", "").replace("\n", "")
                )
                if text:
                    width = max(
                        1, shutil.get_terminal_size(fallback=(80, 24)).columns - 1
                    )

                    for ch in text:
                        if len(line) >= width:
                            line = ""
                        line += ch

                        print(f"\r\033[2K\033[38;5;240m{line}", end="", flush=True)

        if response_piece:
            response_parts.append(response_piece)

            if is_thinking:
                line = ""
                print("\r\033[2K", end="", flush=True)
                is_thinking = False

            # fancy print
            text = response_piece.replace("\r", "").replace("\t", "").replace("\n", "")
            if text:
                width = max(1, shutil.get_terminal_size(fallback=(80, 24)).columns - 1)

                for ch in text:
                    if len(line) >= width:
                        line = ""
                    line += ch

                    print(f"\r\033[2K\033[38;5;240m{line}", end="", flush=True)

    print(f"\r\033[2K\033[0m", end="", flush=True)

    thinking_text = "".join(thinking_parts)
    response_text = "".join(response_parts)
    response_json = parse_json(response_text)

    if log_response:
        gen_tps = None
        prompt_tps = None
        if last_chunk is not None:
            gen_tps = tokens_per_sec(
                last_chunk.get("eval_count"), last_chunk.get("eval_duration")
            )
            prompt_tps = tokens_per_sec(
                last_chunk.get("prompt_eval_count"),
                last_chunk.get("prompt_eval_duration"),
            )
        _log_response(
            user=user,
            model=model,
            think=think,
            temperature=temperature,
            thinking=thinking_text,
            raw_response=response_text,
            parsed=response_json,
            gen_tps=gen_tps,
            prompt_tps=prompt_tps,
        )

    if return_thinking:
        return response_json, thinking_text
    return response_json


def llm_json(
    client: ollama.Client,
    user: str,
    system: str,
    schema: dict,
    model: str = "qwen3.5:9b",
    think: bool = True,
    temperature: float = 0.2,
    num_ctx: int = 8192,
    return_thinking: bool = False,
    notify_user: bool = True,
    log_response: bool = False,
) -> dict | tuple[dict, str] | None:
    """
    client: ollama.Client
    user: user prompt (string)
    system: system prompt (string)
    schema: schema as python dict
    model: optional, ollama model id
    return_thinking: bool
    think: bool
    temperature: float,
    num_ctx: int,
    notify_user: bool,
    log_response: bool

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
            "temperature": temperature,
            "num_ctx": num_ctx,
        },
    )
    gen_tps = tokens_per_sec(response.eval_count, response.eval_duration)
    prompt_tps = tokens_per_sec(
        response.prompt_eval_count, response.prompt_eval_duration
    )

    print(f"Generated response at {gen_tps} tok/s (prompt tps {prompt_tps} tok/s)")

    thinking = response.thinking
    parsed = parse_json(response.response)

    if log_response:
        _log_response(
            user=user,
            model=model,
            think=think,
            temperature=temperature,
            thinking=thinking,
            raw_response=response.response,
            parsed=parsed,
            gen_tps=gen_tps,
            prompt_tps=prompt_tps,
        )

    if return_thinking:
        return parsed, thinking
    return parsed


def main():
    client = ollama.Client("http://localhost:11434")

    response = llm_stream(
        client,
        user="what color is the sky?",
        system="Answer with one word.",
        stream_thinking=True,
        think=True,
        model="qwen3:0.6b",
        temperature=0,
        log_response=True,
        schema={
            "type": "object",
            "properties": {"color": {"type": "string"}},
            "required": ["color"],
        },
    )

    print(response)


if __name__ == "__main__":
    main()
