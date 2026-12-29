import ollama


def main():
    client = ollama.Client(host="http://localhost:11434")

    print("querying qwen3.5:9b")
    response = client.generate(
        model="qwen3.5:9b",
        # think=False,
        # format='json'
        # keep_alive='5m' # controls how long the model stays in ram
        system="",
        prompt="reply with only 'ok'",
        options={
            "temperature": 0.2,
            "num_ctx": 4096,
        },
    )

    print(f"thinking: {response.thinking}")
    print(f"answer: {response.response}")


if __name__ == "__main__":
    main()
