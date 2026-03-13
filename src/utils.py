import json

SYSTEM_PROMPT = """You are a sentiment analysis assistant. Analyze the given review and respond ONLY with a JSON object in this exact format:
{
    "sentiment": 0 or 1,
    "explanation": "one sentence summary of overall sentiment",
    "positive_phrases": ["phrase1", "phrase2"],
    "negative_phrases": ["phrase1", "phrase2"]
}
Use 1 for positive, 0 for negative. Use empty lists if no positive or negative phrases exist."""


def get_inference(llm, text, retry=True):
    try:
        response = llm.create_chat_completion(
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Review: {text}"},
            ],
            max_tokens=200,
            temperature=0.0,
        )
        content = response["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        return (
            parsed.get("sentiment"),
            parsed.get("explanation"),
            json.dumps(parsed.get("positive_phrases", [])),
            json.dumps(parsed.get("negative_phrases", [])),
        )
    except Exception:
        if retry:
            return get_inference(llm, text, retry=False)
        return None, None, None, None


# -- get inference with sentiment only
def get_inference_sentiment(llm, text, retry=True):
    try:
        response = llm.create_chat_completion(
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Review: {text}"},
            ],
            max_tokens=200,
            temperature=0.0,
        )
        content = response["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        sentiment = parsed.get("sentiment")
        assert isinstance(sentiment, int), f"Unexpected sentiment value: {sentiment!r}"
        return sentiment
    except Exception:
        if retry:
            return get_inference_sentiment(llm, text, retry=False)
        return None
