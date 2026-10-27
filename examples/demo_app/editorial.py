"""Illustrative source fixtures for airoute. The auditor only reads this file."""

from openai import AsyncOpenAI

client = AsyncOpenAI()
EDITOR_MODEL = "openai/gpt-4o"
STYLE_GUIDE = (
    "Write precise, concrete prose. Preserve every verified fact. "
    "Use short sentences, keep names and numbers unchanged, and flag uncertainty. "
) * 80


async def summarize(document: str, history: str, request_id: str):
    """An unstable prefix and unlimited history make a costly everyday route."""
    return await client.chat.completions.create(
        model=EDITOR_MODEL,
        messages=[
            {"role": "system", "content": f"Request {request_id}\n{STYLE_GUIDE}"},
            {
                "role": "user",
                "content": f"Conversation so far: {history}\nSummarize this document:\n{document}",
            },
        ],
        reasoning_effort="high",
    )


async def classify_topic(text: str):
    """A tiny classification task has a large reasoning budget."""
    return await client.chat.completions.create(
        model=EDITOR_MODEL,
        messages=[
            {"role": "system", "content": "Return exactly one label: TECH, BUSINESS, or CULTURE."},
            {"role": "user", "content": text},
        ],
        reasoning_effort="high",
        max_tokens=4096,
    )


async def polish_article(article: str):
    """The same guide is included twice in the request."""
    return await client.chat.completions.create(
        model=EDITOR_MODEL,
        messages=[
            {"role": "system", "content": STYLE_GUIDE},
            {
                "role": "user",
                "content": f"Rules:\n{STYLE_GUIDE}\nRewrite the complete article even if nothing changes:\n{article}",
            },
        ],
        max_tokens=12000,
    )


async def cover_image(description: str):
    return await client.images.generate(
        model="openai/gpt-image-1",
        prompt=description,
        n=4,
        size="1536x1024",
        quality="high",
    )


async def batch_labels(items: list[str]):
    labels = []
    for item in items:
        response = await client.chat.completions.create(
            model=EDITOR_MODEL,
            messages=[{"role": "user", "content": f"Classify this as news or opinion: {item}"}],
            max_tokens=32,
        )
        labels.append(response.choices[0].message.content)
    return labels


async def extract_title(document: str):
    """A bounded baseline for an isolated test with a known answer."""
    response = await client.chat.completions.create(
        model="openai/gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": "Return the exact title from the document. Output only the title.",
            },
            {"role": "user", "content": document},
        ],
        max_tokens=64,
        temperature=0,
    )
    return response.choices[0].message.content


async def brief_then_write(document: str):
    """Two dependent calls; the brief is an input to the writing step."""
    brief = await client.chat.completions.create(
        model="openai/gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": "Extract the three most important facts. Preserve exact names and numbers.",
            },
            {"role": "user", "content": document},
        ],
        max_tokens=256,
        temperature=0,
    )
    article = await client.chat.completions.create(
        model=EDITOR_MODEL,
        messages=[
            {
                "role": "system",
                "content": "Write a concise news paragraph using only the supplied facts.",
            },
            {"role": "user", "content": brief.choices[0].message.content},
        ],
        max_tokens=512,
        temperature=0,
    )
    return article.choices[0].message.content
