import os
from typing import List


def rewrite_query(query: str) -> List[str]:
    """Generate diverse paraphrases of the user's query.

    Returns the original plus up to 3 rewrites. If no OPENAI_API_KEY is set
    or the call fails, returns just [query]. Callers can treat this as
    best-effort and merge results across all returned queries.
    """
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        return [query]

    try:
        from openai import OpenAI

        client = OpenAI(api_key=key)
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Rewrite the user's research search query into exactly 3 diverse paraphrases "
                        "that preserve intent. Vary phrasing, terminology, and specificity. "
                        "Return one paraphrase per line, no numbering, no commentary."
                    ),
                },
                {"role": "user", "content": query},
            ],
            temperature=0.3,
            max_tokens=200,
        )
        text = resp.choices[0].message.content or ""
        variants = [
            line.strip("-•* \t").strip()
            for line in text.splitlines()
            if line.strip()
        ]
        return [query] + variants[:3]
    except Exception:
        return [query]
