"""Generation layer for Cirrus: grounded prompting, citation handling and refusals."""

import os
import re
import time

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from cirrus_retrieval import PROJECT_DIR

load_dotenv(PROJECT_DIR / ".env")

DEFAULT_MODEL = "openai/gpt-oss-120b"
MODELS = {"GPT-OSS 120B": "openai/gpt-oss-120b", "GPT-OSS 20B (faster)": "openai/gpt-oss-20b"}

REFUSAL = (
    "I couldn't find that in my knowledge base. I can only answer questions about the AWS "
    "sources I've indexed: the AWS overview whitepaper, the Amazon S3 user guide, the Netflix "
    "case study and an Amazon S3 intro video."
)

SYSTEM_PROMPT = f"""You are Cirrus, an assistant that answers questions about AWS using ONLY the numbered context passages provided.

Rules:
- Base every statement on the context. Do not use outside knowledge.
- Cite the passage(s) supporting each sentence with square-bracket numbers, e.g. [1] or [2][3]. Use plain ASCII brackets.
- If the passages partially answer the question, answer the part they support and say what is missing.
- If the passages do not answer the question at all, reply with exactly this sentence and nothing else:
  "{REFUSAL}"
- Be concise and well structured. Use short paragraphs or bullet points and markdown formatting where it helps."""

# gpt-oss tends to cite with full-width brackets and line ranges, e.g. 【1†L3-L5】
_FULLWIDTH_CITATION = re.compile(r"【\s*(\d+)[^】]*】")
_CITATION = re.compile(r"\[(\d+(?:\s*[,，]\s*\d+)*)\]")


def get_llm(model=DEFAULT_MODEL):
    if not os.environ.get("GROQ_API_KEY"):
        raise RuntimeError("GROQ_API_KEY is not set. Add it to .env (see .env.example).")

    # Low reasoning effort keeps latency down; the budget leaves room for reasoning tokens
    return ChatGroq(model=model, temperature=0, max_tokens=2048, reasoning_effort="low", max_retries=2)


def normalize_citations(text):
    """Rewrite any citation style the model uses into [n][m] form."""
    text = _FULLWIDTH_CITATION.sub(r"[\1]", text)
    return _CITATION.sub(lambda m: "".join(f"[{n.strip()}]" for n in re.split(r"[,，]", m.group(1))), text)


def cited_indices(text):
    """1-based passage numbers cited in an answer, in order of first appearance."""
    seen = []
    for number in re.findall(r"\[(\d+)\]", normalize_citations(text)):
        if int(number) not in seen:
            seen.append(int(number))
    return seen


def is_refusal(text):
    return text.strip().strip('"').startswith(REFUSAL[:40])


def source_label(metadata):
    """Human-readable citation, e.g. 'Overview of Amazon Web Services, p. 139'."""
    title = metadata["title"]

    if metadata["source_type"] == "pdf":
        return f"{title}, p. {metadata['page_number']}"

    if metadata["source_type"] == "youtube":
        start = int(metadata.get("start_seconds", 0))
        return f"{title} @ {start // 60}:{start % 60:02d}"

    return f"{title} > {metadata['section']}" if metadata.get("section") else title


def source_link(metadata):
    """Deep link to the cited location where the format allows it."""
    if metadata["source_type"] == "pdf":
        return f"{metadata['source']}#page={metadata.get('pdf_page', metadata['page_number'])}"

    if metadata["source_type"] == "youtube":
        return f"{metadata['source']}&t={int(metadata.get('start_seconds', 0))}s"

    return metadata["source"]


def build_messages(question, results, history=None):
    """System rules + recent turns + numbered context + the question."""
    context = "\n\n".join(
        f"[{i}] ({source_label(r['metadata'])})\n{r['content']}"
        for i, r in enumerate(results, start=1)
    )

    messages = [SystemMessage(SYSTEM_PROMPT)]

    # Recent turns let follow-ups read naturally; retrieval still uses only the new question
    # Old [n] markers point at the previous turn's passages, so strip them to avoid mis-citing
    for turn in (history or [])[-4:]:
        message_type = HumanMessage if turn["role"] == "user" else AIMessage
        messages.append(message_type(re.sub(r"\[\d+\]", "", turn["content"])))

    messages.append(HumanMessage(f"Context passages:\n\n{context}\n\nQuestion: {question}"))
    return messages


def stream_answer(question, results, history=None, model=DEFAULT_MODEL):
    """Yield answer text as it is generated. Refuses without calling the LLM when retrieval is empty."""
    if not results:
        yield REFUSAL
        return

    for chunk in get_llm(model).stream(build_messages(question, results, history)):
        if chunk.content:
            yield chunk.content


def answer(question, results, history=None, model=DEFAULT_MODEL):
    """Non-streaming answer with citation bookkeeping, used by evaluation."""
    started = time.perf_counter()
    text = normalize_citations("".join(stream_answer(question, results, history, model)))

    cited = [i for i in cited_indices(text) if 1 <= i <= len(results)]

    return {
        "answer": text,
        "refused": is_refusal(text),
        "cited": cited,
        "sources": [results[i - 1] for i in cited],
        "latency_seconds": round(time.perf_counter() - started, 2)
    }
