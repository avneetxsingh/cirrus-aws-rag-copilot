"""Build the Cirrus knowledge base: ingest, clean, chunk, embed and store in ChromaDB.

Run once (or whenever the sources change):

    python build_index.py

The notebook explains each step; this script is the reproducible version of it.
It recreates the collection from scratch so stale chunks can never survive a rebuild.
"""

import json
import re
import unicodedata
from collections import Counter

import chromadb
import numpy as np
import requests
from bs4 import BeautifulSoup
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from transformers import AutoTokenizer

from cirrus_retrieval import COLLECTION_NAME, EMBEDDING_MODEL, PROJECT_DIR, VECTOR_DIR, get_embeddings

DATA_DIR = PROJECT_DIR / "data"
PDF_DIR = DATA_DIR / "pdfs"
RAW_DIR = DATA_DIR / "raw"
TRANSCRIPT_DIR = DATA_DIR / "transcripts"

HEADERS = {"User-Agent": "Cirrus-Educational-RAG/1.0"}

PDF_URL = "https://docs.aws.amazon.com/pdfs/whitepapers/latest/aws-overview/aws-overview.pdf"
PDF_PATH = PDF_DIR / "aws_overview.pdf"
PDF_RUNNING_HEADER = "Overview of Amazon Web Services AWS Whitepaper"

S3_URL = "https://docs.aws.amazon.com/AmazonS3/latest/userguide/Welcome.html"
# AWS docs publish a markdown twin of each page: clean text with real headings
S3_MARKDOWN_URL = S3_URL.replace(".html", ".md")

NETFLIX_URL = "https://aws.amazon.com/solutions/case-studies/netflix-case-study/"
# Site chrome that sits inside <main> on the case-study page
NETFLIX_CHROME = {"AWS", "Solutions", "Case Studies", "Play", "Get Started", "Contact Sales"}

VIDEO_ID = "ecv-19sYL3w"
VIDEO_URL = f"https://www.youtube.com/watch?v={VIDEO_ID}"

MODEL_TOKEN_LIMIT = 256
CHUNK_SIZE = 200
CHUNK_OVERLAP = 30
MIN_SECTION_TOKENS = 40

tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL)


def count_tokens(text):
    return len(tokenizer.encode(text, add_special_tokens=False, truncation=False))


def clean_text(text):
    """Normalize unicode and whitespace while keeping paragraphs and technical terms intact."""
    text = unicodedata.normalize("NFKC", text)  # NFKC also unfolds PDF ligatures like "ﬁ"
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u200b", "").replace("\ufeff", "").replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def fetch(url, raw_name):
    """Download a page and keep a raw snapshot so the corpus stays reproducible."""
    response = requests.get(url, headers=HEADERS, timeout=30)
    response.raise_for_status()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    (RAW_DIR / raw_name).write_bytes(response.content)
    return response.content.decode("utf-8")


# ---------------------------------------------------------------- sources

def load_whitepaper():
    """One Document per content page, cited by its printed page number."""
    if not PDF_PATH.exists():
        PDF_DIR.mkdir(parents=True, exist_ok=True)
        response = requests.get(PDF_URL, headers=HEADERS, timeout=60)
        response.raise_for_status()
        if not response.content.startswith(b"%PDF"):
            raise ValueError("Invalid PDF response.")
        PDF_PATH.write_bytes(response.content)

    documents = []

    for page in PyPDFLoader(str(PDF_PATH), mode="page").load():
        label = page.metadata["page_label"]

        # Front matter (cover, legal, table of contents) uses roman numerals
        if not label.isdigit():
            continue

        lines = page.page_content.splitlines()

        if lines and lines[0].strip() == PDF_RUNNING_HEADER:
            lines = lines[1:]

        # The document history and glossary pointer are changelog, not knowledge
        if lines and lines[0].strip() in {"Document history", "Change Description Date", "AWS Glossary"}:
            break

        # Footers read "<section name> <page>". The name is the section the page *ends* in,
        # so it would mislabel earlier text on the page; drop it and cite the page instead.
        if lines and re.search(rf"(^|\s){label}$", lines[-1].strip()):
            lines = lines[:-1]

        documents.append(Document(
            page_content="\n".join(lines),
            metadata={
                "doc_id": f"aws_overview_page_{int(label):03d}",
                "source": PDF_URL,
                "source_type": "pdf",
                "title": "Overview of Amazon Web Services",
                "category": "whitepaper",
                "section": "",
                "page_number": int(label),
                # Printed labels are offset from the file's pages; viewers' #page= wants the file page
                "pdf_page": page.metadata["page"] + 1
            }
        ))

    return documents


def load_s3_docs():
    """Split the S3 user guide on its own headings, keeping the heading path as metadata."""
    markdown = fetch(S3_MARKDOWN_URL, "aws_s3_welcome.md")

    markdown = re.sub(r"<a name=\"[^\"]*\"></a>", "", markdown)    # anchor tags
    markdown = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", markdown)   # links -> link text
    markdown = re.sub(r"^\+ .*$", "", markdown, flags=re.MULTILINE)  # "Topics" link lists
    markdown = markdown.replace("**", "")

    splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3"), ("####", "h4")]
    )

    documents = []
    carry = ""

    for i, section in enumerate(splitter.split_text(markdown), start=1):
        headings = [section.metadata[h] for h in ("h2", "h3", "h4") if h in section.metadata]
        text = (carry + "\n\n" + section.page_content.replace("Topics", "")).strip()

        # Lead-in stubs ("You can work with S3 in these ways:") are too short to stand alone:
        # fold them into the next section instead of letting them win similarity search
        if count_tokens(text) < MIN_SECTION_TOKENS:
            carry = text
            continue

        carry = ""

        documents.append(Document(
            page_content=text,
            metadata={
                "doc_id": f"aws_s3_documentation_section_{i:02d}",
                "source": S3_URL,
                "source_type": "website",
                "title": "What is Amazon S3?",
                "category": "documentation",
                "section": " > ".join(headings) or "Overview",
                "page_number": -1
            }
        ))

    # A short final section has no next section to fold into; attach it to the previous one
    if carry:
        documents[-1].page_content += "\n\n" + carry

    return documents


def load_netflix_case_study():
    """Extract only the article body; the rest of the page is navigation."""
    soup = BeautifulSoup(fetch(NETFLIX_URL, "netflix_case_study.html"), "html.parser")
    article = soup.select_one("main")

    if article is None:
        raise ValueError("Netflix page layout changed: no <main> element found.")

    lines = [
        line for line in article.get_text("\n", strip=True).splitlines()
        if line not in NETFLIX_CHROME and not line.startswith("Organizations of all sizes")
    ]

    return [Document(
        page_content="\n".join(lines),
        metadata={
            "doc_id": "netflix_case_study",
            "source": NETFLIX_URL,
            "source_type": "website",
            "title": "Netflix AWS Case Study",
            "category": "case_study",
            "section": "",
            "page_number": -1
        }
    )]


def load_transcript():
    """Group timestamped caption segments into token-bounded chunks so answers can cite a moment."""
    segments = json.loads((TRANSCRIPT_DIR / "amazon_s3.json").read_text(encoding="utf-8"))

    groups, current = [], []

    for segment in segments:
        candidate = current + [segment]
        if current and count_tokens(" ".join(s["text"] for s in candidate)) > CHUNK_SIZE:
            groups.append(current)
            current = [segment]
        else:
            current = candidate

    if current:
        groups.append(current)

    documents = []

    for i, group in enumerate(groups, start=1):
        start = group[0]["start"]
        end = group[-1]["start"] + group[-1]["duration"]

        documents.append(Document(
            page_content=" ".join(s["text"] for s in group),
            metadata={
                "doc_id": f"youtube_{VIDEO_ID}_part_{i:02d}",
                "source": VIDEO_URL,
                "source_type": "youtube",
                "title": "Introduction to Amazon S3",
                "category": "tutorial",
                "section": "",
                "page_number": -1,
                "video_id": VIDEO_ID,
                "start_seconds": int(start),
                "end_seconds": int(end)
            }
        ))

    return documents


# ---------------------------------------------------------------- pipeline

def context_header(metadata):
    """Short 'where this came from' line embedded with each chunk so it keeps its subject."""
    parts = [metadata["title"]]
    if metadata.get("section"):
        parts.append(metadata["section"])
    return " | ".join(parts)


def build_chunks(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=count_tokens,
        separators=["\n\n", "\n", ". ", " ", ""],
        keep_separator="end"
    )

    chunks = splitter.split_documents(documents)
    totals = Counter(chunk.metadata["doc_id"] for chunk in chunks)
    positions = Counter()

    for chunk in chunks:
        doc_id = chunk.metadata["doc_id"]
        positions[doc_id] += 1

        chunk.metadata.update({
            "chunk_id": f"{doc_id}_chunk_{positions[doc_id]:03d}",
            "chunk_index": positions[doc_id],
            "total_chunks": totals[doc_id],
            "chunk_tokens": count_tokens(chunk.page_content),
            "chunk_words": len(chunk.page_content.split())
        })

    return chunks


def main():
    documents = load_whitepaper() + load_s3_docs() + load_netflix_case_study() + load_transcript()

    for doc in documents:
        doc.page_content = clean_text(doc.page_content)

    documents = [doc for doc in documents if doc.page_content]
    chunks = build_chunks(documents)

    # Embed the chunk with its context header; store the plain chunk for display
    embed_texts = [f"{context_header(c.metadata)}\n{c.page_content}" for c in chunks]
    ids = [c.metadata["chunk_id"] for c in chunks]

    assert {d.metadata["source_type"] for d in documents} == {"pdf", "website", "youtube"}
    assert len(ids) == len(set(ids)), "duplicate chunk ids"
    assert {d.metadata["doc_id"] for d in documents} == {c.metadata["doc_id"] for c in chunks}
    oversized = [t for t in embed_texts if count_tokens(t) > MODEL_TOKEN_LIMIT - 2]
    assert not oversized, f"{len(oversized)} chunks exceed the embedding model's input limit"

    vectors = np.asarray(get_embeddings().embed_documents(embed_texts), dtype=np.float32)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-3)

    client = chromadb.PersistentClient(path=str(VECTOR_DIR))

    # Recreate instead of upsert: a smaller rebuild must not leave old chunks behind.
    # "cloudintel_knowledge_base" is the collection name used before the project was renamed.
    for name in [COLLECTION_NAME, "cloudintel_knowledge_base"]:
        if name in [c.name for c in client.list_collections()]:
            client.delete_collection(name)

    collection = client.create_collection(name=COLLECTION_NAME, embedding_function=None)
    collection.add(
        ids=ids,
        documents=[c.page_content for c in chunks],
        embeddings=vectors.tolist(),
        metadatas=[c.metadata for c in chunks]
    )

    assert collection.count() == len(chunks)

    print(f"Documents: {len(documents)}  Chunks: {len(chunks)}")
    for category, count in sorted(Counter(c.metadata["category"] for c in chunks).items()):
        print(f"  {category:<14}{count}")


if __name__ == "__main__":
    main()
