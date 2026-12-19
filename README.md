<div align="center">

<img src="assets/cirrus-logo.svg" width="72" alt="Cirrus logo"/>

# Cirrus

**Ask the cloud. Get cited answers.**

A retrieval-augmented AWS assistant that answers from a curated knowledge base, cites every claim to a page, a doc section or a video timestamp, and says so when it doesn't know.

![Python](https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1.x-1C3C3C?logo=langchain&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-1.5-FF6446)
![Groq](https://img.shields.io/badge/Groq-gpt--oss--120b-F55036)
![Streamlit](https://img.shields.io/badge/Streamlit-1.58-FF4B4B?logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-8AB4FF)

<img src="assets/chat.png" alt="Cirrus answering a question about protecting S3 data, with a cited source card" width="900"/>

</div>

---

## Why "Cirrus"?

Cirrus is Latin for *a curl of hair*. Meteorologists use it for the thin, wispy clouds that sit highest in the sky. An assistant that looks down on a pile of AWS documentation from up high and hands you the one clear answer seemed like a fit.

## The problem

AWS knowledge is spread across whitepapers, user guides, customer stories and videos. Each comes in its own format and length, with plenty of overlap. Searching that by hand is slow. Asking a general chatbot is fast, but you can't tell which parts of the answer are real.

I wanted a middle ground: ask in plain English, get a short answer, and be able to check every sentence against its source in one click. If the sources don't cover the question, the assistant should say so instead of guessing.

## What it does

- It answers from four sources in three formats: the *Overview of Amazon Web Services* whitepaper (PDF), the *What is Amazon S3?* user guide (web), the Netflix on AWS case study (web) and an *Introduction to Amazon S3* video (YouTube transcript).
- Each `[n]` in an answer is a link: to the printed page of the PDF, to the S3 guide, or to the exact second in the video.
- Out-of-scope questions ("Who won the 2022 World Cup?") get a plain "that's not in my knowledge base". It doesn't try to bluff.
- A *How Cirrus found this* panel under each answer charts all 20 candidate chunks by similarity and marks which ones were cited, which were sent to the model, which MMR passed over, and which fell below the relevance threshold.
- Embeddings run locally on CPU. The only external call is to the Groq API, which has a free tier.

<table>
<tr>
<td width="50%"><img src="assets/trace.png" alt="Source cards and the retrieval trace panel"/><br/><sub>Source cards and the retrieval trace</sub></td>
<td width="50%"><img src="assets/refusal.png" alt="Cirrus declining an out-of-scope question"/><br/><sub>Declining an out-of-scope question</sub></td>
</tr>
<tr>
<td width="50%"><img src="assets/knowledge.png" alt="Knowledge base page"/><br/><sub>The knowledge base page</sub></td>
<td width="50%"><img src="assets/evaluation.png" alt="Evaluation page"/><br/><sub>Built-in evaluation results</sub></td>
</tr>
</table>

## How it works

```mermaid
flowchart LR
    subgraph Ingest["build_index.py"]
        A[PDF whitepaper] --> C[Clean<br/>drop TOC, headers,<br/>site navigation]
        B1[S3 guide<br/>markdown] --> C
        B2[Netflix case study<br/>article body] --> C
        B3[YouTube captions<br/>with timestamps] --> C
        C --> D[Chunk<br/>200 tokens, 30 overlap<br/>MiniLM tokenizer]
        D --> E[Embed<br/>all-MiniLM-L6-v2<br/>local CPU]
        E --> F[(ChromaDB<br/>438 chunks)]
    end

    subgraph Ask["app.py"]
        Q[Question] --> R[Top-20 by<br/>cosine similarity]
        F --> R
        R --> T{Similarity<br/>≥ 0.40?}
        T -- none --> X[Refuse]
        T -- some --> M[MMR<br/>λ = 0.7, k = 5]
        M --> G[gpt-oss-120b on Groq<br/>numbered passages,<br/>answer with citations or refuse]
        G --> N[Normalize citations<br/>link to page / section / timestamp]
    end
```

| Stage | Choice | Why |
|---|---|---|
| Embeddings | `all-MiniLM-L6-v2`, local, normalized | Free, fast on CPU, no second API key. The trade-off is a 256-token input limit and weaker retrieval than larger models (see *Limitations*). |
| Chunking | Recursive split, **200 tokens**, 30 overlap, measured with the model's own tokenizer | Text past 256 tokens never reaches the vector. Counting characters instead of tokens lets that happen silently. |
| Context headers | Each chunk is embedded as `title \| section` + text | A chunk like "It supports versioning…" loses its subject when it stands alone. |
| Relevance gate | Cosine similarity ≥ 0.40 | Below that, the model never sees the question, so it can't make something up from loosely related text. |
| Diversity | Maximal Marginal Relevance | Overlapping chunks and overlapping sources (the whitepaper and the S3 guide both cover S3) would otherwise fill the context window with near-duplicates. |
| Generation | `openai/gpt-oss-120b` on Groq, temperature 0, low reasoning effort | Strong open-weight model, fast inference, free tier. |
| Citations | Numbered passages + a normalizer for `【1†L3-L5】`-style output | See the bug story below. |

## Results

`python evaluate.py` sends 14 questions through the full pipeline: 11 AWS questions spread across all four sources, and 3 out of scope, one of them deliberately close to the domain (*"How do I create a Google Cloud Storage bucket?"*).

| Metric | Result |
|---|---|
| Source Hit@5 (category level) | 100% |
| In-domain answer rate | **100%** |
| Answers with citations | **100%** |
| Out-of-scope refusal accuracy | 100% |
| Median retrieval latency | 0.02 s |
| Median generation latency | 0.54 s |

Treat these numbers as a smoke test. With 11 in-domain questions, one question moves a rate by about 9 points. Hit@5 also only checks that a chunk from the *expected source type* came back, not that it contained the exact answer sentence. A proper evidence-level evaluation set is first on the roadmap.

### The bug the evaluation caught

The first version of Cirrus refused 5 of the 6 AWS questions it was asked, even though retrieval had found a chunk from the right source for every one of them.

I no longer have that version's answer code, so this is a diagnosis from the evidence rather than a replay. gpt-oss writes citations as `【1†L3-L5】`, with full-width brackets and line ranges, and the only question that got answered was the one where the model happened to cite with a plain `[1]`. A citation check that only knew `[1]` would explain the pattern exactly. Cirrus now rewrites every citation style to `[n]` before doing anything with it, and all 6 of those original questions get cited answers.

### Other problems I found along the way

The [notebook](cirrus_rag_pipeline.ipynb) covers each of these in its last section, *What this notebook taught me*. The short version:

- The top-ranked chunk for "What is Amazon S3?" began with `User GuideFeatures of Amazon S3How Amazon S3 works…`. AWS docs publish a markdown version of every page, so the S3 guide is now loaded from that and split on its real headings.
- The "949-word" Netflix case study turned out to have about 100 words of real content; the rest was site navigation. Only the article body is extracted now.
- The table of contents was in the index. Its ten front-matter pages list nearly every service name, so they matched almost every query. They're dropped, together with the document-history pages.
- Citations pointed at the wrong page: the PDF's physical page 11 is printed page 1. Citations now use the printed number and deep-link with `#page=`.
- Tiny 14-token lead-in lines like "You can work with S3 in these ways:" won similarity search. Sections under 40 tokens are now merged into the next one.

Fixing these cut the index from 756 chunks to 438. Every one of the 438 holds real content.

## Quickstart

```bash
git clone https://github.com/avneetxsingh/cirrus-aws-rag-copilot.git
cd cirrus-aws-rag-copilot

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env               # Windows: copy .env.example .env
                                   # then paste your free Groq key from console.groq.com/keys
streamlit run app.py
```

On Linux without a GPU, install the CPU build of PyTorch first to skip a multi-GB CUDA download: `pip install torch --index-url https://download.pytorch.org/whl/cpu`.

The vector index is committed, so the app works right after install. The embedding model (~90 MB) downloads on first run.

To rebuild the index from the original sources (it downloads the PDF and re-fetches the web pages):

```bash
python build_index.py
```

To re-run the evaluation:

```bash
python evaluate.py
```

## Project structure

```
├── app.py                      Streamlit app: chat, knowledge base and evaluation pages
├── cirrus_retrieval.py         similarity search, threshold, MMR (shared by everything)
├── cirrus_rag.py               prompt, streaming generation, citation handling, refusals
├── build_index.py              ingest → clean → chunk → embed → ChromaDB, with asserts
├── evaluate.py                 end-to-end evaluation → evaluation/*.csv
├── cirrus_rag_pipeline.ipynb   step-by-step walkthrough of the pipeline and its lessons
├── chroma_db/                  persisted vector index (438 chunks)
├── data/transcripts/           saved YouTube captions with timestamps
├── evaluation/                 evaluation results
├── assets/                     logo and screenshots
└── .streamlit/config.toml      theme
```

## Limitations and what I'd do next

- The corpus is small. Four sources is enough to exercise every format, but not enough to stress retrieval. Next: more case studies, more docs pages and a longer video.
- The evaluation only checks source categories. Next: 50+ questions labelled with the exact evidence sentence, so chunking and model choices can be compared fairly no matter where the chunk boundaries fall.
- MiniLM is the weakest part of the stack. `BAAI/bge-small-en-v1.5` has the same 384 dimensions, a 512-token limit and stronger retrieval scores. With the evaluation set in place, swapping it in is a one-line experiment.
- Retrieval is dense only. AWS questions are full of exact names (`S3 Glacier Instant Retrieval`), which keyword search handles better than embeddings. Hybrid BM25 + dense retrieval and a cross-encoder reranker are the next retrieval upgrades.
- Follow-up questions are weak. The model sees the conversation, but retrieval only uses the latest message, so "tell me more about that" can retrieve poorly. Query rewriting would fix that.

## Credits

Source content belongs to Amazon Web Services and is used here for educational purposes: the [AWS Overview whitepaper](https://docs.aws.amazon.com/whitepapers/latest/aws-overview/introduction.html), the [Amazon S3 User Guide](https://docs.aws.amazon.com/AmazonS3/latest/userguide/Welcome.html), the [Netflix case study](https://aws.amazon.com/solutions/case-studies/netflix-case-study/) and the [Introduction to Amazon S3 video](https://www.youtube.com/watch?v=ecv-19sYL3w). This project isn't affiliated with or endorsed by AWS.

Code released under the [MIT License](LICENSE).
