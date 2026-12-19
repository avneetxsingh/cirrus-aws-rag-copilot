"""Cirrus — ask the cloud, get cited answers.

A Streamlit front end for the Cirrus RAG pipeline:

    streamlit run app.py
"""

import html
import re
import time
import uuid
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from cirrus_rag import MODELS, cited_indices, is_refusal, normalize_citations, source_label, source_link, stream_answer
from cirrus_retrieval import PROJECT_DIR, get_embeddings, load_vector_collection, retrieve

st.set_page_config(page_title="Cirrus · AWS knowledge copilot", page_icon="☁️", layout="wide")

LOGO_SVG = (PROJECT_DIR / "assets" / "cirrus-logo.svg").read_text(encoding="utf-8")

CATEGORIES = {
    "whitepaper": ("Whitepaper", "#8AB4FF"),
    "documentation": ("S3 docs", "#5EEAD4"),
    "case_study": ("Case study", "#F0ABFC"),
    "tutorial": ("Video", "#FBBF24"),
}

SUGGESTIONS = [
    (":material/database:", "S3 storage classes", "What are the different Amazon S3 storage classes and when should I use each?"),
    (":material/bolt:", "Serverless", "What is AWS Lambda used for?"),
    (":material/movie:", "Netflix on AWS", "How does Netflix use AWS infrastructure?"),
    (":material/block:", "Try to trip it up", "Who won the FIFA World Cup in 2022?"),
]


# ---------------------------------------------------------------- styling

def inject_css():
    st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

html, body, p, li, td, th, label, input, textarea, .stMarkdown { font-family: 'Inter', sans-serif; }
/* Keep Streamlit's icon font intact: icons are ligature text that needs Material Symbols */
[data-testid="stIconMaterial"], span[class*="material-symbols"] { font-family: 'Material Symbols Rounded' !important; }

/* Night sky with slow-drifting cirrus streaks */
.stApp {
  background:
    radial-gradient(1200px 600px at 85% -10%, rgba(180,156,255,.16), transparent 60%),
    radial-gradient(900px 500px at -10% 10%, rgba(138,180,255,.14), transparent 60%),
    linear-gradient(180deg, #070A14 0%, #0A0F1F 100%);
}
.stApp::before, .stApp::after {
  content: ""; position: fixed; pointer-events: none; z-index: 0;
  width: 70vw; height: 14vh; border-radius: 50%;
  background: linear-gradient(90deg, transparent, rgba(160,180,255,.10), rgba(240,171,252,.07), transparent);
  filter: blur(28px); transform: rotate(-8deg);
  animation: drift 38s ease-in-out infinite alternate;
}
.stApp::before { top: 12vh; left: -10vw; }
.stApp::after  { top: 62vh; left: 30vw; animation-duration: 52s; opacity: .7; }
@keyframes drift { from { transform: translateX(-6vw) rotate(-8deg); } to { transform: translateX(10vw) rotate(-5deg); } }

header[data-testid="stHeader"] { background: rgba(7,10,20,.72); backdrop-filter: blur(14px); border-bottom: 1px solid rgba(138,180,255,.06); }
section[data-testid="stSidebar"] div[data-testid="stButton"] button[kind="tertiary"], section[data-testid="stSidebar"] .st-key-recent button { justify-content:flex-start; text-align:left; }
.block-container { padding-top: 3.2rem; max-width: 980px; }

/* Sidebar */
section[data-testid="stSidebar"] { background: rgba(10,14,28,.92); border-right: 1px solid rgba(138,180,255,.10); }
.brand { display:flex; align-items:center; gap:.7rem; margin:.2rem 0 1.1rem; }
.brand svg { width:38px; height:38px; }
.brand-name { font-family:'Instrument Serif', serif; font-size:1.9rem; line-height:1;
  background: linear-gradient(90deg,#8AB4FF,#B49CFF,#F0ABFC); -webkit-background-clip:text; color:transparent; }
.brand-tag { font-size:.72rem; color:#8B93AD; letter-spacing:.04em; }
.side-label { font-size:.7rem; text-transform:uppercase; letter-spacing:.12em; color:#6B7390; margin:1rem 0 .35rem; }
.kb-mini { font-family:'JetBrains Mono', monospace; font-size:.74rem; color:#8B93AD; line-height:1.7; }

/* Hero */
.hero { text-align:center; margin: 6vh 0 2.2rem; position:relative; z-index:1; }
.hero h1 { font-family:'Instrument Serif', serif; font-weight:400; font-size: clamp(3rem, 7vw, 5.2rem); line-height:1; margin:0;
  background: linear-gradient(100deg,#E6EAF5 10%,#8AB4FF 45%,#B49CFF 70%,#F0ABFC 95%);
  -webkit-background-clip:text; color:transparent; }
.hero h1 em { font-style:italic; }
.hero p { color:#9AA3BF; font-size:1.05rem; margin-top:1rem; }
.hero .chips { display:flex; gap:.5rem; justify-content:center; flex-wrap:wrap; margin-top:1.1rem; }
.chip { font-size:.75rem; padding:.28rem .7rem; border-radius:999px; border:1px solid rgba(255,255,255,.08); background:rgba(255,255,255,.03); color:#B8C0DA; }
.chip b { color:#E6EAF5; font-weight:600; }

/* Suggestion cards */
.st-key-suggestions div[data-testid="stButton"] button {
  width:100%; min-height:86px; justify-content:flex-start; text-align:left; white-space:normal;
  background: rgba(255,255,255,.025); border:1px solid rgba(138,180,255,.14); border-radius:16px; color:#C9D0E6;
  transition: all .2s ease; }
.st-key-suggestions div[data-testid="stButton"] button:hover {
  border-color: rgba(180,156,255,.55); background: rgba(138,180,255,.07); transform: translateY(-2px); color:#fff; }

/* Chat messages */
[data-testid="stChatMessage"] { background: transparent; padding: .4rem 0; position:relative; z-index:1; }
/* User turns: no avatar, right-aligned gradient bubble */
[data-testid="stChatMessageAvatarUser"] { display:none; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stMarkdownContainer"] {
  width: fit-content; max-width: 78%; margin-left: auto;
  background: linear-gradient(135deg, rgba(138,180,255,.18), rgba(180,156,255,.14));
  border:1px solid rgba(138,180,255,.25); border-radius: 18px 18px 4px 18px; padding:.65rem 1rem; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stMarkdownContainer"] p { margin:0; }

/* Citation pills */
a.cite { display:inline-flex; align-items:center; justify-content:center; min-width:1.25rem; height:1.25rem; padding:0 .3rem;
  margin:0 .1rem; border-radius:6px; font: 600 .68rem 'JetBrains Mono', monospace; vertical-align: .15em;
  color:#0A0F1F !important; background: linear-gradient(135deg,#8AB4FF,#B49CFF); text-decoration:none !important; }
a.cite:hover { filter: brightness(1.15); }

/* Source cards */
.sources { display:grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap:.6rem; margin:.4rem 0 .2rem; }
.src { position:relative; display:block; padding:.75rem .85rem .7rem; border-radius:14px; text-decoration:none !important;
  background: rgba(255,255,255,.03); border:1px solid rgba(255,255,255,.07); transition: all .2s ease; }
.src:hover { border-color: rgba(180,156,255,.5); background: rgba(138,180,255,.06); transform: translateY(-2px); }
.src .top { display:flex; align-items:center; gap:.45rem; margin-bottom:.35rem; }
.src .num { font: 600 .68rem 'JetBrains Mono', monospace; color:#0A0F1F; background:linear-gradient(135deg,#8AB4FF,#B49CFF); border-radius:5px; padding:.05rem .35rem; }
.src .cat { font-size:.66rem; text-transform:uppercase; letter-spacing:.08em; font-weight:600; }
.src .label { color:#E6EAF5; font-size:.82rem; font-weight:500; line-height:1.3; margin-bottom:.35rem; }
.src .snip { color:#8B93AD; font-size:.74rem; line-height:1.4; display:-webkit-box; -webkit-line-clamp:3; -webkit-box-orient:vertical; overflow:hidden; }
.src .bar { height:3px; border-radius:3px; background:rgba(255,255,255,.06); margin-top:.55rem; overflow:hidden; }
.src .bar span { display:block; height:100%; border-radius:3px; background:linear-gradient(90deg,#5EEAD4,#8AB4FF,#B49CFF); }
.src .score { position:absolute; top:.7rem; right:.8rem; font: 500 .68rem 'JetBrains Mono', monospace; color:#8B93AD; }

.refusal { border:1px dashed rgba(251,191,36,.35); background: rgba(251,191,36,.05); border-radius:14px; padding:.8rem 1rem; color:#E9D8A6; }
.mono { font-family:'JetBrains Mono', monospace; }
.stat { padding: 1rem 1.1rem; border-radius:16px; background:rgba(255,255,255,.03); border:1px solid rgba(255,255,255,.07); }
.stat .v { font-family:'Instrument Serif', serif; font-size:2.4rem; line-height:1; color:#E6EAF5; }
.stat .k { font-size:.74rem; color:#8B93AD; text-transform:uppercase; letter-spacing:.08em; margin-top:.35rem; }
.stat .d { font-size:.74rem; color:#5EEAD4; margin-top:.25rem; }
.page-title { font-family:'Instrument Serif', serif; font-size:2.8rem; line-height:1.05; margin:.2rem 0 .3rem; }
.page-sub { color:#9AA3BF; margin-bottom:1.4rem; }
div[data-testid="stExpander"] details { border-radius:14px; border-color: rgba(255,255,255,.08); background: rgba(255,255,255,.015); }
[data-testid="stChatInput"] { border-radius: 18px; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- state

def init_state():
    if "chats" not in st.session_state:
        st.session_state.chats = {}
        new_chat()


def new_chat():
    chat_id = uuid.uuid4().hex[:8]
    st.session_state.chats[chat_id] = {"title": "New chat", "messages": []}
    st.session_state.current = chat_id


def current_chat():
    return st.session_state.chats[st.session_state.current]


@st.cache_resource(show_spinner="Waking up the knowledge base…")
def warm_up():
    """Load the embedding model and vector store once per server process."""
    get_embeddings()
    collection = load_vector_collection()
    records = collection.get(include=["metadatas"])["metadatas"]
    return pd.DataFrame(records)


# ---------------------------------------------------------------- rendering

def strip_vectors(results):
    """Drop embedding arrays before storing results in session state."""
    return [{k: v for k, v in r.items() if k != "embedding"} for r in results]


def render_answer_html(text, results):
    """Turn [n] markers into clickable pills that deep-link to the cited source."""
    # Model output is shown as HTML (for the pills), so neutralise any tags it contains
    text = normalize_citations(text).replace("<", "&lt;")

    def pill(match):
        n = int(match.group(1))
        if not 1 <= n <= len(results):
            return ""
        md = results[n - 1]["metadata"]
        return f'<a class="cite" href="{source_link(md)}" target="_blank" title="{html.escape(source_label(md))}">{n}</a>'

    return re.sub(r"\[(\d+)\]", pill, text)


def render_sources(results, cited):
    if not cited:
        return

    cards = []
    for n in cited:
        r = results[n - 1]
        md = r["metadata"]
        name, color = CATEGORIES.get(md["category"], (md["category"], "#8AB4FF"))
        snippet = html.escape(r["content"][:220])
        score = max(0.0, min(1.0, r["similarity"]))
        cards.append(f"""
<a class="src" href="{source_link(md)}" target="_blank">
  <div class="top"><span class="num">{n}</span><span class="cat" style="color:{color}">{name}</span></div>
  <span class="score">{r['similarity']:.2f}</span>
  <div class="label">{html.escape(source_label(md))}</div>
  <div class="snip">{snippet}</div>
  <div class="bar"><span style="width:{score * 100:.0f}%"></span></div>
</a>""")

    st.markdown(f'<div class="sources">{"".join(cards)}</div>', unsafe_allow_html=True)


def trace_chart(trace, settings, cited_ids):
    selected_ids = {r["chunk_id"] for r in trace["selected"]}
    filtered_ids = {r["chunk_id"] for r in trace["filtered"]}

    def status(r):
        if r["chunk_id"] in cited_ids:
            return "Cited in answer"
        if r["chunk_id"] in selected_ids:
            return "Sent to the LLM"
        if r["chunk_id"] in filtered_ids:
            return "Not selected by MMR"
        return "Below threshold"

    colors = {"Cited in answer": "#B49CFF", "Sent to the LLM": "#8AB4FF",
              "Not selected by MMR": "#3B4566", "Below threshold": "#232A40"}

    df = pd.DataFrame([{
        "rank": i + 1, "similarity": r["similarity"], "status": status(r),
        "label": source_label(r["metadata"]), "chunk": r["chunk_id"]
    } for i, r in enumerate(trace["candidates"])])

    fig = go.Figure()
    for name, color in colors.items():
        part = df[df.status == name]
        if part.empty:
            continue
        fig.add_bar(
            x=part["rank"], y=part["similarity"], name=name, marker_color=color, width=0.8,
            customdata=part[["label", "chunk"]],
            hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<br>similarity %{y:.3f}<extra></extra>"
        )

    if settings["threshold"] is not None:
        fig.add_hline(y=settings["threshold"], line_dash="dot", line_color="#FBBF24",
                      annotation_text=f"threshold {settings['threshold']:.2f}", annotation_font_color="#FBBF24")

    fig.update_layout(
        height=260, margin=dict(l=0, r=0, t=10, b=0), barmode="overlay",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#9AA3BF", size=11),
        xaxis=dict(title="candidate rank", dtick=1, gridcolor="rgba(255,255,255,.04)"),
        yaxis=dict(title="cosine similarity", range=[0, 1], gridcolor="rgba(255,255,255,.06)"),
        legend=dict(orientation="h", y=1.15, x=0, font=dict(size=10))
    )
    return fig


def render_trace(msg, key):
    trace, timings, settings = msg["trace"], msg["timings"], msg["settings"]
    cited_ids = {msg["results"][n - 1]["chunk_id"] for n in msg["cited"]}

    with st.expander("How Cirrus found this", icon=":material/troubleshoot:"):
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Candidates", len(trace["candidates"]))
        c2.metric("Above threshold", len(trace["filtered"]))
        c3.metric("Sent to LLM", len(trace["selected"]))
        c4.metric("Retrieval", f"{timings['retrieval'] * 1000:.0f} ms", help="Local embedding + vector search")
        c5.metric("Generation", f"{timings['generation']:.1f} s", help="Groq LLM, streamed")
        st.plotly_chart(trace_chart(trace, settings, cited_ids), width="stretch", key=f"trace-{key}",
                        config={"displayModeBar": False})
        st.caption(
            f"Query embedded locally with MiniLM → top {len(trace['candidates'])} chunks by cosine similarity → "
            f"threshold filter → MMR (λ = {settings['lambda_mult']}) picks {settings['k']} relevant but non-redundant "
            f"passages → {settings['model_name']} answers from those passages only."
        )


def render_assistant(msg, key):
    if is_refusal(msg["content"]):
        st.markdown(f'<div class="refusal">☁️ {html.escape(msg["content"])}</div>', unsafe_allow_html=True)
    else:
        st.markdown(render_answer_html(msg["content"], msg["results"]), unsafe_allow_html=True)
        render_sources(msg["results"], msg["cited"])

        if not msg["cited"]:
            st.caption(":material/warning: This answer has no citations, so check it against the sources below.")

    if msg.get("trace"):
        render_trace(msg, key)


# ---------------------------------------------------------------- sidebar

def sidebar(kb):
    with st.sidebar:
        st.markdown(f"""
<div class="brand">{LOGO_SVG}<div><div class="brand-name">Cirrus</div>
<div class="brand-tag">ask the cloud · get cited answers</div></div></div>""", unsafe_allow_html=True)

        if st.button("New chat", icon=":material/edit_square:", width="stretch", type="primary"):
            new_chat()
            st.rerun()

        chats = [(cid, c) for cid, c in st.session_state.chats.items() if c["messages"]]
        if chats:
            st.markdown('<div class="side-label">Recent</div>', unsafe_allow_html=True)
            recent = st.container(key="recent")
            for cid, chat in reversed(chats):
                active = cid == st.session_state.current
                if recent.button(chat["title"], key=f"chat-{cid}", width="stretch",
                             type="tertiary" if not active else "secondary", icon=":material/chat_bubble:"):
                    st.session_state.current = cid
                    st.rerun()

        st.markdown('<div class="side-label">Retrieval</div>', unsafe_allow_html=True)
        with st.expander("Settings", icon=":material/tune:"):
            model_name = st.selectbox("Model", list(MODELS))
            k = st.slider("Passages sent to the LLM (k)", 3, 8, 5)
            use_mmr = st.toggle("Diversify with MMR", value=True,
                                help="Maximal Marginal Relevance trades a little relevance for less redundancy.")
            lambda_mult = st.slider("MMR λ (relevance ↔ diversity)", 0.3, 1.0, 0.7, 0.05, disabled=not use_mmr)
            threshold = st.slider("Minimum similarity", 0.20, 0.70, 0.40, 0.05,
                                  help="Chunks below this are treated as irrelevant. If none pass, Cirrus declines to answer.")
            picked = st.pills("Sources", list(CATEGORIES), default=list(CATEGORIES), selection_mode="multi",
                              format_func=lambda c: CATEGORIES[c][0])

        counts = kb["category"].value_counts()
        st.markdown('<div class="side-label">Knowledge base</div>', unsafe_allow_html=True)
        st.markdown("<div class='kb-mini'>" + "<br>".join(
            f"<span style='color:{CATEGORIES[c][1]}'>●</span> {CATEGORIES[c][0]:<11} {counts.get(c, 0):>4} chunks"
            for c in CATEGORIES
        ) + f"<br>── {len(kb)} chunks · MiniLM-L6 · Chroma</div>", unsafe_allow_html=True)

    return {
        "model_name": model_name, "model": MODELS[model_name], "k": k,
        "search_type": "mmr" if use_mmr else "similarity", "lambda_mult": lambda_mult,
        "threshold": threshold,
        "where": None if not picked or len(picked) == len(CATEGORIES) else {"category": {"$in": list(picked)}}
    }


# ---------------------------------------------------------------- pages

def hero(kb):
    st.markdown(f"""
<div class="hero">
  <h1>Ask the <em>cloud.</em></h1>
  <p>Cirrus answers AWS questions from a curated knowledge base, and shows its sources for every claim.</p>
  <div class="chips">
    <span class="chip"><b>{kb['doc_id'].nunique()}</b> documents</span>
    <span class="chip"><b>{len(kb)}</b> indexed passages</span>
    <span class="chip"><b>4</b> source types: PDF · docs · case study · video</span>
  </div>
</div>""", unsafe_allow_html=True)

    with st.container(key="suggestions"):
        cols = st.columns(2)
        for i, (icon, title, question) in enumerate(SUGGESTIONS):
            if cols[i % 2].button(f"**{title}**  \n{question}", key=f"suggest-{i}", icon=icon, width="stretch"):
                st.session_state.pending = question
                st.rerun()


def answer_question(question, settings):
    chat = current_chat()
    history = [{"role": m["role"], "content": m["content"]} for m in chat["messages"]]
    chat["messages"].append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant", avatar=":material/cloud:"):
        with st.status("Searching the knowledge base…", expanded=False) as status:
            started = time.perf_counter()
            trace = retrieve(question, k=settings["k"], fetch_k=20, search_type=settings["search_type"],
                             threshold=settings["threshold"], where=settings["where"],
                             lambda_mult=settings["lambda_mult"])
            retrieval_seconds = time.perf_counter() - started
            status.update(label=f"Found {len(trace['selected'])} relevant passages in {retrieval_seconds * 1000:.0f} ms",
                          state="complete")

        results = strip_vectors(trace["selected"])
        placeholder = st.empty()
        text, started = "", time.perf_counter()

        try:
            for token in stream_answer(question, trace["selected"], history, settings["model"]):
                text += token
                placeholder.markdown(render_answer_html(text, results) + " ▍", unsafe_allow_html=True)
        except RuntimeError as error:
            text = ""
            placeholder.error(f"{error}", icon=":material/key:")
        except Exception as error:  # network / rate-limit errors from the API
            text = ""
            placeholder.error(f"The language model request failed: {error}", icon=":material/cloud_off:")

        placeholder.empty()

    if not text:
        chat["messages"].pop()
        return

    message = {
        "role": "assistant",
        "content": normalize_citations(text),
        "results": results,
        "cited": [n for n in cited_indices(text) if 1 <= n <= len(results)],
        "trace": {stage: strip_vectors(items) for stage, items in trace.items()},
        "timings": {"retrieval": retrieval_seconds, "generation": time.perf_counter() - started},
        "settings": settings,
    }
    chat["messages"].append(message)

    if chat["title"] == "New chat":
        chat["title"] = question[:38] + ("…" if len(question) > 38 else "")

    st.rerun()


def chat_page():
    kb = warm_up()
    settings = sidebar(kb)
    chat = current_chat()

    if not chat["messages"]:
        hero(kb)

    for i, msg in enumerate(chat["messages"]):
        if msg["role"] == "user":
            with st.chat_message("user"):
                st.markdown(msg["content"])
        else:
            with st.chat_message("assistant", avatar=":material/cloud:"):
                render_assistant(msg, f"{st.session_state.current}-{i}")
                st.feedback("thumbs", key=f"fb-{st.session_state.current}-{i}")

    prompt = st.chat_input("Ask about AWS services, Amazon S3, Netflix on AWS…")
    prompt = prompt or st.session_state.pop("pending", None)

    if prompt:
        answer_question(prompt, settings)


def stat(col, value, key, delta=""):
    col.markdown(f'<div class="stat"><div class="v">{value}</div><div class="k">{key}</div>'
                 f'{f"<div class=d>{delta}</div>" if delta else ""}</div>', unsafe_allow_html=True)


def knowledge_page():
    kb = warm_up()
    sidebar(kb)

    st.markdown('<div class="page-title">The knowledge base</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Four sources and three formats, cleaned, chunked to fit the embedding model, '
                'and stored with the metadata needed to cite a page, a section or a timestamp.</div>',
                unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    stat(c1, kb["doc_id"].nunique(), "documents")
    stat(c2, len(kb), "chunks")
    stat(c3, f"{kb['chunk_tokens'].mean():.0f}", "avg tokens / chunk")
    stat(c4, "384", "embedding dims")

    st.write("")
    left, right = st.columns([1, 1.4])

    counts = kb["category"].value_counts()
    donut = go.Figure(go.Pie(
        labels=[CATEGORIES[c][0] for c in counts.index], values=counts.values, hole=.62,
        marker=dict(colors=[CATEGORIES[c][1] for c in counts.index], line=dict(color="#070A14", width=3)),
        textinfo="none", hovertemplate="%{label}: %{value} chunks<extra></extra>"
    ))
    donut.update_layout(height=300, margin=dict(l=0, r=0, t=30, b=0), paper_bgcolor="rgba(0,0,0,0)",
                        font=dict(color="#9AA3BF"), title=dict(text="Chunks by source", font=dict(size=13)),
                        legend=dict(orientation="h", y=-0.05))
    left.plotly_chart(donut, width="stretch", config={"displayModeBar": False})

    hist = go.Figure()
    for category, (name, color) in CATEGORIES.items():
        part = kb[kb["category"] == category]
        hist.add_histogram(x=part["chunk_tokens"], name=name, marker_color=color, nbinsx=25, opacity=.85)
    hist.add_vline(x=200, line_dash="dot", line_color="#FBBF24", annotation_text="chunk budget 200",
                   annotation_font_color="#FBBF24")
    hist.update_layout(height=300, barmode="stack", margin=dict(l=0, r=0, t=30, b=0),
                       paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#9AA3BF"),
                       title=dict(text="Chunk size distribution (MiniLM tokens)", font=dict(size=13)),
                       xaxis=dict(gridcolor="rgba(255,255,255,.04)"), yaxis=dict(gridcolor="rgba(255,255,255,.06)"),
                       legend=dict(orientation="h", y=-0.2))
    right.plotly_chart(hist, width="stretch", config={"displayModeBar": False})

    st.markdown("#### Sources")
    sources = (kb.groupby(["title", "category", "source"])
                 .agg(chunks=("chunk_id", "count"), avg_tokens=("chunk_tokens", "mean")).reset_index())
    sources["category"] = sources["category"].map(lambda c: CATEGORIES[c][0])
    st.dataframe(
        sources[["title", "category", "chunks", "avg_tokens", "source"]], hide_index=True, width="stretch",
        column_config={
            "title": "Source", "category": "Type", "chunks": "Chunks",
            "avg_tokens": st.column_config.NumberColumn("Avg tokens", format="%.0f"),
            "source": st.column_config.LinkColumn("Link", display_text="open ↗"),
        }
    )

    st.markdown("#### Pipeline")
    st.markdown("""
| Stage | What happens | Why |
|---|---|---|
| **Ingest** | PyPDF for the whitepaper, the S3 guide's markdown twin, the case study's article body, timestamped captions | Each format keeps what it needs to be cited: page, section, timestamp |
| **Clean** | Unicode normalisation, removal of headers, footers, TOC and navigation | Boilerplate in a chunk means noise in every vector |
| **Chunk** | Recursive split, 200-token budget, 30 overlap, measured with the embedding model's own tokenizer | MiniLM truncates at 256 tokens, so nothing gets silently cut |
| **Embed** | `all-MiniLM-L6-v2`, run locally on CPU, normalized, embedded together with a "title · section" header | Short chunks keep their subject; no paid embedding API |
| **Store** | ChromaDB, persistent, deterministic chunk IDs, rebuilt from scratch on every run | Reproducible, no stale chunks |
| **Retrieve** | Cosine top-20 → similarity threshold → MMR down to *k* | Relevant **and** non-redundant context; no context means a refusal |
| **Generate** | GPT-OSS 120B on Groq, grounded prompt, numbered passages, citation normalisation | Every claim traceable to a passage |
""")


def evaluation_page():
    kb = warm_up()
    sidebar(kb)

    eval_dir = PROJECT_DIR / "evaluation"
    st.markdown('<div class="page-title">Does it actually work?</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">An end-to-end smoke test of retrieval, answering, citation and refusal. '
                'Run it yourself with <code>python evaluate.py</code>.</div>', unsafe_allow_html=True)

    if not (eval_dir / "evaluation_results.csv").exists():
        st.info("No evaluation results yet. Run `python evaluate.py`.")
        return

    results = pd.read_csv(eval_dir / "evaluation_results.csv")
    in_domain = results[results.in_domain]
    out_domain = results[~results.in_domain]
    answered = in_domain[in_domain.answered]

    c1, c2, c3, c4 = st.columns(4)
    stat(c1, f"{in_domain.answered.mean():.0%}", "in-domain answer rate", "first version: 1 of 6 answered")
    stat(c2, f"{answered.has_citations.mean():.0%}" if len(answered) else "–", "answers with citations")
    stat(c3, f"{(~out_domain.answered).mean():.0%}", "out-of-scope refused")
    stat(c4, f"{in_domain.hit_at_5.astype(bool).mean():.0%}", "source hit@5")

    st.write("")
    with st.container(border=True):
        st.markdown("""
**The bug this caught.** The first version refused 5 of the 6 AWS questions it was asked, even though retrieval
had found the right source every time. The original answer code didn't survive, but the evidence points one way:
gpt-oss cites passages as **【1】**, with full-width brackets, and the only answer that got through cited with a plain
**[1]**. Cirrus now rewrites every citation style to `[n]` and answers all 6 of those questions.
""")

    st.markdown("#### Per question")
    view = results.assign(
        verdict=results.apply(
            lambda r: ("✅ answered" if r.answered else "❌ refused") if r.in_domain
            else ("✅ refused" if not r.answered else "❌ answered"), axis=1),
        scope=results.in_domain.map({True: "AWS", False: "out of scope"})
    )
    st.dataframe(
        view[["question", "scope", "verdict", "cited_sources", "retrieval_seconds", "generation_seconds", "answer"]],
        hide_index=True, width="stretch",
        column_config={
            "question": st.column_config.TextColumn("Question", width="medium"),
            "cited_sources": "Citations",
            "retrieval_seconds": st.column_config.NumberColumn("Retrieval (s)", format="%.2f"),
            "generation_seconds": st.column_config.NumberColumn("Generation (s)", format="%.2f"),
            "answer": st.column_config.TextColumn("Answer", width="large"),
        }
    )

    st.caption(
        f"{len(in_domain)} in-domain and {len(out_domain)} out-of-scope questions. This is a smoke test, not a "
        "benchmark: with this few questions one question moves a rate by 7–9 points. Hit@5 is category-level: a hit "
        "means a chunk from the expected source type was retrieved, not that the exact evidence sentence was."
    )


# ---------------------------------------------------------------- main

inject_css()
init_state()

navigation = st.navigation([
    st.Page(chat_page, title="Chat", icon=":material/forum:", default=True),
    st.Page(knowledge_page, title="Knowledge base", icon=":material/library_books:", url_path="knowledge"),
    st.Page(evaluation_page, title="Evaluation", icon=":material/insights:", url_path="evaluation"),
], position="top")
navigation.run()
