import os
import streamlit as st
import chromadb
from openai import OpenAI
from sentence_transformers import SentenceTransformer

COLLECTION_NAME = "security_reports"
EMBED_MODEL = "all-MiniLM-L6-v2"
OPENAI_MODEL = "gpt-4o"

SYSTEM_PAYLOAD_ONLY = """You are a security research assistant.
You have access to a database of vulnerability reports.
Reply with ONLY the raw payload(s) found in the context, formatted as code blocks.
No explanation, no intro text, no commentary. Just the payload(s).
If multiple payloads are found, list them one per code block with the source report ID as a comment."""

SYSTEM_EXPLAIN = """You are a security research assistant.
You have access to a database of vulnerability reports.
When asked about vulnerabilities, payloads, techniques, or bypasses, answer based on the provided report excerpts.
Be specific and include actual payloads when they appear in the context.
Always cite which program/report the technique came from."""

st.set_page_config(page_title="Security RAG", page_icon="🔍", layout="wide")
st.title("🔍 Security Reports RAG")
st.caption("Query vulnerability reports powered by GPT-4o")


@st.cache_resource
def load_resources():
    model = SentenceTransformer(EMBED_MODEL)
    client_db = chromadb.PersistentClient(path="chroma_db")
    collection = client_db.get_collection(COLLECTION_NAME)
    return model, collection


def retrieve(collection, model, question: str, top_k: int):
    embedding = model.encode([question])[0].tolist()
    results = collection.query(
        query_embeddings=[embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    chunks = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        chunks.append({"text": doc, "meta": meta, "distance": dist})
    return chunks


def build_context(chunks):
    parts = []
    for i, chunk in enumerate(chunks, 1):
        m = chunk["meta"]
        header = (
            f"[{i}] Report: {m['title']}\n"
            f"    Program: {m['program']}  |  Severity: {m['severity']}  |  Bounty: ${m['bounty']}\n"
            f"    URL: {m['url']}\n"
        )
        parts.append(header + chunk["text"])
    return "\n\n---\n\n".join(parts)


def ask(client: OpenAI, question: str, context: str, explain: bool):
    system = SYSTEM_EXPLAIN if explain else SYSTEM_PAYLOAD_ONLY
    user_message = f"""Here are relevant excerpts from vulnerability reports:

{context}

---

Question: {question}"""
    stream = client.chat.completions.create(
        model=OPENAI_MODEL,
        max_tokens=1024,
        stream=True,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user_message},
        ],
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta


# Sidebar
with st.sidebar:
    st.header("Settings")
    api_key = st.text_input("OpenAI API Key", type="password",
                            value=os.environ.get("OPENAI_API_KEY", ""))
    top_k = st.slider("Sources to retrieve", 3, 10, 5)
    explain_mode = st.toggle("Explain mode", value=False)
    show_sources = st.toggle("Show sources", value=True)
    st.divider()
    st.markdown("**Quick queries:**")
    quick = [
        "reflected injection bypass technique",
        "stored payload via file upload",
        "DOM-based injection via postMessage",
        "blind payload with external callback",
        "CSP bypass stored vulnerability",
        "injection in OAuth login flow",
        "accesskey onclick filter bypass",
        "iframe stored payload",
    ]
    for q in quick:
        if st.button(q, use_container_width=True):
            st.session_state.query = q

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander(f"📄 {len(msg['sources'])} sources"):
                for s in msg["sources"]:
                    st.markdown(
                        f"**[{s['title']}]({s['url']})**  \n"
                        f"`{s['program']}` · {s['severity']} · ⬆ {s['upvotes']} · 💰 ${s['bounty']}  \n"
                        f"*similarity: {1 - s['distance']:.2f}*"
                    )

# Input
query = st.session_state.pop("query", None)
user_input = st.chat_input("Ask about payloads, techniques, bypasses...") or query

if user_input:
    if not api_key:
        st.error("Set your OpenAI API key in the sidebar.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    model, collection = load_resources()
    openai_client = OpenAI(api_key=api_key)

    with st.spinner("Searching reports..."):
        chunks = retrieve(collection, model, user_input, top_k)
        context = build_context(chunks)

    sources = [
        {
            "title": c["meta"]["title"],
            "url": c["meta"]["url"],
            "program": c["meta"]["program"],
            "severity": c["meta"]["severity"],
            "upvotes": c["meta"]["upvotes"],
            "bounty": c["meta"]["bounty"],
            "distance": c["distance"],
        }
        for c in chunks
    ]

    with st.chat_message("assistant"):
        if show_sources:
            with st.expander(f"📄 {len(sources)} sources retrieved"):
                for s in sources:
                    st.markdown(
                        f"**[{s['title']}]({s['url']})**  \n"
                        f"`{s['program']}` · {s['severity']} · ⬆ {s['upvotes']} · 💰 ${s['bounty']}  \n"
                        f"*similarity: {1 - s['distance']:.2f}*"
                    )
        answer = st.write_stream(ask(openai_client, user_input, context, explain_mode))

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources if show_sources else [],
    })
