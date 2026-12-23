import json
import os

import httpx
import streamlit as st

st.set_page_config(page_title="Private RAG")

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")


def stream_answer(question: str, sources: list):
    try:
        with httpx.stream("POST", f"{API_URL}/ask", json={"question": question}, timeout=120) as response:
            response.raise_for_status()
            event = None
            for line in response.iter_lines():
                if line.startswith("event: "):
                    event = line.removeprefix("event: ")
                elif line.startswith("data: "):
                    data = json.loads(line.removeprefix("data: "))
                    if event == "token":
                        yield data
                    elif event == "sources":
                        sources.extend(data)
                    elif event == "error":
                        yield f"\n\n**Error:** {data['message']}"
    except httpx.HTTPStatusError as error:
        yield f"**Error:** the API returned {error.response.status_code}."
    except httpx.HTTPError:
        yield "**Error:** could not reach the API. Is it running?"


def show_sources(sources: list):
    if not sources:
        return
    with st.expander("Sources"):
        for source in sources:
            similarity = source.get("similarity")
            score = f" ({similarity})" if similarity is not None else ""
            st.markdown(f"[{source['id']}] `{source['source']}` {source.get('heading', '')}{score}")


st.title("Private RAG")
st.caption("Ask questions about the FastAPI documentation. Answers cite their sources.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        show_sources(message.get("sources", []))

question = st.chat_input("Ask about the FastAPI docs")
if question:
    with st.chat_message("user"):
        st.markdown(question)
    st.session_state.messages.append({"role": "user", "content": question})

    sources = []
    with st.chat_message("assistant"):
        answer = st.write_stream(stream_answer(question, sources))
        show_sources(sources)
    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
