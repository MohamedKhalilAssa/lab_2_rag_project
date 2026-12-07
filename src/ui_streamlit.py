"""Streamlit interface for the local RAG API."""
import requests
import streamlit as st

API = "http://127.0.0.1:8000"
st.set_page_config(page_title="RAG Lab", layout="wide")
st.title("Ask a PDF")
st.caption("Index one PDF, ask a question, and inspect the passages behind the answer.")


def request(method, route, **kwargs):
    try:
        response = requests.request(method, API + route, timeout=(5, 900), **kwargs)
        response.raise_for_status()
        return response.json()
    except requests.RequestException as exc:
        detail = exc.response.text if exc.response is not None else str(exc)
        st.error(f"The API request failed: {detail}")
        return None


status = request("GET", "/status")
if status:
    st.info(f'Active PDF: {status["filename"] or "none"} · {status["passages"]} passages')
file = st.file_uploader("Choose a local PDF", type="pdf")
if st.button("Index PDF", disabled=file is None):
    with st.spinner("Extracting passages and creating embeddings…"):
        result = request("POST", "/index", files={"file": (file.name, file.getvalue(), "application/pdf")})
    if result:
        st.success(f'Indexed {result["filename"]}: {result["passages"]} passages.')

question = st.text_input("Question")
k = st.slider("Passages", min_value=1, max_value=10, value=4)
mode = st.radio("Output", ["Passages only", "Answer with sources"], horizontal=True)
if st.button("Run", disabled=not question.strip()):
    route = "/retrieve" if mode == "Passages only" else "/ask"
    with st.spinner("Searching…" if route == "/retrieve" else "Searching and generating an answer…"):
        result = request("POST", route, json={"question": question, "k": k, "mode": "dense"})
    if result:
        if "answer" in result:
            st.subheader("Answer")
            st.write(result["answer"])
        st.subheader("Evidence")
        for passage in result["passages"]:
            st.markdown(f'**[{passage["id"]}] {passage["filename"]} · page {passage["page"]}**')
            st.write(passage["excerpt"])
