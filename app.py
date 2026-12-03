
import streamlit as st
import requests

API_URL = "https://ai-notes-search-engine.onrender.com"

st.set_page_config(
    page_title="AI Notes Search Engine",
    page_icon="📚",
    layout="wide"
)

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "pdf_processed" not in st.session_state:
    st.session_state.pdf_processed = False


st.markdown("""
<style>
.stApp {
    background-color: #000000;
    color: #ffffff;
}
.main .block-container {
    background-color: #000000;
    padding-top: 2rem;
}
.stApp, .stApp p, .stApp label, .stApp span,
.stApp li, .stMarkdown, .stMarkdown p,
.stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {
    color: #ffffff;
}
.main-title {
    font-size: 36px;
    font-weight: 700;
    color: #ffffff;
}
.subtitle {
    color: #cccccc;
    font-size: 16px;
}
[data-testid="stSidebar"] {
    background-color: #111111;
}
[data-testid="stSidebar"] * {
    color: #ffffff;
}
div.stButton > button {
    background-color: #315efb;
    color: #ffffff;
    border: none;
    border-radius: 8px;
    padding: 10px 20px;
    font-weight: 600;
}
div.stButton > button:hover {
    background-color: #2448c7;
    color: #ffffff;
}
.stTextInput input, .stChatInput textarea,
.stFileUploader section {
    background-color: #222222;
    color: #ffffff;
    border: 1px solid #555555;
    border-radius: 8px;
}
[data-testid="stChatMessage"] {
    background-color: #171717;
    border: 1px solid #333333;
    border-radius: 12px;
    padding: 15px;
}
hr {
    border-color: #444444;
}
[data-testid="stAlert"] {
    background-color: #202020;
    color: #ffffff;
}
</style>
""", unsafe_allow_html=True)


with st.sidebar:

    st.title("📚 AI Notes")
    st.caption("Your Personal PDF Assistant")
    st.divider()

    st.subheader("📄 Upload Notes")

    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True
    )

    if st.button("Process PDFs", use_container_width=True):

        if not uploaded_files:
            st.warning("Please upload PDF files first.")

        else:
            files = [
                (
                    "files",
                    (
                        file.name,
                        file.getvalue(),
                        "application/pdf"
                    )
                )
                for file in uploaded_files
            ]

            try:
                with st.spinner("Processing your PDFs..."):

                    response = requests.post(
                        f"{API_URL}/upload",
                        files=files,
                        timeout=300
                    )

                    response.raise_for_status()
                    data = response.json()

                st.session_state.pdf_processed = True
                st.session_state.chat_history = []

                st.success("PDFs processed successfully!")

                st.write("Files:", data["total_files"])
                st.write("Pages:", data["total_pages"])
                st.write("Chunks:", data["total_chunks"])

                for document in data["documents"]:
                    st.write(
                        f"📄 {document['filename']} — "
                        f"{document['pages']} pages"
                    )

            except requests.RequestException as error:
                st.error(f"Upload failed: {error}")


    st.divider()

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

    st.caption("Powered by FastAPI • Qdrant • Groq")


st.markdown(
    '<div class="main-title">AI Notes Search Engine</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Upload your notes. Ask questions. Get intelligent answers.</div>',
    unsafe_allow_html=True
)

st.divider()
st.subheader("💬 Ask Your Notes")

if not st.session_state.pdf_processed:
    st.info("👈 Upload and process PDF files from the sidebar.")


for chat in st.session_state.chat_history:

    with st.chat_message("user"):
        st.write(chat["question"])

    with st.chat_message("assistant"):
        st.write(chat["answer"])

        st.caption("Sources:")

        for source in chat["sources"]:
            st.write(
                f"📄 {source['filename']} — Page {source['page']}"
            )


question = st.chat_input("Ask a question about your PDFs...")

if question:

    if not st.session_state.pdf_processed:
        st.warning("Please upload and process PDF files first.")

    else:
        try:
            with st.spinner("AI is searching your notes..."):

                response = requests.post(
                    f"{API_URL}/ask",
                    json={"question": question},
                    timeout=120
                )

                response.raise_for_status()
                data = response.json()

            st.session_state.chat_history.append({
                "question": question,
                "answer": data["answer"],
                "sources": data["sources"]
            })

            st.rerun()

        except requests.RequestException as error:
            st.error(f"Question failed: {error}")

