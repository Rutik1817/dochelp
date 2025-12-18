import os
import streamlit as st

from langchain_huggingface import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEndpoint
from langchain_groq import ChatGroq

DB_FAISS_PATH = "vectorstore/db_faiss"

@st.cache_resource
def get_vectorstore():
    embedding_model = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')
    db = FAISS.load_local(DB_FAISS_PATH, embedding_model, allow_dangerous_deserialization=True)
    return db

def set_custom_prompt(custom_prompt_template):
    prompt = PromptTemplate(template=custom_prompt_template, input_variables=["context", "question"])
    return prompt

# === SMALL ADDITION: safe snippet helper to avoid IndexError ===
def safe_snippet(page_content: str, max_lines=5, max_chars=800):
    """
    Return a safe snippet: up to `max_lines` non-empty lines joined,
    truncated to `max_chars`. Avoids index errors when page has fewer lines.
    """
    if not page_content:
        return ""
    lines = [ln for ln in page_content.splitlines() if ln.strip()]
    if not lines:
        return page_content.strip()[:max_chars]
    selected = lines[:max_lines]
    joined = " ".join(selected)
    return joined[:max_chars]
# =============================================================

def main():
    st.set_page_config(page_title="Ask Chatbot", layout="wide")
    
    # Page Header
    st.markdown("<h1 style='text-align: center; color:#4A90E2;'>DOCHELP</h1>", unsafe_allow_html=True)
    st.markdown("<hr style='margin-bottom: 25px;'>", unsafe_allow_html=True)

    # Sidebar
    with st.sidebar:
        st.markdown("## ⚙️ Settings & Info")
        st.markdown("""
        - **Embeddings:** MiniLM (HF)  
        - **LLM:** Groq LLaMA 4  
        - **Vector DB:** FAISS  
        """)
        st.info("Start chatting using the input below. Answers come from your vector database.")

    # Initialize chat state
    if 'messages' not in st.session_state:
        st.session_state.messages = []

    # Chat history
    st.markdown("### 📜 Chat History")
    chat_container = st.container()
    with chat_container:
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"], unsafe_allow_html=True)

    # Chat Input
    prompt = st.chat_input("Type your question here...")

    if prompt:
        with st.chat_message("user"):
            st.markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})

        CUSTOM_PROMPT_TEMPLATE = """
        Use the pieces of information provided in the context to answer user's question.
        If you don't know the answer, just say that you don't know. Don't try to make up an answer. 
        Do not provide anything outside the given context.

        Context: {context}
        Question: {question}

        Start the answer directly. No small talk please.
        """

        try:
            with st.spinner("🔍 Retrieving answer..."):
                vectorstore = get_vectorstore()
                if vectorstore is None:
                    st.error("❌ Failed to load the vector store")
                    return

                qa_chain = RetrievalQA.from_chain_type(
                    llm=ChatGroq(
                        model_name="meta-llama/llama-4-maverick-17b-128e-instruct",
                        temperature=0.0,
                            max_tokens=1000,  
                        groq_api_key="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",
                    ),
                    chain_type="stuff",
                    retriever=vectorstore.as_retriever(search_kwargs={'k': 6}),
                    return_source_documents=True,
                    chain_type_kwargs={'prompt': set_custom_prompt(CUSTOM_PROMPT_TEMPLATE)}
                )

                response = qa_chain.invoke({'query': prompt})

                result = response["result"]
                source_documents = response["source_documents"]

                # Format and style answer
                result_to_show = f"> **{result.strip()}**\n\n---\n"
                result_to_show += "**📄 Source Documents:**\n"

                for doc in source_documents:
                    page = doc.metadata.get("page_label", "N/A")
                    source = doc.metadata.get("source", "Unknown").replace("\\", "/")
                    # <-- REPLACED brittle indexing with safe_snippet to prevent IndexError
                    snippet = safe_snippet(doc.page_content, max_lines=5, max_chars=800)
 
                    result_to_show += (
                        f"- **Page {page}** from `{source}`  \n"
                        f"  ➤ *{snippet}...*\n"
                    )

                with st.chat_message("assistant"):
                    st.markdown(result_to_show, unsafe_allow_html=True)

                st.session_state.messages.append({"role": "assistant", "content": result_to_show})

        except Exception as e:
            st.error(f"❌ Error: {str(e)}")

if __name__ == "__main__":
    main()
