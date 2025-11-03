import streamlit as st
import os
import tempfile
from datetime import datetime
from langchain.vectorstores import FAISS
from langchain.document_loaders import PyMuPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationChain

# ==================== DATABASE (Dictionary-based) ====================
class SimpleDatabase:
    def __init__(self):
        self.data = {
            "chat_history": [],
            "documents": {},
            "sessions": {},
            "vectorstores": {}
        }

    def add_chat_message(self, session_id, role, message, timestamp=None):
        """Add a chat message to history"""
        if timestamp is None:
            timestamp = datetime.now().isoformat()

        chat_entry = {
            "session_id": session_id,
            "role": role,
            "message": message,
            "timestamp": timestamp
        }
        self.data["chat_history"].append(chat_entry)

    def get_chat_history(self, session_id):
        """Get chat history for a specific session"""
        return [msg for msg in self.data["chat_history"] 
                if msg["session_id"] == session_id]

    def add_document(self, doc_id, filename, path, status="uploaded"):
        """Add document information"""
        self.data["documents"][doc_id] = {
            "filename": filename,
            "path": path,
            "status": status,
            "uploaded_at": datetime.now().isoformat()
        }

    def get_document(self, doc_id):
        """Get document information"""
        return self.data["documents"].get(doc_id)

    def store_vectorstore(self, doc_id, vectorstore):
        """Store vectorstore in memory"""
        self.data["vectorstores"][doc_id] = vectorstore

    def get_vectorstore(self, doc_id):
        """Retrieve vectorstore"""
        return self.data["vectorstores"].get(doc_id)

# ==================== LEGAL BOT COMPONENTS ====================
class LegalBotEngine:
    def __init__(self, api_key):
        self.api_key = api_key
        os.environ["GOOGLE_API_KEY"] = api_key

        # Initialize general chatbot components
        self.general_llm = ChatGoogleGenerativeAI(
            model="gemini-1.5-pro",
            temperature=0.2
        )

        self.memory = ConversationBufferMemory(
            memory_key="history", 
            return_messages=True
        )

        # General legal assistant prompt
        general_prompt_template = """
You are a helpful legal assistant.
Answer the user's queries in clear, structured format.
If the question is about law, be concise and accurate.

Conversation history:
{history}

User: {input}
Assistant:"""

        general_prompt = PromptTemplate(
            input_variables=["history", "input"],
            template=general_prompt_template
        )

        self.general_conversation = ConversationChain(
            llm=self.general_llm,
            memory=self.memory,
            prompt=general_prompt,
            verbose=False
        )

        # Document-specific components
        self.doc_llm = ChatGoogleGenerativeAI(
            model="gemini-1.5-flash", 
            temperature=0.3
        )

        self.embedding_model = GoogleGenerativeAIEmbeddings(
            model="models/embedding-001"
        )

        # Document analysis prompt
        self.doc_template = """
You are a legal contract analysis assistant.
Use the provided context to answer the user's question.

Rules:
- If relevant context exists, write the main answer without any references.
- After the main answer, list references (page numbers, article numbers, etc.) in parentheses like (Page X), (Article Y).
- Never make up references. Only use those present in the provided context.

Context:
{context}

Question:
{question}

Answer:
"""

        self.doc_prompt = PromptTemplate(
            template=self.doc_template,
            input_variables=["context", "question"]
        )

    def ask_general(self, query):
        """Ask a general legal question"""
        return self.general_conversation.predict(input=query)

    def process_document(self, pdf_path):
        """Process a PDF document and create vector store"""
        # Load document
        loader = PyMuPDFLoader(pdf_path)
        documents = loader.load()

        # Split into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1500, 
            chunk_overlap=300
        )
        docs = text_splitter.split_documents(documents)

        # Create vector store
        vectorstore = FAISS.from_documents(docs, self.embedding_model)

        return vectorstore

    def ask_document(self, query, vectorstore):
        """Ask a question about a specific document"""
        retriever = vectorstore.as_retriever(search_kwargs={"k": 20})

        qa_chain = RetrievalQA.from_chain_type(
            llm=self.doc_llm,
            retriever=retriever,
            chain_type="stuff",
            return_source_documents=True,
            chain_type_kwargs={
                "prompt": self.doc_prompt,
                "verbose": False
            }
        )

        result = qa_chain({"query": query})
        return result["result"]

# ==================== STREAMLIT APP ====================
def main():
    st.set_page_config(
        page_title="Legal AI Assistant",
        page_icon="⚖️",
        layout="wide"
    )

    # Initialize session state
    if "db" not in st.session_state:
        st.session_state.db = SimpleDatabase()

    if "session_id" not in st.session_state:
        st.session_state.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    if "bot_engine" not in st.session_state:
        st.session_state.bot_engine = None

    if "current_doc_id" not in st.session_state:
        st.session_state.current_doc_id = None

    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Sidebar
    with st.sidebar:
        st.title("⚖️ Legal AI Assistant")
        st.markdown("---")

        # API Key input
        api_key = st.text_input(
            "Enter Google API Key",
            type="password",
            help="Your Google Gemini API key"
        )

        if api_key and st.session_state.bot_engine is None:
            st.session_state.bot_engine = LegalBotEngine(api_key)
            st.success("✅ API Key configured!")

        st.markdown("---")

        # Mode selection
        mode = st.radio(
            "Select Mode:",
            ["General Legal Q&A", "Document Analysis"],
            help="Choose between general legal questions or document-specific queries"
        )

        st.markdown("---")

        # Document upload (only for document analysis mode)
        if mode == "Document Analysis":
            st.subheader("📄 Upload Legal Document")
            uploaded_file = st.file_uploader(
                "Upload PDF",
                type=["pdf"],
                help="Upload a legal document for analysis"
            )

            if uploaded_file and st.session_state.bot_engine:
                with st.spinner("Processing document..."):
                    # Save uploaded file temporarily
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                        tmp_file.write(uploaded_file.read())
                        tmp_path = tmp_file.name

                    # Process document
                    try:
                        vectorstore = st.session_state.bot_engine.process_document(tmp_path)

                        # Store in database
                        doc_id = f"doc_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                        st.session_state.db.add_document(
                            doc_id, 
                            uploaded_file.name, 
                            tmp_path,
                            status="processed"
                        )
                        st.session_state.db.store_vectorstore(doc_id, vectorstore)
                        st.session_state.current_doc_id = doc_id

                        st.success(f"✅ Document '{uploaded_file.name}' processed!")
                    except Exception as e:
                        st.error(f"Error processing document: {str(e)}")

            # Show current document
            if st.session_state.current_doc_id:
                doc_info = st.session_state.db.get_document(st.session_state.current_doc_id)
                if doc_info:
                    st.info(f"📄 Current: {doc_info['filename']}")

        st.markdown("---")

        # Clear chat button
        if st.button("🗑️ Clear Chat"):
            st.session_state.messages = []
            st.rerun()

    # Main chat interface
    st.title("💬 Chat with Legal AI")

    # Display mode
    if mode == "General Legal Q&A":
        st.info("🤖 **Mode:** General Legal Questions - Ask any legal question!")
    else:
        st.info("📄 **Mode:** Document Analysis - Ask questions about your uploaded document")
        if not st.session_state.current_doc_id:
            st.warning("⚠️ Please upload a document in the sidebar to start")

    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat input
    if prompt := st.chat_input("Ask your legal question..."):
        if not st.session_state.bot_engine:
            st.error("⚠️ Please enter your API key in the sidebar first!")
            return

        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        st.session_state.db.add_chat_message(
            st.session_state.session_id, 
            "user", 
            prompt
        )

        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    if mode == "General Legal Q&A":
                        response = st.session_state.bot_engine.ask_general(prompt)
                    else:
                        if not st.session_state.current_doc_id:
                            response = "Please upload a document first to ask questions about it."
                        else:
                            vectorstore = st.session_state.db.get_vectorstore(
                                st.session_state.current_doc_id
                            )
                            response = st.session_state.bot_engine.ask_document(
                                prompt, 
                                vectorstore
                            )

                    st.markdown(response)

                    # Save to history
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": response
                    })
                    st.session_state.db.add_chat_message(
                        st.session_state.session_id, 
                        "assistant", 
                        response
                    )

                except Exception as e:
                    error_msg = f"Error: {str(e)}"
                    st.error(error_msg)
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": error_msg
                    })

if __name__ == "__main__":
    main()
