# ⚖️ LegalAI - An AI- powered Legal Assistant

A powerful legal chatbot built with Streamlit, LangChain, and Google Gemini that provides two key functionalities:
1. **General Legal Q&A** - Ask any legal questions and get informed responses
2. **Document Analysis** - Upload legal documents (PDFs) and ask specific questions about them

## Features

- 🤖 **Dual Mode Operation**
  - General legal consultation with conversational memory
  - Document-specific RAG (Retrieval Augmented Generation) analysis

- 📄 **PDF Document Processing**
  - Upload and process legal documents
  - Ask questions with page and article references
  - FAISS vector store for efficient retrieval

- 💬 **Chat Interface**
  - Clean, intuitive Streamlit UI
  - Persistent chat history
  - Session management

- 🗄️ **Simple In-Memory Database**
  - Dictionary-based data storage
  - Chat history tracking
  - Document metadata management

## Tech Stack

- **Frontend:** Streamlit
- **LLM:** Google Gemini (gemini-1.5-pro, gemini-1.5-flash)
- **Framework:** LangChain
- **Vector Store:** FAISS
- **Embeddings:** Google Generative AI Embeddings
- **PDF Processing:** PyMuPDF

## Installation

1. Clone the repository:
```bash
git clone https://github.com/anushkaaaguptaa/legal-ai-assistant.git
cd legal-ai-assistant
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Get your Google API key:
   - Go to [Google AI Studio](https://aistudio.google.com/)
   - Create an API key
   - Keep it secure

## Usage

1. Run the Streamlit app:
```bash
streamlit run legal_ai_app.py
```

2. Enter your Google API key in the sidebar

3. Choose your mode:
   - **General Legal Q&A:** Ask any legal questions
   - **Document Analysis:** Upload a PDF and ask questions about it

### Example Queries

**General Mode:**
- "What is the difference between bail and parole?"
- "Explain the concept of force majeure"
- "What are the essential elements of a valid contract?"

**Document Analysis Mode:**
- "What are the obligations of the lessor?"
- "Summarize Article 5"
- "What are the termination clauses?"

## Project Structure

```
legal-ai-assistant/
├── legal_ai_app.py          # Main Streamlit application
├── requirements.txt          # Python dependencies
├── README.md                 # Project documentation
├── .gitignore               # Git ignore file
└── .env.example             # Example environment file
```

## Database Structure

The application uses a simple dictionary-based in-memory database with the following structure:

```python
{
    "chat_history": [
        {
            "session_id": "...",
            "role": "user|assistant",
            "message": "...",
            "timestamp": "..."
        }
    ],
    "documents": {
        "doc_id": {
            "filename": "...",
            "path": "...",
            "status": "uploaded|processed",
            "uploaded_at": "..."
        }
    },
    "vectorstores": {
        "doc_id": <FAISS_vectorstore_object>
    }
}
```

## Security Notes

⚠️ **Important:** 
- Never commit your API keys to the repository
- Use environment variables or secure key management
- The current implementation stores API keys in session state only
- For production, implement proper authentication and key management

## Future Enhancements

- [ ] Add persistent database (SQLite/MongoDB)
- [ ] Support for multiple document formats (DOCX, TXT)
- [ ] User authentication system
- [ ] Export chat history
- [ ] Advanced document comparison features
- [ ] Multi-language support
- [ ] Citation export functionality

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Built with [LangChain](https://langchain.com/)
- Powered by [Google Gemini](https://ai.google.dev/)
- UI with [Streamlit](https://streamlit.io/)

