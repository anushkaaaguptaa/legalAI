# %%
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss



# %%
from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.document_loaders import PyMuPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain.chains import RetrievalQA

import os
import google.generativeai as genai

from langchain_google_genai import ChatGoogleGenerativeAI

# Set your Gemini API key
os.environ["GOOGLE_API_KEY"] = "AIzaSyDlTDhMX73MNJTiXV67hfeCdWzCFqE_aGg"



# %%
from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.document_loaders import PyMuPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain_google_genai import ChatGoogleGenerativeAI

import os


# %%
loader = PyMuPDFLoader("/content/Draft Concession Agreement_Rolling Stock on Lease_compressed.pdf")
documents = loader.load()


# %%
import fitz  # PyMuPDF

pdf_path = "/content/Draft Concession Agreement_Rolling Stock on Lease_compressed.pdf"
doc = fitz.open(pdf_path)
print(f"Number of pages: {len(doc)}")


# %%
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=300)
docs = text_splitter.split_documents(documents)


# %%
from langchain_google_genai import GoogleGenerativeAIEmbeddings


# %%
embedding_model = GoogleGenerativeAIEmbeddings(model="models/embedding-001")

# %%
vectorstore = FAISS.from_documents(docs, embedding_model)


# %%
retriever = vectorstore.as_retriever(search_kwargs={"k": 20})


# %%
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.3)


# %%
# 6. Custom Prompt Template
template = """
You are a legal contract analysis assistant.
Use the provided context to answer the user's question.

Rules:
- If relevant context exists, first write the main answer without any references.
- After the main answer, in a new paragraph, list references (page numbers, article numbers, etc.) in parentheses like (Page X), (Article Y).
- Never make up references. Only use those present in the provided context.

Context:
{context}

Question:
{question}

Answer:
"""



# %%
from langchain.prompts import PromptTemplate

# %%
prompt = PromptTemplate(
    template=template,
    input_variables=["context", "question"]
)


# %%
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="stuff",  # you can switch to "map_reduce" or "refine" later if needed
    return_source_documents=True,
    chain_type_kwargs={
        "prompt": prompt,  # your custom prompt
        "verbose": True
    }
)

# Example usage:


# %%
query = "What are the obligations of the lessor? Include page numbers."
result = qa_chain({"query": query})
print(result["result"])

# %%
print(result["result"])


def ask(query):
  return qa_chain({"query": query})

result=ask("What is dmrc's scope")

print(result["result"])



