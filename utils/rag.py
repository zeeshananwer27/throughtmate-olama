import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from langchain.llms import HuggingFacePipeline
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain.text_splitter import RecursiveCharacterTextSplitter
import PyPDF2
import docx
from pathlib import Path
from datetime import datetime

# Define paths for local model, data, and FAISS index
MODEL_PATH = './models/llama-3-7b'  # Path to local LLaMA 3 7B
DATA_PATH = './data'  # Folder for uploaded documents and chat logs
FAISS_PATH = './faiss_index'  # FAISS index path

# Create data directory if it doesn't exist
os.makedirs(DATA_PATH, exist_ok=True)

# Sample text for testing (e.g., mock TQ-PLT report)
SAMPLE_TEXT = """
TQ-PLT Study Report: The TQ-PLT formulation was tested for efficacy in glioblastoma cell lines. Results showed a 30% reduction in tumor growth compared to control after 72 hours. The formulation was administered at 10 mg/kg daily. Side effects were minimal, with slight fatigue observed in 10% of subjects. Further studies are recommended to optimize dosing.
"""

def load_model():
    """Load the LLaMA 3 7B model with 4-bit quantization."""
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH,
            torch_dtype=torch.float16,
            device_map='auto',
            load_in_4bit=True
        )
        pipe = pipeline(
            'text-generation',
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=200,
            device_map='auto'
        )
        return HuggingFacePipeline(pipeline=pipe)
    except Exception as e:
        print(f"Error loading model: {e}")
        return None

def load_embeddings():
    """Initialize embeddings for document indexing."""
    try:
        return HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')
    except Exception as e:
        print(f"Error loading embeddings: {e}")
        return None

def extract_text(file_path):
    """Extract text from text, PDF, or DOCX files."""
    file_ext = Path(file_path).suffix.lower()
    try:
        if file_ext == '.txt':
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        elif file_ext == '.pdf':
            with open(file_path, 'rb') as f:
                pdf_reader = PyPDF2.PdfReader(f)
                return ' '.join(page.extract_text() for page in pdf_reader.pages)
        elif file_ext == '.docx':
            doc = docx.Document(file_path)
            return ' '.join(paragraph.text for paragraph in doc.paragraphs)
        else:
            print(f"Unsupported file format: {file_ext}")
            return ''
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
        return ''

def save_conversation(query, response):
    """Save conversation history as a text file and index in FAISS."""
    try:
        global vector_store
        timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
        chat_content = f'Query: {query}\nResponse: {response}\n---\n'
        chat_file = os.path.join(DATA_PATH, f'chat_{timestamp}.txt')
        with open(chat_file, 'w', encoding='utf-8') as f:
            f.write(chat_content)
        if vector_store:
            vector_store.add_texts([chat_content], metadatas=[{'source': chat_file}])
            vector_store.save_local(FAISS_PATH)
            print(f"Saved and indexed conversation: {chat_file}")
        else:
            print("Vector store not initialized.")
    except Exception as e:
        print(f"Error saving conversation: {e}")

def index_uploaded_files(file_paths):
    """Index uploaded files in FAISS."""
    try:
        global vector_store, embed_model, text_splitter
        documents = []
        metadatas = []
        for file_path in file_paths:
            text = extract_text(file_path)
            if text:
                chunks = text_splitter.split_text(text)
                documents.extend(chunks)
                metadatas.extend([{'source': file_path}] * len(chunks))
        if documents:
            vector_store = FAISS.from_texts(documents, embed_model, metadatas=metadatas)
            vector_store.save_local(FAISS_PATH)
            print(f"Indexed {len(documents)} document chunks.")
        else:
            print("No valid documents to index.")
    except Exception as e:
        print(f"Error indexing files: {e}")

def create_vector_store(text_chunks):
    """Create a FAISS vector store from text chunks."""
    try:
        global embed_model
        vector_store = FAISS.from_texts(text_chunks, embed_model)
        vector_store.save_local(FAISS_PATH)
        return vector_store
    except Exception as e:
        print(f"Error creating vector store: {e}")
        return None

def load_vector_store():
    """Load the stored FAISS vector store."""
    try:
        global embed_model
        if os.path.exists(FAISS_PATH):
            return FAISS.load_local(FAISS_PATH, embed_model)
        else:
            print("No existing FAISS index found. Creating new one.")
            return create_vector_store([SAMPLE_TEXT])
    except Exception as e:
        print(f"Error loading vector store: {e}")
        return None

def initialize_rag():
    """Set up the RAG pipeline with LLaMA 3 and FAISS."""
    try:
        global vector_store, llm
        if vector_store is None or llm is None:
            print("Vector store or LLM not initialized.")
            return None
        retriever = vector_store.as_retriever(search_kwargs={'k': 3})
        retrieval_qa_chat_prompt = PromptTemplate(
            input_variables=["context", "input"],
            template="""
            You are an AI research assistant designed to assist users based on provided experimental data or conversation history. Provide accurate and concise answers based on the context. If the context includes conversation history, use it to answer questions about past discussions. Format responses in JSON:

            {{
                "response": "<ACTUAL RESPONSE HERE>",
                "source_files": "<LIST OF SOURCE FILES HERE>"
            }}

            Context: {context}
            Question: {input}
            """
        )
        combine_docs_chain = create_stuff_documents_chain(llm, retrieval_qa_chat_prompt)
        return create_retrieval_chain(retriever, combine_docs_chain)
    except Exception as e:
        print(f"Error initializing RAG: {e}")
        return None

def main():
    """Main function to run the RAG demo."""
    global vector_store, llm, embed_model, text_splitter
    # Initialize components
    llm = load_model()
    embed_model = load_embeddings()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=512, chunk_overlap=128)
    vector_store = load_vector_store()
    retrieval_chain = initialize_rag()

    if retrieval_chain is None or vector_store is None or llm is None:
        print("Failed to initialize RAG system.")
        return

    # Example: Index sample documents
    sample_files = ['sample_tqplt_report.txt']  # Replace with actual file paths
    if sample_files:
        index_uploaded_files(sample_files)

    # Example: Query document
    try:
        query = "Summarize the TQ-PLT study"
        response = retrieval_chain.invoke({"input": query})
        print("Document Query Response:", response['answer'])
        save_conversation(query, response['answer'])

        # Example: Query conversation history
        history_query = "What did we discuss about TQ-PLT?"
        history_response = retrieval_chain.invoke({"input": history_query})
        print("Conversation History Response:", history_response['answer'])
    except Exception as e:
        print(f"Error running query: {e}")

if __name__ == '__main__':
    main()