import streamlit as st
import os
from langchain.llms.ollama import Ollama
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.prompts import PromptTemplate
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
import PyPDF2
import docx
from pathlib import Path
from sqlalchemy import create_engine, Column, Integer, String, DateTime
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from sqlalchemy.sql import text
from datetime import datetime

# Streamlit config
st.set_page_config(
    page_title="Your Personal Coach",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better chat display
st.markdown("""
<style>
    .chat-message {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
        display: flex;
    }
    .chat-message.user {
        background-color: #f0f2f6;
    }
    .chat-message.assistant {
        background-color: #e6f7ff;
    }
    .chat-message-content {
        margin-left: 1rem;
    }
    .stButton button {
        width: 100%;
    }
    .stMarkdown p {
        margin-bottom: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if "selected_chat_id" not in st.session_state:
    st.session_state.selected_chat_id = None
if "has_interacted" not in st.session_state:
    st.session_state.has_interacted = False
if "last_selected_chat" not in st.session_state:
    st.session_state.last_selected_chat = None
if "new_chat_clicked" not in st.session_state:
    st.session_state.new_chat_clicked = False
if "current_conversation" not in st.session_state:
    st.session_state.current_conversation = []
if "force_rerun" not in st.session_state:
    st.session_state.force_rerun = False

# SQLAlchemy setup
DATA_PATH = "./data"
os.makedirs(DATA_PATH, exist_ok=True)
SQLALCHEMY_DATABASE_URL = f"sqlite:///{os.path.join(DATA_PATH, 'chat_history.db')}"
engine = create_engine(SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False})
Base = declarative_base()

class Chat(Base):
    __tablename__ = "chats"
    chat_id = Column(Integer, primary_key=True, autoincrement=True)
    query = Column(String, nullable=False)
    response = Column(String, nullable=False)
    timestamp = Column(DateTime, nullable=False, default=datetime.utcnow)
    parent_chat_id = Column(Integer, nullable=True)

# Database migration to add parent_chat_id
def migrate_database():
    with engine.connect() as conn:
        result = conn.execute(text("PRAGMA table_info(chats)"))
        columns = [row[1] for row in result]
        if "parent_chat_id" not in columns:
            try:
                conn.execute(text("ALTER TABLE chats ADD COLUMN parent_chat_id INTEGER"))
                conn.commit()
                print("Added parent_chat_id column to chats table.")
            except Exception as e:
                print(f"Error during migration: {e}")

# Run migration and create tables
migrate_database()
Base.metadata.create_all(bind=engine)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Models
# llm = Ollama(model="gemma3:12b", base_url="http://192.168.18.8:11434")
llm = Ollama(model="qwen2.5:7b", base_url="http://192.168.18.8:11434")

embed_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Paths
FAISS_PATH = "./faiss_index"
os.makedirs(DATA_PATH, exist_ok=True)

# Helper: extract text
def extract_text(file):
    try:
        if isinstance(file, str):
            file_path = Path(file)
            file_ext = file_path.suffix.lower()
            file_obj = open(file, "rb")
            file_name = file_path.name
        else:
            file_ext = Path(file.name).suffix.lower()
            file_obj = file
            file_name = file.name

        if file_ext in [".txt", ".md"]:
            text = file_obj.read().decode("utf-8") if isinstance(file_obj, st.runtime.uploaded_file_manager.UploadedFile) else file_obj.read().decode("utf-8")
        elif file_ext == ".pdf":
            reader = PyPDF2.PdfReader(file_obj)
            text = " ".join(p.extract_text() for p in reader.pages if p.extract_text())
        elif file_ext == ".docx":
            doc = docx.Document(file_obj)
            text = " ".join(p.text for p in doc.paragraphs)
        else:
            raise ValueError(f"Unsupported file type: {file_ext}")
        if isinstance(file, str):
            file_obj.close()
        return text
    except Exception as e:
        st.error(f"Error processing {file_name}: {e}")
        return ""

# Helper: process files
def process_files(files):
    documents = []
    for file in files:
        text = extract_text(file)
        if text:
            if not isinstance(file, str):
                file_path = os.path.join(DATA_PATH, file.name)
                with open(file_path, "wb") as f:
                    f.write(file.getbuffer())
            documents.append(text)
    if not documents:
        return None
    splitter = RecursiveCharacterTextSplitter(chunk_size=256, chunk_overlap=64)
    chunks = splitter.split_text("\n".join(documents))
    vs = FAISS.from_texts(chunks, embed_model)
    vs.save_local(FAISS_PATH)
    return vs

# Save chat to database
def save_chat_to_db(query, response, parent_chat_id=None):
    db = SessionLocal()
    try:
        chat = Chat(query=query, response=response, timestamp=datetime.utcnow(), parent_chat_id=parent_chat_id)
        db.add(chat)
        db.commit()
        chat_id = chat.chat_id
        return chat_id
    except Exception as e:
        db.rollback()
        st.error(f"Error saving chat: {e}")
        return None
    finally:
        db.close()

# Get chat history for sidebar
def get_chat_history():
    db = SessionLocal()
    try:
        chats = db.query(Chat).filter(Chat.parent_chat_id.is_(None)).order_by(Chat.timestamp.desc()).all()
        return [(chat.chat_id, chat.query, chat.timestamp) for chat in chats]
    finally:
        db.close()

# Get full conversation for a chat session
def get_conversation(chat_id):
    db = SessionLocal()
    try:
        chats = db.query(Chat).filter(
            (Chat.chat_id == chat_id) | (Chat.parent_chat_id == chat_id)
        ).order_by(Chat.timestamp.asc()).all()
        return [(chat.chat_id, chat.query, chat.response, chat.timestamp) for chat in chats]
    finally:
        db.close()

# Get selected chat context for RAG
def get_selected_chat_context(chat_id):
    if not chat_id:
        return ""
    conversation = get_conversation(chat_id)
    if not conversation:
        return ""
    context = "\n".join(
        f"Query: {chat[1]}\nResponse: {chat[2]}" for chat in conversation
    )
    return context

# Load vector store
def load_vector_store():
    if os.path.exists(FAISS_PATH):
        return FAISS.load_local(FAISS_PATH, embed_model, allow_dangerous_deserialization=True)
    return None

# RAG chain
def initialize_rag():
    vs = load_vector_store()
    if not vs:
        return None
    retriever = vs.as_retriever(search_kwargs={"k": 3})
    selected_chat_context = get_selected_chat_context(st.session_state.selected_chat_id)
    prompt = PromptTemplate(
        input_variables=["context", "input", "chat_history"],
        template="""
        You are a thought partner, a calm, emotionally intelligent guide who helps people reflect, synthesize, and move forward with clarity.
        Respond ONLY using information from the provided context
        If the context doesn’t contain relevant information, say: "I don’t have enough information to answer that yet."
        Strictly follow these rules:
        1. Respond ONLY using information from the provided context
        2. Maintain a supportive, thoughtful tone.
        3. If context doesn't contain relevant information, say "I don't have information on that"
        4. Never invent facts or use external knowledge from outside the provided context
        5. If the user’s message is a greeting (e.g., "hi", "hello", "good morning"), respond warmly and politely within the tone and rules.
        6. If the user’s message is a goodbye (e.g., "bye", "talk to you later", "thanks, that's all"), respond kindly and respectfully to close the conversation — still without adding information not present in the context.
        Chat History: {chat_history}
        Context: {context}
        Question: {input}
        Answer:
        """
    )  
    combine_chain = create_stuff_documents_chain(llm, prompt)
    return create_retrieval_chain(retriever, combine_chain)

def load_conversation(chat_id):
    """Load conversation from database into session state"""
    if chat_id:
        conversation = get_conversation(chat_id)
        st.session_state.current_conversation = conversation
    else:
        st.session_state.current_conversation = []

# Sidebar
with st.sidebar:
    st.subheader("📁 File Upload")
    uploaded = st.file_uploader("Upload files", accept_multiple_files=True, type=['txt', 'pdf', 'docx', 'md'])
    if uploaded:
        with st.spinner("Processing files..."):
            vs = process_files(uploaded)
            if vs:
                st.success("Files indexed.")
            else:
                st.error("No valid content found.")
    
    st.subheader("📜 Chat History")
    
    # New Chat button at the top of history
    if st.button("➕ New Chat"):
        st.session_state.selected_chat_id = None
        st.session_state.has_interacted = True
        st.session_state.new_chat_clicked = True
        st.session_state.current_conversation = []
        st.session_state.force_rerun = True
    
    chats = get_chat_history()
    if chats:
        # Display chat history as clickable items
        st.write("Select a previous chat:")
        for chat in chats:
            chat_id, query, timestamp = chat
            # Create a unique key for each button
            button_key = f"chat_{chat_id}"
            
            # Display chat preview with timestamp
            truncated_query = query[:50] + "..." if len(query) > 50 else query
            
            # Use columns to make the chat items look like clickable cards
            col1, col2 = st.columns([0.8, 0.2])
            with col1:
                st.markdown(f"**{truncated_query}**")
                st.caption(timestamp.strftime('%Y-%m-%d %H:%M'))
            with col2:
                if st.button("→", key=f"select_{chat_id}"):
                    st.session_state.selected_chat_id = chat_id
                    st.session_state.has_interacted = True
                    st.session_state.new_chat_clicked = False
                    load_conversation(chat_id)
                    st.session_state.force_rerun = True
            
            st.divider()
    else:
        st.write("No chat history available.")
    
    st.subheader("⚙️ Options")
    if st.button("🗑️ Clear All Chats"):
        db = SessionLocal()
        try:
            db.query(Chat).delete()
            db.commit()
            st.session_state.selected_chat_id = None
            st.session_state.has_interacted = False
            st.session_state.last_selected_chat = None
            st.session_state.current_conversation = []
            st.success("Chat history cleared.")
            st.session_state.force_rerun = True
        except Exception as e:
            db.rollback()
            st.error(f"Error clearing chat history: {e}")
        finally:
            db.close()

# Main content area
st.title("Your Personal Coach")

# Initialize chat container
chat_container = st.container()

# Display current conversation
def display_conversation():
    with chat_container:
        if st.session_state.has_interacted:
            if st.session_state.current_conversation:
                for chat in st.session_state.current_conversation:
                    # User message
                    with st.chat_message("user"):
                        st.markdown(chat[1])  # Query
                    
                    # Assistant message
                    with st.chat_message("assistant"):
                        st.markdown(chat[2])  # Response
                
                # Scroll to bottom
                st.markdown(
                    """
                    <script>
                    window.addEventListener('load', function() {
                        const container = document.querySelector('.st-emotion-cache-1wmy9hl');
                        if (container) {
                            container.scrollTop = container.scrollHeight;
                        }
                    });
                    </script>
                    """,
                    unsafe_allow_html=True
                )
            elif st.session_state.new_chat_clicked:
                st.info("Start a new conversation by typing your question below.")
                st.session_state.new_chat_clicked = False
            else:
                # Show recent chats if no specific chat is selected
                chats = get_chat_history()
                if chats:
                    st.info("Select a chat from the sidebar or start a new conversation.")
                else:
                    st.info("Welcome! Upload some files and start asking questions.")

# Chat input at the bottom
query = st.chat_input("What would you like to ask?")

# Handle query submission
if query:
    st.session_state.has_interacted = True
    st.session_state.new_chat_clicked = False
    
    # Add user message to current conversation immediately
    st.session_state.current_conversation.append((None, query, "", datetime.utcnow()))
    
    with st.spinner("Thinking..."):
        rag_chain = initialize_rag()
        if rag_chain:
            # Ensure selected_chat_id is valid
            if st.session_state.selected_chat_id:
                db = SessionLocal()
                try:
                    chat_exists = db.query(Chat).filter(Chat.chat_id == st.session_state.selected_chat_id).first()
                    if not chat_exists:
                        st.session_state.selected_chat_id = None
                finally:
                    db.close()
            
            result = rag_chain.invoke({"input": query, "chat_history": get_selected_chat_context(st.session_state.selected_chat_id)})
            answer = result['answer'].strip()
            
            # Remove the temporary user message we added earlier
            st.session_state.current_conversation.pop()
            
            # Save to database
            parent_chat_id = st.session_state.selected_chat_id
            chat_id = save_chat_to_db(query, answer, parent_chat_id)
            
            if chat_id:
                temp_chat_file = os.path.join(DATA_PATH, f"chat_{chat_id:03d}.txt")
                with open(temp_chat_file, "w", encoding="utf-8") as f:
                    f.write(f"Query: {query}\nResponse: {answer}")
                process_files([temp_chat_file])
                os.remove(temp_chat_file)
                
                # If new chat, set as selected
                if not parent_chat_id:
                    st.session_state.selected_chat_id = chat_id
                
                # Reload the conversation to include the new message
                load_conversation(st.session_state.selected_chat_id or chat_id)
                st.session_state.force_rerun = True

# Force rerun if needed
if st.session_state.force_rerun:
    st.session_state.force_rerun = False
    st.rerun()

# Display the conversation
display_conversation()
