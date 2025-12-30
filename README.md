
## ✅ Prerequisites

- **Python 3.10** installed  
  👉 [Download Python 3.10](https://www.python.org/downloads/release/python-3100/)

- **Ollama** installed  
  👉 Visit [ollama.com](https://ollama.com) and follow their installation instructions.

---

## 🦙 Download the LLaMA 3.1 8B Model

Once Ollama is installed, pull the required LLaMA model by running:

```bash
ollama run llama3.1:8b
```

---

## 💻 Set Up Your Python Environment

1. **Install `virtualenv`** (if not already installed):

   ```bash
   pip install virtualenv
   ```

2. **Create a new virtual environment**:

   ```bash
   python3.10 -m venv .venv
   ```

3. **Activate the virtual environment** (on Windows):

   ```bash
   .\.venv\Scripts\activate
   ```

4. **Install the project dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

---

## 🚀 Launch the App

Run the Streamlit app:

```bash
streamlit run app.py
```
