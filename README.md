# Adaptive Knowledge Retrieval Engine (AKRE)

AKRE is a lightweight, modular Retrieval-Augmented Generation (RAG) engine designed for simplicity, transparency, and ease of customization.  
It provides a clear, end‑to‑end RAG workflow powered by four core components:

- **Retrieval** – Fetches the most relevant text chunks from your document corpus.  
- **Reranking** – Reorders retrieved chunks to prioritize the most semantically relevant content.  
- **LLM** – Generates high‑quality responses using a self‑hosted language model.  
- **Data Helper** – Handles PDF ingestion and preprocessing.

---

## 📌 Overview

The complete AKRE pipeline is illustrated below:

![](/assets/flow.png)

---

## ⚙️ Installation

### **Prerequisites**
- Python 3.6+
- Ollama (for running local LLMs)
- Poppler (required for PDF extraction)

Install Poppler using the appropriate command for your environment:

```bash
# Debian/Ubuntu
sudo apt install build-essential libpoppler-cpp-dev pkg-config python3-dev

# Fedora/RHEL
sudo yum install gcc-c++ pkgconfig poppler-cpp-devel python3-devel

# macOS
brew install pkg-config poppler python

# Windows (conda)
conda install -c conda-forge poppler
```

### **Install the Package**
```bash
git clone https://github.com/behitek/simple-rag/
cd simple-rag
pip install -e .
```

---

## 🚀 How to Use

Below is a minimal example demonstrating how to load PDFs, process text, retrieve relevant chunks, and generate answers:

```python
import os

from rag.data_helper import PDFReader
from rag.llm import OllamaLLM
from rag.pipeline import Answer, SimpleRAGPipeline
from rag.rerank import CrossEncoderRerank
from rag.retrieval import BM25Retrieval
from rag.text_utils import text2chunk

# Set your PDF path here
sample_pdf = os.path.join(os.path.dirname(__file__), "sample.pdf")
contents = PDFReader(pdf_paths=[sample_pdf]).read()
text = " ".join(contents)
chunks = text2chunk(text, chunk_size=200, overlap=50)
print(f"Number of chunks: {len(chunks)}")

retrieval = BM25Retrieval(documents=chunks)
llm = OllamaLLM(model_name="llama3:instruct")
rerank = CrossEncoderRerank(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")
pipeline = SimpleRAGPipeline(retrieval=retrieval, llm=llm, rerank=rerank)

def run(query: str) -> Answer:
    return pipeline.run(query)

if __name__ == "__main__":
    query = "What can Ollama do?"
    print("Sample query:", query)
    response: Answer = pipeline.run(query)
    print(response.answer)
    print("Now, please ask your own questions!")
    while True:
        query = input("Your question: ")
        response: Answer = run(query)
        print(response.answer)
        print()
```

### 📝 Sample Output

```bash
$ python examples/simple_rag_bm25_ollama.py

Number of chunks: 10
Sample query: What can Ollama do?
Based on the provided context, what can Ollama do?

According to the text, Ollama can:
1. Self-host open-source LLMs such as LLAMA2, Mistral, Phi, and Gemma.
2. Deploy models with custom parameters.
3. Load custom .GGUF models.
4. Use 4‑bit quantization for memory savings.
5. Support NVIDIA, AMD, and Apple GPUs.
6. Provide an OpenAI‑compatible API.

It also runs on Windows (preview), macOS, and Linux.
```

---

## 📂 Examples

Additional usage examples are available in the **examples** directory.

