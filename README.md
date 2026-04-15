# 🛒 Electronics RAG Assistant: A Multimodal Architecture

An advanced, production-grade **Multimodal Retrieval-Augmented Generation (RAG)** application built to intelligently query and retrieve products from massive retail catalogues. 

This repository leverages large language models (LLMs), semantic embeddings, and state-of-the-art visual computing models (BLIP) to ingest, organize, and reason over a massive 50,000+ item dataset comprising Amazon Electronics and Google Store inventories.

The frontend is a beautifully designed, state-of-the-art **Glassmorphic Chatbot UI** written in Vanilla JS/CSS, seamlessly communicating with a high-performance decoupled **Flask** backend.

---

## 🎯 Key Features and Capabilities

*   **Multimodal Reasoning (Text & Visual Search)**: Users can submit standard text questions or upload photos. By leveraging the Salesforce BLIP Vision model, the assistant intelligently "sees" and captions images while deliberately ignoring backgrounds, allowing you to find a product just by snapping a picture.
*   **Massive Scale Retrieval**: Employs `faiss-cpu` combined with SentenceTransformers (`all-MiniLM-L6-v2`) to accurately perform sub-second similarity searches over 168,000+ vector chunks (representing metadata from 50K+ products).
*   **Conversational Assistant**: Integrates with HuggingFace's `meta-llama/Llama-3.2-3B-Instruct` endpoint. Retrieves products as robust context for the LLM to deliver intelligent, conversational, and highly specific natural language responses.
*   **Premium Interactive GUI**: Ditching generic frameworks, the frontend leverages a unified, ChatGPT-like "Sticky Input Bar" chat interface featuring a continuous flow of conversational history and fully interactive product cards.

---

## 🏗️ System Architecture & Internal Components

The platform operates across four primary distinct layers: **Data Ingestion**, **Embedding & Retrieval**, **LLM Reasoning Engine**, and **Web Presentation Layer**.

### 1. Data Ingestion & Transformation 
The system unifies data from complex and differing formats into a single cohesive structure.
*   **PDF Extraction (`chunks.py`)**: Uses optical recognition libraries to split and systematically extract raw feature lists from the dense Google Store `OUTPUT.pdf` file.
*   **JSON Line Streaming (`jsonl_processor.py`)**: Directly streaming a massive 5.2GB Amazon product file (`meta_Electronics.jsonl`) line-by-line prevents RAM bottlenecks. It processes 50,000 top records, normalizing metadata properties alongside product image URLs to ensure a consistent querying interface.

### 2. Semantic Embedding & Vector Storage (`embeddings.py`)
This crucial component constructs the memory of the Assistant.
*   The raw structured products are logically partitioned into smaller text overlapping chunks representing titles, features, variations, and specifications.
*   `sentence-transformers/all-MiniLM-L6-v2` runs over every chunk, translating semantic language into rich multi-dimensional vectors.
*   These representations are stored persistently inside `product_chunks.index` managed precisely by Facebook AI Similarity Search (`FAISS`), which guarantees highly optimized exact-match/L2-Distance queries.

### 3. Visual Search Engine (`image_search.py`)
To enable users to query via "Photos":
*   **Preprocessing**: Uploaded images are algorithmically transformed and centre-cropped by 85% to forcefully discard useless edge details and background tables/shelves.
*   **Conditional Prompting**: The `Salesforce/blip-image-captioning-base` model is forcibly conditioned using "A product photo of:" to guarantee the caption ignores the environment and isolates the item.
*   **Heuristic Overides**: It performs dual-pass detection, stripping away any hanging prepositions and color-coding background words (e.g., removing 'a black laptop on a white desk' to simply 'laptop'), guaranteeing that the vector lookup algorithm receives a hyper-pure semantic description of the object.

### 4. Application API & Client Interface (`app.py` & HTML/JS)
The bridge between the database algorithms and user experience.
*   **Backend Protocol**: A decoupled Flask API exposing RESTful resources (`/api/search` and `/api/search/image`). `app.py` manages asynchronous requests, connects directly to the RAG LLM engine (`llm_reasnor.py`), handles API context limits, organizes formatting pipelines, and gracefully injects data.
*   **Client**: The GUI acts identically to `ChatGPT`. It utilizes asynchronous web API fetches. Sent queries spawn temporary loading indicators (`typing bubbles`). Upon an LLM JSON completion event, it actively parses Markdown syntax and injects gorgeous dynamic product cards seamlessly directly inside the chat flow.

---

## 📁 Repository Map

```
RAG_Product_Catalog/
├── Data/                            # Raw data ingestion folder
│   ├── OUTPUT.pdf                   # Extracted Google device catalogue
│   └── meta_Electronics.jsonl       # Massive 5.2 GB Amazon dataset
│
├── chunks/                          # Processed un-vectorized JSON caches
│   ├── product_catalog.json         # Raw Google objects
│   ├── category_index.json          # Dictionary indexes maps (category → IDs)
│   └── electronics_catalog.json     # Minimized Amazon catalogue (50K records)
│
├── vector_store/                    # The FAISS mathematical memory
│   ├── product_chunks.index         # Binary encoded tensor index (168K rows)
│   └── product_chunks_metadata.pkl  # Pickled associative arrays for retrieval
│
├── templates/
│   └── index.html                   # HTML template holding chatbot architecture
├── static/
│   ├── css/style.css                # Polished glassmorphic variable-driven CSS
│   └── js/app.js                    # Chat history management and DOM injection
│
├── app.py                   # Heart of the backend exposing REST API and serving files
├── image_search.py          # Dual-pass conditioned BLIP Image pipeline
├── jsonl_processor.py       # Algorithmic JSON streaming script (prevents out-of-memory)
├── embeddings.py            # Converts processed datalakes to FAISS representations
├── llm_reasnor.py           # The LLM orchestrator: Combines semantic lookups + HuggingFace APIs
├── python_test_tools        # Extra testing scripts (quick_test.py, query_faiss.py)
├── venv_linux/              # The isolated python environment resolving dependencies
└── .env                     # Hidden file containing highly secure HF_TOKEN API configurations.
```

---

## 🚀 Installation & Execution

### 1. Requirements

- Python 3.10+
- Linux Operating System (Ubuntu/Debian recommended)
- **Minimum ~8 GB RAM** natively on board (Critical for FAISS memory-loading and CPU running the `BLIP` transformers locally)
- A highly active HuggingFace API key setup to execute remote large-scale LLM processing.

### 2. Environment Setup

Clone this repository and immediately activate your environment sandbox:

```bash
cd /home/msis/Downloads/RAG_Product_Catalog
python3 -m venv venv_linux
source venv_linux/bin/activate
```

Next, forcefully resolve backend python prerequisites involving PyTorch deep learning modules and Flask libraries.

```bash
pip install flask flask-cors faiss-cpu sentence-transformers openai python-dotenv transformers torch pillow
```

Ensure your `.env` configuration file connects properly:
```
# Create or open .env in the project root
HF_TOKEN=hf_your_long_api_key_goes_here
```

### 3. Compiling the Data Graph (Only executed ONCE)

The vector graph is empty natively. Execute these pipeline modules chronologically.

**Stream Amazon Data (Truncated to Top 50K due to API/RAM Limits)**:
```bash
python3 jsonl_processor.py
```
**Vectorize Text Representations**:
```bash
python3 embeddings.py
```

### 4. Startup & Utilization

With memory structured, simply boot the local server port. The program utilizes zero debug interference.

```bash
python app.py
```
Navigate sequentially to **http://127.0.0.1:5000** on your modern web browser.

---

## 🧬 Understanding the User Journey (Query Flow)

**Scenario 1: Standard Text Input**
1. User types *"Give me the specs of Pixel 8 Pro"* into the sticky bar.
2. The asynchronous `app.js` payload targets `POST /api/search`.
3. `llm_reasnor.py` calculates vector embeddings and cross-checks the phrase against the 168k+ vectors leveraging mathematical inner-product indexing.
4. Top ~7 accurate metadata chunks execute extraction arrays.
5. Sent simultaneously via REST format to `meta-llama/Llama-3.2-3B-Instruct`.
6. AI builds humanly conversational text + GUI inserts product image cards inline.

**Scenario 2: Visual Query Image Upload**
1. User presses the `+` attachment button on the keyboard, sliding an image context wrapper visually over the form. 
2. Payload targets `POST /api/search/image` securely as `Multipart/FormData`.
3. Server executes `image_search.py`. Local PC computes neural visual geometry via PyTorch.
4. A highly calculated prompt replaces the image context string entirely behind the scenes.
5. The normal search process continues seamlessly identically! 
 
---

## 🛠️ Advanced Modification Parameters

Developers looking to fine-tune operations can modify global variables internally:

| File Destination | Variable String | Function |
|---|---|---|
| `jsonl_processor.py` | `MAX_RECORDS` | Governs the maximum iterations parsed before saving files reducing runtime bloat. |
| `llm_reasnor.py` | `TOP_K` | Controls quantity of FAISS chunk neighbors. Raising injects more knowledge, lowering speeds up operations safely limits input token cost |
| `image_search.py` | `_BACKGROUND_WORDS` | The dictionary list that is algorithmically scrubbed out using Regex processing to ensure BLIP image captions do not query table/walls in vector domains. |
