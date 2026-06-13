# Meeting Summarizer

An AI-powered meeting summarization system that processes Google Meet transcripts and produces structured, encrypted PDF summaries. Built with continual learning — the model improves with each meeting processed.

---

## Features

- **Extractive + Abstractive Summarization** — hybrid pipeline combining TF-IDF, TextRank, and an LLM (MLX on Apple Silicon)
- **Continual Learning** — incremental online training updates speaker roles, keyword models, and quality classifiers with every run
- **Speaker Role Detection** — auto-classifies speakers as Technical, Management, Coordination, or Platform
- **AES-256-CBC Encryption** — transcripts and summaries are encrypted end-to-end
- **PDF Output** — premium-styled PDF summaries with timestamps and speaker attribution
- **MongoDB Integration** — job queue backed by MongoDB Atlas (or a local mock for dev)
- **JavaScript SDK** — drop-in browser SDK (`MinuteMakerSDK.js`) for frontend integration

---

## Project Structure

```
meeting-summarizer/
├── src/
│   ├── pipeline/             # Core NLP pipeline
│   │   ├── continual_pipeline.py   # Main summarization + training loop
│   │   ├── step1_loader.py         # Transcript loader & sorter
│   │   └── model_registry.py       # Model versioning & checkpointing
│   ├── worker/               # Backend job worker
│   │   ├── backend_worker.py       # Polls DB, runs pipeline, submits results
│   │   └── database_connector.py   # MongoDB + MockDB adapters
│   ├── security/             # Encryption layer
│   │   ├── encryption_manager.py   # AES-256-CBC encrypt/decrypt
│   │   └── crypto_utils.py         # Low-level crypto helpers
│   ├── data_prep/            # Data utilities
│   │   ├── json_parser.py          # Google Meet JSON transcript parser
│   │   └── text_cleaner.py         # Text normalization & filler removal
│   └── MinuteMakerSDK.js     # Browser SDK for frontend integration
├── scripts/                  # Utility & data generation scripts
│   ├── generate_messy_transcript.py
│   ├── generate_valid_upload.py
│   ├── encrypt_labeled_raw.py
│   └── fetch_specific_doc.py
├── tests/                    # Integration & API tests
│   ├── test_api.py
│   ├── check_db_status.py
│   └── verify_summary_blob.py
├── data/
│   └── raw/                  # Input transcripts (JSON)
├── models/                   # Saved model weights & registry
├── outputs/                  # Generated summaries (gitignored)
├── logs/                     # Training logs & TensorBoard events
├── config.yaml               # Full pipeline configuration
├── requirements.txt          # Python dependencies
├── environment.yml           # Conda environment
├── .env.example              # Environment variable template
└── start_worker.sh           # Production worker launcher
```

---

## Quick Start

### 1. Clone & set up environment

```bash
git clone https://github.com/your-username/meeting-summarizer.git
cd meeting-summarizer

# Using conda (recommended — Apple Silicon optimized)
conda env create -f environment.yml
conda activate meeting-summarizer

# Or using pip
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env with your MongoDB URI, encryption key, and API keys
```

### 3. Run the summarization pipeline directly

```bash
python -m src.pipeline.continual_pipeline path/to/transcript.json
```

### 4. Start the backend worker (polls MongoDB for jobs)

```bash
./start_worker.sh
# or
python src/worker/backend_worker.py
```

---

## Input Format

The pipeline accepts Google Meet-style JSON transcripts:

```json
[
  { "start": 0.0,  "speaker": "Alice", "text": "Let's discuss the Q4 roadmap." },
  { "start": 5.2,  "speaker": "Bob",   "text": "I think we should prioritize the API migration." },
  { "start": 12.8, "speaker": "Alice", "text": "Agreed. Timeline?" }
]
```

---

## Frontend SDK

Include `src/MinuteMakerSDK.js` in your frontend project:

```js
import { MinuteMakerSDK } from './MinuteMakerSDK.js';

const sdk = new MinuteMakerSDK(
  'https://your-app.onrender.com',
  'YourExact32CharacterSecretKeyHere',
  'your_api_key'
);

// Upload transcript for summarization
await sdk.uploadTranscript(meetingId, transcriptJson);

// Retrieve completed summary
const summary = await sdk.getSummary(meetingId);
```

---

## Configuration

All pipeline settings are controlled via `config.yaml`:

| Section | Key settings |
|---|---|
| `model` | Base model, sequence length, dropout |
| `training` | Learning rate, batch size, epochs, early stopping |
| `heuristics` | Method weights (TF-IDF, TextRank, position, etc.) |
| `inference` | Batch size, chunking, output formatting |
| `hardware` | Device (`mps` for Apple Silicon), RAM targets |

---

## Tech Stack

| Component | Technology |
|---|---|
| NLP Models | DistilBERT (extractive), MLX-LM / Mistral (abstractive) |
| ML Framework | PyTorch + Hugging Face Transformers |
| Apple Silicon | MPS backend + MLX for on-device inference |
| Continual Learning | SGD with partial_fit (sklearn), incremental Naive Bayes |
| Encryption | AES-256-CBC (Python `cryptography`, JS WebCrypto API) |
| Database | MongoDB Atlas (production) / JSON file mock (dev) |
| PDF Generation | fpdf2 |
| Backend | Flask + Render |

---

## License

MIT
