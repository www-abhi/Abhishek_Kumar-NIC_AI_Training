# Offline "e-Office & GFR" Policy Assistant (Local RAG)

An offline chatbot for district officers. It answers administrative questions **only** from the policy documents in `data/` and cites the exact Rule or Section. It runs on the CPU through Ollama, and no external APIs are called.

## Files
| Path | Purpose |
|---|---|
| `NIC_Policy_Assistant.ipynb` | Main deliverable: ingestion, vector index, RAG chain, verification tests (already run, outputs saved) |
| `rag_assistant.py` | Reusable pipeline plus command-line chat |
| `data/gfr_procurement_rules.txt` | GFR procurement and IT assets extract (sample from the case study) |
| `data/eoffice_sop_manual.txt` | NIC e-Office SOP v4.2 (sample from the case study) |
| `vector_store/` | On-disk index: `embeddings.npy` (9 × 768) and `chunks.json` (text and citations) |

## Setup (one time, needs internet)
```
ollama pull qwen2.5:0.5b-instruct
ollama pull nomic-embed-text
pip install numpy requests pandas jupyter      # pypdf optional, for PDF circulars
```
After this, everything runs offline. Check that Ollama is running by opening http://localhost:11434 or running `ollama serve`.

## Run
```
jupyter notebook NIC_Policy_Assistant.ipynb       # step-by-step walkthrough
python rag_assistant.py --rebuild                 # rebuild the index after changing data/
python rag_assistant.py "How long should physical Dak be kept after scanning?"
python rag_assistant.py                           # interactive chat
```

## Design
1. **Ingestion:** reads every `.txt`, `.md` or `.pdf` in `data/` and splits it into one chunk per `Rule N:` or `Section X.Y:` heading, so each chunk carries its exact citation. Long sections, or documents without headings, are split into 800-character windows with 120 characters of overlap.
2. **Vector index:** `nomic-embed-text` embeddings through the local Ollama API, using the `search_document:` and `search_query:` prefixes. The index is a normalised NumPy matrix saved to disk, and search is cosine similarity.
3. **RAG chain:** retrieves the top 3 chunks.
   * **Guard 1:** if the best score is below 0.65, the bot refuses without calling the LLM. In testing, questions that were in scope scored at least 0.70 and out-of-scope ones at most 0.62.
   * It keeps only the chunks within 0.05 of the best score.
   * It uses the strict grounding system prompt from Hint 2, with temperature 0.
   * **Guard 2:** if the model says the answer is missing, the bot returns only the exact refusal sentence.
   * It attaches the citation and the source file name.

## Verification results (qwen2.5:0.5b-instruct, CPU)
| Test | Answer | Result |
|---|---|---|
| Direct fact lookup | Rs. 50,000 (Rule 154) | PASS |
| Multi-condition rule | Physically degaussed or shredded (Rule 196) | PASS |
| Cross-document / SOP | Above Rs. 25,000; unsigned notes are not valid for audit clearance (Section 1.1) | PASS |
| Timeframe | 6 months (Section 4.0) | PASS |
| Hallucination trap (GPF) | "This information is not available in the provided circulars." | PASS |

Each answer takes about 5 seconds on the CPU. Refusals take about 2 seconds because the LLM is not called.

**Known limitation:** an out-of-scope question phrased in the same procurement vocabulary ("open tender enquiry limit") scores like a real question in retrieval. The 0.5B model, and `llama3.2:3b` too, then reuse a figure from a nearby rule. Off-topic questions are refused reliably. The notebook shows this case. To reduce the risk: always show the cited source, use a larger model, or add a reranker.

To change models, edit `LLM_MODEL` at the top of `rag_assistant.py` (for example `qwen2.5:1.5b` or `llama3.2:1b`).
