# Smart Call QA Agent

E2E speech intelligence demo pipeline for automated customer-call analysis using ASR and LLM-based semantic understanding, speaker diarization, and rule-based orchestration.

---

## Overview

This demo project demonstrates a realistic conversational AI workflow for customer-support call analysis.

The system processes raw audio recordings and produces:

* speaker-separated transcripts
* structured semantic analysis
* sentiment detection
* escalation recommendations
* automated decision routing

The goal is to simulate a lightweight production-oriented speech analytics pipeline similar to systems used in:

* call-center QA
* conversational AI
* customer-support automation
* speech intelligence platforms

---

## Pipeline Architecture

```text
Audio Call
   ↓
Speaker Diarization (pyannote.audio)
   ↓
Speaker-separated audio segments
   ↓
ASR (Whisper)
   ↓
Structured transcript
   ↓
LLM semantic analysis
   ↓
JSON output
   ↓
Decision / escalation layer
```

---

## Example Output

### Input Transcript

```text
[CUSTOMER]
I want to cancel my subscription because the service quality is poor.

[AGENT]
I’m sorry to hear that. Let me see what I can do.
```

### Generated JSON

```json
{
  "summary": "Customer requests cancellation due to dissatisfaction with service quality.",
  "customer_intent": "Cancel subscription",
  "sentiment": "negative",
  "confidence": 0.91,
  "decision": "RETENTION_WORKFLOW"
}
```

---

## Repository Structure

```text
call-center-QA-agent/
│
├── api.py  ← API endpoint
├── asr.py  ← transcribe
├── config.py
├── decision.py  ← decision_layer, turn_decision
├── diarization.py  ← diarization, extract_segments
├── llm.py  ← backends
├── pipeline.py  ← CallAnalysisPipeline class (analyze / analyze_diarized)
├── run_agent.py  ← thin CLI entry point
├── data/
├── output/
├── requirements.txt
└── README.md
```

---

## Installation

```
conda create -n env_name python=3.11
conda activate env_name
```

```bash
git clone <repo-url>
cd call-center-QA-agent

pip install -r requirements.txt
```

---

## Environment Variables

In case, you want to use Anthropic or Groq LLM, create a `.env` file:

```bash
GROQ_API_KEY=your_key_here
HF_TOKEN=your_huggingface_token
```

---

## Running the Pipeline

With CLI

```
# Non-diarized
conda run -n env_name env KMP_DUPLICATE_LIB_OK=TRUE python run_agent.py path_to_audio

# Diarized
conda run -n env_name env KMP_DUPLICATE_LIB_OK=TRUE python run_agent.py path_to_audio --diarize
```

With a simple API

To test from the command line:

```
# Non-diarized
curl -X POST http://localhost:8000/analyze \
   -F "file=@data/customer_call_02_angry.wav" 

# Diarized
curl -X POST http://localhost:8000/analyze/diarized \
   -F "file=@data/ubereats_dialogue_01.wav"
```

To run the server:
```
  conda run -n env_name env KMP_DUPLICATE_LIB_OK=TRUE uvicorn api:app --host 0.0.0.0 --port 8000 2>&1 & sleep 6 && curl -s http://localhost:8000/openapi.json
```
