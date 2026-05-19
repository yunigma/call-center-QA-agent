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
├── asr.py
├── llm.py
├── run_agent.py
├── utils.py
├── data/
├── output/
├── requirements.txt
└── README.md
```

---

## Installation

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

```
conda run -n env_name env KMP_DUPLICATE_LIB_OK=TRUE python run_agent.py path_to_audio --diarize
```
