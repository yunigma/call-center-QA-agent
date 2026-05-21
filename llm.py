#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import re
import json
import logging
import os

logger = logging.getLogger(__name__)

EXPECTED_FIELDS = {"summary", "customer_intent", "sentiment", "agent_quality_confidence"}


def _parse_json(raw):
    # Scan backwards so we pick the last (actual) JSON block, not an echoed example
    for m in reversed(list(re.finditer(r"\{", raw))):
        try:
            obj, _ = json.JSONDecoder().raw_decode(raw[m.start():])
            return obj
        except json.JSONDecodeError:
            continue
    logger.warning("LLM returned no parseable JSON. Raw output: %r", raw)
    return {}

BACKEND = os.environ.get("LLM_BACKEND", "qwen")  # "claude", "groq", or "qwen"

# --- Claude backend ---
def _run_claude(prompt):
    import anthropic
    client = anthropic.Anthropic()
    message = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=512,
        messages=[{"role": "user", "content": prompt}],
    )
    raw = message.content[0].text
    return _parse_json(raw)


# --- Groq backend ---
def _run_groq(prompt):
    import requests
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    response = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={"model": "llama-3.1-8b-instant", "max_tokens": 512,
              "messages": [{"role": "user", "content": prompt}]},
    )
    response.raise_for_status()
    raw = response.json()["choices"][0]["message"]["content"]
    return _parse_json(raw)


# --- Qwen backend (optional, requires torch + transformers) ---
_qwen_tokenizer = None
_qwen_model = None

def _get_qwen_model():
    global _qwen_tokenizer, _qwen_model
    if _qwen_model is None:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        # model_name = "Qwen/Qwen2-7B-Instruct"
        model_name = "Qwen/Qwen2.5-0.5B-Instruct"
        _qwen_tokenizer = AutoTokenizer.from_pretrained(model_name)
        _qwen_model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    dtype="auto",
                    device_map="cpu",
                    low_cpu_mem_usage=True,
                    attn_implementation="eager",
                    )
    return _qwen_tokenizer, _qwen_model

def _run_qwen(prompt):
    tokenizer, model = _get_qwen_model()
    inputs = tokenizer(prompt, return_tensors="pt")
    input_len = inputs["input_ids"].shape[1]
    outputs = model.generate(**inputs, max_new_tokens=300)
    raw = tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True)
    return _parse_json(raw)


# --- Shared ---
from config import MAX_CHUNK_CHARS


def split_transcript(text, max_chars=MAX_CHUNK_CHARS):
    if len(text) <= max_chars:
        return [text]
    chunks, current, current_len = [], [], 0
    for word in text.split():
        word_len = len(word) + (1 if current else 0)
        if current_len + word_len > max_chars:
            chunks.append(" ".join(current))
            current, current_len = [word], len(word)
        else:
            current.append(word)
            current_len += word_len
    if current:
        chunks.append(" ".join(current))
    return chunks


def build_prompt(transcript):
    return f"""You are an AI assistant analyzing customer service calls.

Transcript:
{transcript}

Return a JSON with:
- summary (short)
- customer_intent (one sentence)
- sentiment (happy, angry, frustrated, confused, neutral)
- agent_quality_confidence (from 0.0 to 1.0)

Only return valid JSON, no extra text."""


def run_llm(prompt):
    if BACKEND == "qwen":
        result = _run_qwen(prompt)
    elif BACKEND == "groq":
        result = _run_groq(prompt)
    else:
        result = _run_claude(prompt)
    missing = EXPECTED_FIELDS - result.keys()
    if missing:
        logger.warning("LLM response missing fields: %s", missing)
    return result
