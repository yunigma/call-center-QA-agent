#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Test audio: ./data/customer_call_01_neutral.wav
# Run:
# python run_agent.py path_to_audio
# conda run -n whisper_env env python run_agent.py path_to_audio
# KMP_DUPLICATE_LIB_OK=TRUE --- to avoid the conflict when faster-whisper and torch are both loaded in the same process.

import argparse
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).parent / ".env", override=True)

from asr import transcribe
import llm as llm


def analyze_call(audio_path):
    transcript = transcribe(audio_path)
    print("ASR output:")
    print(transcript)
    prompt = llm.build_prompt(transcript)
    return llm.run_llm(prompt)


def decision_layer(analysis):
    if analysis["sentiment"] == "angry" or analysis["sentiment"] == "frustrated" or analysis["sentiment"] == "confused":
        if analysis["agent_quality_confidence"] > 0.6:
            return "ESCALATE_TO_SUPERVISOR"
    elif "cancel" in analysis["customer_intent"].lower():
        return "RETENTION_WORKFLOW"
    else:
        return "NO_ACTION"


def main():
    parser = argparse.ArgumentParser(description="Analyze a customer service call.")
    parser.add_argument("audio_path", help="Path to the audio file")
    args = parser.parse_args()

    analysis = analyze_call(args.audio_path)
    print(analysis)
    print("The overall decision:")
    print(decision_layer(analysis))


if __name__ == "__main__":
    main()
