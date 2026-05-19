#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Test audio: /Users/yulianigmatulina/Documents/work/projects/call_center_agent/data/4329526_5s.wav
# Test audio conversation: /Users/yulianigmatulina/Documents/work/projects/call_center_agent/data/ubereats_dialogue.flac
# Run:
# python run_agent.py path_to_audio
# conda run -n whisper_env env KMP_DUPLICATE_LIB_OK=TRUE python /Users/yulianigmatulina/Documents/work/projects/call_center_agent/run_agent.py path_to_audio

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Test audio: ./data/customer_call_01_neutral.wav
# Run:
# python run_agent.py path_to_audio
# conda run -n whisper_env env python run_agent.py path_to_audio
# KMP_DUPLICATE_LIB_OK=TRUE --- to avoid the conflict when faster-whisper and torch are both loaded in the same process.

import argparse
import json
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).parent / ".env", override=True)

from asr import transcribe
import llm as llm


def save_output(audio_path, records):
    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(exist_ok=True)
    audioname = Path(audio_path).stem
    output_path = output_dir / f"{audioname}_analysis.json"
    with open(output_path, "w") as f:
        json.dump(records, f, indent=2)
    print(f"\nResults saved to {output_path}")


def split_transcript(text, max_chars=200):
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


def analyze_call(audio_path):
    transcript = transcribe(audio_path)
    print("ASR output:")
    print(transcript)
    analysis = llm.run_llm(llm.build_prompt(transcript))
    analysis["transcript"] = transcript
    return analysis


def analyze_call_diarized(audio_path):
    from utils import diarization, extract_segments
    from itertools import groupby

    print("Running diarization...")
    diarization_result = diarization(audio_path)

    print("Extracting speaker segments to data/segments/...")
    segments = extract_segments(audio_path, diarization_result)
    print(f"Extracted {len(segments)} segments.\n")

    # Transcribe each segment, drop silent ones
    transcribed = []
    for segment_path, speaker in segments:
        transcript = transcribe(segment_path).strip()
        if not transcript:
            continue
        print(f"[{speaker}] {transcript}")
        transcribed.append((speaker, transcript))

    # Merge only consecutive segments from the same speaker
    results = []
    for speaker, group in groupby(transcribed, key=lambda x: x[0]):
        full_transcript = " ".join(t for _, t in group)
        print(f"\n--- Full transcript for {speaker} ---")
        print(full_transcript)
        chunks = split_transcript(full_transcript)
        chunk_analyses = []
        for chunk in chunks:
            analysis = llm.run_llm(llm.build_prompt(chunk))
            analysis["transcript"] = chunk
            chunk_analyses.append(analysis)
        results.append({"speaker": speaker, "transcript": full_transcript, "chunks": chunk_analyses})

    return results


_DECISION_PRIORITY = {"ESCALATE_TO_SUPERVISOR": 2, "RETENTION_WORKFLOW": 1, "NO_ACTION": 0}


def decision_layer(analysis):
    sentiment = analysis.get("sentiment", "").lower()
    confidence = analysis.get("agent_quality_confidence", 0)
    intent = analysis.get("customer_intent", "").lower()

    if sentiment in ("angry", "frustrated", "confused"):
        if isinstance(confidence, (int, float)) and confidence > 0.5:
            return "ESCALATE_TO_SUPERVISOR"
    elif "cancel" in intent:
        return "RETENTION_WORKFLOW"
    return "NO_ACTION"


def turn_decision(chunk_analyses):
    decisions = [decision_layer(c) for c in chunk_analyses]
    return max(decisions, key=lambda d: _DECISION_PRIORITY.get(d, 0))


def main():
    parser = argparse.ArgumentParser(description="Analyze a customer service call.")
    parser.add_argument("audio_path", help="Path to the audio file")
    parser.add_argument("--diarize", action="store_true", help="Apply speaker diarization before analysis")
    args = parser.parse_args()

    if args.diarize:
        results = analyze_call_diarized(args.audio_path)
        for turn in results:
            turn["decision"] = turn_decision(turn["chunks"])
            print(turn)
            print(f"Decision for {turn['speaker']}: {turn['decision']}")
        save_output(args.audio_path, results)
    else:
        analysis = analyze_call(args.audio_path)
        analysis["decision"] = decision_layer(analysis)
        print(analysis)
        print("The overall decision:")
        print(analysis["decision"])
        save_output(args.audio_path, [analysis])


if __name__ == "__main__":
    main()
