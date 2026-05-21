#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Run:
# python run_agent.py path_to_audio
# conda run -n whisper_env env KMP_DUPLICATE_LIB_OK=TRUE python run_agent.py path_to_audio

import argparse
import json
import logging
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).parent / ".env", override=True)

logging.basicConfig(level=logging.INFO, format="%(message)s")

from pipeline import CallAnalysisPipeline


def save_output(audio_path, records):
    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / f"{Path(audio_path).stem}_analysis.json"
    with open(output_path, "w") as f:
        json.dump(records, f, indent=2)
    print(f"\nResults saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Analyze a customer service call.")
    parser.add_argument("audio_path", help="Path to the audio file")
    parser.add_argument("--diarize", action="store_true", help="Apply speaker diarization before analysis")
    args = parser.parse_args()

    pipeline = CallAnalysisPipeline()

    if args.diarize:
        results = pipeline.analyze_diarized(args.audio_path)
        for turn in results:
            print(turn)
            print(f"Decision for {turn['speaker']}: {turn['decision']}")
        save_output(args.audio_path, results)
    else:
        analysis = pipeline.analyze(args.audio_path)
        print(analysis)
        print(f"The overall decision: {analysis['decision']}")
        save_output(args.audio_path, [analysis])


if __name__ == "__main__":
    main()
