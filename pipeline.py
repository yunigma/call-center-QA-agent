#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import logging
from itertools import groupby

from asr import transcribe
import llm
from decision import decision_layer, turn_decision

logger = logging.getLogger(__name__)


class CallAnalysisPipeline:

    def analyze(self, audio_path: str) -> dict:
        transcript = transcribe(audio_path)
        logger.info("ASR output: %s", transcript)
        analysis = llm.run_llm(llm.build_prompt(transcript))
        analysis["transcript"] = transcript
        analysis["decision"] = decision_layer(analysis)
        return analysis

    def analyze_diarized(self, audio_path: str) -> list:
        from diarization import diarization as run_diarization, extract_segments

        logger.info("Running diarization...")
        diarization_result = run_diarization(audio_path)

        logger.info("Extracting speaker segments...")
        segments = extract_segments(audio_path, diarization_result)
        logger.info("Extracted %d segments.", len(segments))

        transcribed = []
        for segment_path, speaker in segments:
            transcript = transcribe(segment_path).strip()
            if not transcript:
                continue
            logger.info("[%s] %s", speaker, transcript)
            transcribed.append((speaker, transcript))

        results = []
        for speaker, group in groupby(transcribed, key=lambda x: x[0]):
            full_transcript = " ".join(t for _, t in group)
            logger.info("Full transcript for %s: %s", speaker, full_transcript)
            chunk_analyses = []
            for chunk in llm.split_transcript(full_transcript):
                analysis = llm.run_llm(llm.build_prompt(chunk))
                analysis["transcript"] = chunk
                chunk_analyses.append(analysis)
            results.append({
                "speaker": speaker,
                "transcript": full_transcript,
                "chunks": chunk_analyses,
                "decision": turn_decision(chunk_analyses),
            })

        return results
