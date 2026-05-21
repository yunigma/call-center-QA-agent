#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
from config import SEGMENTS_DIR


def diarization(audio_path):
    from pyannote.audio import Pipeline
    pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1"
        )
    diarization_result = pipeline(audio_path)

    return diarization_result


def extract_segments(audio_path, diarization_segs, output_dir=SEGMENTS_DIR):
    from pydub import AudioSegment
    audio = AudioSegment.from_wav(audio_path)

    os.makedirs(output_dir, exist_ok=True)
    segments = []

    for i, (turn, _, speaker) in enumerate(
        diarization_segs.itertracks(yield_label=True)
    ):
        start_ms = int(turn.start * 1000)
        end_ms = int(turn.end * 1000)

        segment = audio[start_ms:end_ms]

        audioname = os.path.basename(audio_path).split('.')[0]
        filename = f"{audioname}_{speaker}_{i}.wav"
        filepath = os.path.join(output_dir, filename)
        segment.export(filepath, format="wav")
        segments.append((filepath, speaker))

    return segments
