#!/usr/bin/env python3
"""Mandarin Apple Podcast → Vocab Listening-Practice Generator.

End-to-end pipeline:
  1. Prompt for an Apple Podcast episode URL
     (e.g. https://podcasts.apple.com/us/podcast/<slug>/id<showId>?i=<episodeId>).
  2. Resolve the episode's audio via Apple's official iTunes Lookup API (match the
     episode by exact trackId == the `i=` value → direct CDN episodeUrl) and
     download it (yt-dlp -x mp3) into ./inputs/. Falls back to yt-dlp's
     ApplePodcasts extractor when the episode predates the lookup window.
  3. Transcribe with Google Chirp 3 (default; pass --stt mai for Azure
     MAI-Transcribe-1.5), with word-level timestamps. Convert Hans → Hant-TW
     via OpenCC. Cache JSON.
  4. Extract N *new* vocab words/phrases (N = --vocab-number, default 40) with
     the OpenAI API (each item carries pinyin, a contextual SSML explanation, a
     plain-text explanation and a short English gloss). Items already in the
     known-vocab store are dropped and the model is asked again for the
     shortfall (--vocab-rounds, default 2 = one follow-up). Cache vocab.json,
     write vocab.tsv, then record the kept items back into the store.
  5. Translate every sentence (Cloud Translate v3) for the playback pairs.
  6. Slice the source audio into ~10-min chunks snapped to sentence ends.
  7. For each sentence containing ≥1 vocab item, render an Azure TTS explanation
     clip = OpenAI's per-vocab SSML explanation(s) + original sentence slice +
     synthetic sentence TTS + English sentence translation, with 500 ms breaks.
     Sentences without vocab are skipped unless --all-sentences is passed; it
     plays them as original slice + English translation + original slice again.
  8. Assemble each chunk:
       original_chunk + 1s + part1 + expl1 + 1s + part2 + expl2 + 1s + … + tail
     and concatenate all chunks (2s between chunks) into outputs/<stem>.mp3.

The language-agnostic pipeline lives in src/common/ytpipeline.py (orchestration)
and src/common/ytcommon.py (library helpers); Apple-podcast download lives in
src/common/applepodcast.py; the Mandarin-specific pieces (OpenCC s2tw conversion,
the OpenAI vocab params, and the voices) live in
src/mandarin/common/langconfig.py, shared with the YouTube converter.

I/O folders (created at invocation cwd):
  inputs/                 - downloaded MP3
  intermediates/<stem>/   - transcript.json, vocab.json, vocab.tsv, tts/, chunks/
  outputs/                - final concatenated study MP3


Known-vocab store (so the same words aren't taught twice):
  src/<lang>/known_vocab.tsv - shared by this script and its sibling converter.
    Seed it from an Anki export, then every run appends what it extracted:
      python3 src/common/vocabstore.py import --lang <lang> <export.txt> --dry-run
      python3 src/common/vocabstore.py import --lang <lang> <export.txt>
      python3 src/common/vocabstore.py check  --lang <lang> intermediates/<stem>/vocab.tsv
      python3 src/common/vocabstore.py forget --lang <lang> <stem>
    Bypass with --no-known-vocab (don't filter) or --no-record-vocab (don't append).

Credentials (next to this script):
  key.json       - {"azSpeechKey": "<Azure Cognitive Services key>",
                    "azSpeechRegion": "<e.g. eastus>",
                    "azSttEndpoint": "<Foundry host for MAI-Transcribe; only for --stt mai,
                                       e.g. https://<resource>.cognitiveservices.azure.com;
                                       optional, else derived from azSpeechRegion>",
                    "gcsBucket": "<GCS bucket for STT staging (default Chirp path)>",
                    "cApi": "<OpenAI API key for vocab extraction>",
                    "cApiBaseUrl": "<Azure OpenAI base URL for vocab extraction>"}
  jumeau-gc.json - Google Cloud service account JSON (used for Chirp STT + Translate v3)

Dependencies:
  pip install -r requirements.txt
  brew install ffmpeg   # pydub MP3 decode; also used by yt-dlp
  python3 applepodcastconverter.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make src/ importable so `from common.ytpipeline import ...` works when the
# script is run directly from this directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.applepodcast import download_apple_podcast  # noqa: E402
from common.ytpipeline import run_pipeline  # noqa: E402
from mandarin.common.langconfig import MANDARIN, mandarin_word_postprocess  # noqa: E402

SCRIPT_DIR = Path(__file__).resolve().parent


def main():
    run_pipeline(
        MANDARIN,
        SCRIPT_DIR,
        downloader=download_apple_podcast,
        url_label="Apple Podcast episode URL",
        word_postprocess=mandarin_word_postprocess,
        description=__doc__,
    )


if __name__ == "__main__":
    main()
