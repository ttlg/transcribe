#!/usr/bin/env python3
"""AI transcription CLI powered by Gemini."""

import argparse
import json
import math
import mimetypes
import os
import sys
import time
from pathlib import Path

import yaml

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TOKENS_PER_SECOND = 32
INLINE_SIZE_LIMIT = 20 * 1024 * 1024  # 20 MB

MODELS = {
    "flash-lite": "gemini-2.5-flash-lite",
    "flash": "gemini-2.0-flash",
    "pro": "gemini-2.5-pro",
}

WHISPER_MODELS = ["tiny", "base", "small", "medium", "large", "turbo"]

# Pricing per 1M tokens (input_audio, output_text)
PRICING = {
    "flash-lite": (0.30, 0.40),
    "flash": (0.70, 0.40),
    "pro": (1.25, 10.00),
}

AUDIO_MIME_MAP = {
    ".mp3": "audio/mp3",
    ".wav": "audio/wav",
    ".flac": "audio/flac",
    ".aac": "audio/aac",
    ".ogg": "audio/ogg",
    ".m4a": "audio/m4a",
    ".aiff": "audio/aiff",
    ".opus": "audio/opus",
    ".webm": "audio/webm",
    ".mp4": "audio/mp4",
    ".mpga": "audio/mpeg",
    ".mpeg": "audio/mpeg",
}

PRESETS_PATH = Path(__file__).parent.parent / "presets.yml"

# ---------------------------------------------------------------------------
# JSON schema for structured output
# ---------------------------------------------------------------------------


def build_response_schema(*, speakers: bool, word_timestamps: bool) -> dict:
    """Build JSON schema for Gemini structured output."""
    word_props = {
        "word": {"type": "STRING"},
    }
    if word_timestamps:
        word_props["start"] = {"type": "NUMBER"}
        word_props["end"] = {"type": "NUMBER"}

    segment_props = {
        "start": {"type": "NUMBER"},
        "end": {"type": "NUMBER"},
        "text": {"type": "STRING"},
    }
    if speakers:
        segment_props["speaker"] = {"type": "STRING"}
    if word_timestamps:
        segment_props["words"] = {
            "type": "ARRAY",
            "items": {"type": "OBJECT", "properties": word_props, "required": list(word_props.keys())},
        }

    return {
        "type": "OBJECT",
        "properties": {
            "language": {"type": "STRING"},
            "segments": {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "properties": segment_props,
                    "required": list(segment_props.keys()),
                },
            },
        },
        "required": ["language", "segments"],
    }


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------


def build_prompt(
    *,
    speakers: bool = False,
    num_speakers: int | None = None,
    timestamps: str | None = None,
    language: str | None = None,
    translate: str | None = None,
    vocabulary: list[str] | None = None,
) -> str:
    parts = [
        "Transcribe this audio verbatim. Output every spoken word faithfully.",
        "Include natural punctuation and capitalization.",
    ]

    if speakers:
        if num_speakers:
            parts.append(
                f"There are {num_speakers} speakers. Identify each speaker and label them as SPEAKER_1, SPEAKER_2, etc."
            )
        else:
            parts.append(
                "Identify each speaker and label them as SPEAKER_1, SPEAKER_2, etc."
            )

    if timestamps == "word":
        parts.append(
            "Include start and end timestamps (in seconds, as decimal numbers) for each segment AND each word."
        )
    elif timestamps == "segment":
        parts.append(
            "Include start and end timestamps (in seconds, as decimal numbers) for each segment."
        )

    if language:
        parts.append(f"The audio is in {language}.")

    if translate:
        parts.append(f"Translate the transcription into {translate}.")

    if vocabulary:
        terms = ", ".join(vocabulary)
        parts.append(f"The following terms may appear in the audio: {terms}.")

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Audio helpers
# ---------------------------------------------------------------------------


def detect_mime(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in AUDIO_MIME_MAP:
        return AUDIO_MIME_MAP[ext]
    mime, _ = mimetypes.guess_type(str(path))
    if mime and mime.startswith("audio/"):
        return mime
    return "audio/mp3"


def get_audio_duration(path: Path) -> float | None:
    """Try to get duration via ffprobe. Returns seconds or None."""
    import subprocess

    try:
        r = subprocess.run(
            [
                "ffprobe",
                "-v", "quiet",
                "-show_entries", "format=duration",
                "-of", "csv=p=0",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if r.returncode == 0 and r.stdout.strip():
            return float(r.stdout.strip())
    except (FileNotFoundError, ValueError, subprocess.TimeoutExpired):
        pass
    return None


def estimate_tokens(duration_seconds: float) -> int:
    return int(math.ceil(duration_seconds * TOKENS_PER_SECOND))


# ---------------------------------------------------------------------------
# Gemini API
# ---------------------------------------------------------------------------


def transcribe_audio(
    file_path: Path,
    *,
    model_key: str = "flash",
    speakers: bool = False,
    num_speakers: int | None = None,
    timestamps: str | None = None,
    language: str | None = None,
    translate: str | None = None,
    vocabulary: list[str] | None = None,
    verbose: bool = False,
) -> dict:
    """Transcribe an audio file via Gemini API. Returns parsed JSON dict."""
    from google import genai
    from google.genai import types

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        print("Error: GEMINI_API_KEY or GOOGLE_API_KEY environment variable required.", file=sys.stderr)
        sys.exit(1)

    client = genai.Client(api_key=api_key)
    model_id = MODELS[model_key]
    mime = detect_mime(file_path)
    file_size = file_path.stat().st_size

    if verbose:
        print(f"  Model: {model_id}", file=sys.stderr)
        print(f"  File: {file_path} ({file_size / 1024 / 1024:.1f} MB, {mime})", file=sys.stderr)

    # Upload via File API or inline
    if file_size > INLINE_SIZE_LIMIT:
        if verbose:
            print(f"  Uploading via File API...", file=sys.stderr)
        uploaded = client.files.upload(file=str(file_path))
        # Wait for processing
        while uploaded.state and uploaded.state.name == "PROCESSING":
            time.sleep(2)
            uploaded = client.files.get(name=uploaded.name)
        audio_part = uploaded
    else:
        audio_data = file_path.read_bytes()
        audio_part = types.Part.from_bytes(data=audio_data, mime_type=mime)

    prompt = build_prompt(
        speakers=speakers,
        num_speakers=num_speakers,
        timestamps=timestamps,
        language=language,
        translate=translate,
        vocabulary=vocabulary,
    )

    word_ts = timestamps == "word"
    schema = build_response_schema(speakers=speakers, word_timestamps=word_ts)

    if verbose:
        print(f"  Calling Gemini...", file=sys.stderr)

    response = client.models.generate_content(
        model=model_id,
        contents=[prompt, audio_part],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=schema,
        ),
    )

    try:
        result = json.loads(response.text)
    except (json.JSONDecodeError, AttributeError) as e:
        print(f"Error: Failed to parse Gemini response: {e}", file=sys.stderr)
        if hasattr(response, "text"):
            print(f"Raw response:\n{response.text[:2000]}", file=sys.stderr)
        sys.exit(1)

    # Attach metadata
    duration = get_audio_duration(file_path)
    usage = getattr(response, "usage_metadata", None)
    result["metadata"] = {
        "file": str(file_path),
        "duration": duration,
        "language": result.get("language", "unknown"),
        "model": model_id,
        "speakers": len(set(s.get("speaker", "") for s in result.get("segments", []) if s.get("speaker"))),
    }
    if usage:
        result["metadata"]["tokens"] = {
            "input": getattr(usage, "prompt_token_count", None),
            "output": getattr(usage, "candidates_token_count", None),
        }

    return result


# ---------------------------------------------------------------------------
# Whisper (local)
# ---------------------------------------------------------------------------


def transcribe_whisper(
    file_path: Path,
    *,
    whisper_model: str = "turbo",
    language: str | None = None,
    translate: str | None = None,
    word_timestamps: bool = False,
    verbose: bool = False,
) -> dict:
    """Transcribe an audio file via OpenAI Whisper CLI (local). Returns parsed dict."""
    import subprocess
    import tempfile

    if verbose:
        print(f"  Whisper model: {whisper_model}", file=sys.stderr)
        print(f"  File: {file_path}", file=sys.stderr)

    with tempfile.TemporaryDirectory() as tmpdir:
        cmd = [
            "whisper", str(file_path),
            "--model", whisper_model,
            "--output_format", "json",
            "--output_dir", tmpdir,
            "--verbose", "False",
        ]
        if language:
            cmd.extend(["--language", language])
        if translate:
            cmd.extend(["--task", "translate"])
        if word_timestamps:
            cmd.extend(["--word_timestamps", "True"])

        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            print(f"Error: Whisper failed: {r.stderr}", file=sys.stderr)
            sys.exit(1)

        # Find the JSON output
        json_files = list(Path(tmpdir).glob("*.json"))
        if not json_files:
            print("Error: Whisper produced no JSON output", file=sys.stderr)
            sys.exit(1)

        with open(json_files[0]) as f:
            result = json.load(f)

    segments = []
    for seg in result.get("segments", []):
        entry: dict = {
            "start": seg["start"],
            "end": seg["end"],
            "text": seg["text"].strip(),
        }
        if word_timestamps and "words" in seg:
            entry["words"] = [
                {"word": w["word"].strip(), "start": w["start"], "end": w["end"]}
                for w in seg["words"]
            ]
        segments.append(entry)

    detected_lang = result.get("language", "unknown")
    duration = get_audio_duration(file_path)

    return {
        "language": detected_lang,
        "segments": segments,
        "metadata": {
            "file": str(file_path),
            "duration": duration,
            "language": detected_lang,
            "model": f"whisper-{whisper_model}",
            "speakers": 0,
        },
    }


# ---------------------------------------------------------------------------
# Format converters
# ---------------------------------------------------------------------------


def _ts(seconds: float) -> str:
    """Format seconds to HH:MM:SS,mmm (SRT style)."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int(round((seconds % 1) * 1000))
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _ts_vtt(seconds: float) -> str:
    """Format seconds to HH:MM:SS.mmm (VTT style)."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int(round((seconds % 1) * 1000))
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def format_srt(data: dict) -> str:
    lines = []
    for i, seg in enumerate(data.get("segments", []), 1):
        start = _ts(seg.get("start", 0))
        end = _ts(seg.get("end", 0))
        text = seg.get("text", "")
        speaker = seg.get("speaker")
        if speaker:
            text = f"[{speaker}] {text}"
        lines.append(f"{i}\n{start} --> {end}\n{text}\n")
    return "\n".join(lines)


def format_vtt(data: dict) -> str:
    lines = ["WEBVTT", ""]
    for seg in data.get("segments", []):
        start = _ts_vtt(seg.get("start", 0))
        end = _ts_vtt(seg.get("end", 0))
        text = seg.get("text", "")
        speaker = seg.get("speaker")
        if speaker:
            text = f"<v {speaker}>{text}"
        lines.append(f"{start} --> {end}\n{text}\n")
    return "\n".join(lines)


def format_txt(data: dict) -> str:
    lines = []
    has_speakers = any(s.get("speaker") for s in data.get("segments", []))
    current_speaker = None
    for seg in data.get("segments", []):
        text = seg.get("text", "")
        speaker = seg.get("speaker")
        if has_speakers and speaker:
            if speaker != current_speaker:
                if current_speaker is not None:
                    lines.append("")
                lines.append(f"{speaker}:")
                current_speaker = speaker
            lines.append(text)
        else:
            lines.append(text)
    return "\n".join(lines) + "\n"


def format_json(data: dict) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2) + "\n"


FORMATTERS = {
    "txt": format_txt,
    "srt": format_srt,
    "vtt": format_vtt,
    "json": format_json,
}

FORMAT_EXT = {
    "txt": ".txt",
    "srt": ".srt",
    "vtt": ".vtt",
    "json": ".json",
}


# ---------------------------------------------------------------------------
# Cost estimation
# ---------------------------------------------------------------------------


def estimate_cost(file_path: Path, model_key: str) -> None:
    duration = get_audio_duration(file_path)
    if duration is None:
        file_size = file_path.stat().st_size
        # Rough estimate: assume ~128kbps
        duration = file_size / (128 * 1024 / 8)
        print(f"  Duration: ~{duration:.0f}s (estimated from file size)", file=sys.stderr)
    else:
        print(f"  Duration: {duration:.1f}s ({duration / 60:.1f} min)", file=sys.stderr)

    input_tokens = estimate_tokens(duration)
    # Rough estimate: ~1 output token per 2 audio tokens
    output_tokens = input_tokens // 2

    audio_price, text_price = PRICING[model_key]
    input_cost = input_tokens / 1_000_000 * audio_price
    output_cost = output_tokens / 1_000_000 * text_price
    total = input_cost + output_cost

    print(f"  Model: {model_key} ({MODELS[model_key]})", file=sys.stderr)
    print(f"  Input tokens: {input_tokens:,} (~${input_cost:.4f})", file=sys.stderr)
    print(f"  Output tokens: ~{output_tokens:,} (~${output_cost:.4f})", file=sys.stderr)
    print(f"  Estimated cost: ${total:.4f}", file=sys.stderr)


# ---------------------------------------------------------------------------
# Presets
# ---------------------------------------------------------------------------


def load_presets() -> dict:
    if PRESETS_PATH.exists():
        with open(PRESETS_PATH) as f:
            return yaml.safe_load(f) or {}
    return {}


def apply_preset(args: argparse.Namespace, preset_name: str) -> argparse.Namespace:
    presets = load_presets()
    if preset_name not in presets:
        print(f"Error: Unknown preset '{preset_name}'. Available: {', '.join(presets.keys())}", file=sys.stderr)
        sys.exit(1)
    preset = presets[preset_name]
    # Only apply preset values for args that weren't explicitly set
    for key, value in preset.items():
        if key == "format":
            key = "output_format"
        if getattr(args, key, None) is None:
            setattr(args, key, value)
    return args


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def save_output(data: dict, fmt: str, output_path: Path | None, input_path: Path) -> None:
    formatter = FORMATTERS[fmt]
    text = formatter(data)

    if output_path is not None and str(output_path) == "-":
        sys.stdout.write(text)
        return

    if output_path is None:
        # Default: same directory as input, same name, new extension
        out = input_path.with_suffix(FORMAT_EXT[fmt])
    elif output_path.is_dir():
        out = output_path / (input_path.stem + FORMAT_EXT[fmt])
    else:
        out = output_path

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"  Saved: {out}", file=sys.stderr)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        prog="transcribe",
        description="AI transcription CLI powered by Gemini",
    )
    parser.add_argument("files", nargs="*", help="Audio file(s) to transcribe. Use - for stdin.")
    parser.add_argument("-f", "--format", dest="output_format", default=None,
                        choices=["txt", "srt", "vtt", "json", "all"],
                        help="Output format (default: txt)")
    parser.add_argument("-o", "--output", default=None,
                        help="Output path: file, directory, or - for stdout")
    parser.add_argument("-m", "--model", default=None,
                        choices=list(MODELS.keys()),
                        help="Model (default: flash)")
    parser.add_argument("-w", "--whisper", default="turbo",
                        choices=WHISPER_MODELS, metavar="MODEL",
                        help="Whisper model (default: turbo). MODEL: tiny, base, small, medium, large, turbo")
    parser.add_argument("--gemini", action="store_true", default=False,
                        help="Use Gemini API instead of Whisper")
    parser.add_argument("-p", "--preset", default=None,
                        help="Preset name (meeting, lecture, podcast, etc.)")

    group = parser.add_argument_group("transcription options")
    group.add_argument("--speakers", action="store_true", default=None,
                       help="Enable speaker diarization")
    group.add_argument("--num-speakers", type=int, default=None,
                       help="Hint for number of speakers")
    group.add_argument("--timestamps", nargs="?", const="segment", default=None,
                        choices=["segment", "word"],
                        help="Add timestamps (default: segment)")
    group.add_argument("--language", default=None,
                       help="Audio language (auto-detected if omitted)")
    group.add_argument("--translate", default=None,
                       help="Translate output to this language")
    group.add_argument("--vocabulary", default=None,
                       help="Comma-separated vocabulary hints")

    parser.add_argument("--estimate", action="store_true",
                        help="Estimate cost without transcribing")
    parser.add_argument("--presets", action="store_true",
                        help="List available presets")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="Verbose output")

    args = parser.parse_args()

    # List presets
    if args.presets:
        presets = load_presets()
        for name, conf in presets.items():
            desc = ", ".join(f"{k}={v}" for k, v in conf.items())
            print(f"  {name}: {desc}")
        return

    if not args.files:
        parser.error("the following arguments are required: files")

    # Apply preset (before defaults)
    if args.preset:
        args = apply_preset(args, args.preset)

    # Apply defaults for unset values
    if args.model is None:
        args.model = "flash"
    if args.output_format is None:
        args.output_format = "txt"

    # Parse vocabulary
    vocab = None
    if args.vocabulary:
        vocab = [v.strip() for v in args.vocabulary.split(",") if v.strip()]

    # Handle stdin
    files = []
    for f in args.files:
        if f == "-":
            import tempfile
            tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            tmp.write(sys.stdin.buffer.read())
            tmp.close()
            files.append(Path(tmp.name))
        else:
            p = Path(f)
            if not p.exists():
                print(f"Error: File not found: {f}", file=sys.stderr)
                sys.exit(1)
            files.append(p)

    output_path = None
    if args.output:
        if args.output == "-":
            output_path = Path("-")
        else:
            output_path = Path(args.output)

    # Determine output formats
    formats = list(FORMATTERS.keys()) if args.output_format == "all" else [args.output_format]

    for file_path in files:
        print(f"Transcribing: {file_path.name}", file=sys.stderr)

        if args.estimate:
            if args.gemini:
                estimate_cost(file_path, args.model)
            else:
                print("  Whisper is free (local). $0.00", file=sys.stderr)
            continue

        if args.gemini:
            result = transcribe_audio(
                file_path,
                model_key=args.model,
                speakers=bool(args.speakers),
                num_speakers=args.num_speakers,
                timestamps=args.timestamps,
                language=args.language,
                translate=args.translate,
                vocabulary=vocab,
                verbose=args.verbose,
            )
        else:
            result = transcribe_whisper(
                file_path,
                whisper_model=args.whisper,
                language=args.language,
                translate=args.translate,
                word_timestamps=(args.timestamps == "word"),
                verbose=args.verbose,
            )

        for fmt in formats:
            save_output(result, fmt, output_path, file_path)

    # Clean up stdin temp files
    for f in args.files:
        if f == "-":
            for fp in files:
                if str(fp).startswith("/tmp/") or str(fp).startswith("/var/"):
                    try:
                        fp.unlink()
                    except OSError:
                        pass


if __name__ == "__main__":
    main()
