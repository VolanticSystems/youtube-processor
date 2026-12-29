# YouTube Processor

[![tests](https://github.com/VolanticSystems/youtube-processor/actions/workflows/tests.yml/badge.svg)](https://github.com/VolanticSystems/youtube-processor/actions/workflows/tests.yml)

Turns long videos (lectures, interviews, panel discussions, meetings) into study material you can navigate: a structured summary in which every point links to the moment it was made, plus a clean, readable transcript.

It runs on your own machine as a small web app. Paste a YouTube link, and the result is saved to a library of ordinary files on disk.

![The library page, with a box for a YouTube link and the processed videos by category](docs/library.png)

## What you get

For each video:

- **A summary** with sections and bullet points. Every one carries a timestamp that opens the video at that moment.
- **A cleaned-up transcript**, with filler words removed and paragraphs added, next to the unedited original.
- **A player page** for the downloaded video, with English subtitles. Clicking a timestamp in the summary jumps the player to it.
- **A shareable copy** of the summary: one HTML file that works without the app.

![The top of a finished summary, with an overview and linked timestamps](docs/summary.png)

## Quick start

You need:

- Python 3.12
- [ffmpeg](https://ffmpeg.org/) and [Node.js](https://nodejs.org/) on your `PATH`
- Firefox, signed in to YouTube. The app reads its cookies, because YouTube often refuses anonymous requests.
- An [OpenRouter](https://openrouter.ai/) API key. Processing a video makes paid calls to a language model.

```
git clone https://github.com/VolanticSystems/youtube-processor.git
cd youtube-processor
python -m venv venv
```

Activate the environment with `venv\Scripts\activate` on Windows, or `source venv/bin/activate` elsewhere. Then:

```
pip install -r requirements.txt
```

Save your API key as the only line in this file, inside your home folder:

```
.config/openrouter/youtube_processor_key.txt
```

Start the app and open <http://localhost:5000>:

```
python app.py
```

The Settings page shows whether the key and ffmpeg were found.

The app is developed and used on Windows. It has not been tested on macOS or Linux.

## How it works

1. **Fetch.** `yt-dlp` gets the video's details, chapters and captions.
2. **Split.** If the author provided at least three chapters, starting within the first minute, the summary follows them. Otherwise the transcript is cut into 15-minute pieces.
3. **Summarize.** A language model works through one piece at a time.
4. **Join.** Each piece also sees a minute of transcript on either side and the last points already written, so a thought that crosses a boundary is finished once, not lost or repeated.
5. **Overview.** A final pass writes the introduction from the finished sections and the opening of the transcript.

### Why it works in pieces

Given a two-hour transcript in one go, a model tends to write what looks like a complete summary and stop, leaving the end of the video out. Working in pieces makes full coverage a property of the design instead of something to hope for.

The same thinking applies elsewhere. Whatever can be done reliably in code is not left to the model:

- Timestamp labels are calculated from the link they belong to.
- Transcript excerpts are quoted from the transcript, not written again.
- An answer is accepted only if the model finished it. One that was cut off is retried, never saved as if it were whole.

### Limits

The summaries are written by a language model working from captions. Captions contain mistakes and do not say who is speaking, so names, technical terms and attributions can be wrong. When something matters, follow the timestamp and listen.

## Other languages and local recordings

The web page handles YouTube videos with English captions. Two more routes are available from Python.

**Dutch videos** are summarized in English and given translated English subtitles. The translation is written specifically for Dutch.

```python
from processor import process_video
process_video("VIDEO_ID", source_lang="nl")
```

**Your own recordings** are transcribed on your machine with Whisper, and `pyannote.audio` tells the voices apart. The transcript is then sent to the language model like any other.

```python
from processor import process_local_video
process_local_video("talk.mp4", "Title of the talk", source_lang="en")
```

This route needs an NVIDIA card with about 8 GB of memory, a [CUDA build of PyTorch](https://pytorch.org/get-started/locally/), and:

```
pip install faster-whisper pyannote.audio
```

To tell voices apart, accept the terms of [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1) and set `HF_TOKEN`. Without it, the recording is still transcribed and summarized.

## Configuration

`config.yaml` holds the model, its thinking level, the library folder and the port.

| Environment variable | Purpose |
| --- | --- |
| `OPENROUTER_API_KEY` | The API key. Used instead of the key file if set. |
| `HF_TOKEN` | HuggingFace token, only for telling voices apart in local recordings. |
| `SOCKS5_PROXIES` | Optional. Comma-separated proxies such as `socks5://user:pass@host1.example.com:1080`. The app moves to the next one when YouTube blocks a request. |

Keys and tokens are read when needed and never stored in this folder.

## Where things are

Each video has its own folder, `library/<category>/<title> [<id>]/`, containing HTML, JSON, subtitles and the video. There is no database, so ordinary backups and file searches work.

| File | Role |
| --- | --- |
| `app.py` | Web pages and background jobs |
| `processor.py` | Fetching, transcription, translation and model calls |
| `windowed_summary.py` | Splitting, summarizing and joining the pieces |
| `share_export.py` | The shareable copy |
| `audit_library.py` | Checks every summary for broken links, bad timestamps and damaged text |
| `fix_mechanical.py`, `rebuild_summaries.py` | Repair what the audit finds |

To run the tests:

```
pip install pytest
python -m pytest
```

## License

MIT. See [LICENSE](LICENSE). Made by [Volantic Systems](https://github.com/VolanticSystems).
