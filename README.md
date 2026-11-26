# Voix

A transcript-first audio editor. Transcribe a recording with whisper.cpp, then edit the
audio by editing the words: select words, press Delete to cut them, press Delete again
to bring them back. Playback skips the cut parts, and export renders only what's left.

## Features

- **Word-level editing.** Click, drag, or double-click words to select them. Delete removes
  them, and undo/redo works across word edits and cut-border moves.
- **Waveform with cut borders.** Each cut shows as a shaded region with a handle on each
  edge. Drag a handle to fine-tune where a cut starts or ends, for example to remove a
  leftover fragment of a word.
- **Zoom.** Zoom down to 50 ms across the screen for precise handle placement. The
  waveform is recomputed from the audio as you zoom.
- **Skip cuts toggle.** Playback can jump over cut segments (default) or play them normally
  for auditioning.
- **Snapped word timing.** Whisper's word times are refined to the measured speech onsets
  and offsets, so highlights and cuts line up with the audio.
- **Export.** Save the edited audio as WAV, or the kept words as a `.txt`.
- **Autosave.** Transcripts and edits are saved automatically and restored when you reopen
  the same file.

Press **F1** in the app for the full keyboard shortcut list.

## Requirements

- Windows (the whisper.cpp binary and the launcher are Windows-specific)
- Python 3.11 or newer
- [ffmpeg](https://ffmpeg.org/) on your `PATH`, used to decode input audio
- A whisper.cpp build and a ggml model (see below)

## Setup

1. Create the virtual environment and install the Python dependencies:

   ```bat
   python -m venv venv
   venv\Scripts\pip install -r requirements.txt
   ```

2. Install whisper.cpp under `vendor\whisper\`. The app looks for these files:

   ```
   vendor\whisper\whisper-cli.exe     (or main.exe)
   vendor\whisper\model\ggml-base.en.bin   (any ggml *.bin model works; base.en is the default choice)
   ```

   Build or download whisper.cpp from <https://github.com/ggml-org/whisper.cpp>, and download a
   model with its `download-ggml-model` script or from the Hugging Face repository linked there.
   The `vendor/` folder is git-ignored, so each machine needs its own copy.

3. Start the app with `run.bat`, or with `venv\Scripts\python.exe app.py`.

## Usage

1. **Open** an audio file (Ctrl+O). Most formats ffmpeg can read work, including video
   containers, since only the audio track is used.
2. **Transcribe** (Ctrl+T). The first run takes a while; progress shows in the status bar.
3. **Edit:**
   - Select words with a click, a drag, or a double-click, then press **Delete**.
     Press it again to restore them.
   - Drag on the waveform to select the words in a time range.
   - Drag the orange handles on the waveform to move cut borders. Zoom in first for precision.
4. **Export** the audio (Ctrl+E) or the transcript text (Ctrl+Shift+E).

## Where files are stored

Decoded audio, whisper output, and project files are cached in
`%LOCALAPPDATA%\Clarity\cache`. Your original audio files are never modified. Deleting that
folder resets all transcripts and edits.

## Development

Run the unit tests for the editing model:

```bat
venv\Scripts\python.exe -m unittest test_model
```

Layout of the code:

| File | Purpose |
| --- | --- |
| `app.py` | Qt user interface: waveform, transcript view, toolbar, playback |
| `model.py` | Pure editing logic: words, paragraphs, cut runs, undo/redo, timing refinement. No Qt. |
| `audioio.py` | ffmpeg decoding, whisper.cpp invocation with progress, WAV export, cache paths |
| `test_model.py` | Unit tests for `model.py` |
| `run.bat` | Launcher that checks for the virtualenv and starts the app |

Keep UI-independent behavior in `model.py` so it stays testable without a display.

## License

No license has been chosen yet.
