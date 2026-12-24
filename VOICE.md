# JARVIS reference voice v1.0

Extract the private kit into a new folder inside your existing JARVIS folder. Close the previous assistant. Run Preview_voice.cmd to hear a greeting and question without opening the mic. Then use Start_JARVIS.cmd for normal hands-free operation. The full app starts microphone listening. Use Pause mic to stop listening. To roll back, close this version and use the old launcher.

Windows requires Python or the existing parent venv. The first run may download dependencies and speech models. Replies use the existing local Ollama setup. The app shares the existing JarvisSpeech2 cache, memory and preferences. Keep jarvis_reference.wav private. If it fails validation, extract a fresh copy from the kit.

The private Windows build connects the Natural conversation pipeline to the original hands-free ZipVoice reference and transcript. Both startup and conversation use the same local engine. The public module expects engine(cache, fetch, path) with a Path for the cache, the host model downloader and a path to the private recording. It returns a function mapping text to samples and sample rate.

Run python -m unittest with NumPy installed. Nine tests passed in the private build on Linux. The public module tests skip the recording check without the private WAV. Tests use simulated model output. A separate Linux integration run with sherpa-onnx 2.0.4 generated the startup (2.29 s) and preview (4.25 s) at 24 kHz from the private reference. Whisper tiny.en recovered all expected words in both outputs. Neither waveform clipped. Speaker similarity, Windows playback and microphone behavior remain unverified.
