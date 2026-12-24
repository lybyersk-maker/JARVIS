"""Offline JARVIS speech. The reference recording stays local."""
import hashlib
import io
import os
from pathlib import Path
import shutil
import tarfile
import wave

GREETING = "Welcome aboard, Captain. All systems online."
REFERENCE_SHA = "ea8d023372e67b044007a59bd2f424c2230af6d8cabdb465349ec86e231406d7"
MODEL = "sherpa-onnx-zipvoice-distill-int8-zh-en-emilia"
FILES = {"encoder.int8.onnx", "decoder.int8.onnx", "tokens.txt", "lexicon.txt"}


def reference(path):
    import numpy as np
    with path.open("rb") as src:
        data = src.read(400001)
    if hashlib.sha256(data).hexdigest() != REFERENCE_SHA:
        raise ValueError("Incorrect or damaged jarvis_reference.wav. Extract the voice kit again.")
    with wave.open(io.BytesIO(data)) as w:
        return w.getframerate(), np.frombuffer(w.readframes(w.getnframes()), "<i2").astype("float32") / 32768


def extract(archive, cache):
    # Copy only these four model data files; never use archive paths as destinations.
    with tarfile.open(archive, "r|bz2") as bundle:
        for member in bundle:
            name = Path(member.name).name
            if name not in FILES or not member.isfile():
                continue
            dst = cache / name
            tmp = dst.with_suffix(".partial")
            with bundle.extractfile(member) as src, tmp.open("wb") as out:
                shutil.copyfileobj(src,out)
            tmp.replace(dst)
    if not all((cache/f).is_file() for f in FILES):
        raise RuntimeError("ZipVoice archive has an unexpected layout.")


def engine(cache, fetch, path):
    sr, samples_ref = reference(path)
    import sherpa_onnx as so
    import numpy as np
    if not all((cache/f).is_file() for f in FILES):
        archive = fetch("tts-models",MODEL+".tar.bz2")
        print("Unpacking the local speech model...",flush=True)
        extract(archive, cache)
        archive.unlink()
    vocab = fetch("tts-models","lexicon-en-us.txt")
    # Adapt common words to non-rhotic pronunciation.
    overrides = {
        "myself":"m a ɪ s ˈ ɛ l f", "my":"m a ɪ",
        "variety":"v ə ɹˈ a ɪ ə t i",
        "a":"ə", "jarvis":"d ʒˈ ɑː v ɪ s", "are":"ɑː",
        "pleasure":"p lˈ ɛ ʒ ə","your":"j ɔː","after":"ˈ ɑː f t ə",
        "task":"tˈ ɑː s k","tasks":"tˈ ɑː s k s","answer":"ˈ ɑː n s ə",
        "work":"wˈ ɜː k","start":"s tˈ ɑː t","here":"h ɪ ə",
        "better":"bˈ ɛ t ə", "for":"f ɔː", "morning":"mˈ ɔː n ɪ ŋ",
        "computer":"k ə m p jˈ uː t ə","first":"fˈ ɜː s t",
        "ask":"ˈ ɑː s k", "last":"lˈ ɑː s t", "can't":"kˈ ɑː n t"
    }
    adjusted = cache/"jarvis-reference-en.txt"
    with vocab.open(encoding="utf8") as source, adjusted.open("w", encoding="utf8") as dest:
        for row in source:
            if row.split(" || ",1)[0] not in overrides:
                dest.write(row)
        for word,phones in overrides.items():
            print(word, "||", phones, file=dest)
    vocab = adjusted
    vocoder = fetch("vocoder-models","vocos_24khz.onnx")
    z = so.OfflineTtsZipvoiceModelConfig(
        tokens=str(cache/"tokens.txt"), encoder=str(cache/"encoder.int8.onnx"),
        decoder=str(cache/"decoder.int8.onnx"), lexicon=str(cache/"lexicon.txt")+","+str(vocab),
        vocoder=str(vocoder),guidance_scale=1.15)
    config = so.OfflineTtsConfig(model=so.OfflineTtsModelConfig(
        zipvoice=z, provider="cpu",num_threads=min(5,os.cpu_count() or 2),debug=False))
    if not config.validate():
        raise RuntimeError("ZipVoice could not open the downloaded model files.")
    tts = so.OfflineTts(config)
    params = so.GenerationConfig()
    params.reference_sample_rate = sr
    params.reference_audio = samples_ref
    params.reference_text = "Allow me to introduce myself. I am Jarvis. And I'm here to assist you with a variety of tasks as best I can."
    params.num_steps = 5
    params.speed = 0.99
    params.extra["min_char_in_sentence"] = "160"
    def render(text):
        result = tts.generate(text,params)
        samples = np.asarray(result.samples,dtype="float32").reshape(-1)
        if not samples.size or not np.isfinite(samples).all() or np.max(np.abs(samples))<0.001:
            raise ValueError("No audible samples were generated.")
        y = join_pauses(samples,result.sample_rate)
        # Gentle treble rolloff without modulating the volume of individual syllables.
        rate = result.sample_rate
        f = np.fft.rfftfreq(len(y),1/rate)
        h = np.interp(f,[0,50,100,260,1850,3500,6000,9000,12000],[-60,-20,-.5,0,0,-1,-3,-6,-45])
        out = np.fft.irfft(np.fft.rfft(y)*10**(h/20),n=len(y))
        return out.astype("float32"), rate
    return render


def join_pauses(y, rate):
    # Keep natural breath pauses; shorten only long, very quiet gaps.
    import numpy as np
    step = max(1,int(rate*.01))
    n = len(y)//step
    if not n:
        return y
    level = np.max(np.abs(y[:n*step].reshape(n,step)),axis=1)
    silent = level < level.max()*.006
    edges = np.flatnonzero(np.diff(np.r_[False,silent,False].astype(int)))
    keep = np.ones(len(y),dtype=bool)
    for a,b in edges.reshape(-1,2):
        if b-a > 55:
            keep[(a+12)*step:(b-12)*step] = False
    return y[keep]
