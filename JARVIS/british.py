import os, re, hashlib, tarfile, shutil
from pathlib import Path
def prepare_voice(CACHE,fetch):
    name="kokoro-multi-lang-v1_0"
    folder=CACHE/"kokoro-clear-v1"
    files={"model.onnx","tokens.txt","voices.bin","LICENSE"}
    if all((folder/f).is_file() for f in files):return folder
    folder.mkdir(exist_ok=True)
    archive=fetch("tts-models",name+".tar.bz2")
    with archive.open("rb") as src:
        digest=hashlib.file_digest(src,"sha256").hexdigest()
    if digest!="60703707bc05ccd48d60e1eb723f38b07d6e474795a0b6a588d7220400e0f7a4":
        archive.unlink()
        raise ValueError("Unexpected voice model download. Please check the version before retrying.")
    print("Preparing local UK voice. This can take a few minutes.",flush=True)
    with tarfile.open(archive,"r|bz2") as bundle:
        for item in bundle:
            filename=Path(item.name).name
            if filename not in files or not item.isfile():continue
            target=folder/filename
            tmp=target.with_suffix(".partial")
            with bundle.extractfile(item) as src,tmp.open("wb") as out:
                shutil.copyfileobj(src,out)
            tmp.replace(target)
    if not all((folder/f).is_file() for f in files):raise IOError("Incomplete voice installation")
    archive.unlink()
    return folder


def engine(cache,fetch,sid=26,speed=.98):
    import ctypes as c
    import espeakng_loader as es
    import numpy as np
    import onnxruntime as ort
    ort.disable_telemetry_events()
    p=prepare_voice(cache,fetch)
    lib=c.CDLL(es.get_library_path())
    lib.espeak_Initialize.argtypes=[c.c_int,c.c_int,c.c_char_p,c.c_int]
    if lib.espeak_Initialize(2,0,os.fsencode(Path(es.get_data_path()).parent),0x8000)<=0:
        raise RuntimeError("Could not load English pronunciation data")
    lib.espeak_SetVoiceByName.argtypes=[c.c_char_p]
    if lib.espeak_SetVoiceByName(b"en")!=0:raise RuntimeError("Could not select UK pronunciation")
    ipa=lib.espeak_TextToPhonemes
    ipa.argtypes=[c.POINTER(c.c_void_p),c.c_int,c.c_int]
    ipa.restype=c.c_char_p
    options=ort.SessionOptions()
    options.intra_op_num_threads=min(3,os.cpu_count() or 2)
    options.add_session_config_entry("session.intra_op.allow_spinning","0")
    session=ort.InferenceSession(str(p/"model.onnx"),options,providers=["CPUExecutionProvider"])
    vocab={r[0]:int(r[2:]) for r in (p/"tokens.txt").read_text(encoding="utf8").splitlines() if r}
    table=np.fromfile(p/"voices.bin",dtype="<f4").reshape(-1,510,256)
    style=table[sid]
    def phones(t):
        raw=c.create_string_buffer(t.encode("utf8"))
        pos=c.cast(raw,c.c_void_p)
        out=[]
        while pos.value:
            old=pos.value
            chunk=ipa(c.byref(pos),1,2)
            if not chunk or pos.value==old:break
            out.append(chunk.decode().strip())
        return " ".join(out).replace("g","ɡ").replace("r","ɹ").replace("tʃ","ʧ").replace("dʒ","ʤ")
    def render(text):
        text=re.sub(r"(\d):(\d\d)\b",r"\1 \2",text)
        ph="".join(x if re.fullmatch(r"[,;:!?.]+",x) else " "+phones(x) for x in re.split(r"([,;:!?]+|(?<!\d)\.+|\.+(?!\d))",text) if x.strip()).strip()
        ids=[vocab[ch] for ch in ph if ch in vocab]
        if not ids:raise ValueError("No pronounceable speech")
        if len(ids)>509:
            i=text.rfind(" ",0,len(text)//2+1)
            if i<1:i=len(text)//2
            if i<1:raise ValueError("Speech too long")
            return np.concatenate((render(text[:i])[0],render(text[i:])[0])),24000
        pace=1.0
        if "!" in text:pace=1.035
        elif text.rstrip().endswith("?"):pace=.985
        elif re.search(r"\b(sorry|rough|tough|take your time|sleep well)\b",text,re.I):pace=.965
        y=session.run(["audio"],{"tokens":np.asarray([[0,*ids,0]],np.int64),"style":style[len(ids)][None,:],"speed":np.array([pace*speed],np.float32)})[0]
        if not y.size or not np.isfinite(y).all():raise ValueError("Invalid voice output")
        return y.reshape(-1)/max(1.,float(np.max(np.abs(y)))/.9),24000
    return render


