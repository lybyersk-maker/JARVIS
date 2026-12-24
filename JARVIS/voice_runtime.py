"""Local speech settings, diagnostics, sentence boundaries and PCM output."""
import io
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import re
import time
import wave

DEFAULT = dict(voice="George", speed=.98, volume=.9, output="System default",
               buffer_ms=120, streaming=True, shortcut=True, effects="Off", pitch="Native")
VOICES = {"George":26, "Daniel":24, "Lewis":27, "Reference":None}
log = logging.getLogger("jarvis.voice")
log.propagate = False
cfg = DEFAULT.copy()


def configure(root):
    root.mkdir(exist_ok=True,parents=True)
    if not log.handlers:
        handler=RotatingFileHandler(root/"voice.log",maxBytes=500000,backupCount=2,encoding="utf8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        log.addHandler(handler)
        log.setLevel(logging.INFO)
    cfg.update(DEFAULT)
    try:
        values=json.loads((root/"voice.json").read_text(encoding="utf8"))
        for k, choices in dict(voice=VOICES, streaming=(True,False), shortcut=(True,False),
                               buffer_ms=(80,120,200,300)).items():
            if type(values.get(k)) is type(DEFAULT[k]) and values[k] in choices:
                cfg[k]=values[k]
        for k,lo,hi in (("volume",.05,1.),("speed",.85,1.15)):
            if isinstance(values.get(k),(float,int)) and lo<=values[k]<=hi:cfg[k]=float(values[k])
        if isinstance(values.get("output"),str):cfg["output"]=values["output"]
    except FileNotFoundError:pass
    except (ValueError,AttributeError,TypeError):log.warning("Invalid voice preferences")
    log.info("Voice session requested=%s buffer_ms=%d",cfg["voice"],cfg["buffer_ms"])


def elapsed(stage, start):
    log.info("%s_ms=%.1f",stage,1000*(time.perf_counter()-start))


def sentences(buf):
    # Wait for whitespace to distinguish decimals and incomplete tokens.
    pos=0
    for m in re.finditer(r'''(?<=[.!?])["’”']?\s+''',buf):
        s=buf[pos:m.end()].strip()
        if re.search(r"\b(?:Mrs?|Ms|Dr|Prof|Sr|Jr|vs|e\.g|i\.e|[A-Z])\.$",s):continue
        if s:
            yield s,m.end()
            pos=m.end()


def number(n):
    small="zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
    if n<20:return small[n]
    if n<100:return ("x x twenty thirty forty fifty sixty seventy eighty ninety".split()[n//10]
                      +(" "+small[n%10] if n%10 else ""))
    for div,word in ((1000000," million"),(1000," thousand"),(100," hundred")):
        if n>=div:return number(n//div)+word+(" "+number(n%div) if n%div else "")


def pronounce(text):
    text=re.sub(r"\b(\d{1,2}):(\d{2})\b",lambda m:m[1]+" "+("oh " if m[2][0]=="0" and m[2]!="00" else "")+(str(int(m[2])) if m[2]!="00" else "o'clock"),text)
    text=re.sub(r"(?<=\d)%"," percent",text)
    text=re.sub(r"\b(\d{1,9})\.(\d+)\b",lambda m:number(int(m[1]))+" point "+" ".join(number(int(c)) for c in m[2]),text)
    return re.sub(r"\b\d{1,9}\b",lambda m:number(int(m[0])),text)


def outputs():
    import sounddevice as sd
    apis=sd.query_hostapis()
    return {f"{d['name']} ({apis[d['hostapi']]['name']})":i
            for i,d in enumerate(sd.query_devices()) if d["max_output_channels"]}


def play_pcm(data, stale, start=None):
    import numpy as np
    import sounddevice as sd
    if stale():return
    with wave.open(io.BytesIO(data)) as w:
        if w.getnchannels()!=1 or w.getsampwidth()!=2:raise ValueError("Expected mono PCM16")
        rate=w.getframerate()
        x=np.frombuffer(w.readframes(w.getnframes()),"<i2").astype("float32")*(cfg["volume"]/32768)
    if not len(x) or rate<8000:raise ValueError("Invalid PCM")
    dev=None
    if cfg["output"]!="System default":
        dev=outputs().get(cfg["output"])
        if dev is None:raise RuntimeError("Selected output disconnected")
    info=sd.query_devices(dev,kind="output")
    channels=min(2,int(info["max_output_channels"]))
    target=int(info["default_samplerate"])
    if target!=rate:
        if target<rate:
            sd.check_output_settings(device=dev,channels=channels,dtype="float32",samplerate=rate)
            target=rate
        else:
            x=np.interp(np.arange(round(len(x)*target/rate))*rate/target,np.arange(len(x)),x).astype("f")
    frames=np.ascontiguousarray(np.repeat(x[:,None],channels,axis=1),dtype="float32")
    tick=time.perf_counter()
    step=max(1,target//50)
    underruns=0
    with sd.OutputStream(device=dev,samplerate=target,channels=channels,dtype="float32",
                         latency=cfg["buffer_ms"]/1000) as out:
        for i in range(0,len(frames),step):
            if stale():
                out.abort()
                return
            underruns+=int(bool(out.write(frames[i:i+step])))
            if not i:
                elapsed("output_open_to_write",tick)
                if start is not None:elapsed("endpoint_to_first_write",start)
                log.info("output_hz=%d device_latency_ms=%.1f",target,out.latency*1000)
    log.info("underruns=%d",underruns)
    if underruns and cfg["buffer_ms"]<300:cfg["buffer_ms"]=min(300,cfg["buffer_ms"]+80)


def settings(app,root,check):
    import tkinter as tk
    from tkinter import ttk,messagebox
    win=tk.Toplevel(app)
    win.title("JARVIS voice")
    try:devices=list(outputs())
    except Exception:devices=[]
    fields={}
    for i,(key,label,values) in enumerate([
        ("voice","Local voice",list(VOICES)),("speed","Speed",[.85,.92,.98,1.,1.06,1.15]),
        ("volume","Volume",[.25,.5,.65,.8,.9,1.]),("output","Speakers",["System default"]+devices),
        ("buffer_ms","Buffer (ms)",[80,120,200,300]),("streaming","Stream sentences",[True,False]),
        ("shortcut","Ctrl + . interrupts",[True,False])]):
        ttk.Label(win,text=label).grid(row=i,column=0,padx=10,pady=5,sticky="w")
        field=ttk.Combobox(win,values=[str(x) for x in values],state="readonly",width=34)
        field.set(str(cfg[key]))
        field.grid(row=i,column=1,padx=10)
        fields[key]=field
    ttk.Label(win,text="Native pitch • Effects off • Select microphone on dashboard").grid(row=7,columnspan=2,pady=6)
    def reset():
        for key,f in fields.items():f.set(str(DEFAULT[key]))
    def save():
        values=DEFAULT.copy()
        for key,f in fields.items():
            kind=type(DEFAULT[key])
            values[key]=(f.get()=="True") if kind is bool else kind(f.get())
        tmp=root/"voice.json.tmp"
        try:
            tmp.write_text(json.dumps(values),encoding="utf8")
            tmp.replace(root/"voice.json")
        except OSError as exc:
            messagebox.showerror("Voice settings",str(exc),parent=win)
            return
        win.destroy()
    ttk.Button(win,text="Restore defaults",command=reset).grid(row=8,column=0,pady=8)
    ttk.Button(win,text="Save for next start",command=save).grid(row=8,column=1)
    ttk.Button(win,text="Open local diagnostics",command=lambda:os.startfile(str(root/"voice.log"))).grid(row=9,columnspan=2,pady=8)
    ttk.Button(win,text="Sound check",command=lambda:(win.destroy(),check())).grid(row=10,column=0,pady=6)
    ttk.Button(win,text="Local Codex",command=lambda:codex(win,root)).grid(row=10,column=1)


class TurnResult:
    def __init__(self,tag,value):
        self.tag=tag
        self.value=value


class TurnQueue:
    def __init__(self,results,pipe,tag):
        self.results,self.pipe,self.tag=results,pipe,tag

    def put(self,value):
        if self.pipe.epoch==self.tag:self.results.put(TurnResult(self.tag,value))


class Engine:
    """Use a single active engine. Try each backend at most once per session."""
    def __init__(self,cache,fetch,root,reference,british):
        self.factories={
            "Kokoro":lambda:british(cache,fetch,VOICES[cfg["voice"]] or 26,cfg["speed"]),
            "ZipVoice":lambda:reference(cache,fetch,root/"jarvis_reference.wav",cfg["speed"])}
        self.order=["Kokoro","ZipVoice"]
        if cfg["voice"]=="Reference":self.order.reverse()
        self.fallback=False
        self.render=None
        self.load()

    def load(self):
        while self.order:
            name=self.order.pop(0)
            started=time.perf_counter()
            try:
                self.render=self.factories[name]()
                self.name=name
                elapsed("engine_load",started)
                log.info("active_engine=%s",name)
                return
            except Exception as e:
                log.error("load_error=%s backend=%s",type(e).__name__,name)
                self.fallback=True
        raise RuntimeError("Speech engines unavailable. Check voice.log and first-run downloads.")

    def __call__(self,text):
        import numpy as np
        while self.render:
            try:
                y,rate=self.render(text)
                if rate!=24000 or not len(y) or not np.isfinite(y).all() or np.max(abs(y))<.0001:
                    raise ValueError("No valid speech")
                return y,rate
            except Exception as e:
                log.error("render_error=%s backend=%s",type(e).__name__,self.name)
                if not self.order:
                    self.render=None
                    raise
                self.render=None
                self.fallback=True
                self.load()
        raise RuntimeError("Restart voice after checking diagnostics")


def codex(parent,root):
    from tkinter import messagebox
    import shutil,subprocess,webbrowser
    exe=shutil.which("codex.exe",path=os.environ.get("PATH",""))
    if exe and Path(exe).resolve().parent==Path.cwd().resolve():exe=None
    if not exe:
        if messagebox.askyesno("Codex","Open the official Codex installation instructions in your browser?",parent=parent,default="no"):
            webbrowser.open("https://developers.openai.com/codex/cli/")
        return
    if messagebox.askyesno("Open local Codex?", "Start a separate Codex session in an empty support folder? No audio, logs or project files will be sent by JARVIS. Review permissions before granting access.",default="no",parent=parent):
        folder=Path(__import__("tempfile").mkdtemp(prefix="JarvisSupport-"))
        subprocess.Popen([exe],cwd=folder,creationflags=subprocess.CREATE_NEW_CONSOLE)


def sound_check(data,index,recognizer,transcribe,cancel):
    """Keep room audio and the transcript in memory only."""
    import numpy as np
    import sounddevice as sd
    rate=int(sd.query_devices(index,"input")["default_samplerate"])
    frames=[]
    flags=[]
    def capture(block,count,stamp,status):
        if status:flags.append(True)
        if len(frames)<100:frames.append(block[:,0].copy())
    with sd.InputStream(device=index,channels=1,samplerate=rate,dtype="float32",
                        blocksize=rate//10,callback=capture):
        if cancel.wait(.25):return "Cancelled"
        play_pcm(data,cancel.is_set)
        if cancel.wait(.45):return "Cancelled"
    if not frames:raise RuntimeError("No microphone frames")
    x=np.concatenate(frames)
    peak=float(np.max(abs(x)))
    t=time.perf_counter()
    words=transcribe(recognizer,x,rate).lower()
    elapsed("check_stt",t)
    matches=len(set(re.findall("[a-z]+",words)) & set("welcome back sir all systems online".split()))
    log.info("room_test words=%d/6 peak=%.3f input_flags=%d",matches,peak,len(flags))
    return (f"Recognised {matches} of 6 words. Microphone peak {peak:.0%}. Input warnings {len(flags)}. "
            "Use speakers for this check. Headphones can give a low score.")


def run_check(app,voice,pipe,index,synth,greeting,load_ears,transcribe):
    from tkinter import messagebox
    import threading,queue
    if voice.enabled or voice.busy or pipe.pending or pipe.playing or pipe.render is None or getattr(voice,"testing",False):
        messagebox.showinfo("Sound check","Pause the microphone and wait until speech finishes first.",parent=app)
        return
    if index is None:
        messagebox.showerror("Sound check","Select a microphone first.",parent=app)
        return
    if not messagebox.askyesno("Sound check","Play the greeting and listen through the selected microphone for a few seconds? Then time a fixed test question on local Ollama. Only measurements are saved locally.",default="no",parent=app):return
    voice.testing=True
    answers=queue.Queue()
    def worker():
        try:
            t=time.perf_counter()
            with pipe.rendering:data=synth(pipe.render,greeting)
            generation=time.perf_counter()-t
            if voice.closed.is_set():return
            if voice.rec is None:voice.rec=load_ears()
            result=sound_check(data,index,voice.rec,transcribe,voice.closed)
            if voice.closed.is_set():return
            try:ai=check_ai(voice.scope["MODEL"])
            except Exception as e:
                log.warning("check_ai_error=%s",type(e).__name__)
                ai="Local Ollama check unavailable."
            answers.put(f"{result}\n{pipe.render.name} generation {generation:.2f}s.\n{ai}")
        except Exception as e:
            log.error("check_error=%s",type(e).__name__)
            answers.put("Check failed. Check the selected devices and voice.log.")
    def poll():
        if answers.empty():
            app.after(100,poll)
            return
        voice.testing=False
        messagebox.showinfo("Sound check",answers.get(),parent=app)
    threading.Thread(target=worker,daemon=True).start()
    poll()

# Only public, fixed phrases may leave the in-memory LRU.
COMMON={"Welcome back, sir. All systems online.", "Good night, sir.", "I'm here.",
        "Of course.", "I'm listening.", "Good to hear from you.", "You're welcome.",
        "I hear you.", "I'm JARVIS, your AI assistant.", "Of course. What did you have in mind?"}


def phrase_cache(root,engine,text,data=None):
    if text not in COMMON or not isinstance(engine,Engine):return
    import hashlib
    key=hashlib.sha256(f"v2|{engine.name}|{cfg['voice']}|{cfg['speed']}|{text}".encode()).hexdigest()
    path=root/"voice-phrases"/(key+".wav")
    try:
        if data is not None:
            path.parent.mkdir(exist_ok=True)
            tmp=path.with_suffix(".tmp")
            tmp.write_bytes(data)
            tmp.replace(path)
        elif path.exists() and path.stat().st_size<=450000:
            buf=path.read_bytes()
            with wave.open(io.BytesIO(buf)) as w:
                if w.getparams()[:3]==(1,2,24000) and w.getnframes() and len(w.readframes(w.getnframes()))==2*w.getnframes():
                    return buf
    except (OSError,EOFError,wave.Error):
        log.warning("Phrase cache unavailable")


def check_ai(model):
    """Local synthetic prompt only. Never include prior conversations."""
    import requests
    started=time.perf_counter()
    first=None
    with requests.Session() as session:
        session.trust_env=False
        with session.post("http://127.0.0.1:11434/api/chat", json={
                "model":model, "stream":True, "keep_alive":"2h",
                "messages":[{"role":"user","content":"Reply with just the word ready."}],
                "options":{"num_predict":8,"num_ctx":4096}}, timeout=(2,25),
                stream=True,allow_redirects=False) as response:
            response.raise_for_status()
            for line in response.iter_lines(chunk_size=1):
                if not line:continue
                part=json.loads(line)
                if part.get("error"):raise RuntimeError("AI error")
                if first is None and part.get("message",{}).get("content"):
                    first=time.perf_counter()-started
                if part.get("done") and first is not None:
                    total=time.perf_counter()-started
                    load=part.get("load_duration",0)/1e9
                    log.info("check_model=%s load_ms=%.1f first_token_ms=%.1f total_ms=%.1f",model,load*1000,first*1000,total*1000)
                    return f"AI load {load:.2f}s, first text {first:.2f}s, total {total:.2f}s."
    raise RuntimeError("Empty local reply")
