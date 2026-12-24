import io,json,queue,sys,tempfile,threading,time,unittest,wave
from pathlib import Path
from unittest.mock import patch, MagicMock
import numpy as np
import jarvis_restored as app
import voice_runtime as vr


def render(text):
    return np.full(2400,.35,dtype='f'),24000


class Pipeline(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for ctx in (patch.object(app,"CACHE",Path(tmp.name)),patch.dict(vr.cfg,vr.DEFAULT)):
            ctx.start()
            self.addCleanup(ctx.stop)
        self.pipe=app.SpeechPipeline(render)
        self.addCleanup(self.pipe.close)
        self.scope=dict(_pipe=self.pipe,results=queue.Queue(),conversation=[dict(role="system",content=app.PERSONA)],MODEL="llama3.2:3b",OLLAMA_URL="http://127.0.0.1:11434/api/chat")
        self.voice=app.HandsFree(self.scope)

    def wait(self):
        for _ in range(400):
            if not app.talking.is_set():return
            time.sleep(.005)
        self.fail("Queue did not drain")

    def test_sentences(self):
        self.assertEqual([s for s,_ in vr.sentences("Dr. Smith has 3.5 minutes. Is that enough? Yes")],
                         ["Dr. Smith has 3.5 minutes.","Is that enough?"])

    def test_numbers(self):
        self.assertEqual(vr.pronounce("42% at 3:15"),"forty two percent at three fifteen")

    def test_early_and_tail(self):
        hit=threading.Event()
        words=[]
        def capture(t):
            words.append(t)
            hit.set()
            return render(t)
        self.pipe.render=capture
        def pieces(**kw):
            yield b'{"message":{"content":"The workshop is ready. "}}'
            self.assertTrue(hit.wait(1))
            yield b'{"message":{"content":"What is next?"},"done":true}'
        with patch("requests.Session") as api,patch.object(app,"cancellable_play"):
            response=api.return_value.__enter__.return_value.post.return_value.__enter__.return_value
            response.iter_lines.side_effect=pieces
            app.stream_reply(self.scope,"Describe the workshop")
            self.voice.poll()
            self.wait()
        self.assertEqual(words,["The workshop is ready.","What is next?"])

    def test_offline(self):
        with patch("requests.Session",side_effect=AssertionError),patch.object(app,"cancellable_play") as play:
            app.stream_reply(self.scope,"good night")
            self.voice.poll()
            self.wait()
            self.assertEqual(self.scope["last_spoken"],"Good night, sir.")
            play.assert_called_once()

    def test_ai_failure(self):
        with patch("requests.Session",side_effect=ConnectionError),patch.object(app,"cancellable_play"):
            app.stream_reply(self.scope,"Describe the workshop")
            self.voice.poll()
            self.wait()
            self.assertIn("Ollama",self.scope["last_spoken"])

    def test_stop_and_new_turn(self):
        active=threading.Event()
        def locked(data,stale,start):
            active.set()
            while not stale():time.sleep(.002)
        with patch.object(app,"cancellable_play",locked):
            self.pipe.put("First.")
            self.assertTrue(active.wait(1))
            tag=self.pipe.epoch
            self.pipe.silence()
            self.wait()
        self.pipe.begin()
        with patch.object(app,"cancellable_play") as play:
            self.pipe.put("Stale.",expected=tag)
            self.pipe.put("New.")
            self.wait()
            play.assert_called_once()

    def test_extended(self):
        with patch.object(app,"cancellable_play") as play:
            for _ in range(120):self.pipe.put("Same.")
            self.wait()
            self.assertEqual(play.call_count,120)
            self.assertEqual(len(self.pipe.cache),1)
            self.assertFalse((app.CACHE/"voice-phrases").exists())

    def test_rapid(self):
        with patch.object(app,"cancellable_play"):
            for i in range(100):
                self.pipe.begin()
                self.pipe.put(str(i))
            self.wait()
            self.assertEqual(self.pipe.pending,0)

    def test_fallback(self):
        first=MagicMock(return_value=MagicMock(side_effect=ValueError))
        second=MagicMock(return_value=render)
        engine=vr.Engine(app.CACHE,None,app.CACHE,second,first)
        engine("First")
        engine("Next")
        first.assert_called_once()
        second.assert_called_once()
        self.assertTrue(engine.fallback)
        vr.phrase_cache(app.CACHE,engine,app.GREETING,app.synth(render,app.GREETING))
        self.assertTrue(vr.phrase_cache(app.CACHE,engine,app.GREETING))

    def test_no_retry_loop(self):
        factory=MagicMock(side_effect=RuntimeError)
        with self.assertRaises(RuntimeError):vr.Engine(app.CACHE,None,app.CACHE,factory,factory)
        self.assertEqual(factory.call_count,2)

    def test_output_failure_recovers(self):
        with patch.object(app,"cancellable_play",side_effect=[OSError,None]):
            self.pipe.put("One.")
            self.wait()
            self.assertTrue(self.pipe.error)
            self.pipe.put("Two.")
            self.wait()
            self.assertFalse(self.pipe.error)

    def test_formats_and_underruns(self):
        sd=MagicMock()
        sd.query_devices.return_value=dict(default_samplerate=48000,max_output_channels=2)
        stream=sd.OutputStream.return_value.__enter__.return_value
        stream.latency=.12
        stream.write.side_effect=[True,False,False,False,False]
        with patch.dict(sys.modules,sounddevice=sd):
            vr.play_pcm(app.synth(render,"Test"),lambda:False)
        x=np.concatenate([call.args[0] for call in stream.write.call_args_list])
        self.assertEqual(x.shape,(4800,2))
        self.assertEqual(x.dtype,np.float32)
        self.assertGreater(vr.cfg["buffer_ms"],120)
        self.assertTrue(np.array_equal(x[:,0],x[:,1]))
        self.assertLess(np.max(abs(x)),.36)

    def test_mic_recovery(self):
        self.voice.enabled=True
        self.voice.events.put(("error","Disconnected"))
        self.voice.events.put(("end",None))
        self.voice.poll()
        self.assertFalse(self.voice.enabled)
        with patch.object(self.voice,"listen") as restart:
            self.voice.begin(0)
            self.voice.thread.join(1)
            restart.assert_called_once()
        self.voice.close()

    def test_endpoint(self):
        sd=MagicMock()
        sd.query_devices.return_value=dict(default_samplerate=16000,max_input_channels=1)
        frames=[np.zeros((1280,1)) for _ in range(10)]+[np.tile([-.1,.1],640)[:,None] for _ in range(5)]+[np.zeros((1280,1)) for _ in range(9)]
        sd.InputStream.return_value.__enter__.return_value=sd.InputStream.return_value
        sd.InputStream.return_value.read.side_effect=[(x,False) for x in frames]
        self.voice.follow.set()
        with patch.dict(sys.modules,sounddevice=sd),patch.object(app,"Detector"):
            _,n=app.watch(None,0,self.voice.off,self.voice.events,self.voice.follow)
        self.assertEqual(n,9)

    def test_no_overlap(self):
        count=0
        maximum=0
        def play(*a):
            nonlocal count,maximum
            count+=1
            maximum=max(maximum,count)
            time.sleep(.002)
            count-=1
        with patch.object(app,"cancellable_play",play):
            for i in range(15):self.pipe.put("Audio")
            self.wait()
        self.assertEqual(maximum,1)

    def test_room_check(self):
        sd=MagicMock()
        sd.query_devices.return_value={"default_samplerate":48000}
        def mic(**kw):
            kw["callback"](np.ones((4800,1),dtype="f")*.25,4800,None,False)
            return MagicMock()
        sd.InputStream.side_effect=mic
        cancel=MagicMock()
        cancel.wait.return_value=False
        with patch.dict(sys.modules,sounddevice=sd),patch.object(vr,"play_pcm"):
            status=vr.sound_check(b"bytes",1,None,lambda *args:app.GREETING,cancel)
        self.assertIn("6 of 6",status)
        self.assertFalse(list(app.CACHE.iterdir()))

    def test_local_diagnostic(self):
        with patch("requests.Session") as api:
            post=api.return_value.__enter__.return_value.post
            post.return_value.__enter__.return_value.iter_lines.return_value=[
                b'{"message":{"content":"ready"},"load_duration":200000000,"done":true}']
            self.assertIn("0.20s",vr.check_ai("llama3.2:3b"))
            self.assertFalse(post.call_args.kwargs["allow_redirects"])
            self.assertEqual(len(post.call_args.kwargs["json"]["messages"]),1)

    def test_cache_no_private_audio(self):
        self.assertIsNone(vr.phrase_cache(app.CACHE,None,"secret",b"x"))
        self.assertFalse(list(app.CACHE.iterdir()))

    def test_permission(self):
        with patch.object(app.subprocess,"Popen") as launch:
            self.assertIn("Cancelled",app.confirm_open("Notepad",lambda _:False))
            launch.assert_not_called()

    def test_close_restart(self):
        self.pipe.close()
        self.assertFalse(any(j.is_alive() for j in self.pipe.jobs))
        p=app.SpeechPipeline(render)
        p.close()
        self.assertFalse(any(j.is_alive() for j in p.jobs))

    def test_reject_bad_pcm(self):
        for x in (np.array([]),np.array([np.inf])):
            with self.assertRaises(ValueError):app.synth(lambda t:(x,24000),"Hello")
        with self.assertRaises(ValueError):app.synth(lambda t:(np.ones(100),44100),"Hello")

    def test_pressure(self):
        import hashlib
        stop=threading.Event()
        def work():
            while not stop.is_set():hashlib.sha256(b"X"*65536).digest()
        t=threading.Thread(target=work)
        t.start()
        try:
            with patch.object(app,"cancellable_play") as play:
                for i in range(45):self.pipe.put("Test "+str(i))
                self.wait()
                self.assertEqual(play.call_count,45)
        finally:
            stop.set()
            t.join()

    def test_private_routes(self):
        if not (app.ROOT/"local_routes.json").exists():self.skipTest("Private kit only")
        with patch.object(app,"profile",return_value={"Full name":"Test User"}):
            self.assertEqual(app.personal_answer("what is my full name"),"Test User")

    def test_restricted_host(self):
        self.scope["OLLAMA_URL"]="https://invalid.invalid/api/chat"
        with patch("requests.Session") as session:
            app.stream_reply(self.scope,"Describe the workshop")
            session.assert_not_called()

    def test_stale_async_result(self):
        result=vr.TurnQueue(self.scope["results"],self.pipe,self.pipe.epoch)
        self.pipe.silence()
        result.put(("old",True))
        self.assertTrue(self.scope["results"].empty())
