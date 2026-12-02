#!/usr/bin/env python3
"""CSI camera vision application: face detection, letters and facial expression.

No cloud inference. Preview binds to 127.0.0.1; use an SSH port forward.
Expression labels describe visual appearance, not a person's actual mental state.
"""
import argparse
from contextlib import ExitStack
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import signal
from threading import Event, Lock, Thread
import time
from urllib.parse import urlsplit

import cv2
import numpy as np
from letters import LetterModel, camera_ink, normalize_ink

ROOT = Path(__file__).resolve().parent
MODES = ("preview", "face", "expression", "letters")
EXPRESSIONS = ["angry", "disgust", "fearful", "happy", "neutral", "sad", "surprised"]
EXPRESSION_ZH = ["愤怒样表情", "厌恶样表情", "恐惧样表情", "微笑", "中性", "悲伤样表情", "惊讶"]


class FaceDetector:
    def __init__(self):
        self.model = cv2.FaceDetectorYN.create(str(ROOT/"models/yunet.onnx"), "", (320,240), 0.8, 0.3, 1000)

    def detect(self, frame):
        h, w = frame.shape[:2]
        scale = min(1.0, 320.0/w)
        small = cv2.resize(frame, (round(w*scale), round(h*scale)))
        self.model.setInputSize((small.shape[1], small.shape[0]))
        _, faces = self.model.detect(small)
        if faces is None:
            return []
        faces[:, :14] /= scale
        return sorted(faces, key=lambda face: face[2]*face[3], reverse=True)


class ExpressionModel:
    def __init__(self):
        self.model = cv2.dnn.readNet(str(ROOT/"models/expression.onnx"))
        self.target = np.array([[38.2946,51.6963],[73.5318,51.5014],[56.0252,71.7366],
                                [41.5493,92.3655],[70.7299,92.2041]], np.float32)

    def predict(self, frame, face):
        # Least-squares non-reflective similarity alignment to five landmarks.
        source = face[4:14].reshape(5,2)
        x, y = source[:,0], source[:,1]
        a = np.zeros((10,4),np.float32)
        a[0::2] = np.column_stack((x,-y,np.ones(5),np.zeros(5)))
        a[1::2] = np.column_stack((y,x,np.zeros(5),np.ones(5)))
        scale, rotation, tx, ty = np.linalg.lstsq(a,self.target.ravel(),rcond=None)[0]
        matrix = np.float32([[scale,-rotation,tx],[rotation,scale,ty]])
        aligned = cv2.warpAffine(frame,matrix,(112,112))
        rgb = cv2.cvtColor(aligned,cv2.COLOR_BGR2RGB).astype(np.float32)/127.5-1.0
        self.model.setInput(cv2.dnn.blobFromImage(rgb),"data")
        logits = self.model.forward("label").ravel()
        probs = np.exp(logits-logits.max());probs /= probs.sum()
        index = int(probs.argmax())
        return index, float(probs[index])


class ModeControl:
    """HTTP threads request a mode; only the capture thread loads/runs models."""
    def __init__(self, mode):
        self.lock = Lock()
        self.requested = mode
        self.revision = 0
        self.error = None

    def request(self, mode):
        with self.lock:
            self.requested = mode
            self.revision += 1
            self.error = None

    def pending(self):
        with self.lock:
            return self.requested, self.revision

    def reject(self, revision, active, error):
        with self.lock:
            if revision == self.revision:
                self.requested = active
                self.error = error

    def status(self):
        with self.lock:
            return {"requested_mode": self.requested, "mode_error": self.error,
                    "available_modes": list(MODES)}


class Models:
    def __init__(self):
        self.detector = self.expression = self.letters = None

    def prepare(self, mode):
        if mode in ("face", "expression") and self.detector is None:
            self.detector = FaceDetector()
        if mode == "expression" and self.expression is None:
            self.expression = ExpressionModel()
        if mode == "letters" and self.letters is None:
            self.letters = LetterModel(ROOT/"models/letters_hog_svm.npz")


class Preview:
    def __init__(self, port, control):
        self.lock = Lock(); self.jpeg = b""; self.status = {"state":"starting"}
        owner = self
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def reply(self, code, body, content_type="application/json; charset=utf-8"):
                self.send_response(code)
                self.send_header("Content-Type",content_type)
                self.send_header("Content-Length",str(len(body)))
                self.send_header("Cache-Control","no-store")
                self.end_headers()
                try: self.wfile.write(body)
                except (BrokenPipeError,ConnectionResetError): pass

            def do_POST(self):
                if self.path != "/mode":
                    self.send_error(404);return
                # Match the browser origin, including the local forwarded port.
                origin = self.headers.get("Origin")
                if origin and (urlsplit(origin).scheme not in ("http", "https") or
                               urlsplit(origin).netloc != self.headers.get("Host")):
                    self.send_error(403);return
                if self.headers.get_content_type() != "application/json":
                    self.send_error(415);return
                try:
                    size = int(self.headers.get("Content-Length", "0"))
                    if not 0 < size <= 256:
                        raise ValueError("Invalid request size")
                    payload = json.loads(self.rfile.read(size))
                    if not isinstance(payload, dict) or payload.get("mode") not in MODES:
                        raise ValueError("Unknown mode")
                except (ValueError, UnicodeError):
                    self.reply(400, b'{"error":"Expected a valid mode"}');return
                control.request(payload["mode"])
                self.reply(202, json.dumps(control.status()).encode("utf-8"))

            def do_GET(self):
                path = self.path.split("?",1)[0]
                if path == "/":
                    body = (ROOT/"viewer.html").read_bytes(); content_type = "text/html; charset=utf-8"
                elif path == "/frame.jpg":
                    with owner.lock: body = owner.jpeg
                    content_type = "image/jpeg"
                    if not body:
                        self.send_error(503,"First frame not ready");return
                elif path == "/status":
                    with owner.lock: status = dict(owner.status)
                    status.update(control.status())
                    body = json.dumps(status,ensure_ascii=False).encode("utf-8")
                    content_type = "application/json; charset=utf-8"
                else:
                    self.send_error(404);return
                self.reply(200, body, content_type)
        self.server = ThreadingHTTPServer(("127.0.0.1",port),Handler)
        self.thread = Thread(target=self.server.serve_forever,daemon=True)
        self.thread.start()

    def update(self, jpeg, status):
        with self.lock:
            self.jpeg = jpeg; self.status = status

    def close(self):
        self.server.shutdown();self.server.server_close();self.thread.join(timeout=2)


def annotate(frame, face, text):
    x,y,w,h = [int(v) for v in face[:4]]
    cv2.rectangle(frame,(x,y),(x+w,y+h),(70,220,80),2)
    cv2.putText(frame,text,(max(0,x),max(18,y-8)),cv2.FONT_HERSHEY_SIMPLEX,0.55,(70,220,80),2)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",nargs="?",default="preview",choices=MODES,help="initial mode; switch in the browser; face detects faces without identity enrollment")
    parser.add_argument("--image",type=Path,help="use an image file instead of opening CSI camera")
    parser.add_argument("--video",type=Path,help="use a video file instead of opening CSI camera")
    parser.add_argument("--rotate",type=int,choices=(0,90,180,270),default=0)
    parser.add_argument("--frames",type=int,default=0,help="stop after N frames; 0 runs until Ctrl+C")
    parser.add_argument("--duration",type=float,default=0)
    parser.add_argument("--fps",type=float,default=5)
    parser.add_argument("--port",type=int,default=8080,help="localhost preview port; 0 disables preview")
    parser.add_argument("--output",type=Path,help="new output directory; defaults to output/run_TIMESTAMP")
    args=parser.parse_args()
    if args.image and args.video: parser.error("choose --image or --video")
    if args.fps<=0 or args.frames<0 or args.duration<0:
        parser.error("invalid numeric parameter")
    cv2.setNumThreads(2)
    stop=Event()
    for signum in (signal.SIGINT,signal.SIGTERM): signal.signal(signum,lambda *_:stop.set())
    if hasattr(signal,"SIGHUP"): signal.signal(signal.SIGHUP,lambda *_:stop.set())
    out=args.output or ROOT/"output"/datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True,exist_ok=False)
    mode=args.mode
    control=ModeControl(mode)
    models=Models();models.prepare(mode)
    print(f"MODE={args.mode}; output={out}",flush=True)
    if args.mode=="face": print("人脸检测：显示位置、检测分数和当前画面人脸数量，无需录入。",flush=True)
    if args.mode=="expression": print("表情标签仅描述画面特征，不代表真实情绪或心理状态。",flush=True)
    if args.mode=="letters": print("请将白纸上的单个 A-Z 字母放入绿色框，正向、清晰、留白；不区分大小写。",flush=True)
    with ExitStack() as stack:
        preview=Preview(args.port,control) if args.port else None
        if preview:
            stack.callback(preview.close)
            print(f"PREVIEW=http://127.0.0.1:{args.port} (forward this port via SSH)",flush=True)
            print("在浏览器中切换人脸检测、表情识别、手写字母或纯预览，无需重启。",flush=True)
        if args.image:
            original=cv2.imread(str(args.image))
            if original is None: raise RuntimeError(f"Cannot read image: {args.image}")
            read=lambda: original.copy()
        elif args.video:
            capture=cv2.VideoCapture(str(args.video));stack.callback(capture.release)
            if not capture.isOpened(): raise RuntimeError("Cannot open video")
            def read():
                ok,frame=capture.read()
                return frame if ok else None
        else:
            from picamera2 import Picamera2
            camera=Picamera2();stack.callback(camera.close)
            camera.configure(camera.create_video_configuration(
                main={"size":(640,480),"format":"RGB888"},buffer_count=2,
                controls={"FrameRate":10}))
            camera.start();stack.callback(camera.stop)
            time.sleep(1.5)
            read=lambda: camera.capture_array("main")
        log=stack.enter_context((out/"events.jsonl").open("w",encoding="utf-8"))
        start=time.monotonic(); frame_number=0
        try:
            while not stop.is_set():
                t=time.monotonic()
                if args.duration and t-start>=args.duration: break
                requested,revision=control.pending()
                if requested != mode:
                    try:
                        models.prepare(requested)
                    except Exception as error:
                        message=f"无法切换到 {requested}，继续 {mode}：{error}"
                        control.reject(revision,mode,message)
                        print(message,flush=True)
                    else:
                        mode=requested
                        print(f"MODE_CHANGED={mode}",flush=True)
                frame=read()
                if frame is None: break
                if max(frame.shape[:2])>960:
                    frame=cv2.resize(frame,None,fx=960/max(frame.shape[:2]),fy=960/max(frame.shape[:2]))
                if args.rotate:
                    frame=cv2.rotate(frame,{90:cv2.ROTATE_90_CLOCKWISE,180:cv2.ROTATE_180,270:cv2.ROTATE_90_COUNTERCLOCKWISE}[args.rotate])
                display=frame.copy(); result={"mode":mode,"frame":frame_number,"elapsed":round(t-start,3)}
                if mode in ("face","expression"):
                    faces=models.detector.detect(frame)
                    result["faces"]=[];result["detected_faces"]=len(faces)
                    for face in (faces if mode=="face" else faces[:3]):
                        if mode=="face":
                            score=float(face[14])
                            item={"detection_score":round(score,4)}
                            label=f"Face {score:.2f}"
                        else:
                            index,score=models.expression.predict(frame,face)
                            label=EXPRESSIONS[index] if score>=0.45 else "uncertain"
                            item={"expression":label,"label_zh":EXPRESSION_ZH[index] if score>=0.45 else "不确定",
                                  "candidate":EXPRESSIONS[index],"model_score":round(score,4)}
                        item["box"]=[int(v) for v in face[:4]]
                        result["faces"].append(item);annotate(display,face,label)
                    cv2.putText(display,f"Faces: {len(faces)}",(10,25),cv2.FONT_HERSHEY_SIMPLEX,0.7,(70,220,80),2)
                elif mode=="letters":
                    h,w=frame.shape[:2]
                    if args.image: x,y,size=0,0,min(h,w);roi=frame
                    else:
                        size=int(min(h,w)*0.55);x,y=(w-size)//2,(h-size)//2
                        roi=frame[y:y+size,x:x+size]
                    ink=camera_ink(roi)
                    predictions=[] if ink is None else models.letters.predict_ink(ink)
                    result["top3"]=predictions
                    result["note"]="SVM分数不是概率；空白和非字母输入不属于训练类别"
                    label=predictions[0]["letter"] if predictions else "Place one letter here"
                    cv2.rectangle(display,(x,y),(x+size,y+size),(70,220,80),2)
                    cv2.putText(display,label,(x,max(25,y-10)),cv2.FONT_HERSHEY_SIMPLEX,0.9,(70,220,80),2)
                    if ink is not None:
                        normalized=normalize_ink(ink)
                        thumb=cv2.cvtColor(cv2.resize(normalized,(84,84)),cv2.COLOR_GRAY2BGR)
                        display[0:84,0:84]=thumb
                result["processing_ms"]=round((time.monotonic()-t)*1000,1)
                encoded=cv2.imencode(".jpg",display,[cv2.IMWRITE_JPEG_QUALITY,85])[1].tobytes()
                if preview: preview.update(encoded,result)
                # Only the latest annotated frame is persisted, not a video recording.
                (out/"latest.jpg").write_bytes(encoded)
                (out/"latest.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
                log.write(json.dumps(result,ensure_ascii=False)+"\n");log.flush()
                print(json.dumps(result,ensure_ascii=False),flush=True)
                frame_number+=1
                if args.image or (args.frames and frame_number>=args.frames): break
                stop.wait(max(0,1/args.fps-(time.monotonic()-t)))
        finally:
            print("STOPPED; camera/preview resources will be released.",flush=True)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
