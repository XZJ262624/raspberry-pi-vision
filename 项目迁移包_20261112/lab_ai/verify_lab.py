"""Offline functional checks using OpenCV's public example and EMNIST samples."""
import json
from pathlib import Path
import subprocess
import socket
import shutil
import sys
import tempfile
import time
import urllib.request
import urllib.error

import cv2
import numpy as np
from letters import LetterModel, camera_ink
from vision_lab import FaceDetector, ExpressionModel

ROOT=Path(__file__).resolve().parent
cv2.setNumThreads(2)
start=time.monotonic()
photo=cv2.imread(str(ROOT/"data/opencv_expression_example.jpg"))
assert photo is not None
photo=cv2.resize(photo,None,fx=960/max(photo.shape[:2]),fy=960/max(photo.shape[:2]))
faces=FaceDetector().detect(photo)
assert len(faces)>=2, len(faces)
assert FaceDetector().detect(np.zeros((240,320,3),np.uint8))==[]
expression=ExpressionModel()
label,score=expression.predict(photo,faces[0])
assert 0<=label<7 and 0<=score<=1
del expression
model=LetterModel(ROOT/"models/letters_hog_svm.npz")
sample_dir=ROOT/"letter_samples" if (ROOT/"letter_samples").exists() else ROOT/"output/letter_samples"
sample=cv2.imread(str(sample_dir/"A.png"));assert sample is not None
ink=camera_ink(sample)
assert ink is not None and model.predict_ink(ink)[0]["letter"]=="A"
assert camera_ink(np.full((240,240,3),255,np.uint8)) is None
report={"public_example_faces_detected":len(faces),"blank_frame_no_faces":True,
        "expression_output_class":label,"expression_output_score":round(score,4),
        "letter_sample_A":True,"blank_paper_rejected":True}

# Exercise browser preview without opening a camera.
with tempfile.TemporaryDirectory(prefix="vision_verify_") as temporary:
    folder=Path(temporary); video=folder/"test.avi"
    # Run the actual face CLI without a gallery; verify every detection is reported.
    subprocess.run([sys.executable,str(ROOT/"vision_lab.py"),"face","--image",
                    str(ROOT/"data/opencv_expression_example.jpg"),"--port","0",
                    "--output",str(folder/"face")],check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    result=json.loads((folder/"face/latest.json").read_text(encoding="utf-8"))
    assert result["detected_faces"]==len(faces)==len(result["faces"])
    assert all("detection_score" in item and "name" not in item for item in result["faces"])
    report["face_cli_without_enrollment"]=True
    with socket.socket() as listener:
        listener.bind(("127.0.0.1",0));port=listener.getsockname()[1]
    video_frame=cv2.resize(photo,(640,480))
    writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*"MJPG"),5,(640,480))
    assert writer.isOpened()
    for _ in range(160):writer.write(video_frame)
    writer.release()
    # Omit the initial mode to verify the unified launch defaults to preview.
    command=[sys.executable,str(ROOT/"vision_lab.py"),"--video",str(video),
             "--port",str(port),"--duration","18","--fps","5","--output",str(folder/"run")]
    with (folder/"process.log").open("w",encoding="utf-8") as log:
        process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
        try:
            for _ in range(40):
                try:
                    with urllib.request.urlopen(f'http://127.0.0.1:{port}/status',timeout=1) as response:
                        status=json.load(response)
                    if status.get('mode')=='preview': break
                except OSError: pass
                time.sleep(.1)
            else: raise AssertionError('preview server did not become ready')
            with urllib.request.urlopen(f'http://127.0.0.1:{port}/frame.jpg') as response: body=response.read()
            assert body[:2]==b'\xff\xd8'
            with urllib.request.urlopen(f'http://127.0.0.1:{port}/') as response:
                page=response.read()
            assert all(('data-mode="'+mode+'"').encode() in page for mode in ('face','expression','letters','preview'))
            previous_frame=status['frame']
            seen=[]
            for mode in ('face','expression','letters','face','preview','expression','letters','preview'):
                request=urllib.request.Request(f'http://127.0.0.1:{port}/mode',
                    data=json.dumps({'mode':mode}).encode(),
                    headers={'Content-Type':'application/json','Origin':f'http://127.0.0.1:{port}'})
                with urllib.request.urlopen(request,timeout=2) as response:
                    assert response.status==202
                deadline=time.monotonic()+5
                while time.monotonic()<deadline:
                    with urllib.request.urlopen(f'http://127.0.0.1:{port}/status',timeout=2) as response:
                        status=json.load(response)
                    assert not status['mode_error'],status
                    if status.get('mode')==mode and status['frame']>previous_frame: break
                    time.sleep(.1)
                else: raise AssertionError(('mode switch timed out',mode,status))
                assert process.poll() is None,'switching must preserve the same process'
                assert status['requested_mode']==mode
                if mode in ('face','expression'):
                    assert status['detected_faces']>=2,status
                    assert 'top3' not in status
                    field='detection_score' if mode=='face' else 'expression'
                    assert all(field in face and 'name' not in face for face in status['faces'])
                elif mode=='letters':
                    assert isinstance(status['top3'],list) and 'faces' not in status
                else:
                    assert 'faces' not in status and 'top3' not in status
                previous_frame=status['frame'];seen.append(mode)
            for payload,content_type,origin,expected in (
                (b'{"mode":"enroll"}','application/json',None,400),
                (b'[]','application/json',None,400),
                (b'{','application/json',None,400),
                (b'{"mode":"face"}','text/plain',None,415),
                (b'{"mode":"face"}','application/json','http://unrelated.invalid',403)):
                headers={'Content-Type':content_type}
                if origin: headers['Origin']=origin
                request=urllib.request.Request(f'http://127.0.0.1:{port}/mode',data=payload,headers=headers)
                try:
                    urllib.request.urlopen(request,timeout=2)
                except urllib.error.HTTPError as error:
                    assert error.code==expected,(error.code,expected)
                else: raise AssertionError('invalid mode request was accepted')
            report['live_mode_switches']=seen
            report['invalid_mode_requests_rejected']=True
            process.wait(timeout=22)
            assert process.returncode==0,(folder/"process.log").read_text(encoding='utf-8')
            assert (folder/"run/latest.jpg").exists()
            events=[json.loads(line) for line in (folder/"run/events.jsonl").read_text(encoding='utf-8').splitlines()]
            assert {event['mode'] for event in events}=={'preview','face','expression','letters'}
            assert [event['frame'] for event in events]==list(range(len(events)))
        finally:
            if process.poll() is None: process.terminate();process.wait(timeout=5)

    # A missing optional model must not terminate an already-running preview.
    isolated=folder/'missing_model';isolated.mkdir();(isolated/'models').mkdir()
    for name in ('vision_lab.py','viewer.html','letters.py'):
        shutil.copy2(ROOT/name,isolated/name)
    shutil.copy2(ROOT/'models/yunet.onnx',isolated/'models/yunet.onnx')
    with socket.socket() as listener:
        listener.bind(('127.0.0.1',0));failure_port=listener.getsockname()[1]
    base=f'http://127.0.0.1:{failure_port}'
    command=[sys.executable,str(isolated/'vision_lab.py'),'--video',str(video),
             '--port',str(failure_port),'--duration','12','--output',str(folder/'recovery')]
    with (folder/'recovery.log').open('w',encoding='utf-8') as log:
        process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
        try:
            for _ in range(50):
                try:
                    with urllib.request.urlopen(base+'/status',timeout=1) as response: status=json.load(response)
                    if status.get('mode')=='preview': break
                except OSError: pass
                time.sleep(.1)
            else: raise AssertionError('recovery preview did not start')
            with urllib.request.urlopen(urllib.request.Request(base+'/mode',
                data=b'{"mode":"expression"}',headers={'Content-Type':'application/json'}),timeout=2): pass
            for _ in range(50):
                with urllib.request.urlopen(base+'/status',timeout=2) as response: status=json.load(response)
                if status['mode_error']: break
                time.sleep(.1)
            else: raise AssertionError('missing model error not reported')
            assert status['mode']==status['requested_mode']=='preview',status
            failed_frame=status['frame']
            with urllib.request.urlopen(urllib.request.Request(base+'/mode',
                data=b'{"mode":"face"}',headers={'Content-Type':'application/json'}),timeout=2): pass
            for _ in range(50):
                with urllib.request.urlopen(base+'/status',timeout=2) as response: status=json.load(response)
                if status.get('mode')=='face' and status['frame']>failed_frame: break
                time.sleep(.1)
            else: raise AssertionError('valid mode did not recover after model error')
            assert status['mode_error'] is None
            process.terminate();process.wait(timeout=5)
            assert process.returncode==0
            report['model_failure_keeps_stream_and_recovers']=True
        finally:
            if process.poll() is None: process.terminate();process.wait(timeout=5)
report['http_preview_and_logs']=True
report['seconds']=round(time.monotonic()-start,2)
(ROOT/"output/verification.json").write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
