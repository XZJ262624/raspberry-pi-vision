"""Train on the official EMNIST train split; evaluate only on its test split.

Dataset origin: https://www.nist.gov/itl/products-and-services/emnist-dataset
The pinned mirror download is recorded in assets_manifest.json.
Letters merges upper/lowercase into 26 classes. Scores are SVM margins, not probabilities.
"""
import argparse
import gzip
import json
from pathlib import Path
import time

import cv2
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits
from letters import feature

ROOT = Path(__file__).resolve().parent


def load(split):
    base = ROOT / "data" / f"emnist-letters-{split}"
    images = np.frombuffer(gzip.decompress(Path(str(base)+"-images-idx3-ubyte.gz").read_bytes()), np.uint8, offset=16)
    # EMNIST IDX stores each image transposed relative to its upright appearance.
    images = images.reshape(-1,28,28).transpose(0,2,1)
    labels = np.frombuffer(gzip.decompress(Path(str(base)+"-labels-idx1-ubyte.gz").read_bytes()), np.uint8, offset=8)
    assert len(images) == len(labels) and set(labels) == set(range(1,27))
    return images, labels


def features(images):
    result = np.empty((len(images),324),np.float32)
    for i, im in enumerate(images):
        result[i] = feature(im)
        if i and i % 10000 == 0: print(f"HOG {i}/{len(images)}",flush=True)
    return result


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--per-class",type=int,default=2400)
    args=parser.parse_args()
    started=time.monotonic()
    cv2.setNumThreads(2)
    train, y=load("train")
    test, yt=load("test")
    rng=np.random.default_rng(2026)
    selected=np.concatenate([rng.choice(np.flatnonzero(y==c),min(args.per_class,int((y==c).sum())),replace=False) for c in range(1,27)])
    x=features(train[selected]); ys=y[selected]
    xt=features(test)
    print(f"Training linear SVM: {len(ys)} train / {len(yt)} independent test samples",flush=True)
    with threadpool_limits(limits=4):
        model=LinearSVC(C=1.0,dual=False,max_iter=5000,random_state=2026).fit(x,ys)
    pred=model.predict(xt)
    scores=model.decision_function(xt)
    top3=model.classes_[np.argsort(scores,axis=1)[:,-3:]]
    metrics={"dataset":"EMNIST Letters", "classes":26,"case_sensitive":False,
             "train_samples":len(ys),"test_samples":len(yt),"random_seed":2026,
             "test_accuracy":float(accuracy_score(yt,pred)),
             "test_top3_accuracy":float(np.mean(np.any(top3==yt[:,None],axis=1))),
             "seconds":round(time.monotonic()-started,2),
             "note":"Held-out dataset accuracy, not live camera accuracy. SVM scores are not probabilities.",
             "confusion_matrix":confusion_matrix(yt,pred,labels=np.arange(1,27)).tolist()}
    (ROOT/"models").mkdir(exist_ok=True)
    np.savez_compressed(ROOT/"models/letters_hog_svm.npz",weights=model.coef_.astype(np.float32),bias=model.intercept_.astype(np.float32),classes=model.classes_)
    (ROOT/"output/letters_metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    # Save actual held-out handwriting samples for visual and Pi smoke tests.
    samples=ROOT/"output/letter_samples";samples.mkdir(exist_ok=True)
    for c in range(1,27):
        im=test[np.flatnonzero(yt==c)[0]]
        paper=255-cv2.resize(im,(168,168),interpolation=cv2.INTER_NEAREST)
        canvas=np.full((240,240),255,np.uint8);canvas[36:204,36:204]=paper
        cv2.imwrite(str(samples/f"{chr(64+c)}.png"),canvas)
    print(json.dumps({k:v for k,v in metrics.items() if k!='confusion_matrix'},indent=2),flush=True)
