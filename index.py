import os
import sys
from multiprocessing import Pool
import cv2 as cv
import numpy as np
import pandas as pd
from sklearn.svm import SVC

# AI (Claude): parametri su izabrani isprobavanjem na snimcima iz data/videos. AI je koristen jer je trebalo
# pokrenuti detekciju na svih 20 snimaka, pogledati gdje su kocke i auto na ekranu i isprobati mnogo kombinacija
FRAME_WIDTH = 960
FRAME_STEP = 8
WINDOW_SIZE = (64, 64)
STEP_SIZE = 8
SCALES = [0.75, 0.5625]
SCORE_THRESHOLD = 0.3
NMS_IOU = 0.3
ROI_X = (0.355, 0.645)
ROI_Y = (0.05, 0.85)
ZONE_X = (0.427, 0.573)
ZONE_Y = (0.11, 0.85)
MIN_FRAMES = 1
MISS_FRAMES = 2

def get_hog():
    return cv.HOGDescriptor(_winSize=WINDOW_SIZE, _blockSize=(16, 16), _blockStride=(8, 8),
                            _cellSize=(8, 8), _nbins=9)

def load_features(folder, hog):
    features = []
    for name in os.listdir(folder):
        img = cv.cvtColor(cv.imread(os.path.join(folder, name)), cv.COLOR_BGR2GRAY)
        features.append(hog.compute(cv.resize(img, WINDOW_SIZE)).flatten())
    return features

def train_classifier(train_dir, hog):
    pos = load_features(os.path.join(train_dir, 'pos'), hog)
    neg = load_features(os.path.join(train_dir, 'neg'), hog)
    clf = SVC(kernel='linear')
    clf.fit(np.array(pos + neg), np.array([1] * len(pos) + [0] * len(neg)))
    return clf

# AI (Claude): klizni prozor sa vjezbi je prosiren, jer na vjezbama vraca samo jedan najbolji prozor,
# a ovdje na frejmu moze biti vise kocki. Dodat je scale, jer kocke rastu kako prilaze
# automobilu, pa ih prozor od 64x64 ne bi obuhvatio. HOG za sve prozore se racuna odjednom (winStride).
def sliding_window(image, hog, clf, scale):
    if scale != 1.0:
        image = cv.resize(image, (int(image.shape[1] * scale), int(image.shape[0] * scale)))
    w, h = WINDOW_SIZE
    boxes = [(x / scale, y / scale, (x + w) / scale, (y + h) / scale)
             for y in range(0, image.shape[0] - h + 1, STEP_SIZE)
             for x in range(0, image.shape[1] - w + 1, STEP_SIZE)]
    features = hog.compute(image, winStride=(STEP_SIZE, STEP_SIZE), padding=(0, 0)).reshape(len(boxes), -1)
    scores = features @ clf.coef_[0] + clf.intercept_[0]
    keep = scores > SCORE_THRESHOLD
    return [b for b, k in zip(boxes, keep) if k], scores[keep].tolist()

def iou(a, b):
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / float(area_a + area_b - inter)

def non_max_suppression(boxes, scores):
    kept = []
    for i in np.argsort(scores)[::-1]:
        if all(iou(boxes[i], boxes[j]) < NMS_IOU for j in kept):
            kept.append(i)
    return [boxes[i] for i in kept]

def detect_boxes(gray, hog, clf):
    frame_h, frame_w = gray.shape
    rx1, rx2 = int(ROI_X[0] * frame_w), int(ROI_X[1] * frame_w)
    ry1, ry2 = int(ROI_Y[0] * frame_h), int(ROI_Y[1] * frame_h)
    roi = gray[ry1:ry2, rx1:rx2]
    boxes, scores = [], []
    for scale in SCALES:
        b, s = sliding_window(roi, hog, clf, scale)
        boxes += b
        scores += s
    return [(x1 + rx1, y1 + ry1, x2 + rx1, y2 + ry1) for (x1, y1, x2, y2) in non_max_suppression(boxes, scores)]

def boxes_in_zone(boxes, frame_w, frame_h):
    count = 0
    for (x1, y1, x2, y2) in boxes:
        cx, cy = (x1 + x2) / 2 / frame_w, (y1 + y2) / 2 / frame_h
        if ZONE_X[0] <= cx <= ZONE_X[1] and ZONE_Y[0] <= cy <= ZONE_Y[1]:
            count += 1
    return count

# AI (Claude): logika brojanja (present, missing, peak) je osmisljena uz AI, jer na vjezbama nema primjera
# za brojanje objekata koji nestaju. Kocka se broji kada je bila u zoni, pa je zona ostala prazna;
# naslagane kocke daju peak = 2. cap.grab() i CAP_PROP_N_THREADS su dodati zbog brzine (limit od 1 minuta).
def process_video(path, hog, clf):
    count = peak = present = missing = 0
    cap = cv.VideoCapture(path, cv.CAP_FFMPEG, [cv.CAP_PROP_N_THREADS, 1])
    frame_num = 0
    while True:
        frame_num += 1
        if frame_num % FRAME_STEP != 0:
            if not cap.grab():
                break
            continue
        grabbed, frame = cap.read()
        if not grabbed:
            break
        frame = cv.resize(frame, (FRAME_WIDTH, int(frame.shape[0] * FRAME_WIDTH / frame.shape[1])))
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        in_zone = boxes_in_zone(detect_boxes(gray, hog, clf), gray.shape[1], gray.shape[0])
        if in_zone > 0:
            present += 1
            missing = 0
            peak = max(peak, in_zone)
        elif present > 0:
            missing += 1
            if missing >= MISS_FRAMES:
                if present >= MIN_FRAMES:
                    count += peak
                peak = present = missing = 0
    cap.release()
    return count

def init_worker(classifier):
    global worker_hog, worker_clf
    cv.setNumThreads(1)
    worker_hog = get_hog()
    worker_clf = classifier

def process_video_worker(path):
    return process_video(path, worker_hog, worker_clf)

def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else 'data'
    clf = train_classifier('train', get_hog())
    csv = pd.read_csv(os.path.join(folder, 'count.csv'))
    paths = [os.path.join(folder, 'videos', name + '.mp4') for name in csv['video']]
    order = sorted(range(len(paths)), key=lambda i: -os.path.getsize(paths[i]))
    with Pool(initializer=init_worker, initargs=(clf,)) as pool:
        results = pool.map(process_video_worker, [paths[i] for i in order], chunksize=1)
    predictions = [0] * len(paths)
    for i, r in zip(order, results):
        predictions[i] = r
    print(np.mean(np.abs(np.array(predictions) - csv['count'].values)))

if __name__ == '__main__':
    main()