# AI (Claude) koristen za pisanje ove pomocne skripte. Nije dio konacnog rjesenja.

# Pomocna skripta za pravljenje skupa za obucavanje (trening skupa).
"""
    Pokretanje (iz korijena projekta):
        1. `bash helpers/frames.sh` - izdvaja frejmove u `frames_cubes` (snimci sa kockama) i `frames_no_cubes`
           (snimci bez kocki), iz `frames_no_cubes` pravi nasumicne negativne isjecke (nije kocka) u `train/neg`
           i na kraju radi hard negative mining (korak 3)
        2. `python helpers/train.py crop frames_cubes train/pos` - rucno oznacavanje kocki misem
           (ENTER za svaku kocku, ESC za sledecu sliku), isjecci se cuvaju u `train/pos`
        3. `python helpers/train.py hard frames_no_cubes train/neg` - hard negative mining: obuci SVM,
           pusti detektor na frejmove bez kocki i sve sto nadje (a nije kocka) dodaj u negativne primjere
"""
import os
import sys
import random
import cv2 as cv

# da bi se mogao uvesti index.py iz korijena projekta
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

FRAME_WIDTH = 960


def resize(frame):
    scale = FRAME_WIDTH / frame.shape[1]
    return cv.resize(frame, (FRAME_WIDTH, int(frame.shape[0] * scale)))


def extract_frames(video_path, out_dir, every_n):
    os.makedirs(out_dir, exist_ok=True)
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    cap = cv.VideoCapture(video_path)
    i = 0
    saved = 0
    while True:
        grabbed, frame = cap.read()
        if not grabbed:
            break
        if i % every_n == 0:
            cv.imwrite(os.path.join(out_dir, f'{video_name}_{i}.png'), resize(frame))
            saved += 1
        i += 1
    cap.release()
    print(f'Sacuvano {saved} frejmova.')


def crop(frames_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    total = 0
    for name in sorted(os.listdir(frames_dir)):
        img = cv.imread(os.path.join(frames_dir, name))
        rects = cv.selectROIs('Oznaci kocke (ENTER za svaku, ESC za sledecu sliku)', img, showCrosshair=False)
        base = os.path.splitext(name)[0]
        for j, (x, y, w, h) in enumerate(rects):
            cv.imwrite(os.path.join(out_dir, f'{base}_{j}.png'), img[y:y + h, x:x + w])
        total += len(rects)
    cv.destroyAllWindows()
    print(f'Sacuvano {total} isjecaka u {out_dir}.')


def random_negatives(frames_dir, out_dir, per_frame, min_size=32, max_size=128):
    random.seed(42)  # isti isjecci pri svakom pokretanju
    os.makedirs(out_dir, exist_ok=True)
    total = 0
    for name in sorted(os.listdir(frames_dir)):
        img = cv.imread(os.path.join(frames_dir, name))
        h, w = img.shape[:2]
        base = os.path.splitext(name)[0]
        for j in range(per_frame):
            size = random.randint(min_size, max_size)
            x = random.randint(0, w - size)
            y = random.randint(0, h - size)
            cv.imwrite(os.path.join(out_dir, f'{base}_{j}.png'), img[y:y + size, x:x + size])
            total += 1
    print(f'Sacuvano {total} negativnih isjecaka u {out_dir}.')


def hard_negatives(frames_dir, out_dir, round_name):
    # Hard negative mining (Dalal i Triggs): SVM se obuci na trenutnim primjerima, pa se detektor pusti
    # na frejmove na kojima sigurno nema kocki. Sve sto tamo nadje je greska (npr. pecurke, auto, znakovi),
    # pa se ti isjecci dodaju u negativne primjere i SVM se pri sledecem obucavanju na njima popravi.
    import index
    index.SCORE_THRESHOLD = 0.0  # ovdje se uzimaju i nesigurne detekcije, da bi SVM naucio i njih
    hog = index.get_hog()
    clf = index.train_classifier('train', hog)
    total = 0
    for name in sorted(os.listdir(frames_dir)):
        img = cv.imread(os.path.join(frames_dir, name))
        gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
        base = os.path.splitext(name)[0]
        for j, (x1, y1, x2, y2) in enumerate(index.detect_boxes(gray, hog, clf)):
            x1, y1, x2, y2 = max(0, int(x1)), max(0, int(y1)), int(x2), int(y2)
            cv.imwrite(os.path.join(out_dir, f'{round_name}_{base}_{j}.png'), img[y1:y2, x1:x2])
            total += 1
    print(f'Hard negative mining ({round_name}): dodato {total} negativnih isjecaka u {out_dir}.')


USAGE = """Upotreba:
    python helpers/train.py frames <video> <izlazni_folder> <svaki_n_ti_frejm>
    python helpers/train.py crop <folder_sa_frejmovima> train/pos
    python helpers/train.py neg <folder_sa_frejmovima_bez_kocki> train/neg <isjecaka_po_frejmu>
    python helpers/train.py hard <folder_sa_frejmovima_bez_kocki> train/neg <ime_kruga>"""

if __name__ == '__main__':
    args = sys.argv[1:]
    if len(args) == 4 and args[0] == 'frames':
        extract_frames(args[1], args[2], int(args[3]))
    elif len(args) == 3 and args[0] == 'crop':
        crop(args[1], args[2])
    elif len(args) == 4 and args[0] == 'neg':
        random_negatives(args[1], args[2], int(args[3]))
    elif len(args) == 4 and args[0] == 'hard':
        hard_negatives(args[1], args[2], args[3])
    else:
        sys.exit(USAGE)