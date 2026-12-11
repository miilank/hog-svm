#!/bin/bash
# Pokrece se iz korijena projekta: bash helpers/frames.sh
SKRIPTA=helpers/train.py
# snimci bez pokupljenih kocki (count.csv = 0) i na kojima se kocke ni ne vide.
# video16 ima 0 u count.csv, ali se na njemu vide kocke (igrac do njih ne stigne), pa nije ovdje.
BEZ_KOCKI="8 19 20"

rm -rf frames_no_cubes train/neg
for i in $(seq 1 20); do
    if [[ " $BEZ_KOCKI " == *" $i "* ]]; then
        python "$SKRIPTA" frames "data/videos/video$i.mp4" frames_no_cubes 5
    else
        python "$SKRIPTA" frames "data/videos/video$i.mp4" frames_cubes 30
    fi
done

# nasumicni negativni isjecci
python "$SKRIPTA" neg frames_no_cubes train/neg 10

# hard negative mining, dva kruga (train/pos mora vec postojati)
python "$SKRIPTA" hard frames_no_cubes train/neg hard1
python "$SKRIPTA" hard frames_no_cubes train/neg hard2

echo "train/pos: $(ls train/pos | wc -l), train/neg: $(ls train/neg | wc -l)"
