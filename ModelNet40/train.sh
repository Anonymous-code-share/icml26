#!/bin/sh

python main.py --model DGCNN --msg test4 --seed 8276 &&\

python main.py --model pointNet2ssg --msg test4 --seed 8276 &&\

python main.py --model pointMLP --msg test4 --seed 8276 &&\