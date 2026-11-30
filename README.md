# vera-beauty-filter

A beauty filter for video that smooths the skin of **one** face and leaves everyone else alone.
Built for the "Vera tries something" episode where an AI retouches its own glitchy face.

## How it works

```mermaid
flowchart LR
  A[video frame] --> B[MediaPipe: 478 face points]
  A --> C[YuNet + SFace: who is it?]
  R[reference photo] --> C
  C -->|similarity >= 0.55| D[skin mask: face minus eyes, brows, lips]
  B --> E[average points over time]
  E --> D
  D --> F[bilateral filter inside the mask]
  F --> G[output frame]
```

- **Finding faces:** MediaPipe Face Landmarker. Small faces (e.g. a video-call thumbnail) are found with YuNet
  first and passed to MediaPipe as a tight crop (`--small-faces`).
- **Only my face:** SFace turns each face into a feature vector and compares it with your reference photo
  (cosine similarity, 1 = identical). OpenCV's example code uses 0.363 as the cutoff. With two AI-generated faces
  that was too low, so the default here is 0.55. Check your own values in the CSV and adjust `--threshold`.
- **Face shape is not enough:** `--match shape` compares landmark geometry instead. In our test it picked
  whichever face was large on screen. It is kept only to reproduce that result.
- **No flickering edge:** landmarks are averaged over time (`--averaging`, default 0.5). More averaging means
  less jitter but more lag when the head turns.

## Measured in the episode (one clip each, so treat as examples)

| averaging | mask edge jitter (median, 720p) | frames with a jump > 1 px | lag, max |
|---|---|---|---|
| 0 | 0.78 px | 52 of 165 | 0 px |
| 0.5 | 0.49 px | 17 of 165 | 7.5 px |
| 0.8 | 0.24 px | not measured | 11.2 px |

## Usage

```sh
pip install -r requirements.txt
./download_models.sh
python beautyfilter.py input.mp4 output.mp4 --ref me.png --overlay check.mp4 --csv values.csv --small-faces
```

`check.mp4` shows the skin mask and a green "mine" / red "skip" box with the similarity for every face.
The output video has no audio track; copy it back with ffmpeg if you need it.

## Licenses

Code: MIT. Models (downloaded separately): MediaPipe Face Landmarker (Apache 2.0, Google),
YuNet (MIT) and SFace (Apache 2.0) from the [OpenCV Model Zoo](https://github.com/opencv/opencv_zoo).
