# Traffic Anomaly Lab

Finds dangerous driving in ordinary video from one fixed roadside camera, without calibrating the camera first.

**Live demo: https://adityagabale12.github.io/urban-traffic-anomaly/**

Open a finished example, or analyse your own traffic video. Everything runs in your browser, so the video never leaves your device.

![Front page](docs/home.png)

## What it finds

| Event | How it is recognised |
|---|---|
| Wrong-way travel | Other vehicles at the same spot went the opposite way |
| Stationary vehicle | Standing still where others drive through or have to go around |
| Excess speed | Above the posted limit, or far faster than everyone else there |
| Harsh braking | Slowing harder than 4.2 m/s² |
| Weaving | Swinging sideways around its own path |
| Near miss | Two road users on course to meet within 1.6 s, followed by a close pass |
| Person in traffic | On foot in the vehicle lane with something approaching |

Each result has the video next to a reconstructed ground plan, a time–space diagram, speed and acceleration profiles, the score of every model, CSV export, and a notice to the traffic police in English, Marathi or Hindi.

![Analysis page](docs/analysis.png)

## How it works

```
video ─► YOLOv8n (ONNX) ─► ByteTrack-style tracker ─► pixels to metres ─► smoothed tracks
                                                                              │
            each vehicle compared with others that used the same spot (27 features, 3.2 s windows)
                                                                              │
        ┌──────────────┬───────────────────┬────────────────────┬─────────────┘
      Rules     Isolation forest    GRU autoencoder      Random forest
        └──────────────┴─────────┬─────────┴────────────────────┘
                    logistic meta-model ─► events, evidence, notice
```

- **No calibration.** Camera height and horizon are estimated from how vehicles shrink with distance. Marking a rectangle of known size on the road makes speeds more accurate.
- **No fixed idea of normal.** Every vehicle is judged against the others that passed the same place, so two-way streets and junctions work without setup.
- **Four models.** The random forest is the strongest, but it is nearly blind to a type of event it was never taught. The autoencoder, trained only on normal driving, covers part of that gap.

The full write-up, with equations, ablation and references, is on the [methods page](https://adityagabale12.github.io/urban-traffic-anomaly/#methods).

## Results

Labelled footage of road incidents is rarely open, so the models are trained and tested on simulated mixed traffic. Two road layouts, a T-junction and a curved road, were kept out of training.

| 100 minutes per test set | Precision | Recall | F1 | False alarms per minute |
|---|---|---|---|---|
| **Layouts never seen in training** | 85% | 60% | 0.70 | 0.40 |
| Layouts used in training, new scenes | 89% | 75% | 0.82 | 0.12 |
| Fixed-threshold baseline, unseen layouts | 6% | 61% | 0.11 | 48.16 |

On unseen layouts, 64 of 74 wrong-way, stationary, speeding and weaving events are found. Harsh braking is the weak spot, with 88 of 180.

In real footage with staged events, the system got 6 of 6 wrong-way, 6 of 8 stopping and 4 of 6 speeding cases right. Those two clips were also used during development, so this shows that the chain works on real video. It is not an independent accuracy figure.

Without a marked rectangle, the typical speed error is 10%, and nine in ten simulated cameras are within 21%.

## Limitations

- The camera has to stay still. Dashcam video does not work.
- Not tested at night, in heavy rain, or on Indian footage.
- Auto-rickshaws are detected as cars or trucks, because the detector was trained on COCO, which has no such class.
- Speeds are estimates and are not evidence for a fine.

## Run it on your computer

Needs Python 3.10 or newer.

```bash
git clone https://github.com/adityagabale12/urban-traffic-anomaly.git
cd urban-traffic-anomaly
./start.sh          # Mac and Linux. On Windows, double-click start.bat
```

It opens at `http://localhost:8000`. To try it, choose **Analyse a video** and pick `data/samples/street-staged.mp4`.

## Project layout

| Folder | |
|---|---|
| `traffic_anomaly/` | Detection, tracking, geometry, features, models and the local web app (FastAPI) |
| `web/` | The interface in plain HTML, CSS and JavaScript. `web/engine/` is the in-browser version of the analysis |
| `training/` | Traffic simulator data, training, evaluation, ablation and the website build |
| `models/` | Trained models and the evaluation results |
| `tests/` | 41 tests |

## Train, evaluate, test

```bash
pip install -r requirements-train.txt
python training/train.py            # about 20 minutes on 2 cores
python training/evaluate.py         # results on simulated roads
python training/ablation.py         # what if an event type is new?
python training/speed_accuracy.py   # speed error over simulated cameras
python -m pytest
```

The website is built into a folder and published on the `gh-pages` branch:

```bash
npm install onnxruntime-web@1.31.1
python training/build_site.py node_modules/onnxruntime-web site
```

## Credits

- Detector: YOLOv8n by [Ultralytics](https://github.com/ultralytics/ultralytics), AGPL-3.0
- Example street footage: [vehicle_counting_tensorflow](https://github.com/ahmetozlu/vehicle_counting_tensorflow) by Ahmet Özlü, MIT
- In-browser inference: [ONNX Runtime Web](https://github.com/microsoft/onnxruntime), MIT
- Fonts: STIX Two Text, IBM Plex Sans Condensed and Mukta, SIL Open Font Licence
- Methods: ByteTrack (Zhang et al., 2022), Intelligent Driver Model (Treiber et al., 2000), Isolation Forest (Liu et al., 2008)

Made by Aditya Gabale.
