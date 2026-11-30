# Runnable CSST 106 lab procedures

The browser portfolio provides immediate, local demonstrations. These Python scripts implement the OpenCV/scikit-learn/Ultralytics procedures described in the supplied handouts and save reproducible artifacts under `sample_results/`. The bundled bus photo is the public Ultralytics demo image at https://ultralytics.com/images/bus.jpg; it is sample data, not a student-collected image.

## Setup (Windows PowerShell)

From the project root:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r python\requirements.txt
python python\scripts\download_sample.py
```

Run modules from the `python` directory (so `cv_labs` resolves as a package):

```powershell
cd python
python -m cv_labs.lab01_images
python -m cv_labs.lab02_edges
python -m cv_labs.lab03_histogram
python -m cv_labs.lab04_surf
python -m cv_labs.lab05_pca
python -m cv_labs.lab06_yolo predict --model yolo11n.pt
python -m cv_labs.lab07_segmentation
python generate_sample_report.py
```

Pass `--image PATH` to Activities 1–4 and 7 to use your own image. Pass `--out PATH` to choose an output directory. Activity 5 downloads the Labeled Faces in the Wild sample the first time it runs; it saves eigenfaces, a cumulative-variance plot, a confusion matrix, misclassified examples, and a classification report. Activity 6 downloads pretrained `yolo11n.pt` weights on first inference. To run video, pass a video file path with `--source`; webcam input uses `--source 0`.

## Custom YOLO dataset

Create a YOLO-format dataset and `data.yaml`, then run:

```powershell
python -m cv_labs.lab06_yolo train --data PATH\TO\data.yaml --epochs 100
python -m cv_labs.lab06_yolo val --model PATH\TO\best.pt --data PATH\TO\data.yaml
```

Training cannot be presented as completed without the student's annotated dataset. The supplied handout explains the expected `/images/{train,val}` and `/labels/{train,val}` structure.

## SURF and semantic segmentation notes

SURF needs an OpenCV-contrib build compiled with nonfree SURF enabled. Many prebuilt wheels expose no usable SURF implementation. Activity 4 records that condition and still runs SIFT/ORB comparisons when SURF is unavailable.

Activity 7 supports Otsu thresholding, adaptive thresholding, Canny boundaries, seed-based region growing, and watershed. Add `--semantic` to run pretrained DeepLabV3 MobileNet semantic segmentation; this downloads torchvision weights on first use.

The generated report at `sample_results/sample-lab-report.html` is explicitly a **sample demonstration report**, using the Ultralytics bus sample and LFW dataset. It is not evidence that the student ran these activities. Replace sample outputs with your own if submitting personal experiment results.
