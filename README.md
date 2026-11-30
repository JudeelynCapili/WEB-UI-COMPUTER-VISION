# Vision Atelier · CSST 106

A responsive, pink-and-violet computer vision laboratory portfolio for **Capili, Judeelyn M. · BSCS 4A**. It organizes the seven supplied lab activities into one browser-based interface.

## Open the site

Open `index.html` in a current desktop or mobile browser. No build step or server is required. Google Fonts are optional; the page falls back to system fonts. Image operations run locally in the browser.

## Activities

1. **Image fundamentals** — grayscale, crop, resize, rotate and pixel inspection.
2. **Edge detection** — Sobel gradient magnitude and a Canny-style edge pipeline.
3. **Histograms and contrast** — global equalization, contrast stretch, tile-based adaptive enhancement and histogram comparison.
4. **SURF feature study** — Hessian-response keypoint explorer. This educational approximation does not compute SURF descriptors or replace OpenCV-contrib SURF.
5. **PCA and eigenfaces** — small uploaded-image-set PCA visualization. This is not the supplied LFW + whitened PCA + SVM experiment; run the Python procedure from the source activity for that result.
6. **YOLOv11 object detection** — draw and export normalized YOLO annotations. Model inference/training requires Ultralytics and model weights and is not represented as completed in this browser app.
7. **Image segmentation** — Otsu thresholding, local adaptive thresholding, edge map and click-seed region growing. Semantic segmentation requires a separately trained/pretrained model.

The activity sequence follows the seven experiment topics. The source documents have inconsistent numbering in some headings (for example, the edge detection document labels itself Laboratory Exercise 3); the UI normalizes the navigation to Activities 1–7 without changing the topic names.

## Report and source materials

- `lab-report.html` is a print-ready report scaffold. Open it, fill each activity's results and conclusions with your own observations, add screenshots, then use **Print / Save as PDF**. Print the completed version for the required hard copy.
- `sample_results/sample-lab-report.html` is a separate, clearly labeled demonstration report generated from the included sample data. It shows what a completed report can look like, but it is not a personal lab submission.
- `references/` contains the seven supplied experiment documents for instructor review.
- `python/` contains runnable OpenCV, scikit-learn and YOLO procedures, requirements and setup instructions.

Do not enter fabricated metrics or screenshots: the report scaffold deliberately leaves evidence fields for results from your own runs.

## GitHub

This folder is ready to publish as a static GitHub repository. GitHub Pages can serve `index.html` from the repository root.
