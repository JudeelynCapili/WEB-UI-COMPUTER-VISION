from __future__ import annotations

import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "sample_results"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def img(rel, alt, width="48%"):
    target = Path(rel)
    if not (RESULTS / target).is_file():
        return ""
    return f'<figure style="width:{width}"><img src="{html.escape(target.as_posix())}" alt="{html.escape(alt)}"><figcaption>{html.escape(alt)}</figcaption></figure>'


def page(number, title, objective, procedure, algorithm, observed, images):
    media = "<div class='images'>" + "".join(images) + "</div>" if images else "<p>Evidence image not generated. See activity output folder.</p>"
    return f"""<section class="page"><div class="kicker">SAMPLE DEMONSTRATION · ACTIVITY {number:02}</div>
    <h1>{html.escape(title)}</h1><p class="meta">Capili, Judeelyn M. · BSCS 4A · CSST 106</p>
    <h2>Objective</h2><p>{objective}</p><h2>Procedure</h2><p>{procedure}</p>
    <div class="callout"><b>Algorithms / techniques:</b> {algorithm}</div>
    <h2>Sample result and observation</h2><p>{observed}</p>{media}
    <h2>Conclusion</h2><p>The results show how the selected computer vision method processes the input image or dataset. The figures above correspond to the sample data listed on the cover.</p>
    <div class="footer">CSST 106 · COMPUTER VISION LABORATORY</div></section>"""


def main():
    reports = []
    a1 = read_json(RESULTS / "Activity_01/sample/analysis.json")
    reports.append(page(1, "Image fundamentals", "Inspect pixel-array dimensions, color channels, grayscale conversion and basic image operations.",
        "Loaded the supplied Ultralytics bus image; recorded shape and the center pixel; produced grayscale, center crop, half-size resize and 90-degree rotation.",
        "OpenCV image arrays; BGR-to-gray conversion; ROI slicing; interpolation resize; 90-degree rotation.",
        f"The sample is {a1.get('width','—')}×{a1.get('height','—')} pixels with {a1.get('channels','—')} channels. OpenCV stores color pixels in BGR order; the center pixel in RGB order is {a1.get('center_pixel_rgb','—')}.",
        [img("Activity_01/sample/original.jpg","Original sample"), img("Activity_01/sample/grayscale.png","Grayscale"), img("Activity_01/sample/crop.jpg","Center crop"), img("Activity_01/sample/rotated.jpg","Rotated sample"), img("Activity_01/sample/edited_center_pixel.jpg","Center pixel changed to red")]))
    reports.append(page(2, "Sobel and Canny edge detection", "Compare edge evidence from image gradients and a multi-stage edge detector.",
        "Converted the sample to grayscale; blurred it with a 3×3 Gaussian kernel; computed horizontal and vertical Sobel gradients and combined magnitude; applied Canny at thresholds 100 and 200.",
        "Gaussian blur; Sobel x/y; gradient magnitude; Canny non-maximum suppression and hysteresis.",
        "Sobel magnitude retains edge-strength detail and appears thicker. Canny suppresses many weak responses and produces a more selective edge map; threshold changes affect continuity and noise sensitivity.",
        [img("Activity_02/sample/original.png","Input grayscale"),img("Activity_02/sample/sobel.png","Sobel magnitude"),img("Activity_02/sample/canny.png","Canny edge map")]))
    reports.append(page(3, "Histogram and contrast enhancement", "Compare global equalization, adaptive contrast enhancement and contrast stretching.",
        "Calculated the grayscale histogram; applied OpenCV global equalization and CLAHE using an 8×8 grid and clip limit 2.0; applied 2nd–98th percentile contrast stretching.",
        "Histogram/CDF redistribution; cv2.equalizeHist; CLAHE; percentile contrast stretch.",
        "Global equalization spreads image intensities over a broader range. CLAHE enhances local regions with clipping to limit noise amplification. Contrast stretching maps a robust percentile range toward 0–255.",
        [img("Activity_03/sample/original.png","Original grayscale"),img("Activity_03/sample/equalized.png","Global equalization"),img("Activity_03/sample/clahe.png","CLAHE"),img("Activity_03/sample/histograms.png","Before and after histograms","100%")]))
    feat=read_json(RESULTS/"Activity_04/sample/features.json")
    comp=feat.get("comparisons",{})
    reports.append(page(4, "SURF feature study", "Explore keypoints, descriptors and threshold-sensitive Hessian-based feature detection.",
        "Attempted SURF detection at Hessian threshold 400; recorded availability; ran SIFT and ORB as documented alternatives and saved their keypoint visualizations.",
        "SURF Hessian keypoints/descriptors when available; SIFT scale-space features; ORB binary keypoints.",
        f"SURF status: {feat.get('SURF_status','not recorded')}. SIFT detected {comp.get('SIFT',{}).get('keypoints','—')} keypoints; ORB detected {comp.get('ORB',{}).get('keypoints','—')}. The current OpenCV wheel does not provide enabled SURF, so these results do not claim SURF descriptors.",
        [img("Activity_04/sample/sift_keypoints.jpg","SIFT keypoints"),img("Activity_04/sample/orb_keypoints.jpg","ORB keypoints")]))
    m5=read_json(RESULTS/"Activity_05/sample/metrics.json")
    reports.append(page(5, "PCA and eigenfaces", "Reduce LFW face images with whitened PCA and classify reduced features using an RBF SVM.",
        "Loaded LFW identities with at least 70 images; made the 80/20 random-state-42 split; fit randomized PCA with 150 components and whitening on training data only; trained a balanced RBF SVM; evaluated test predictions.",
        "Centered pixel vectors; randomized PCA; whitening; cumulative explained variance; balanced SVC with RBF kernel.",
        f"LFW sample: {m5.get('n_samples','—')} images, {m5.get('n_classes','—')} classes, {m5.get('n_features','—')} pixel features. Test accuracy {m5.get('test_accuracy','—')}; {m5.get('misclassified_test_faces','—')} test faces misclassified. Components for 90% variance: {m5.get('components_for_90_percent','—')}. See the full classification report in Activity_05/sample/classification_report.txt.",
        [img("Activity_05/sample/eigenfaces.png","First twelve eigenfaces"),img("Activity_05/sample/cumulative_variance.png","Cumulative explained variance"),img("Activity_05/sample/confusion_matrix.png","Test confusion matrix","100%"),img("Activity_05/sample/misclassified_faces.png","Misclassified test examples","100%")]))
    yolo_rows=[]
    try:
        yolo_rows=json.loads((RESULTS/"Activity_06/sample/detections.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        pass
    detections=sum(len(row.get("detections",[])) for row in yolo_rows)
    detected_names=sorted({d["class_name"] for row in yolo_rows for d in row.get("detections",[])})
    reports.append(page(6, "YOLOv11 object detection", "Run pretrained object detection and review bounding boxes, class labels and confidence scores.",
        "Loaded Ultralytics YOLO11n pretrained weights; ran inference on the bundled Ultralytics bus sample; saved annotated output and detection metadata. No custom training was run because no student dataset was supplied.",
        "YOLO11n object detection; confidence filtering; bounding boxes and class scores.",
        f"The sample run processed {len(yolo_rows)} frame(s) and returned {detections} detection(s). Detected labels: {', '.join(detected_names) or 'No stored detections'}. This is pretrained demo inference, not custom-dataset evaluation.",
        [img("Activity_06/sample/bus_00000.jpg","YOLO11n annotated sample","100%")]))
    m7=read_json(RESULTS/"Activity_07/sample/segmentation_metrics.json")
    reports.append(page(7, "Image segmentation", "Compare threshold, region, edge, watershed and optionally semantic segmentation outputs.",
        "Applied Otsu's global threshold, adaptive Gaussian threshold, Canny edges, connected seed-region growth from the image center, and marker-based watershed.",
        "Otsu thresholding; adaptive thresholding; Canny; four-neighbor region growing; distance-transform watershed.",
        f"Otsu selected threshold {m7.get('otsu_threshold','—')}; the center seed at {m7.get('region_seed_xy','—')} grew to {m7.get('region_grown_pixels','—')} pixels at tolerance {m7.get('region_tolerance','—')}; watershed found {m7.get('watershed_connected_foreground_regions','—')} connected foreground markers. The pretrained DeepLabV3 MobileNet sample labeled these pixel counts: {m7.get('semantic_pixel_counts_by_class',{})}.",
        [img("Activity_07/sample/otsu.png","Otsu mask"),img("Activity_07/sample/adaptive.png","Adaptive threshold mask"),img("Activity_07/sample/region_grow.png","Seed region"),img("Activity_07/sample/watershed.jpg","Watershed boundaries"),img("Activity_07/sample/semantic_overlay.jpg","Pretrained DeepLab semantic overlay"),img("Activity_07/sample/semantic_mask.png","Semantic label mask")]))
    style="""<style>@page{size:A4;margin:16mm}*{box-sizing:border-box}body{font:12px/1.55 Arial,sans-serif;color:#342b3c;margin:0;background:#faf8fb}.toolbar{position:sticky;top:0;background:#fff;padding:12px 4vw;border-bottom:1px solid #eee;display:flex;justify-content:space-between}.toolbar a,.toolbar button{background:#fff;border:1px solid #e8dce8;color:#895a86;border-radius:6px;padding:8px 11px;text-decoration:none;cursor:pointer}.page{background:#fff;max-width:850px;margin:24px auto;padding:42px 52px;min-height:1080px;box-shadow:0 5px 30px #41324610;break-after:page}.kicker{color:#a86196;font-size:9px;letter-spacing:2px;font-weight:bold}.page h1{font:600 28px Georgia,serif;color:#382d40;margin:8px 0}.meta{color:#918596;font-size:10px;border-bottom:1px solid #eee;padding-bottom:14px}.page h2{font:600 16px Georgia,serif;color:#795d7c;margin:22px 0 4px}.page p{margin:5px 0}.callout{margin:14px 0;background:#f8f2f8;border-left:3px solid #ad679b;padding:10px}.images{display:flex;flex-wrap:wrap;gap:2%;align-items:flex-start;margin:12px 0}.images figure{margin:0 0 12px}.images img{width:100%;max-height:350px;object-fit:contain;border:1px solid #eee;border-radius:4px}.images figcaption{font-size:9px;color:#87788c;margin-top:4px}.footer{border-top:1px solid #eee;margin-top:28px;padding-top:10px;font-size:9px;color:#aa96aa;letter-spacing:.5px}.cover{min-height:1060px;display:flex;flex-direction:column;justify-content:space-between}.cover h1{font-size:42px}.notice{background:#fcf2f7;border:1px solid #eddbea;padding:14px;border-radius:6px;color:#825c7d}@media print{body{background:#fff}.toolbar{display:none}.page{box-shadow:none;margin:0 auto;padding:0;max-width:none;min-height:258mm}.cover{min-height:258mm}.images img{max-height:230px}}.cover-index{margin:48px 0 30px;padding:20px 22px;background:linear-gradient(120deg,#fcf7fb,#f8f4fc);border:1px solid #eee5f0;border-radius:8px}.cover-index h2{margin:0 0 12px;color:#795d7c;font:600 15px Georgia,serif}.cover-index-grid{display:grid;grid-template-columns:1fr 1fr;gap:0 24px}.cover-index-item{display:flex;gap:11px;align-items:baseline;padding:8px 0;border-top:1px solid #eadfeb;font-size:11px}.cover-index-item b{color:#a86196;font-size:9px;letter-spacing:1px}.source-note{color:#766d7b;font-size:10px}.cover-tail{margin-top:auto;padding-top:22px}</style>"""
    cover="""<section class='page cover'><div><div class='kicker'>CSST 106 - COMPUTER VISION</div><h1>Laboratory Report</h1><p class='meta'>Capili, Judeelyn M. | BSCS 4A | 1st Semester 2026-2027</p><p class='source-note'>Worked examples use the Ultralytics bus image and the Labeled Faces in the Wild dataset.</p></div><div class='cover-index'><h2>Activities in this report</h2><div class='cover-index-grid'><div class='cover-index-item'><b>01</b><span>Image fundamentals</span></div><div class='cover-index-item'><b>02</b><span>Edge detection</span></div><div class='cover-index-item'><b>03</b><span>Histogram and contrast</span></div><div class='cover-index-item'><b>04</b><span>SURF feature study</span></div><div class='cover-index-item'><b>05</b><span>PCA and eigenfaces</span></div><div class='cover-index-item'><b>06</b><span>YOLO object detection</span></div><div class='cover-index-item'><b>07</b><span>Image segmentation</span></div></div></div><div class='cover-tail'><p>OpenCV | scikit-learn | Ultralytics YOLO</p><div class='footer'>CSST 106 - COMPUTER VISION LABORATORY</div></div></section>"""
    body="<!doctype html><html><head><meta charset='utf-8'><title>CSST 106 · Sample Lab Results</title>"+style+"</head><body><div class='toolbar'><a href='../index.html'>← Vision Atelier</a><button onclick='window.print()'>Print / Save as PDF</button></div>"+cover+"".join(reports)+"</body></html>"
    output=RESULTS/"sample-lab-report.html"
    output.write_text(body,encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()

