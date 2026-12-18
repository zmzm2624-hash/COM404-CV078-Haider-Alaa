# CV-078 | Ship detection in satellite images

COM404 • Al-Farabi University • Haider Alaa Mani Bunwan Al-Lami

Locate large vessels in harbour scenes, classify image chips and compare scene counts with a visual reference.

## Data and sources
[Robert Hammell, Ships in Satellite Imagery](https://www.kaggle.com/datasets/rhammell/ships-in-satellite-imagery) • Planet imagery. The program fetches the PNG data automatically. If Kaggle requires login, download the archive manually and put it at data/ships.zip. Do not commit the dataset.

Python implementation developed with ChatGPT using [OpenCV HOG](https://docs.opencv.org/4.x/d5/d33/structcv_1_1HOGDescriptor.html), [scikit-learn LinearSVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html), NumPy, Matplotlib and ReportLab. AI assistance included coding, debugging, visual estimates and drafting.

## Run
Open CV078.ipynb in Google Colab and run all cells, or follow the local steps below. The notebook contains the same code and reference data.

Use Python 3.11 or 3.12 in a fresh environment. From the project root run

    python -m pip install -r requirements.txt
    python main.py
    python report.py

To demonstrate quickly, run main.py again with the data already downloaded. Keep the default settings for the report.

## Method
Split the 4,000 chips by class with seed 78. Fit a linear SVM on HOG features, mine difficult training negatives and refit. Scan all scenes with 80 x 80 windows, filter background and shape, then suppress overlapping boxes. Count distinct large open-water vessels (about 40 pixels or longer), ignoring wakes, small boats and docked vessels. reference.csv supplies comparison counts only and never trains the classifier.

## Results
The supplied run achieved 97.0% chip accuracy and 0.99572 ROC-AUC on 800 held-out chips. The full scenes produced 63 boxes. See results/counts.csv for the visual comparison, results/boxes.csv for coordinates in pixels from the top left, results/metrics.csv for confusion counts, results/roc.png for the ROC curve and the eight JPEGs for detections. The AI visual review found 51 ships across eight scenes. Mean absolute count error was 1.75 ships per scene. These are visual estimates without human verification. Green boxes show predictions. Numbered yellow circles in visual_*.jpg show the approximate centres listed in centres.csv. The detector never uses these coordinates. Some wakes and coastal structures cause false positives.

![Scene 2](results/sfbay_2.jpg)
