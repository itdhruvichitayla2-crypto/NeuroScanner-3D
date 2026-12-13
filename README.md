# NeuroScan AI: brain tumor MRI classification (4 classes)
1. Install Python 3.11 or 3.12. In this folder: `python -m venv venv`, `venv\Scripts\activate`, `pip install -r requirements.txt`
2. Unzip Code102.zip here, so that `Code102/Training` and `Code102/Testing` exist.
3. `python baseline.py` (classical ML, CPU). Tested result: 87.4% test accuracy.
4. `python train.py` (ResNet18 transfer learning). Use Google Colab with a GPU: upload this folder and the ZIP.
   First run needs internet for the pretrained weights. Download `model.pth` into this folder.
5. Free chat key from Google AI Studio, then `set GEMINI_API_KEY=your-key` (Mac: `export`).
6. `python app.py`, open http://127.0.0.1:5000

## EDA findings (say these to the judges)
- 7,200 JPGs, balanced: 1,400 train + 400 test per class. No corrupt files.
- Mixed formats (RGB, grey, RGBA) and 447 image sizes: all converted to grey and resized.
- 322 extra duplicate copies; 111 groups cross train/test (mostly meningioma).
  Removed from training, leaving 5,299. Near-duplicates and same-patient slices may remain.
- No masks or patient data: this is classification, not segmentation.

## Team
Data: EDA charts, data.py. Model: baseline.py, train.py, error analysis. Web: app.py, slides, demo video.
