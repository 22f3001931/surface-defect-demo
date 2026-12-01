# Industrial surface defect segmentation - demo app

Streamlit app for the IITM DL & GenAI project (Kaggle: industrial-surface-defect-detection).
U-Net with ResNet34 encoder (input upscaled 2x), 5-fold ensemble, per-class post-processing tuned on out-of-fold predictions.

| | score |
|---|---|
| pooled out-of-fold (5 folds, tuned) | 0.7195 |
| Kaggle leaderboard (6-model ensemble) | 0.71662 |

Run locally: `pip install -r requirements.txt` then `streamlit run streamlit_app.py`.
Weights (float16) are in `weights/` (`models.json` lists them); `postprocess.json` holds the tuned thresholds.
Experiment tracking: Weights & Biases project `22f3001931-dl-genai-project/22f3001931-t32026`.
