# 🌾 CropVision AI — Crop Yield Prediction for Sustainable Agriculture

An AI-powered system that predicts crop yields using **XGBoost + PyTorch (CUDA)** with **SHAP explainability** and an interactive **climate scenario dashboard**.

## ✨ Key Features

- **Dual ML Models**: XGBoost (fast inference) + PyTorch Deep Network (GPU-accelerated on CUDA)
- **SHAP Explainability**: Transparent feature importance showing what drives yield predictions
- **Climate Scenario Slider**: Interactive "what-if" analysis for temperature and rainfall changes
- **Regional Heatmap**: Compare yields across 10 Indian agricultural regions
- **Premium Dashboard**: Glassmorphism dark-mode UI with real-time updates

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train models (generates data + trains XGBoost & PyTorch)
python train.py

# 3. Launch dashboard
python app.py
# Open http://localhost:5000
```

## 📁 Project Structure

```
├── data/
│   ├── generate_dataset.py     # Synthetic dataset generator
│   └── crop_yield_dataset.csv  # Generated dataset
├── src/
│   ├── data_preprocessing.py   # Feature engineering & encoding
│   ├── model.py                # XGBoost + PyTorch CropYieldNet
│   ├── explainability.py       # SHAP analysis & visualizations
│   └── predict.py              # Prediction with climate scenarios
├── static/
│   ├── index.html              # Dashboard UI
│   ├── styles.css              # Premium dark-mode styles
│   └── app.js                  # Client-side logic & Chart.js
├── models/                     # Saved models & SHAP artifacts
├── train.py                    # Training entry point
├── app.py                      # Flask API server
└── requirements.txt
```

## 🧠 Models

| Model | Type | Purpose |
|-------|------|---------|
| XGBoost | Gradient Boosting | Primary predictions + SHAP |
| CropYieldNet | PyTorch DNN (CUDA) | GPU-accelerated deep learning |

## 🌍 Aligned with UN SDGs
- **SDG 2**: Zero Hunger — optimizing food production
- **SDG 13**: Climate Action — modeling climate impacts
- **SDG 15**: Life on Land — promoting sustainable practices
