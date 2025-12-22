## How you should get the data for this repo
1) Go to your google drive and download the json file - processed_data.json locally on your laptop
2) Open your code editor and drag and drop the downloaded file into the repository. OPTIONAL: Then make a venv, go into your venv, and run pip install requirements.txt
3) Run python3 process_image_data.py
4) This will create a processed_image_data.json
5) read_processed_data.py has the script for loading the processed json into memory

## Chlorine Concentration Prediction Pipeline

### Setup
1. Create a virtual environment (recommended):
   ```bash
   python -m venv venv
   venv\Scripts\activate  # Windows
   source venv/bin/activate  # Mac/Linux
   ```

2. Install required packages:
   ```bash
   pip install -r requirements.txt
   ```

### Running the Complete Pipeline

To run the entire pipeline (augmentation + feature extraction + model training):
```bash
python run_full_pipeline.py
```

This will:
1. **Augment images** with realistic variations (rotation, flip, blur, lighting changes, etc.)
2. **Extract enhanced features** including RGB, HSV, LAB color spaces, ratios, and statistics
3. **Train and compare** Lasso and Ridge regression models
4. **Generate results** including comparison metrics and visualizations

### Individual Scripts

You can also run each step separately:

#### 1. Image Augmentation
```bash
python augment_images.py
```
Creates augmented dataset with realistic transformations:
- Rotation (-5° to +5°)
- Random flips
- Subtle blur (minimal, realistic)
- Brightness/contrast adjustments
- Subtle dilation/erosion
- Color temperature shifts
- Minimal noise
- Gamma correction

#### 2. Feature Extraction
```bash
python extract_features.py
```
Extracts comprehensive color features:
- **RGB statistics**: mean and standard deviation
- **Normalized RGB**: chromaticity coordinates (different from R/255!)
- **Color ratios**: R/G, R/B, G/B (lighting-invariant)
- **Color differences**: R-G, R-B, G-B
- **HSV features**: Hue, Saturation, Value statistics
- **LAB features**: Lightness, A, B statistics (perceptually uniform)
- **Additional metrics**: brightness, saturation, dominant channel

#### 3. Model Training
```bash
python train_models.py
```
Trains and compares:
- Lasso Regression (L1 regularization, alpha=0.1)
- Ridge Regression (L2 regularization, alpha=0.1)

Provides:
- Training and testing metrics (R², RMSE, MAE)
- Cross-validation scores
- Overfitting analysis
- Comparison table
- Prediction visualizations

### Output Files

After running the pipeline, you'll have:
- `augmented_image_data.json` - Augmented images with concentration labels
- `features_data.json` - Extracted features for all images
- `model_comparison.csv` - Detailed comparison of Lasso vs Ridge
- `model_comparison.png` - Visualization of actual vs predicted values

### Key Improvements

1. **Data Augmentation**: 5x more training data with realistic variations
2. **Enhanced Features**: 30+ features instead of just 6 RGB values
3. **Better Color Representation**:
   - HSV for perceptual color analysis
   - LAB for uniform color space
   - Ratios for lighting invariance
4. **Model Comparison**: Direct comparison of Lasso vs Ridge with multiple metrics