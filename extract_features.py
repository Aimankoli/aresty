import json
import numpy as np
import pandas as pd
import cv2

def rgb_to_hsv(rgb_array):
    """Convert RGB image to HSV color space"""
    rgb_uint8 = np.array(rgb_array, dtype=np.uint8)
    hsv = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2HSV)
    return hsv

def rgb_to_lab(rgb_array):
    """Convert RGB image to LAB color space"""
    rgb_uint8 = np.array(rgb_array, dtype=np.uint8)
    lab = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2LAB)
    return lab

def extract_color_features(image_rgb_array):
    """
    Extract comprehensive color features from RGB image.

    Features extracted:
    - RGB statistics (mean, std)
    - HSV statistics (mean, std)
    - LAB statistics (mean, std)
    - Color ratios (R/G, R/B, G/B)
    - Color differences (R-G, R-B, G-B)
    - Normalized RGB
    - Color intensity metrics
    """
    rgb_array = np.array(image_rgb_array, dtype=np.float32)

    features = {}

    # === RGB Features ===
    # Mean values
    features['mean_R'] = np.mean(rgb_array[:, :, 0])
    features['mean_G'] = np.mean(rgb_array[:, :, 1])
    features['mean_B'] = np.mean(rgb_array[:, :, 2])

    # Standard deviations (captures color variation/uniformity)
    features['std_R'] = np.std(rgb_array[:, :, 0])
    features['std_G'] = np.std(rgb_array[:, :, 1])
    features['std_B'] = np.std(rgb_array[:, :, 2])

    # === Normalized RGB (chromaticity) ===
    # These are different from just dividing by 255 - they're normalized by total intensity
    total_intensity = features['mean_R'] + features['mean_G'] + features['mean_B']
    if total_intensity > 0:
        features['norm_r'] = features['mean_R'] / total_intensity
        features['norm_g'] = features['mean_G'] / total_intensity
        features['norm_b'] = features['mean_B'] / total_intensity
    else:
        features['norm_r'] = 0
        features['norm_g'] = 0
        features['norm_b'] = 0

    # === Color Ratios (useful for color comparison, lighting-invariant) ===
    if features['mean_G'] > 0:
        features['ratio_R_G'] = features['mean_R'] / features['mean_G']
    else:
        features['ratio_R_G'] = 0

    if features['mean_B'] > 0:
        features['ratio_R_B'] = features['mean_R'] / features['mean_B']
        features['ratio_G_B'] = features['mean_G'] / features['mean_B']
    else:
        features['ratio_R_B'] = 0
        features['ratio_G_B'] = 0

    # === Color Differences ===
    features['diff_R_G'] = features['mean_R'] - features['mean_G']
    features['diff_R_B'] = features['mean_R'] - features['mean_B']
    features['diff_G_B'] = features['mean_G'] - features['mean_B']

    # === HSV Color Space Features ===
    hsv = rgb_to_hsv(image_rgb_array)

    features['mean_H'] = np.mean(hsv[:, :, 0])  # Hue
    features['mean_S'] = np.mean(hsv[:, :, 1])  # Saturation
    features['mean_V'] = np.mean(hsv[:, :, 2])  # Value (brightness)

    features['std_H'] = np.std(hsv[:, :, 0])
    features['std_S'] = np.std(hsv[:, :, 1])
    features['std_V'] = np.std(hsv[:, :, 2])

    # === LAB Color Space Features ===
    # LAB is perceptually uniform and good for color analysis
    lab = rgb_to_lab(image_rgb_array)

    features['mean_L'] = np.mean(lab[:, :, 0])  # Lightness
    features['mean_A'] = np.mean(lab[:, :, 1])  # Green-Red component
    features['mean_B_lab'] = np.mean(lab[:, :, 2])  # Blue-Yellow component

    features['std_L'] = np.std(lab[:, :, 0])
    features['std_A'] = np.std(lab[:, :, 1])
    features['std_B_lab'] = np.std(lab[:, :, 2])

    # === Additional Metrics ===
    # Overall brightness/intensity
    features['brightness'] = np.mean(rgb_array)

    # Color saturation estimate (distance from grayscale)
    gray_estimate = np.mean([features['mean_R'], features['mean_G'], features['mean_B']])
    features['color_saturation'] = np.sqrt(
        (features['mean_R'] - gray_estimate)**2 +
        (features['mean_G'] - gray_estimate)**2 +
        (features['mean_B'] - gray_estimate)**2
    )

    # Dominant wavelength indicator (simplified)
    max_channel = max(features['mean_R'], features['mean_G'], features['mean_B'])
    if max_channel == features['mean_R']:
        features['dominant_channel'] = 0  # Red dominant
    elif max_channel == features['mean_G']:
        features['dominant_channel'] = 1  # Green dominant
    else:
        features['dominant_channel'] = 2  # Blue dominant

    return features

def process_augmented_data(input_json, output_json):
    """
    Load augmented image data and extract features for ML models.

    Args:
        input_json: Path to augmented image data JSON
        output_json: Path to save extracted features JSON
    """
    print(f"Loading augmented data from {input_json}...")
    with open(input_json, 'r') as f:
        data = json.load(f)

    print(f"Loaded {len(data)} images.")
    print("Extracting features...")

    processed_data = []

    for idx, item in enumerate(data):
        if (idx + 1) % 100 == 0:
            print(f"Processed {idx + 1}/{len(data)} images...")

        concentration = float(item['concentration'])
        image_rgb_array = item['image_rgb_array']

        # Extract all color features
        features = extract_color_features(image_rgb_array)

        # Add concentration as the target variable
        features['concentration'] = concentration

        # Add metadata if available
        if 'augmented' in item:
            features['is_augmented'] = item['augmented']
        else:
            features['is_augmented'] = False

        processed_data.append(features)

    print(f"\nExtracted {len(features) - 1} features per image (excluding concentration).")

    # Create DataFrame
    df = pd.DataFrame(processed_data)

    print("\nFeature extraction complete!")
    print("\nDataFrame Info:")
    print(df.info())
    print("\nFirst 5 rows:")
    print(df.head())

    # Save to JSON
    print(f"\nSaving features to {output_json}...")
    df.to_json(output_json, orient='records', indent=2)

    print(f"Features saved to {output_json}")

    return df

if __name__ == "__main__":
    # Process augmented data
    input_file = 'augmented_image_data.json'
    output_file = 'features_data.json'

    df = process_augmented_data(input_file, output_file)

    print("\n" + "="*60)
    print("FEATURE SUMMARY")
    print("="*60)
    print(f"Total samples: {len(df)}")
    print(f"Total features: {len(df.columns) - 1}")  # Exclude concentration
    print("\nFeature categories:")
    print("  - RGB statistics: mean_R, mean_G, mean_B, std_R, std_G, std_B")
    print("  - Normalized RGB (chromaticity): norm_r, norm_g, norm_b")
    print("  - Color ratios: ratio_R_G, ratio_R_B, ratio_G_B")
    print("  - Color differences: diff_R_G, diff_R_B, diff_G_B")
    print("  - HSV statistics: mean_H, mean_S, mean_V, std_H, std_S, std_V")
    print("  - LAB statistics: mean_L, mean_A, mean_B_lab, std_L, std_A, std_B_lab")
    print("  - Additional: brightness, color_saturation, dominant_channel")
    print("\nReady for model training!")
