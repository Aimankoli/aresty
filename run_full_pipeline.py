"""
Complete pipeline for chlorine test image analysis:
1. Augment images with realistic variations
2. Extract enhanced color features
3. Train and compare Lasso vs Ridge regression models
"""

import sys
import os

def run_pipeline(augmentations_per_image=5, alpha=0.1):
    """
    Run the complete pipeline.

    Args:
        augmentations_per_image: Number of augmented versions per original image
        alpha: Regularization parameter for Lasso and Ridge
    """
    print("="*70)
    print("CHLORINE CONCENTRATION PREDICTION PIPELINE")
    print("="*70)

    # Step 1: Image Augmentation
    print("\n" + "="*70)
    print("STEP 1: IMAGE AUGMENTATION")
    print("="*70)
    print(f"Creating {augmentations_per_image} augmented versions per image...")
    print("Augmentations include:")
    print("  - Random rotation (-5° to +5°)")
    print("  - Random flips (horizontal/vertical)")
    print("  - Subtle blur (simulating focus variations)")
    print("  - Brightness/contrast adjustments (lighting conditions)")
    print("  - Subtle morphological operations (dilation/erosion)")
    print("  - Color temperature shifts")
    print("  - Minimal noise addition")
    print("  - Gamma correction (exposure variations)")

    try:
        from augment_images import augment_dataset

        augmented_data = augment_dataset(
            input_json='processed_image_data.json',
            output_json='augmented_image_data.json',
            augmentations_per_image=augmentations_per_image
        )

        print("\n✓ Image augmentation completed successfully!")

    except FileNotFoundError as e:
        print(f"\n✗ Error: Could not find 'processed_image_data.json'")
        print("Please ensure you have run the data processing steps first.")
        print("See README.md for instructions.")
        return False
    except Exception as e:
        print(f"\n✗ Error during augmentation: {e}")
        return False

    # Step 2: Feature Extraction
    print("\n" + "="*70)
    print("STEP 2: ENHANCED FEATURE EXTRACTION")
    print("="*70)
    print("Extracting comprehensive color features...")
    print("Feature categories:")
    print("  - RGB statistics (mean, std)")
    print("  - Normalized RGB chromaticity")
    print("  - Color ratios (R/G, R/B, G/B)")
    print("  - Color differences (R-G, R-B, G-B)")
    print("  - HSV color space (Hue, Saturation, Value)")
    print("  - LAB color space (Lightness, A, B)")
    print("  - Additional metrics (brightness, saturation, dominant channel)")

    try:
        from extract_features import process_augmented_data

        df = process_augmented_data(
            input_json='augmented_image_data.json',
            output_json='features_data.json'
        )

        print("\n✓ Feature extraction completed successfully!")

    except Exception as e:
        print(f"\n✗ Error during feature extraction: {e}")
        return False

    # Step 3: Model Training and Comparison
    print("\n" + "="*70)
    print("STEP 3: MODEL TRAINING AND COMPARISON")
    print("="*70)
    print(f"Training both models with alpha={alpha}...")
    print("Models:")
    print("  - Lasso Regression (L1 regularization)")
    print("  - Ridge Regression (L2 regularization)")

    try:
        from train_models import (
            load_features, prepare_data, train_and_evaluate_model,
            compare_models, plot_predictions, Lasso, Ridge
        )

        # Load and prepare data
        df = load_features('features_data.json')
        X_train, X_test, y_train, y_test, scaler, feature_names = prepare_data(df)

        # Train models
        lasso_model = Lasso(alpha=alpha, random_state=42, max_iter=10000)
        ridge_model = Ridge(alpha=alpha, random_state=42)

        lasso_results = train_and_evaluate_model(
            lasso_model, "Lasso Regression", X_train, X_test, y_train, y_test
        )

        ridge_results = train_and_evaluate_model(
            ridge_model, "Ridge Regression", X_train, X_test, y_train, y_test
        )

        # Compare models
        comparison_df = compare_models(lasso_results, ridge_results)
        comparison_df.to_csv('model_comparison.csv', index=False)

        # Create visualization
        try:
            plot_predictions(lasso_results, ridge_results)
        except:
            print("\nNote: Visualization could not be created (this is optional)")

        print("\n✓ Model training and comparison completed successfully!")

    except Exception as e:
        print(f"\n✗ Error during model training: {e}")
        import traceback
        traceback.print_exc()
        return False

    # Summary
    print("\n" + "="*70)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*70)
    print("\nGenerated files:")
    print("  1. augmented_image_data.json - Augmented image dataset")
    print("  2. features_data.json - Extracted features for all images")
    print("  3. model_comparison.csv - Detailed comparison of models")
    print("  4. model_comparison.png - Visualization of predictions")
    print("\nYou can now review the results and use the best model for predictions!")

    return True

if __name__ == "__main__":
    # Configuration
    AUGMENTATIONS_PER_IMAGE = 5  # Create 5 augmented versions of each image
    ALPHA = 0.1  # Regularization parameter for both models

    print("\nConfiguration:")
    print(f"  Augmentations per image: {AUGMENTATIONS_PER_IMAGE}")
    print(f"  Alpha (regularization): {ALPHA}")
    print()

    # Run the pipeline
    success = run_pipeline(
        augmentations_per_image=AUGMENTATIONS_PER_IMAGE,
        alpha=ALPHA
    )

    if success:
        sys.exit(0)
    else:
        print("\n" + "="*70)
        print("PIPELINE FAILED")
        print("="*70)
        print("Please check the error messages above and fix any issues.")
        sys.exit(1)
