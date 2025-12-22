import json
import numpy as np
import cv2
from scipy.ndimage import rotate, gaussian_filter
import random

def apply_rotation(image, angle_range=(-5, 5)):
    """Apply small random rotation to simulate camera angle variations"""
    angle = random.uniform(angle_range[0], angle_range[1])
    return rotate(image, angle, reshape=False, order=1)

def apply_flip(image):
    """Randomly flip image horizontally or vertically"""
    flip_type = random.choice([None, 0, 1, -1])  # None, horizontal, vertical, both
    if flip_type is None:
        return image
    return np.flip(image, axis=flip_type)

def apply_blur(image, sigma_range=(0.1, 0.5)):
    """Apply very subtle Gaussian blur to simulate slight focus issues"""
    if random.random() < 0.3:  # Only apply to 30% of images
        sigma = random.uniform(sigma_range[0], sigma_range[1])
        return gaussian_filter(image, sigma=(sigma, sigma, 0))
    return image

def apply_brightness_contrast(image, brightness_range=(-15, 15), contrast_range=(0.9, 1.1)):
    """Adjust brightness and contrast to simulate lighting variations"""
    brightness = random.uniform(brightness_range[0], brightness_range[1])
    contrast = random.uniform(contrast_range[0], contrast_range[1])

    adjusted = image.astype(np.float32) * contrast + brightness
    return np.clip(adjusted, 0, 255).astype(np.uint8)

def apply_morphological_ops(image, kernel_size=2):
    """Apply very subtle dilation or erosion"""
    if random.random() < 0.2:  # Only apply to 20% of images
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        operation = random.choice(['dilate', 'erode'])

        if operation == 'dilate':
            return cv2.dilate(image, kernel, iterations=1)
        else:
            return cv2.erode(image, kernel, iterations=1)
    return image

def apply_color_temperature(image, shift_range=(-10, 10)):
    """Apply subtle color temperature shift to simulate different lighting conditions"""
    if random.random() < 0.3:  # Apply to 30% of images
        shift = random.uniform(shift_range[0], shift_range[1])
        adjusted = image.astype(np.float32).copy()

        # Warm (positive) or cool (negative) shift
        adjusted[:, :, 0] = np.clip(adjusted[:, :, 0] - shift, 0, 255)  # Red
        adjusted[:, :, 2] = np.clip(adjusted[:, :, 2] + shift, 0, 255)  # Blue

        return adjusted.astype(np.uint8)
    return image

def apply_noise(image, noise_level=2):
    """Add very subtle Gaussian noise"""
    if random.random() < 0.2:  # Apply to 20% of images
        noise = np.random.normal(0, noise_level, image.shape)
        noisy_image = image.astype(np.float32) + noise
        return np.clip(noisy_image, 0, 255).astype(np.uint8)
    return image

def apply_gamma_correction(image, gamma_range=(0.9, 1.1)):
    """Apply subtle gamma correction to simulate exposure variations"""
    if random.random() < 0.3:  # Apply to 30% of images
        gamma = random.uniform(gamma_range[0], gamma_range[1])
        inv_gamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255
                          for i in range(256)]).astype(np.uint8)
        return cv2.LUT(image, table)
    return image

def augment_image(image_array, seed=None):
    """
    Apply a random combination of augmentations to simulate real-world conditions.
    All augmentations are subtle to maintain data integrity.
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    image = np.array(image_array, dtype=np.uint8)

    # Apply augmentations in a realistic order
    image = apply_flip(image)
    image = apply_rotation(image)
    image = apply_brightness_contrast(image)
    image = apply_gamma_correction(image)
    image = apply_color_temperature(image)
    image = apply_blur(image)
    image = apply_morphological_ops(image)
    image = apply_noise(image)

    return image.tolist()

def augment_dataset(input_json, output_json, augmentations_per_image=5):
    """
    Load images from JSON, create augmented versions, and save to new JSON.

    Args:
        input_json: Path to input JSON file with image data
        output_json: Path to output JSON file for augmented data
        augmentations_per_image: Number of augmented versions to create per original image
    """
    print(f"Loading data from {input_json}...")
    with open(input_json, 'r') as f:
        data = json.load(f)

    print(f"Loaded {len(data)} original images.")

    augmented_data = []

    # Keep all original images
    for item in data:
        augmented_data.append(item)

    print(f"Creating {augmentations_per_image} augmented versions per image...")

    # Create augmented versions
    for idx, item in enumerate(data):
        if (idx + 1) % 10 == 0:
            print(f"Processing image {idx + 1}/{len(data)}...")

        concentration = item['concentration']
        original_image = item['image_rgb_array']

        for aug_num in range(augmentations_per_image):
            # Use different seed for each augmentation
            seed = idx * 1000 + aug_num
            augmented_image = augment_image(original_image, seed=seed)

            augmented_data.append({
                'concentration': concentration,
                'image_rgb_array': augmented_image,
                'augmented': True,
                'original_idx': idx,
                'aug_num': aug_num
            })

    print(f"\nTotal images after augmentation: {len(augmented_data)}")
    print(f"  - Original images: {len(data)}")
    print(f"  - Augmented images: {len(augmented_data) - len(data)}")

    print(f"\nSaving augmented data to {output_json}...")
    with open(output_json, 'w') as f:
        json.dump(augmented_data, f)

    print("Augmentation complete!")
    return augmented_data

if __name__ == "__main__":
    # Set parameters
    input_file = 'processed_image_data.json'
    output_file = 'augmented_image_data.json'
    augmentations_per_image = 5  # Create 5 augmented versions of each image

    # Run augmentation
    augmented_data = augment_dataset(
        input_file,
        output_file,
        augmentations_per_image=augmentations_per_image
    )

    print(f"\nAugmented dataset saved to {output_file}")
    print(f"You can now use this file for feature extraction and model training.")
