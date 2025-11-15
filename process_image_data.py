import json
import numpy as np
import pandas as pd

# Load the JSON data
print("Loading data from processed_image_data.json...")
with open('processed_image_data.json', 'r') as f:
    loaded_images_data = json.load(f)

print(f"Loaded {len(loaded_images_data)} entries.")

# Process the data
flattened_data = []

for item in loaded_images_data:
    concentration_value = float(item['concentration'])

    # Convert the image_rgb_array back to numpy array for calculation
    image_rgb_array = np.array(item['image_rgb_array'])

    # Calculate average RGB values
    avg_red = np.mean(image_rgb_array[:, :, 0])
    avg_green = np.mean(image_rgb_array[:, :, 1])
    avg_blue = np.mean(image_rgb_array[:, :, 2])

    # Calculate normalized RGB values (divide by 255)
    norm_avg_red = avg_red / 255.0
    norm_avg_green = avg_green / 255.0
    norm_avg_blue = avg_blue / 255.0

    flattened_data.append({
        'Concentration': concentration_value,
        'Avg_Red': avg_red,
        'Avg_Green': avg_green,
        'Avg_Blue': avg_blue,
        'Norm_Avg_Red': norm_avg_red,
        'Norm_Avg_Green': norm_avg_green,
        'Norm_Avg_Blue': norm_avg_blue
    })

# Create DataFrame
df_rgb_data = pd.DataFrame(flattened_data)

print("\nDataFrame 'df_rgb_data' created successfully.")
print("\nFirst 5 rows of df_rgb_data:")
print(df_rgb_data.head())
print("\nInfo of df_rgb_data:")
df_rgb_data.info()

# Export to JSON
output_filename = 'processed_data.json'
with open(output_filename, 'w') as f:
    json.dump(flattened_data, f, indent=2)

print(f"\nData exported to {output_filename}")
print(f"Total entries exported: {len(flattened_data)}")
