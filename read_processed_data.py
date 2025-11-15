import json
import pandas as pd

# Load the processed data from JSON
print("Loading processed data from processed_data.json...")
with open('processed_data.json', 'r') as f:
    processed_data = json.load(f)

print(f"Loaded {len(processed_data)} entries.")

# Convert to DataFrame for easy manipulation
df = pd.DataFrame(processed_data)

print("\nDataFrame created successfully.")
print("\nFirst 10 rows:")
print(df.head(10))

print("\nDataFrame Info:")
df.info()

print("\nDataFrame Statistics:")
print(df.describe())

# Now you can use 'df' for your ML models
# For example:
# X = df[['Avg_Red', 'Avg_Green', 'Avg_Blue', 'Norm_Avg_Red', 'Norm_Avg_Green', 'Norm_Avg_Blue']]
# y = df['Concentration']
