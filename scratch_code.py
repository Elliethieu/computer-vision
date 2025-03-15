'''
import pandas as pd

df = pd.read_parquet('/nobackup/thieu/UniversalFakeDetect/datasets_Dalle_and_others/mscoco.parquet')
print(df.head())  # Inspect first few rows
print(df.columns)  # Check column names


import os

path_stable_diff_v_1_5 = '/nobackup/thieu/UniversalFakeDetect/datasets_Dalle_and_others/GenImage/stable_diffusion_v_1_5/imagenet_ai_0424_sdv5/train/ai'

# Navigate up to the "stable_diffusion_v_1_5" directory
folder_name = path_stable_diff_v_1_5.split('/')[-4]

# Create the .npy file name
npy_file_name = f"{folder_name}.npy"

print(npy_file_name)  # Output: stable_diffusion_v_1_5.npy



import os
print(os.cpu_count()) #I have 8 cpus on my Thinkpad

import torch

# Check if a GPU is available
if torch.cuda.is_available():
    print("Running on GPU")
else:
    print("Running on CPU")


import torch

device = torch.device("cpu")  # Force CPU
x = torch.randn(3, 3).to(device)
print(f"Running on: {x.device}")  # Outputs: cpu


import torch
print(torch.cuda.is_available())
'''
'''
import os
print(os.path.join(os.path.dirname(__file__), "experiments_pickle_files", "Dalle_val.pickle"))'''

'''
import numpy as np

final_file = './extracted_features/Dalle3_huggingface_19k_features.npy'
file_1  = './extracted_features/features_chunk_0.npy'
file_2  = './extracted_features/features_chunk_5000.npy'
other_file= './extracted_features/Dalle3_huggingface_19k_features_fixed.npy'


# Example: Re-saving the merged file
import numpy as np

final_features = np.memmap('./extracted_features/Dalle3_huggingface_19k_features.npy', dtype='float32', mode='r')
np.save('./extracted_features/Dalle3_huggingface_19k_features_fixed.npy', final_features)


# Load the file
try:
    features = np.load(other_file, mmap_mode='r', allow_pickle=False)  # Use mmap_mode='r' to avoid loading all into memory
    print(f"Loaded features with shape: {features.shape}")
except Exception as e:
    print(f"Error loading the file: {e}")
'''
'''
import numpy as np

# Path to the file
memmap_file = './extracted_features/Dalle3_huggingface_19k_features.npy'

# Load the flat array
final_features = np.memmap(memmap_file, dtype='float32', mode='r')

# Expected dimensions
num_samples = 19024  # Replace with actual number of samples
feature_dim = 768    # Replace with actual feature dimension

# Reshape into 2D matrix
reshaped_features = final_features.reshape((num_samples, feature_dim))

# Save the reshaped matrix as a proper .npy file
fixed_file = './extracted_features/Dalle3_huggingface_19k_features_fixed.npy'
np.save(fixed_file, reshaped_features)

print(f"Reshaped and saved features to {fixed_file} with shape: {reshaped_features.shape}")

    
'''
'''

from PIL import Image, UnidentifiedImageError
import os

def validate_images(directory):
    for root, _, files in os.walk(directory):
        for file in files:
            file_path = os.path.join(root, file)
            try:
                with Image.open(file_path) as img:
                    img.verify()  # Verify image integrity
            except (UnidentifiedImageError, IOError):
                print(f"Invalid image found and removed: {file_path}")
                os.remove(file_path)

validate_images('/nobackup/thieu/UniversalFakeDetect/datasets_Dalle_and_others/GenImage')


import os

def list_directories(path):
    directories = []
    for root, dirs, files in os.walk(path):
        for dir_name in dirs:
            directories.append(os.path.join(root, dir_name))
    return directories

# Example usage
path = '/nobackup/thieu/UniversalFakeDetect/datasets_Dalle_and_others/imagenet/ILSVRC/Data/CLS-LOC/train'  # Replace with your folder path
directories = list_directories(path)
for directory in directories:
    print(directory)
'''

import numpy as np

lambd_labeled = np.load('/nobackup/thieu/UniversalFakeDetect/constraint_result/constraint_opt_cvxpy_lambda_labeled.npy')
for i,x in enumerate(lambd_labeled):
    print(i)