import sys
sys.path.append('../../mysoftware')

import os
import torch
import numpy as np

from torch.utils.data import DataLoader
from data import create_dataloader
from options.train_options import TrainOptions
from networks.trainer import Trainer
from data.feature_dataloader import create_feature_dataloader

def get_val_opt():
    val_opt = TrainOptions().parse(print_options=False)
    val_opt.isTrain = False
    val_opt.no_resize = False
    val_opt.no_crop = False
    val_opt.serial_batches = True
    val_opt.data_label = 'val'
    val_opt.jpg_method = ['pil']
    val_opt.batch_size = 128  # Adjust batch size as needed
    val_opt.num_workers = 4  # Enable parallel data loading
    val_opt.arch = 'CLIP:ViT-L/14'
    return val_opt

def save_features_memmap(data_loader, model, save_dir, save_file, feature_dim):
    """
    Extract features and save them incrementally into a single .npy file using memmap.

    Args:
        data_loader (DataLoader): DataLoader for the dataset.
        model (torch.nn.Module): Feature extraction model.
        save_dir (str): Directory to save the features.
        save_file (str): Name of the .npy file to save features.
        feature_dim (int): Dimensionality of the features output by the model.
    """

    # Ensure save directory exists
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, save_file)

    # Estimate the total number of samples
    total_samples = len(data_loader.dataset)
    print(f"Total samples: {total_samples}")

    # Create a memory-mapped file for incremental saving
    feature_matrix = np.memmap(save_path, dtype='float32', mode='w+', shape=(total_samples, feature_dim))

    with torch.no_grad():
        offset = 0  # Track the row index for writing features
        for i, (images, paths) in enumerate(data_loader):
            # Extract features
            features = model.model(images, return_feature=True).cpu().numpy()

            # Write features directly to the memory-mapped file
            batch_size = features.shape[0]
            feature_matrix[offset:offset + batch_size, :] = features
            offset += batch_size

            # Print progress
            print(f"Processed batch {i + 1}/{len(data_loader)}, saved {offset} images' features")

    # Flush changes to disk
    feature_matrix.flush()
    print(f"Final feature matrix saved to {save_path}")

def extract_and_save_all_features(data_root, model, save_root, batch_size=32, num_workers=4, feature_dim=512):
    """
    Extract features for all images in a directory tree, preserving the structure using save_features_memmap.

    Args:
        data_root (str): Root directory containing subfolders of images.
        model (torch.nn.Module): Feature extraction model.
        save_root (str): Root directory to save the feature files.
        batch_size (int): Number of images to process per batch.
        num_workers (int): Number of subprocesses for data loading.
        feature_dim (int): Dimensionality of the features output by the model.
    """
    # Ensure the save root directory exists
    os.makedirs(save_root, exist_ok=True)

    # Traverse the directory tree
    for root, dirs, files in os.walk(data_root):
        print(f"Scanning {root}: {len(files)} files found")
        # Filter image files
        image_files = [f for f in files if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        if not image_files:
            continue

        # Compute the relative path for saving features
        relative_path = os.path.relpath(root, data_root)
        save_path = os.path.join(save_root, relative_path)
        os.makedirs(save_path, exist_ok=True)

         # Create DataLoader for the current folder
        data_loader = create_feature_dataloader(root, batch_size=batch_size, num_workers=num_workers)

        # Save features for the current folder using memory-mapped file
        feature_file_path = os.path.join(save_path, "features.npy")
        save_features_memmap(data_loader, model, feature_file_path, feature_dim)

if __name__ == '__main__':
    
    # Path to the root folder containing subfolders of images
    data_root = 'datasets_dalle_and_others'

    # Path to save features preserving the directory structure
    save_root = 'extracted_features'

    # Define feature dimensionality based on your model
    feature_dim = 768  # CLIP output has 768 dimensional features

    # Parse options and set up the environment
    val_opt = get_val_opt()

    # Initialize model directly
    model = Trainer(val_opt)
    model.eval()
    model.return_feature = True

    # Save features incrementally
    extract_and_save_all_features(data_root, model, save_root, batch_size=32, num_workers=4, feature_dim=feature_dim)
'''#load the saved features
features = np.load(os.path.join(save_dir, save_file))
print(features.shape)  # (num_images, feature_dim)

import numpy as np
features = np.load('./extracted_features/folder1/features.npy', mmap_mode='r')
print(features.shape)  # (num_images_in_folder, feature_dim)
'''
