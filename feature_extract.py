import sys
#sys.path.append('../../mysoftware')

import os
import torch
import numpy as np

from torch.utils.data import DataLoader
from options.train_options import TrainOptions
from networks.trainer import Trainer
from data.feature_dataloader import create_feature_dataloader

def get_val_opt(data_path):
    val_opt = TrainOptions().parse(print_options=False)
    val_opt.isTrain = False
    val_opt.no_resize = False
    val_opt.no_crop = False
    val_opt.serial_batches = True
    val_opt.data_label = 'val'
    val_opt.jpg_method = ['pil']
    val_opt.dataroot = data_path  # Set the data path
    val_opt.batch_size = 32  # Adjust batch size as needed
    val_opt.num_workers = 4  # Enable parallel data loading
    val_opt.arch = 'CLIP:ViT-L/14'
    return val_opt

def save_features_memmap(data_loader, model, save_dir, save_file, feature_dim, device):
    """
    Extract features and save them incrementally into a single .npy file using memmap.

    Args:
        data_loader (DataLoader): DataLoader for the dataset.
        model (torch.nn.Module): Feature extraction model.
        save_dir (str): Directory to save the features.
        save_file (str): Name of the .npy file to save features.
        feature_dim (int): Dimensionality of the features output by the model.
        device (torch.device): Device to use (GPU or CPU).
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
            # Move images to the appropriate device
            images = images.to(device)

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


if __name__ == '__main__':
    # Check for GPU availability
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Path to the dataset
    data_path = './datasets_Dalle_and_others/others/fake/ADM_2k'#/path/to/your/data'
    save_dir = './extracted_features'
    save_file = 'trial_features_2.npy'

    # Define feature dimensionality based on your model
    feature_dim = 768  # Example: 512-dimensional features

    # Parse options and set up the environment
    val_opt = get_val_opt(data_path)

    # Initialize model directly
    model = Trainer(val_opt)
    model.eval()
    model.return_feature = True

    # Create data loader
    
    data_loader = create_feature_dataloader(data_path=data_path, batch_size=32, num_workers=4)

    # Save features incrementally
    save_features_memmap(data_loader, model, save_dir, save_file, feature_dim, device)

'''#load the saved features
features = np.load(os.path.join(save_dir, save_file))
print(features.shape)  # (num_images, feature_dim)'''
