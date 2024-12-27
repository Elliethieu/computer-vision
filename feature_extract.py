import os
import torch
import numpy as np
from torch.utils.data import DataLoader
from options.train_options import TrainOptions
from networks.trainer import Trainer
from data.feature_dataloader import create_feature_dataloader

def list_directories(path):
    directories = []
    for root, dirs, files in os.walk(path):
        for dir_name in dirs:
            directories.append(os.path.join(root, dir_name))
    return directories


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


def save_features(data_loader, model, save_dir, save_file, feature_dim, device):
    """
    Extract features and save them directly into a single .npy file.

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

    # Initialize an empty numpy array in memory
    feature_matrix = np.zeros((total_samples, feature_dim), dtype='float32')

    with torch.no_grad():
        offset = 0  # Track the row index for writing features
        for i, (images, paths) in enumerate(data_loader):
            # Move images to the appropriate device
            images = images.to(device)

            # Extract features
            features = model.model(images, return_feature=True).cpu().numpy()

            # Write features to the array
            batch_size = features.shape[0]
            feature_matrix[offset:offset + batch_size, :] = features
            offset += batch_size

            # Print progress
            print(f"Processed batch {i + 1}/{len(data_loader)}, saved {offset} images' features")

    # Save the final feature matrix as a .npy file
    np.save(save_path, feature_matrix)
    print(f"Final feature matrix saved to {save_path}")


if __name__ == '__main__':
    # get test data_paths from fake folder:
    path = '/nobackup/thieu/UniversalFakeDetect/datasets_Dalle_and_others/Dalle/Dalle3_huggingface_19k'  # Replace with your folder path
    #directories = list_directories(path)
    directories = [path]
    print(directories)
    
    
    # Check for GPU availability
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Set save directory
    save_dir = './extracted_features'


    # Define feature dimensionality based on your model
    feature_dim = 768  # Example: 768-dimensional features


    for data_path in directories:
        print(f"Processing folder: {data_path}")

        # Parse options and set up the environment
        val_opt = get_val_opt(data_path)

        # Initialize model directly
        model = Trainer(val_opt)
        model.eval()
        model.return_feature = True

        # Create data loader
        data_loader = create_feature_dataloader(data_path=data_path, batch_size=32, num_workers=4)

        #save feature 
        save_file = f"{os.path.basename(data_path)}.npy"
        save_path = os.path.join(save_dir, save_file)
        save_features(data_loader, model, save_dir, save_file, feature_dim, device)
        print(f"Saved features to {save_path}")

        # Load and validate the saved features
        try:
            features = np.load(save_path)
            print(f"Loaded features with shape: {features.shape}")
        except Exception as e:
            print(f"Error loading the saved features: {e}")
