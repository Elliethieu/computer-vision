import os
import torch
import numpy as np
import torch.nn as nn
from torch.utils.data import DataLoader
from options.train_options import TrainOptions
from data.feature_dataloader import create_feature_dataloader

from models.mae import init_mae_viTB16, MAEVisionTransformer, partial 
from networks.trainer import Trainer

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


def save_features(data_loader, model_name, save_dir, save_file, device):
    """
    Extract features and save them directly into a single .npy file.

    Args:
        data_loader (DataLoader): DataLoader for the dataset.
        model (torch.nn.Module): Feature extraction model. 'clip' or 'mae'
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

    feature_dim = 768
    # Initialize an empty numpy array in memory
    feature_matrix = np.zeros((total_samples, feature_dim), dtype='float32')

    with torch.no_grad():
        # Initilize the model according to name, and set feature dimension (before loading data)
        if model_name == 'clip':
            val_opt = get_val_opt(data_path)  # Parse options and set up the environment
            model = Trainer(val_opt)
            model.eval()
            model.return_feature = True
            # clip has 768 for next to last layer
            #feature_dim = 768  
        elif model_name == 'mae':
            model = MAEVisionTransformer(
            patch_size=16, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4, qkv_bias=True,
            norm_layer=partial(nn.LayerNorm, eps=1e-6), drop_path_rate=0,
            num_classes=2, ret_emb=True,
            pretrain=True)
            model.eval()
            #feature_dim = model.get_embedding_dim()
            print('mae feature dim: ', feature_dim)
        else:
            raise ValueError(f"Unsupported model name: {model_name}")
                

        offset = 0  # Track the row index for writing features
        for i, (images, paths) in enumerate(data_loader):
            # Move images to the appropriate device
            images = images.to(device)

            # Check which model is being used and extract features
            if model_name == 'clip':
                features = model.model(images, return_feature=True).cpu().numpy()

            elif model_name == 'mae':
                model = model.to(device)
                #features = model.forward(images, ret_features=True)[1].cpu().numpy() #old practice
                features = model(images, ret_features=True)[1].cpu().numpy() #better practice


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
    # choose 'clip' or 'mae' as the model:
    model_name = 'clip'

    # get test data_paths from fake folder:
    path_Dalle = '/nobackup/thieu/UniversalFakeDetect/datasets_Dalle_and_others/Dalle/Dalle3_huggingface_19k'
    path_ADM = '/nobackup/thieu/UniversalFakeDetect/datasets_Dalle_and_others/GenImage/ADM/imagenet_ai_0508_adm/train/ai'  # Replace with your folder path
    path_BigGAN = '/nobackup/thieu/UniversalFakeDetect/datasets_Dalle_and_others/GenImage/BigGAN/imagenet_ai_0419_biggan/train/ai'
    path_glide = '/nobackup/thieu/UniversalFakeDetect/datasets_Dalle_and_others/GenImage/glide/imagenet_glide/train/ai'
    path_VQDM = '/nobackup/thieu/UniversalFakeDetect/datasets_Dalle_and_others/GenImage/VQDM/imagenet_ai_0419_vqdm/train/ai'
    path_wukong = '/nobackup/thieu/UniversalFakeDetect/datasets_Dalle_and_others/GenImage/wukong/imagenet_ai_0424_wukong/train/ai'
    path_Midjourney = '/nobackup/thieu/UniversalFakeDetect/datasets_Dalle_and_others/GenImage/Midjourney/imagenet_midjourney/train/ai'
    path_stable_diff_v_1_4 = '/nobackup/thieu/UniversalFakeDetect/datasets_Dalle_and_others/GenImage/stable_diffusion_v_1_4/imagenet_ai_0419_sdv4/train/ai'
    path_stable_diff_v_1_5 = '/nobackup/thieu/UniversalFakeDetect/datasets_Dalle_and_others/GenImage/stable_diffusion_v_1_5/imagenet_ai_0424_sdv5/train/ai'
    path_Dalle2 = '/nobackup/thieu/UniversalFakeDetect/datasets_Dalle_and_others/others/dalle2_synthbuster_1k'

    real_path = '/nobackup/thieu/UniversalFakeDetect/datasets_Dalle_and_others/imagenet/ILSVRC/Data/CLS-LOC/test'
    
    Dalle_test_path = '/nobackup/thieu/UniversalFakeDetect/datasets_Dalle_and_others/Dalle/dalle3_synthbuster_1k'

    others_test_path = '/nobackup/thieu/UniversalFakeDetect/datasets_Dalle_and_others/others/fake'
    #directories = list_directories(others_test_path)
    #directories = [Dalle_test_path]
    directories = [path_Dalle2]
    #directories = [path_ADM,path_BigGAN, path_glide, path_VQDM, path_wukong, path_Midjourney, path_stable_diff_v_1_4, path_stable_diff_v_1_5]
    #print(directories)
    
    
    # Check for GPU availability
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Set save directory
    save_dir = './extracted_features/test'


    for data_path in directories:
        print(f"Processing folder: {data_path}")

        # Create data loader and load data from path and preprocess according to the model
        data_loader = create_feature_dataloader(data_path=data_path, model= model_name, batch_size=32, num_workers=4)

        # initialize model, extract features and save feature
        save_file = f"{os.path.basename(data_path)}.npy"
        
        #folder_name = data_path.split('/')[-4] 
        #save_file = f"{folder_name}.npy"
        
        #save_file = "imagenet.npy"
        save_path = os.path.join(save_dir, save_file)
        save_features(data_loader, model_name, save_dir, save_file, device) #features are extracted here
        print(f"Saved features to {save_path}")

        # Load and validate the saved features
        try:
            features = np.load(save_path)
            print(f"Loaded features with shape: {features.shape}")
        except Exception as e:
            print(f"Error loading the saved features: {e}")

    
