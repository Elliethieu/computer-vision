import os
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms
from torchvision.transforms import InterpolationMode
import clip

class FeatureExtractionDataset(Dataset):
    def __init__(self, data_path, transform=None):
        """
        Dataset class for feature extraction.

        Args:
            data_path (str): Path to the directory containing images.
            transform (callable, optional): Transformations to apply to the images.
        """
        self.data_path = data_path
        self.image_paths = [
            os.path.join(data_path, fname) for fname in os.listdir(data_path) if fname.lower().endswith(('.png', '.jpg', '.jpeg'))
        ]
        self.transform = transform if transform else transforms.Compose([
            transforms.Resize((224, 224)),  # Resize images for model input
            transforms.ToTensor(),         # Convert images to tensors
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])  # Normalize to [-1, 1]
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        img = Image.open(img_path).convert("RGB")  # Ensure RGB format
        img = self.transform(img)
        return img, img_path  # Return image and its path for reference


def create_feature_dataloader(data_path, model= 'mae', batch_size=32, num_workers=4):
    """
    Create a DataLoader for feature extraction.

    Args:
        model: clip or mae (Clip Vit L14 or masked auto encoder) 
        data_path (str): Path to the directory containing images.
        batch_size (int, optional): Number of images per batch. Defaults to 32.
        num_workers (int, optional): Number of subprocesses for data loading. Defaults to 4.

    Returns:
        DataLoader: A PyTorch DataLoader for feature extraction.
    """
    if model == 'clip':
        _, transform = clip.load("ViT-L/14")
    elif model == 'mae':
        transform =  transforms.Compose([
                    transforms.Resize(256, interpolation=InterpolationMode.BICUBIC),
                    transforms.CenterCrop(224),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
        
    dataset = FeatureExtractionDataset(data_path, transform = transform)
    data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return data_loader
