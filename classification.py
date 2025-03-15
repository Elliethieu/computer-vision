import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score

import wandb

use_wandb = False
backbone = 'clip' #mae or clip for backbone feature extraction
mode = 'single'  #'single' for 1 linear layer (linear classifier), 'multi' for 2 linear layer

#Random sampling numbers
n = 19000  # Number of training samples from Dalle matrix

# Number of training samples from others matrix
m_1 = 1900*2 #real
m_2 = 1900*2 #ADM
m_3 = 1900*2 #BigGAN
m_4 = 1900*2 #glide
m_5 = 1900*2 #midjourney
m_6 = 0 #stable diff v14
m_7 = 0 #stable diff v15
m_8 = 0 #VQDM
m_9 = 0 #wukong

# Initialize a W&B run
if use_wandb:
    wandb.init(project="Dalle_detect", name="linear classifier and soft NN", config={
        "backbone": backbone,
        "mode": mode,
        "training data number": {"Dalle" : n, "others": [m_1, m_2, m_3, m_4, m_5, m_6, m_7, m_8, m_9]},
        "learning_rate": 0.001
    })

# Step 1: Load matrices 

if backbone  == 'clip':
    matrix_Dalle = np.load('extracted_features/Dalle3_huggingface_19k.npy') 

    matrix_real = np.load('extracted_features/imagenet_features.npy') 
    matrix_ADM = np.load('extracted_features/ADM_features.npy')
    matrix_BigGAN = np.load('extracted_features/BigGAN_features.npy')
    matrix_glide = np.load('extracted_features/glide_features.npy')
    matrix_Midjourney = np.load('extracted_features/Midjourney_features.npy')
    matrix_stable_diff_v_1_4 = np.load('extracted_features/stable_diffusion_v_1_4_features.npy')
    matrix_stable_diff_v_1_5 = np.load('extracted_features/stable_diffusion_v_1_5_features.npy')
    matrix_VQDM = np.load('extracted_features/VQDM_features.npy')
    matrix_wukong = np.load('extracted_features/wukong_features.npy')
elif  backbone == 'mae':
    matrix_Dalle = np.load('extracted_features_mae/Dalle3_huggingface_19k.npy') 

    matrix_real = np.load('extracted_features_mae/imagenet.npy') 
    matrix_ADM = np.load('extracted_features_mae/ADM.npy')
    matrix_BigGAN = np.load('extracted_features_mae/BigGAN.npy')
    matrix_glide = np.load('extracted_features_mae/glide.npy')
    matrix_Midjourney = np.load('extracted_features_mae/Midjourney.npy')
    matrix_stable_diff_v_1_4 = np.load('extracted_features_mae/stable_diffusion_v_1_4.npy')
    matrix_stable_diff_v_1_5 = np.load('extracted_features_mae/stable_diffusion_v_1_5.npy')
    matrix_VQDM = np.load('extracted_features_mae/VQDM.npy')
    matrix_wukong = np.load('extracted_features_mae/wukong.npy')

# Set the seed for reproducibility
np.random.seed(42)

#get random training data
indices_Dalle = np.random.choice(matrix_Dalle.shape[0], n, replace=False)

indices_real = np.random.choice(matrix_real.shape[0], m_1+1000, replace=False)
indices_ADM = np.random.choice(matrix_ADM.shape[0], m_2, replace=False)
indices_BigGAN = np.random.choice(matrix_BigGAN.shape[0], m_3, replace=False)
indices_glide = np.random.choice(matrix_glide.shape[0], m_4 +1000, replace=False)
indices_Midjourney = np.random.choice(matrix_Midjourney.shape[0], m_5, replace=False)
indices_stable_diff_v_1_4 = np.random.choice(matrix_stable_diff_v_1_4.shape[0], m_6, replace=False)
indices_stable_diff_v_1_5 = np.random.choice(matrix_stable_diff_v_1_5.shape[0], m_7+ 1000, replace=False)
indices_VQDM = np.random.choice(matrix_VQDM.shape[0], m_8, replace=False)
indices_wukong = np.random.choice(matrix_wukong.shape[0], m_9, replace=False)


samples_Dalle = matrix_Dalle[indices_Dalle]

samples_real = matrix_real[indices_real]
test_real = samples_real[-1000:]
samples_real = samples_real[: -1000]

samples_ADM = matrix_ADM[indices_ADM]

samples_BigGAN = matrix_BigGAN[indices_BigGAN]

samples_glide = matrix_glide[indices_glide]
test_glide_4B5 = samples_glide[-1000:]
samples_glide = samples_glide[:-1000]

samples_Midjourney = matrix_Midjourney[indices_Midjourney]

samples_stable_diff_v_1_4 = matrix_stable_diff_v_1_4[indices_stable_diff_v_1_4]

samples_stable_diff_v_1_5 = matrix_stable_diff_v_1_5[indices_stable_diff_v_1_5]
test_stable_diff_v_1_5 = samples_stable_diff_v_1_5[-1000:]
samples_stable_diff_v_1_5 = samples_stable_diff_v_1_5[:-1000]

samples_VQDM = matrix_VQDM[indices_VQDM]
samples_wukong = matrix_wukong[indices_wukong]

samples_others = np.vstack((samples_real, samples_ADM, samples_BigGAN, samples_glide, \
                samples_Midjourney, samples_stable_diff_v_1_4, samples_stable_diff_v_1_5,\
                samples_VQDM, samples_wukong))
#print('Dalle_features: ',samples_Dalle[:2])

# Step 3: Label the training data samples
labels_Dalle = np.zeros(samples_Dalle.shape[0])
labels_others = np.ones(samples_others.shape[0])

# Step 4: Combine the training data
X = np.vstack((samples_Dalle, samples_others))
#print(type(labels_Dalle))
#print(type(labels_others))
# print(labels_Dalle.shape, labels_others.shape)

#y = np.concatenate(labels_Dalle, labels_others)
y = np.hstack((labels_Dalle, labels_others))

# Shuffle the training data
shuffle_indices = np.random.permutation(X.shape[0])
X = X[shuffle_indices]
y = y[shuffle_indices]

# Convert to PyTorch tensors
X = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.float32)

# Step 5: Split data into training and testing sets
#X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
#ignore because all current data is for training. Validation will come later

# Step 6: Define the model
#a) Linear Classifier
class LinearClassifier(nn.Module):
    def __init__(self, input_dim=768):
        """
        Args:
            input_dim (int): Dimension of the input features.
        """
        reduced_dim = 1 #768, 512, 248, 124, 64, 32, 1
        super(LinearClassifier, self).__init__()
        # Define all layers in __init__
        self.linear_single = nn.Linear(input_dim, 1)  # Single-layer binary classification
        self.linear1_multi = nn.Linear(input_dim, reduced_dim)  # First layer for multi
        self.linear2_multi = nn.Linear(reduced_dim, 1)  # Second layer for multi

        

        
    def forward(self, x, mode =  'single'):
        """
        Args:
            x (Tensor): Input tensor.
            mode (str): "single" for single linear layer, "multi" for two-layer ReLU setup.
        
        Returns:
            Tensor: Model output.
        """
        if mode == "single":
            # Single-layer binary classification
            return torch.sigmoid(self.linear_single(x))  # Use sigmoid activation for binary classification, needed for BCE loss
        elif mode == "multi":
            # Two-layer setup with ReLU activation
            return torch.sigmoid(self.linear2_multi(F.relu(self.linear1_multi(x))))
            #return torch.sigmoid(self.linear_single(x))

    
input_dim = X.shape[1]
model = LinearClassifier(input_dim)

# Step 9: Setup the evaluation dataset #moved up here from later in the file
if backbone == 'clip':
    test_Dalle = np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/dalle3_synthbuster_1k.npy') 

    # Dictionary of test datasets
    test_data = {"ImageNet real": test_real,
        "ADM": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/ADM_2k.npy')[:1000],
        "BigGAN": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/BigGAN_2k.npy')[:1000],
        "firefly_synthbuster": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/firefly_synthbuster_1k.npy'),
        "glide_4B5" : test_glide_4B5, 
        "glide_50_27": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/glide_50_27_universalfake_1k.npy'),
        "glide_100_10": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/glide_100_10_universalfake_1k.npy'),
        "glide_100_27": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/glide_100_27_universalfake_1k.npy'),
        "guided": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/guided_universalfake_1k.npy'),
        "ldm_100": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/ldm_100_universalfake_1k.npy'),
        "ldm_200_cfg": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/ldm_200_cfg_universalfake_1k.npy'),
        "ldm_200": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/ldm_200_universalfake_1k.npy'),
        "midjourney": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/midjourney-v5_synthbuster_1k.npy'),
        "stable_diff_v_1_3": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/stable-diffusion-1-3_synthbuster_1k.npy'),
        "stable_diff_v_1_4": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/stable-diffusion-1-4_synthbuster_1k.npy'),
        "stable_diff_v_1_5": test_stable_diff_v_1_5,
        "stable_diff_v_2": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/stable-diffusion-2_synthbuster_1k.npy'),
        "stable_diff_xl": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/stable-diffusion-xl_synthbuster_1k.npy'),
        "VQDM": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/VQDM_2k.npy')[:1000],
        "wukong": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/wukong_2k.npy')[:1000],
    }

elif backbone == 'mae':
    test_Dalle = np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/dalle3_synthbuster_1k.npy') 

    # Dictionary of test datasets, gets 1k samples for each
    test_data = {"ImageNet real": test_real,
        "ADM": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/ADM_2k.npy')[:1000],
        "BigGAN": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/BigGAN_2k.npy')[:1000],
        "firefly_synthbuster": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/firefly_synthbuster_1k.npy'),
        "glide_4B5" : test_glide_4B5, 
        "glide_50_27": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/glide_50_27_universalfake_1k.npy'),
        "glide_100_10": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/glide_100_10_universalfake_1k.npy'),
        "glide_100_27": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/glide_100_27_universalfake_1k.npy'),
        "guided": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/guided_universalfake_1k.npy'),
        "ldm_100": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/ldm_100_universalfake_1k.npy'),
        "ldm_200_cfg": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/ldm_200_cfg_universalfake_1k.npy'),
        "ldm_200": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/ldm_200_universalfake_1k.npy'),
        "midjourney": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/midjourney-v5_synthbuster_1k.npy'),
        "stable_diff_v_1_3": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/stable-diffusion-1-3_synthbuster_1k.npy'),
        "stable_diff_v_1_4": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/stable-diffusion-1-4_synthbuster_1k.npy'),
        "stable_diff_v_1_5": test_stable_diff_v_1_5,
        "stable_diff_v_2": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/stable-diffusion-2_synthbuster_1k.npy'),
        "stable_diff_xl": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/stable-diffusion-xl_synthbuster_1k.npy'),
        "VQDM": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/VQDM_2k.npy')[:1000],
        "wukong": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/wukong_2k.npy')[:1000],
    }

eval_indices_Dalle = np.random.permutation(test_Dalle.shape[0])
val_Dalle = test_Dalle[eval_indices_Dalle[:200]]
test_Dalle = test_Dalle[eval_indices_Dalle[200:]]

eval_indices_real = np.random.permutation(test_data["ImageNet real"].shape[0])
val_real = test_data["ImageNet real"][eval_indices_real[:200]]
test_real = test_data["ImageNet real"][eval_indices_real[200:]]

eval_indices_ADM = np.random.permutation(test_data["ADM"].shape[0])
val_ADM = test_data["ADM"][eval_indices_ADM[:200]]
test_ADM = test_data["ADM"][eval_indices_ADM[200:]]

eval_indices_BigGAN = np.random.permutation(test_data["BigGAN"].shape[0])
val_BigGAN = test_data["BigGAN"][eval_indices_BigGAN[:200]]
test_BigGAN = test_data["BigGAN"][eval_indices_BigGAN[200:]]

eval_indices_firefly_synthbuster = np.random.permutation(test_data["firefly_synthbuster"].shape[0])
val_firefly_synthbuster = test_data["firefly_synthbuster"][eval_indices_firefly_synthbuster[:200]]
test_firefly_synthbuster = test_data["firefly_synthbuster"][eval_indices_firefly_synthbuster[200:]]

eval_indices_glide_4B5 = np.random.permutation(test_data["glide_4B5"].shape[0])
val_glide_4B5 = test_data["glide_4B5"][eval_indices_glide_4B5[:200]]
test_glide_4B5 = test_data["glide_4B5"][eval_indices_glide_4B5[200:]]

eval_indices_glide_50_27 = np.random.permutation(test_data["glide_50_27"].shape[0])
val_glide_50_27 = test_data["glide_50_27"][eval_indices_glide_50_27[:200]]
test_glide_50_27 = test_data["glide_50_27"][eval_indices_glide_50_27[200:]]

eval_indices_glide_100_10 = np.random.permutation(test_data["glide_100_10"].shape[0])
val_glide_100_10 = test_data["glide_100_10"][eval_indices_glide_100_10[:200]]
test_glide_100_10 = test_data["glide_100_10"][eval_indices_glide_100_10[200:]]

eval_indices_glide_100_27 = np.random.permutation(test_data["glide_100_27"].shape[0])
val_glide_100_27 = test_data["glide_100_27"][eval_indices_glide_100_27[:200]]
test_glide_100_27 = test_data["glide_100_27"][eval_indices_glide_100_27[200:]]

eval_indices_guided = np.random.permutation(test_data["guided"].shape[0])
val_guided = test_data["guided"][eval_indices_guided[:200]]
test_guided = test_data["guided"][eval_indices_guided[200:]]

eval_indices_ldm_100 = np.random.permutation(test_data["ldm_100"].shape[0])
val_ldm_100 = test_data["ldm_100"][eval_indices_ldm_100[:200]]
test_ldm_100 = test_data["ldm_100"][eval_indices_ldm_100[200:]]

eval_indices_ldm_200_cfg = np.random.permutation(test_data["ldm_200_cfg"].shape[0])
val_ldm_200_cfg = test_data["ldm_200_cfg"][eval_indices_ldm_200_cfg[:200]]
test_ldm_200_cfg = test_data["ldm_200_cfg"][eval_indices_ldm_200_cfg[200:]]

eval_indices_ldm_200 = np.random.permutation(test_data["ldm_200"].shape[0])
val_ldm_200 = test_data["ldm_200"][eval_indices_ldm_200[:200]]
test_ldm_200 = test_data["ldm_200"][eval_indices_ldm_200[200:]]

eval_indices_midjourney = np.random.permutation(test_data["midjourney"].shape[0])
val_midjourney = test_data["midjourney"][eval_indices_midjourney[:200]]
test_midjourney = test_data["midjourney"][eval_indices_midjourney[200:]]

eval_indices_stable_diff_v_1_3 = np.random.permutation(test_data["stable_diff_v_1_3"].shape[0])
val_stable_diff_v_1_3 = test_data["stable_diff_v_1_3"][eval_indices_stable_diff_v_1_3[:200]]
test_stable_diff_v_1_3 = test_data["stable_diff_v_1_3"][eval_indices_stable_diff_v_1_3[200:]]

eval_indices_stable_diff_v_1_4 = np.random.permutation(test_data["stable_diff_v_1_4"].shape[0])
val_stable_diff_v_1_4 = test_data["stable_diff_v_1_4"][eval_indices_stable_diff_v_1_4[:200]]
test_stable_diff_v_1_4 = test_data["stable_diff_v_1_4"][eval_indices_stable_diff_v_1_4[200:]]

eval_indices_stable_diff_v_1_5 = np.random.permutation(test_data["stable_diff_v_1_5"].shape[0])
val_stable_diff_v_1_5 = test_data["stable_diff_v_1_5"][eval_indices_stable_diff_v_1_5[:200]]
test_stable_diff_v_1_5 = test_data["stable_diff_v_1_5"][eval_indices_stable_diff_v_1_5[200:]]

eval_indices_stable_diff_v_2 = np.random.permutation(test_data["stable_diff_v_2"].shape[0])
val_stable_diff_v_2 = test_data["stable_diff_v_2"][eval_indices_stable_diff_v_2[:200]]
test_stable_diff_v_2 = test_data["stable_diff_v_2"][eval_indices_stable_diff_v_2[200:]]

eval_indices_stable_diff_xl = np.random.permutation(test_data["stable_diff_xl"].shape[0])
val_stable_diff_xl = test_data["stable_diff_xl"][eval_indices_stable_diff_xl[:200]]
test_stable_diff_xl = test_data["stable_diff_xl"][eval_indices_stable_diff_xl[200:]]

eval_indices_VQDM = np.random.permutation(test_data["VQDM"].shape[0])
val_VQDM = test_data["VQDM"][eval_indices_VQDM[:200]]
test_VQDM = test_data["VQDM"][eval_indices_VQDM[200:]]

eval_indices_wukong = np.random.permutation(test_data["wukong"].shape[0])
val_wukong = test_data["wukong"][eval_indices_wukong[:200]]
test_wukong = test_data["wukong"][eval_indices_wukong[200:]]

val_others = np.vstack((val_real, val_ADM, val_BigGAN, val_firefly_synthbuster, val_glide_4B5, val_glide_50_27, val_glide_100_10,
val_glide_100_27, val_guided, val_ldm_100, val_ldm_200_cfg, val_ldm_200, val_midjourney, val_stable_diff_v_1_3,
val_stable_diff_v_1_4, val_stable_diff_v_1_5, val_stable_diff_v_2, val_stable_diff_xl, val_VQDM, val_wukong))

val_labels_Dalle = np.zeros(val_Dalle.shape[0])
val_labels_others = np.ones(val_others.shape[0])

val_X = np.vstack((val_Dalle, val_others))
val_y = np.hstack((val_labels_Dalle, val_labels_others))

# Step 7: Define loss function and optimizer
criterion = nn.BCELoss()  # Binary Cross-Entropy Loss
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Early stopping parameters
patience = 100
best_val_loss = float('inf')
epochs_no_improve = 0

# Step 8: Training loop
epochs = 100
batch_size = 19000
train_data = torch.utils.data.TensorDataset(X, y)
train_loader = torch.utils.data.DataLoader(train_data, batch_size=batch_size, shuffle=True)

val_data = torch.utils.data.TensorDataset(torch.tensor(val_X, dtype=torch.float32), torch.tensor(val_y, dtype=torch.float32))
val_loader = torch.utils.data.DataLoader(val_data, batch_size=batch_size, shuffle=False)

for epoch in range(epochs):
    model.train()
    epoch_loss = 0.0

    # Training phase
    for batch_X, batch_y in train_loader:
        optimizer.zero_grad()  # Clear gradients
        outputs = model(batch_X, mode = mode).squeeze()  # Forward pass #change mode between single and multi here
        loss = criterion(outputs, batch_y)  # Compute loss
        loss.backward()  # Backpropagation
        optimizer.step()  # Update weights
        epoch_loss += loss.item()

    # Validation Phase
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for val_X_batch, val_y_batch in val_loader:
            val_outputs = model(val_X_batch, mode= mode).squeeze()
            val_loss += criterion(val_outputs, val_y_batch).item()

    val_loss /= len(val_loader)
    
    # print(f"Epoch {epoch + 1}/{epochs}, Loss: {epoch_loss:.4f}")
    print(f"Epoch {epoch + 1}/{epochs}, Training Loss: {epoch_loss:.4f}, Validation Loss: {val_loss:.4f}")

    # Early stopping check
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        epochs_no_improve = 0
        best_model_state = model.state_dict()
    else:
        epochs_no_improve += 1

    # Stop training
    if epochs_no_improve >= patience:
        print(f"Early stopping triggered after {epoch + 1} epochs!")
        break

model.load_state_dict(best_model_state)

# # # Step 9: Setup the evaluation dataset
# # if backbone == 'clip':
# #     test_Dalle = np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/dalle3_synthbuster_1k.npy') 

# #     # Dictionary of test datasets
#     test_data = {"ImageNet real": test_real,
#         "ADM": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/ADM_2k.npy')[:1000],
#         "BigGAN": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/BigGAN_2k.npy')[:1000],
#         "firefly_synthbuster": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/firefly_synthbuster_1k.npy'),
#         "glide_4B5" : test_glide_4B5, 
#         "glide_50_27": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/glide_50_27_universalfake_1k.npy'),
#         "glide_100_10": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/glide_100_10_universalfake_1k.npy'),
#         "glide_100_27": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/glide_100_27_universalfake_1k.npy'),
#         "guided": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/guided_universalfake_1k.npy'),
#         "ldm_100": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/ldm_100_universalfake_1k.npy'),
#         "ldm_200_cfg": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/ldm_200_cfg_universalfake_1k.npy'),
#         "ldm_200": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/ldm_200_universalfake_1k.npy'),
#         "midjourney": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/midjourney-v5_synthbuster_1k.npy'),
#         "stable_diff_v_1_3": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/stable-diffusion-1-3_synthbuster_1k.npy'),
#         "stable_diff_v_1_4": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/stable-diffusion-1-4_synthbuster_1k.npy'),
#         "stable_diff_v_1_5": test_stable_diff_v_1_5,
#         "stable_diff_v_2": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/stable-diffusion-2_synthbuster_1k.npy'),
#         "stable_diff_xl": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/stable-diffusion-xl_synthbuster_1k.npy'),
#         "VQDM": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/VQDM_2k.npy')[:1000],
#         "wukong": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/wukong_2k.npy')[:1000],
#     }

# elif backbone == 'mae':
#     test_Dalle = np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/dalle3_synthbuster_1k.npy') 

#     # Dictionary of test datasets
#     test_data = {"ImageNet real": test_real,
#         "ADM": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/ADM_2k.npy')[:1000],
#         "BigGAN": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/BigGAN_2k.npy')[:1000],
#         "firefly_synthbuster": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/firefly_synthbuster_1k.npy'),
#         "glide_4B5" : test_glide_4B5, 
#         "glide_50_27": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/glide_50_27_universalfake_1k.npy'),
#         "glide_100_10": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/glide_100_10_universalfake_1k.npy'),
#         "glide_100_27": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/glide_100_27_universalfake_1k.npy'),
#         "guided": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/guided_universalfake_1k.npy'),
#         "ldm_100": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/ldm_100_universalfake_1k.npy'),
#         "ldm_200_cfg": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/ldm_200_cfg_universalfake_1k.npy'),
#         "ldm_200": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/ldm_200_universalfake_1k.npy'),
#         "midjourney": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/midjourney-v5_synthbuster_1k.npy'),
#         "stable_diff_v_1_3": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/stable-diffusion-1-3_synthbuster_1k.npy'),
#         "stable_diff_v_1_4": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/stable-diffusion-1-4_synthbuster_1k.npy'),
#         "stable_diff_v_1_5": test_stable_diff_v_1_5,
#         "stable_diff_v_2": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/stable-diffusion-2_synthbuster_1k.npy'),
#         "stable_diff_xl": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/stable-diffusion-xl_synthbuster_1k.npy'),
#         "VQDM": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/VQDM_2k.npy')[:1000],
#         "wukong": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/wukong_2k.npy')[:1000],
#     }    

test_data = {"ImageNet real": test_real, "ADM": test_ADM, "BigGAN": test_BigGAN, "firefly_synthbuster": test_firefly_synthbuster,
"glide_4B5" : test_glide_4B5, "glide_50_27": test_glide_50_27, "glide_100_10": test_glide_100_10, "glide_100_27": test_glide_100_27,
"guided": test_guided, "ldm_100": test_ldm_100, "ldm_200_cfg": test_ldm_200_cfg, "ldm_200": test_ldm_200, "midjourney": test_midjourney,
"stable_diff_v_1_3": test_stable_diff_v_1_3, "stable_diff_v_1_4": test_stable_diff_v_1_4, "stable_diff_v_1_5": test_stable_diff_v_1_5,
"stable_diff_v_2": test_stable_diff_v_2, "stable_diff_xl": test_stable_diff_xl, "VQDM": test_VQDM, "wukong": test_wukong}

# Step 10: Evaluate the model
# List of generator names
generator_names = list(test_data.keys())


model.eval()
result={}
with torch.no_grad():
    #test on Dalle 3
    print(f"Evaluating Dalle 3:")
    test_Dalle_set = torch.tensor(test_Dalle, dtype=torch.float32)
    labels_test_Dalle = torch.zeros(test_Dalle_set.size(0)) #Dalle has labels 0
    y_pred_Dalle = model(test_Dalle_set).squeeze()
    print("Dalle prediction: ", y_pred_Dalle[: 10])
    y_pred_labels_Dalle = (y_pred_Dalle >= 0.5).float() #true is converted to 1, false is converted to 0 in Pytorch
    #print("Dalle prediction after converting: ", y_pred_labels_Dalle[:10])

    true_positive = (y_pred_labels_Dalle == labels_test_Dalle).float().sum()
    false_negative= (y_pred_labels_Dalle != labels_test_Dalle).float().sum()
    print("True positive: ", int(true_positive.item()), "False negative: ", int(false_negative.item()))
    
    Dalle_accuracy = float( true_positive/ (true_positive + false_negative))
    Dalle_ap = average_precision_score(labels_test_Dalle, y_pred_Dalle, pos_label=0)

    print('Dalle accuracy: ', float(Dalle_accuracy), " Dalle average precision: ", Dalle_ap)
    result['Dalle'] = [ true_positive, false_negative, None, None, Dalle_accuracy, Dalle_ap]

    total_true_negative = 0
    total_false_positive = 0
    for generator in generator_names:
        print(f"Evaluating {generator}:")
        test_dataset = test_data[generator] 
        test_dataset = torch.tensor(test_dataset, dtype=torch.float32)
        labels_test = torch.ones(test_dataset.size(0)) #other generators have label 1)
        y_pred = model(test_dataset).squeeze()
        print('raw_prediction', y_pred[:10])
        y_pred_labels = (y_pred >= 0.5).float()  # Thresholding at 0.5. if >=0.5 gets labeled = 1, else labeled= 0

        true_negative = (y_pred_labels == labels_test).float().sum() #number of being able to predict not Dalle
        false_positive = (y_pred_labels != labels_test).float().sum()

        total_true_negative += true_negative
        total_false_positive += false_positive

        print("True negative: ", int(true_negative.item()), "False positive: ", int(false_positive.item()))

        Accuracy = (true_negative)/( false_positive + true_negative )
        

        y_true_combined = torch.cat((labels_test_Dalle, labels_test), dim=0)  # Combine labels
        y_scores_combined = torch.cat((y_pred_Dalle, y_pred), dim=0)  # Combine scores

        # Convert to NumPy arrays for scikit-learn
        y_true_np = y_true_combined.cpu().numpy()
        y_scores_np = y_scores_combined.cpu().numpy()
        #print(y_true_np[:10])
        #print( y_scores_np[:10])
       

        # Calculate Average Precision
        ap = average_precision_score(y_true_np, y_scores_np, pos_label=1)

        #print("Accuracy: ", Accuracy.item(), " Precision: ", "Average Precision: ", ap)
        result[generator] = [None, None, float(true_negative), float(false_positive), Accuracy.item(),  ap]

    Overall_Accuracy = (true_positive + total_true_negative)/(true_positive + total_false_positive + total_true_negative + false_negative)
    print("Overall_Accuracy: ", Overall_Accuracy.item())

# Log results using wandb
if use_wandb:   
    table = wandb.Table(columns=["Generator", "TP", "FN", "TN", "FP", "Accuracy", "Average Precision"])
    for key, values in result.items():
        tp, fn, tn, fp, ac, ap = values  # Unpack values, some might be None
        table.add_data(key, tp, fn, tn, fp, ac, ap)
    
    # Log the table
    wandb.log({"Precomputed Metrics": table})

    wandb.finish()

print(result)
