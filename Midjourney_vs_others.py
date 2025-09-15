import numpy as np
from sklearn.metrics import average_precision_score
from sklearn.metrics import roc_auc_score

from sklearn.manifold import TSNE
#import matplotlib.pyplot as plt
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim 
 
backbone = 'clip'
mode = 'single'



# Record the start time
start_time = time.time()

#STEP 1: set the number of training an validation data

# Number of labeled train from others matrix for ID data
m_0  = 200   # Midjourney
m_1  = 0   # real
m_2  = 0   # ADM
m_3  = 0   # BigGAN
m_4  = 0   # glide
m_5  = 0   # glide_50_27
m_6  = 0   # glide_100_10
m_7  = 0   # glide_100_27
m_8  = 0   # guided
m_9  = 0   # Dalle
m_10 = 0   # stable_diff_v_1_4
m_11 = 0   # stable_diff_v_1_5
m_12 = 0   # VQDM
m_13 = 0   # wukong
m_14 = 0   # firefly
m_15 = 0   # stable_diff_xl
m_16 = 0   # ldm_100
m_17 = 0   # ldm_200_cfg
m_18 = 0   # ldm_200
m_19 = 0   # stable_diff_v_1_3
m_20 = 0   # stable_diff_v_2
m_21 = 200   # Dalle2



#validation data for the labeled data set, which is the same number of data as the labeled set
# New values: 200 if original is nonzero, else 0
k_0 = m_0

k_1 = m_1
k_2 = m_2
k_3 = m_3
k_4 = m_4
k_5 = m_5
k_6 = m_6
k_7 = m_7
k_8 = m_8
k_9 = m_9
k_10 = m_10 
k_11 = m_11
k_12 = m_12
k_13 = m_13
k_14 = m_14
k_15 = m_15
k_16 = m_16
k_17 = m_17
k_18 = m_18
k_19 = m_19
k_20 = m_20
k_21 = m_21

# Step 2: Load matrices
if backbone == 'clip':
    matrix_Midjourney = np.load('extracted_features/Midjourney_features.npy')

    matrix_real = np.load('extracted_features/imagenet_features.npy') 
    matrix_ADM = np.load('extracted_features/ADM_features.npy')
    matrix_BigGAN = np.load('extracted_features/BigGAN_features.npy')
    matrix_glide = np.load('extracted_features/glide_features.npy')
    matrix_glide_50_27 = np.load('extracted_features/test/glide_50_27_universalfake_1k.npy') #
    matrix_glide_100_10 = np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/glide_100_10_universalfake_1k.npy')#
    matrix_glide_100_27 = np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/glide_100_27_universalfake_1k.npy')#
    matrix_guided = np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/guided_universalfake_1k.npy')#
    matrix_Dalle = np.load('extracted_features/Dalle3_huggingface_19k.npy') 
    matrix_stable_diff_v_1_4 = np.load('extracted_features/stable_diffusion_v_1_4_features.npy')
    matrix_stable_diff_v_1_5 = np.load('extracted_features/stable_diffusion_v_1_5_features.npy')
    matrix_VQDM = np.load('extracted_features/VQDM_features.npy')
    matrix_wukong = np.load('extracted_features/wukong_features.npy')
    matrix_firefly = np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/firefly_synthbuster_1k.npy')
    matrix_stable_diff_xl = np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/stable-diffusion-xl_synthbuster_1k.npy')    
    matrix_ldm_100 = np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/ldm_100_universalfake_1k.npy')#
    matrix_ldm_200_cfg = np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/ldm_200_cfg_universalfake_1k.npy')
    matrix_ldm_200 = np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/ldm_200_universalfake_1k.npy')#
    matrix_stable_diff_v_1_3 = np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/stable-diffusion-1-3_synthbuster_1k.npy')#
    matrix_stable_diff_v_2 = np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/stable-diffusion-2_synthbuster_1k.npy')#
    matrix_Dalle2 = np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/dalle2_synthbuster_1k.npy')

# Set the seed for reproducibility
np.random.seed(42)

#get random training data
# Sample indices (these data are for: labeled, validation labeled)
# Select indices from each matrix

indices_Midjourney = np.random.choice(matrix_Midjourney.shape[0], m_0 + k_0 + 600, replace=False)

indices_real = np.random.choice(matrix_real.shape[0], m_1 + k_1 + 600, replace=False)
indices_ADM = np.random.choice(matrix_ADM.shape[0], m_2 + k_2 + 600, replace=False)
indices_BigGAN = np.random.choice(matrix_BigGAN.shape[0], m_3 + k_3 + 600, replace=False)
indices_glide = np.random.choice(matrix_glide.shape[0], m_4 + k_4 + 600, replace=False)
indices_glide_50_27 = np.random.choice(matrix_glide_50_27.shape[0], m_5 + k_5 + 600, replace=False)
indices_glide_100_10 = np.random.choice(matrix_glide_100_10.shape[0], m_6 + k_6 + 600, replace=False)
indices_glide_100_27 = np.random.choice(matrix_glide_100_27.shape[0], m_7 + k_7 + 600, replace=False)
indices_guided = np.random.choice(matrix_guided.shape[0], m_8 + k_8 + 600, replace=False)
indices_Dalle = np.random.choice(matrix_Dalle.shape[0], m_9 + k_9 + 600, replace=False)
indices_stable_diff_v_1_4 = np.random.choice(matrix_stable_diff_v_1_4.shape[0], m_10 + k_10 + 600, replace=False)
indices_stable_diff_v_1_5 = np.random.choice(matrix_stable_diff_v_1_5.shape[0], m_11 + k_11 + 600, replace=False)
indices_VQDM = np.random.choice(matrix_VQDM.shape[0], m_12 + k_12 + 600, replace=False)
indices_wukong = np.random.choice(matrix_wukong.shape[0], m_13 + k_13 + 600, replace=False)
indices_firefly = np.random.choice(matrix_firefly.shape[0], m_14 + k_14 + 600, replace=False)
indices_stable_diff_xl = np.random.choice(matrix_stable_diff_xl.shape[0], m_15 + k_15 + 600, replace=False)
indices_ldm_100 = np.random.choice(matrix_ldm_100.shape[0], m_16 + k_16 + 600, replace=False)
indices_ldm_200_cfg = np.random.choice(matrix_ldm_200_cfg.shape[0], m_17 + k_17 + 600, replace=False)
indices_ldm_200 = np.random.choice(matrix_ldm_200.shape[0], m_18 + k_18 + 600, replace=False)
indices_stable_diff_v_1_3 = np.random.choice(matrix_stable_diff_v_1_3.shape[0], m_19 + k_19 + 600, replace=False)
indices_stable_diff_v_2 = np.random.choice(matrix_stable_diff_v_2.shape[0], m_20 + k_20 + 600, replace=False)
indices_Dalle2 = np.random.choice(matrix_Dalle2.shape[0], m_21 + k_21 + 600, replace=False)

# Data splits
# Midjourney
train_Midjourney = matrix_Midjourney[indices_Midjourney][:m_0]
val_Midjourney   = matrix_Midjourney[indices_Midjourney][m_0 : m_0 + k_0]
test_Midjourney  = matrix_Midjourney[indices_Midjourney][-600:]

# Real
train_real = matrix_real[indices_real][:m_1]
val_real   = matrix_real[indices_real][m_1 : m_1 + k_1]
test_real  = matrix_real[indices_real][-600:]


# ADM
train_ADM = matrix_ADM[indices_ADM][:m_2]
val_ADM   = matrix_ADM[indices_ADM][m_2 : m_2 + k_2]
test_ADM  = matrix_ADM[indices_ADM][-600:]

# BigGAN
train_BigGAN = matrix_BigGAN[indices_BigGAN][:m_3]
val_BigGAN   = matrix_BigGAN[indices_BigGAN][m_3 : m_3 + k_3]
test_BigGAN  = matrix_BigGAN[indices_BigGAN][-600:]

# glide
train_glide = matrix_glide[indices_glide][:m_4]
val_glide   = matrix_glide[indices_glide][m_4 : m_4 + k_4]
test_glide  = matrix_glide[indices_glide][-600:]

# glide_50_27
train_glide_50_27 = matrix_glide_50_27[indices_glide_50_27][:m_5]
val_glide_50_27   = matrix_glide_50_27[indices_glide_50_27][m_5 : m_5 + k_5]
test_glide_50_27  = matrix_glide_50_27[indices_glide_50_27][-600:]

# glide_100_10
train_glide_100_10 = matrix_glide_100_10[indices_glide_100_10][:m_6]
val_glide_100_10   = matrix_glide_100_10[indices_glide_100_10][m_6 : m_6 + k_6]
test_glide_100_10  = matrix_glide_100_10[indices_glide_100_10][-600:]

# glide_100_27
train_glide_100_27 = matrix_glide_100_27[indices_glide_100_27][:m_7]
val_glide_100_27   = matrix_glide_100_27[indices_glide_100_27][m_7 : m_7 + k_7]
test_glide_100_27  = matrix_glide_100_27[indices_glide_100_27][-600:]

# guided
train_guided = matrix_guided[indices_guided][:m_8]
val_guided   = matrix_guided[indices_guided][m_8 : m_8 + k_8]
test_guided  = matrix_guided[indices_guided][-600:]

# Dalle
train_Dalle = matrix_Dalle[indices_Dalle][:m_9]
val_Dalle   = matrix_Dalle[indices_Dalle][m_9 : m_9 + k_9]
test_Dalle  = matrix_Dalle[indices_Dalle][-600:]

# stable_diff_v_1_4
train_stable_diff_v_1_4 = matrix_stable_diff_v_1_4[indices_stable_diff_v_1_4][:m_10]
val_stable_diff_v_1_4   = matrix_stable_diff_v_1_4[indices_stable_diff_v_1_4][m_10 : m_10 + k_10]
test_stable_diff_v_1_4  = matrix_stable_diff_v_1_4[indices_stable_diff_v_1_4][-600:]

# stable_diff_v_1_5
train_stable_diff_v_1_5 = matrix_stable_diff_v_1_5[indices_stable_diff_v_1_5][:m_11]
val_stable_diff_v_1_5   = matrix_stable_diff_v_1_5[indices_stable_diff_v_1_5][m_11 : m_11 + k_11]
test_stable_diff_v_1_5  = matrix_stable_diff_v_1_5[indices_stable_diff_v_1_5][-600:]

# VQDM
train_VQDM = matrix_VQDM[indices_VQDM][:m_12]
val_VQDM   = matrix_VQDM[indices_VQDM][m_12 : m_12 + k_12]
test_VQDM  = matrix_VQDM[indices_VQDM][-600:]

# wukong
train_wukong = matrix_wukong[indices_wukong][:m_13]
val_wukong   = matrix_wukong[indices_wukong][m_13 : m_13 + k_13]
test_wukong  = matrix_wukong[indices_wukong][-600:]

# firefly
train_firefly = matrix_firefly[indices_firefly][:m_14]
val_firefly   = matrix_firefly[indices_firefly][m_14 : m_14 + k_14]
test_firefly  = matrix_firefly[indices_firefly][-600:]

# stable_diff_xl
train_stable_diff_xl = matrix_stable_diff_xl[indices_stable_diff_xl][:m_15]
val_stable_diff_xl   = matrix_stable_diff_xl[indices_stable_diff_xl][m_15 : m_15 + k_15]
test_stable_diff_xl  = matrix_stable_diff_xl[indices_stable_diff_xl][-600:]

# ldm_100
train_ldm_100 = matrix_ldm_100[indices_ldm_100][:m_16]
val_ldm_100   = matrix_ldm_100[indices_ldm_100][m_16 : m_16 + k_16]
test_ldm_100  = matrix_ldm_100[indices_ldm_100][-600:]

# ldm_200_cfg
train_ldm_200_cfg = matrix_ldm_200_cfg[indices_ldm_200_cfg][:m_17]
val_ldm_200_cfg   = matrix_ldm_200_cfg[indices_ldm_200_cfg][m_17 : m_17 + k_17]
test_ldm_200_cfg  = matrix_ldm_200_cfg[indices_ldm_200_cfg][-600:]

# ldm_200
train_ldm_200 = matrix_ldm_200[indices_ldm_200][:m_18]
val_ldm_200   = matrix_ldm_200[indices_ldm_200][m_18 : m_18 + k_18]
test_ldm_200  = matrix_ldm_200[indices_ldm_200][-600:]

# stable_diff_v_1_3
train_stable_diff_v_1_3 = matrix_stable_diff_v_1_3[indices_stable_diff_v_1_3][:m_19]
val_stable_diff_v_1_3   = matrix_stable_diff_v_1_3[indices_stable_diff_v_1_3][m_19 : m_19 + k_19]
test_stable_diff_v_1_3  = matrix_stable_diff_v_1_3[indices_stable_diff_v_1_3][-600:]

# stable_diff_v_2
train_stable_diff_v_2 = matrix_stable_diff_v_2[indices_stable_diff_v_2][:m_20]
val_stable_diff_v_2   = matrix_stable_diff_v_2[indices_stable_diff_v_2][m_20 : m_20 + k_20]
test_stable_diff_v_2  = matrix_stable_diff_v_2[indices_stable_diff_v_2][-600:]

# Dalle2
train_Dalle2 = matrix_Dalle2[indices_Dalle2][:m_21]
val_Dalle2   = matrix_Dalle2[indices_Dalle2][m_21 : m_21 + k_21]
test_Dalle2  = matrix_Dalle2[indices_Dalle2][-600:]


#for these we have extra data in the test file, however, we don't need extra data further, so this is never used
validation_data = {"Dalle": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/dalle3_synthbuster_1k.npy')[600:800],  
        "ImageNet real": test_real[600:800],
        "ADM": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/ADM_2k.npy')[600:800],
        "BigGAN": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/BigGAN_2k.npy')[600:800],        
        "glide_4B5" : test_glide[600:800], 
        "midjourney": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/midjourney-v5_synthbuster_1k.npy')[600:800],
        "stable_diff_v_1_4": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/stable-diffusion-1-4_synthbuster_1k.npy')[600:800],
        "stable_diff_v_1_5": test_stable_diff_v_1_5[600:800],
        "VQDM": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/VQDM_2k.npy')[600:800],
        "wukong": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/wukong_2k.npy')[600:800],
        "firefly_synthbuster": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/firefly_synthbuster_1k.npy')[600:800],
        "firefly_SynthWildX": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/firefly_SynthWildX_500.npy'),       
        "stable_diff_xl": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/stable-diffusion-xl_synthbuster_1k.npy')[600:800],     
    }

# stack training data
train = np.vstack((
    train_Midjourney,
    train_real, train_ADM, train_BigGAN, train_glide,
    train_glide_50_27, train_glide_100_10, train_glide_100_27,
    train_guided, train_Dalle, train_stable_diff_v_1_4,
    train_stable_diff_v_1_5, train_VQDM, train_wukong,
    train_firefly, train_stable_diff_xl, train_ldm_100,
    train_ldm_200_cfg, train_ldm_200, train_stable_diff_v_1_3,
    train_stable_diff_v_2, train_Dalle2
))

# stack validation data
val = np.vstack((
    val_Midjourney,
    val_real, val_ADM, val_BigGAN, val_glide,
    val_glide_50_27, val_glide_100_10, val_glide_100_27,
    val_guided, val_Dalle, val_stable_diff_v_1_4,
    val_stable_diff_v_1_5, val_VQDM, val_wukong,
    val_firefly, val_stable_diff_xl, val_ldm_100,
    val_ldm_200_cfg, val_ldm_200, val_stable_diff_v_1_3,
    val_stable_diff_v_2, val_Dalle2
))

# Training labels
labels_midjourney = np.zeros(train_Midjourney.shape[0])   # Midjourney = 0
labels_others = np.ones(train.shape[0] - train_Midjourney.shape[0])
labels = np.hstack([labels_midjourney, labels_others])

# Validation labels
labels_val_midjourney = np.zeros(val_Midjourney.shape[0])
labels_val_others = np.ones(val.shape[0] - val_Midjourney.shape[0])
labels_val = np.hstack([labels_val_midjourney, labels_val_others])


#change labeled training data to torch tensors for the data loader
train = torch.tensor(train, dtype=torch.float32)  # Ensure float32 type
labels = torch.tensor(labels, dtype=torch.float32)

#print to check
#print("check training data labels", labels[len(train_Midjourney) - 10 : len(train_Midjourney) + 10])

#change validation set to torch tensors for the data loader
val = torch.tensor(val, dtype=torch.float32)
labels_val = torch.tensor(labels_val, dtype=torch.float32)
#print("check validation set: ", labels_val[len(val_Midjourney) -10 : len(val_Midjourney) +10])



#CHANGE: FOR THE GENERATES WITH ONLY 1K DATA POINTS, 600 FOR TEST, 200 FOR TRAINING, 200 FOR VALIDATION
# Step 7: Setup the test set 
if backbone == 'clip': #600 data pts for test, 200 for validation, 200 for training (the hard and few train ones)
    
    #this doesn't have test_real as I evaluate it separately
    test_data = {
    "Midjourney": test_Midjourney,
    "ADM": test_ADM,
    "BigGAN": test_BigGAN,
    "glide": test_glide,
    "glide_50_27": test_glide_50_27,
    "glide_100_10": test_glide_100_10,
    "glide_100_27": test_glide_100_27,
    "guided": test_guided,
    "Dalle": test_Dalle,
    "stable_diff_v_1_4": test_stable_diff_v_1_4,
    "stable_diff_v_1_5": test_stable_diff_v_1_5,
    "VQDM": test_VQDM,
    "wukong": test_wukong,
    "firefly": test_firefly,  # renamed for consistency with training
    "ldm_100": test_ldm_100,
    "ldm_200_cfg": test_ldm_200_cfg,
    "ldm_200": test_ldm_200,
    "stable_diff_v_1_3": test_stable_diff_v_1_3,
    "stable_diff_v_2": test_stable_diff_v_2,
    "stable_diff_xl": test_stable_diff_xl,
    "Dalle_2": test_Dalle2,
}

'''
    test_data = {"ImageNet real": test_real,
        "ADM": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/ADM_2k.npy')[:600],
        "BigGAN": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/BigGAN_2k.npy')[:600],        
        "glide" : test_glide,
        "glide_50_27": test_glide_50_27,
        "glide_100_10": test_glide_100_10,
        "glide_100_27": test_glide_100_27,
        "guided": test_guided,
        "Dalle" : np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/dalle3_synthbuster_1k.npy')[:600],  
        "stable_diff_v_1_4": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/stable-diffusion-1-4_synthbuster_1k.npy')[:600],
        "stable_diff_v_1_5": test_stable_diff_v_1_5,
        "VQDM": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/VQDM_2k.npy')[:600],
        "wukong": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/wukong_2k.npy')[:600],
        "firefly_synthbuster": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/firefly_synthbuster_1k.npy')[:600],
        "ldm_100": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/ldm_100_universalfake_1k.npy')[:600],
        "ldm_200_cfg": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/ldm_200_cfg_universalfake_1k.npy')[:600],
        "ldm_200": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/ldm_200_universalfake_1k.npy')[:600],
        "stable_diff_v_1_3": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/stable-diffusion-1-3_synthbuster_1k.npy')[:600],
        "stable_diff_v_2": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/stable-diffusion-2_synthbuster_1k.npy')[:600],
        "stable_diff_xl": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/stable-diffusion-xl_synthbuster_1k.npy')[:600],     
        "Dalle_2": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/dalle2_synthbuster_1k.npy')[:600],
    }
'''    
    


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

    
input_dim = 768
model = LinearClassifier(input_dim)


# Step 7: Define loss function and optimizer
criterion = nn.BCELoss()  # Binary Cross-Entropy Loss
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Step 8: Training loop
epochs = 1000
batch_size = 1900000
train_data = torch.utils.data.TensorDataset(train, labels)
train_loader = torch.utils.data.DataLoader(train_data, batch_size=batch_size, shuffle=False)


    
best_val_loss = float('inf')
patience = 10
counter = 0

for epoch in range(epochs):
    model.train()
    epoch_loss = 0.0

    # Training phase
    for batch_X, batch_y in train_loader:
        optimizer.zero_grad()
        outputs = model(batch_X, mode=mode).squeeze()

        loss = criterion(outputs, batch_y) 
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()

    # Validation phase (no gradient computation)
    model.eval()
    with torch.no_grad():
        val_outputs = model(val, mode=mode).squeeze()
        val_loss = criterion(val_outputs, labels_val)
        total_val_loss = val_loss.item() 

    # Early stopping logic
    if total_val_loss < best_val_loss - 1e-4:  # small threshold to avoid float jitter
        best_val_loss = total_val_loss
        best_model_state = model.state_dict()
        counter = 0
    else:
        counter += 1
        if counter >= patience:
            print(f"Early stopping at epoch {epoch + 1}. No improvement for {patience} consecutive epochs.")
            model.load_state_dict(best_model_state)  # Restore best model
            break

    if (epoch +1) % 100 == 0:
        print(f"Epoch {epoch + 1}/{epochs}, Training Loss: {epoch_loss:.4f}, Val Loss: {total_val_loss:.4f}")


# Step 10: Evaluate the model
# List of generator names
generator_names = list(test_data.keys())


model.eval()
result={}
with torch.no_grad():
    print("BCE loss on training data: ", criterion(model(train), labels.view(-1, 1)).item())

    print(f"Evaluating Midjourney:")
    test_midjourney_set = torch.tensor(test_Midjourney, dtype=torch.float32)
    labels_test_midjourney = torch.zeros(test_midjourney_set.size(0))  # Midjourney = 0
    y_pred_midjourney = model(test_midjourney_set).squeeze()

    all_preds = [y_pred_midjourney.clone()]
    all_labels = [labels_test_midjourney.clone()]

    # threshold outputs at 0.5
    y_pred_labels_midjourney = (y_pred_midjourney >= 0.5).float()

    midjourney_ap = average_precision_score(labels_test_midjourney, y_pred_midjourney, pos_label=0)
    print(" Midjourney average precision: ", midjourney_ap)


    for generator in generator_names:
        print(f"Evaluating {generator}:")
        test_dataset = test_data[generator] 
        test_dataset = torch.tensor(test_dataset, dtype=torch.float32)
        labels_test = torch.ones(test_dataset.size(0))  # all non-midjourney generators are labeled 1
        y_pred = model(test_dataset).squeeze()
        #print('raw_prediction', y_pred[:10])
        
        all_preds.append(y_pred)
        all_labels.append(labels_test)
        
        y_true_combined = torch.cat((labels_test_midjourney, labels_test), dim=0)  # Combine labels
        y_scores_combined = torch.cat((y_pred_midjourney, y_pred), dim=0)  # Combine scores

        # Convert to NumPy arrays for scikit-learn
        y_true_np = y_true_combined.cpu().numpy()
        y_scores_np = y_scores_combined.cpu().numpy()
        #print(y_true_np[:10])
        #print( y_scores_np[:10])
    
        # Calculate Average Precision
        ap = average_precision_score(y_true_np, y_scores_np, pos_label=1)
        roc_auc = roc_auc_score(y_true_np, y_scores_np)

        print( "AP: ", ap, "ROC_AUC: ", roc_auc )


    combined_preds = (torch.cat(all_preds, dim=0)).cpu().numpy()
    combined_labels = (torch.cat(all_labels, dim =0)).cpu().numpy()

    
    Overall_roc_auc = roc_auc_score(combined_labels, combined_preds)

    print("Overall roc_auc: ", Overall_roc_auc)

    total_ap= average_precision_score(combined_labels, combined_preds, pos_label = 1)
    
    print("Overall AP: ", total_ap)






