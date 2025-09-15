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
threshold = 0.5
mode = 'single'
lambd_values = [0.01350]

#use result of Dalle vs Real to determine easy vs hard
easy_generators = [ "ADM", "BigGAN", "glide_4B5", "VQDM"]

ID_generators = ["wukong", "stable_diff_v_1_4", "stable_diff_v_1_5"]

no_data_generators = ["glide_50_27", "glide_100_10", "glide_100_27", "guided", "ldm_100", "ldm_200", "stable_diff_v_1_3", "stable_diff_v_2"]

hard_generators = ["midjourney", "firefly_synthbuster", "stable_diff_xl"] #,"stable_diff_v_1_4", "stable_diff_v_1_3"] #, "ldm_200_cfg"] #test names

#semi_hard_generators = [ "stable_diff_v_2", "ldm_100", "ldm_200", "ldm_200_cfg"]
# Record the start time
start_time = time.time()

# Random sampling number
#D_in_distribution
m_0 = 200  # Number of labeled samples from Dalle matrix for ID data

# Number of labeled samples from others matrix for ID data
m_1 = 0 # real
m_2 = 0 # ADM
m_3 = 0 # BigGAN
m_4 = 0 # glide 4B5
m_5 = 0 # midjourney
m_6 = 67 # stable_diffusion_v_1_4
m_7 = 67 # stable_diffusion_v_1_5
m_8 = 0 #VQDM
m_9 = 67 #wukong
    #the three following generators always have 0 data points in ID (don't have enough data for labeled data)
m_10 = 0 # firefly
m_11 = 0 # stable_diff_xl
m_12 = 0 # ldm_200_cfg

#D_wild #total = 2800 data points
m_0_prime = 871 # Number of samples from Dalle matrix for wild

# Number of samples from others matrix for wild
m_1_prime = 67   # real
m_2_prime = 67  # ADM
m_3_prime = 67   # BigGAN
m_4_prime = 67  # glide
m_5_prime = 67  # midjourney
m_6_prime = 67  # stable_diffusion_v_1_4
m_7_prime = 67  # stable_diffusion_v_1_5
m_8_prime = 67  # VQDM
m_9_prime = 67   # wukong
    #this is the generators that only appear in the wild data
m_10_prime = 67  # firefly
m_11_prime = 67 # stable_diff_xl
m_12_prime = 67 # ldm_200_cfg
m_13_prime = 67 # Dalle2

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
k_10 = m_10 #these three are the hard generators, so m_i are always 0 
k_11 = m_11
k_12 = m_12


#validation data for the wild set, also exactly equal to the wild set:
k_0_prime = m_0_prime

k_1_prime = m_1_prime
k_2_prime = m_2_prime
k_3_prime = m_3_prime
k_4_prime = m_4_prime
k_5_prime = m_5_prime
k_6_prime = m_6_prime
k_7_prime = m_7_prime
k_8_prime = m_8_prime
k_9_prime = m_9_prime
k_10_prime = m_10_prime #these are expected to be 200 each generator (wild data for hard generators)
k_11_prime = m_11_prime
k_12_prime = m_12_prime
k_13_prime = m_13_prime



# Step 1: Load matrices
if backbone == 'clip':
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
    matrix_firefly = np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/firefly_SynthWildX_500.npy')
    matrix_stable_diff_xl = np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/stable-diffusion-xl_synthbuster_1k.npy')[-400:]     
    matrix_ldm_200_cfg = np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/ldm_200_cfg_universalfake_1k.npy')[-400:]
    matrix_Dalle2 = np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/dalle2_synthbuster_1k.npy')[-400:]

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
# Sample indices (these data are for: labeled,  wild, validation labeled, validation wild)
# Select indices from each matrix
indices_Dalle = np.random.choice(matrix_Dalle.shape[0], m_0 + m_0_prime + k_0 + k_0_prime, replace=False)

indices_real = np.random.choice(matrix_real.shape[0], m_1 + m_1_prime + k_1 + k_1_prime + 1000, replace=False)
indices_ADM = np.random.choice(matrix_ADM.shape[0], m_2 + m_2_prime + k_2 + k_2_prime, replace=False)
indices_BigGAN = np.random.choice(matrix_BigGAN.shape[0], m_3 + m_3_prime + k_3 + k_3_prime, replace=False)
indices_glide = np.random.choice(matrix_glide.shape[0], m_4 + m_4_prime + k_4 + k_4_prime + 1000, replace=False)
indices_Midjourney = np.random.choice(matrix_Midjourney.shape[0], m_5 + m_5_prime + k_5 + k_5_prime, replace=False)
indices_stable_diff_v_1_4 = np.random.choice(matrix_stable_diff_v_1_4.shape[0], m_6 + m_6_prime + k_6 + k_6_prime, replace=False)
indices_stable_diff_v_1_5 = np.random.choice(matrix_stable_diff_v_1_5.shape[0], m_7 + m_7_prime + k_7 + k_7_prime + 1000, replace=False)
indices_VQDM = np.random.choice(matrix_VQDM.shape[0], m_8 + m_8_prime + k_8 + k_8_prime, replace=False)
indices_wukong = np.random.choice(matrix_wukong.shape[0], m_9 + m_9_prime + k_9 + k_9_prime, replace=False)

# Data splits
samples_Dalle = matrix_Dalle[indices_Dalle][:m_0]
Dalle_wild = matrix_Dalle[indices_Dalle][m_0:m_0 + m_0_prime]
val_Dalle = matrix_Dalle[indices_Dalle][m_0 + m_0_prime : m_0 + m_0_prime + k_0]
val_Dalle_wild = matrix_Dalle[indices_Dalle][m_0 + m_0_prime + k_0:]

samples_real = matrix_real[indices_real][:m_1]
real_wild = matrix_real[indices_real][m_1:m_1 + m_1_prime]
val_real = matrix_real[indices_real][m_1 + m_1_prime : m_1 + m_1_prime + k_1]
val_real_wild = matrix_real[indices_real][m_1 + m_1_prime + k_1:-1000]
test_real = matrix_real[indices_real][-1000:]

samples_ADM = matrix_ADM[indices_ADM][:m_2]
ADM_wild = matrix_ADM[indices_ADM][m_2:m_2 + m_2_prime]
val_ADM = matrix_ADM[indices_ADM][m_2 + m_2_prime : m_2 + m_2_prime + k_2]
val_ADM_wild = matrix_ADM[indices_ADM][m_2 + m_2_prime + k_2:]

samples_BigGAN = matrix_BigGAN[indices_BigGAN][:m_3]
BigGAN_wild = matrix_BigGAN[indices_BigGAN][m_3:m_3 + m_3_prime]
val_BigGAN = matrix_BigGAN[indices_BigGAN][m_3 + m_3_prime : m_3 + m_3_prime + k_3]
val_BigGAN_wild = matrix_BigGAN[indices_BigGAN][m_3 + m_3_prime + k_3:]

samples_glide = matrix_glide[indices_glide][:m_4]
glide_wild = matrix_glide[indices_glide][m_4:m_4 + m_4_prime]
val_glide = matrix_glide[indices_glide][m_4 + m_4_prime : m_4 + m_4_prime + k_4]
val_glide_wild = matrix_glide[indices_glide][m_4 + m_4_prime + k_4:-1000]
test_glide_4B5 = matrix_glide[indices_glide][-1000:]

samples_Midjourney = matrix_Midjourney[indices_Midjourney][:m_5]
Midjourney_wild = matrix_Midjourney[indices_Midjourney][m_5:m_5 + m_5_prime]
val_Midjourney = matrix_Midjourney[indices_Midjourney][m_5 + m_5_prime : m_5 + m_5_prime + k_5]
val_Midjourney_wild = matrix_Midjourney[indices_Midjourney][m_5 + m_5_prime + k_5:]

samples_stable_diff_v_1_4 = matrix_stable_diff_v_1_4[indices_stable_diff_v_1_4][:m_6]
stable_diff_v_1_4_wild = matrix_stable_diff_v_1_4[indices_stable_diff_v_1_4][m_6:m_6 + m_6_prime]
val_stable_diff_v_1_4 = matrix_stable_diff_v_1_4[indices_stable_diff_v_1_4][m_6 + m_6_prime : m_6 + m_6_prime + k_6]
val_stable_diff_v_1_4_wild = matrix_stable_diff_v_1_4[indices_stable_diff_v_1_4][m_6 + m_6_prime + k_6:]

samples_stable_diff_v_1_5 = matrix_stable_diff_v_1_5[indices_stable_diff_v_1_5][:m_7]
stable_diff_v_1_5_wild = matrix_stable_diff_v_1_5[indices_stable_diff_v_1_5][m_7:m_7 + m_7_prime]
val_stable_diff_v_1_5 = matrix_stable_diff_v_1_5[indices_stable_diff_v_1_5][m_7 + m_7_prime : m_7 + m_7_prime + k_7]
val_stable_diff_v_1_5_wild = matrix_stable_diff_v_1_5[indices_stable_diff_v_1_5][m_7 + m_7_prime + k_7:-1000]
test_stable_diff_v_1_5 = matrix_stable_diff_v_1_5[indices_stable_diff_v_1_5][-1000:]

samples_VQDM = matrix_VQDM[indices_VQDM][:m_8]
VQDM_wild = matrix_VQDM[indices_VQDM][m_8:m_8 + m_8_prime]
val_VQDM = matrix_VQDM[indices_VQDM][m_8 + m_8_prime : m_8 + m_8_prime + k_8]
val_VQDM_wild = matrix_VQDM[indices_VQDM][m_8 + m_8_prime + k_8:]

samples_wukong = matrix_wukong[indices_wukong][:m_9]
wukong_wild = matrix_wukong[indices_wukong][m_9:m_9 + m_9_prime]
val_wukong = matrix_wukong[indices_wukong][m_9 + m_9_prime : m_9 + m_9_prime + k_9]
val_wukong_wild = matrix_wukong[indices_wukong][m_9 + m_9_prime + k_9:]

#wild data for the hard generators
firefly_wild = matrix_firefly[:m_10_prime] #these three hard generators are only in the wild data
stable_diff_xl_wild = matrix_stable_diff_xl[:m_11_prime]
ldm_200_cfg_wild = matrix_ldm_200_cfg[:m_12_prime]
Dalle2_wild = matrix_Dalle2[:m_13_prime]

# corresponding validation sets for the wild data  of hard generators (start from m_i_prime to end)
val_firefly_wild = matrix_firefly[m_10_prime:]
val_stable_diff_xl_wild = matrix_stable_diff_xl[m_11_prime:]
val_ldm_200_cfg_wild = matrix_ldm_200_cfg[m_12_prime:]
val_Dalle2_wild = matrix_Dalle2[m_13_prime:]

#this is labeled data for training
samples = np.vstack((samples_Dalle, samples_real, samples_ADM, samples_BigGAN, samples_glide, \
                samples_Midjourney, samples_stable_diff_v_1_4, samples_stable_diff_v_1_5,\
                samples_VQDM, samples_wukong)) 


#this is the wild data set 
wild_data = np.vstack((Dalle_wild, real_wild, ADM_wild, BigGAN_wild, glide_wild, \
                Midjourney_wild, stable_diff_v_1_4_wild, stable_diff_v_1_5_wild,\
                VQDM_wild, wukong_wild, firefly_wild, stable_diff_xl_wild, ldm_200_cfg_wild, Dalle2_wild))

#validation set for the labeled data and the wild data: 
val_labeled_samples = np.vstack((val_Dalle, val_real, val_ADM, val_BigGAN, val_glide,
                        val_Midjourney, val_stable_diff_v_1_4, val_stable_diff_v_1_5,
                        val_VQDM, val_wukong))

val_wild_data = np.vstack((val_Dalle_wild, val_real_wild, val_ADM_wild, val_BigGAN_wild, val_glide_wild,
                           val_Midjourney_wild, val_stable_diff_v_1_4_wild, val_stable_diff_v_1_5_wild,
                           val_VQDM_wild, val_wukong_wild, val_firefly_wild, val_stable_diff_xl_wild, 
                           val_ldm_200_cfg_wild, val_Dalle2_wild))





# Step 3: Label the training data samples
labels_Dalle = np.zeros(samples_Dalle.shape[0])
labels_others = np.ones(samples.shape[0] - samples_Dalle.shape[0])
labels = np.hstack([labels_Dalle, labels_others])

labels_val_Dalle = np.zeros(val_Dalle.shape[0])
labels_val_others = np.ones(val_labeled_samples.shape[0] - val_Dalle.shape[0])
labels_val_labeled_samples = np.hstack((labels_val_Dalle, labels_val_others))


labels_wild_data = np.ones(wild_data.shape[0])
labels_val_wild_data = np.ones(val_wild_data.shape[0])


#change to torch tensors for the data loader
    #for labeled data
samples = torch.tensor(samples, dtype=torch.float32)  # Ensure float32 type
labels = torch.tensor(labels, dtype=torch.float32)

    #for wild data
wild_data = torch.tensor(wild_data, dtype=torch.float32)  # Ensure float32 type
labels_wild_data = torch.tensor(labels_wild_data, dtype=torch.float32)
    
    #for validation set for labeled data
val_labeled_samples = torch.tensor(val_labeled_samples, dtype=torch.float32)
labels_val_labeled_samples = torch.tensor(labels_val_labeled_samples, dtype=torch.float32)

    #for validation set for wild data
val_wild_data = torch.tensor(val_wild_data, dtype=torch.float32)
labels_val_wild_data = torch.ones(val_wild_data.shape[0], dtype=torch.float32)  # assuming all wild = 1


# Step 7: Setup the test set 
if backbone == 'clip': #600 data pts for evaluation, 200 for validation, 200 for wild adding (the hard and few samples ones)
    test_Dalle = np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/dalle3_synthbuster_1k.npy')[:600] 

    test_data = {"ImageNet real": test_real[:600],
        "ADM": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/ADM_2k.npy')[:600],
        "BigGAN": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/BigGAN_2k.npy')[:600],        
        "glide_4B5" : test_glide_4B5[:600], 
        "midjourney": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/midjourney-v5_synthbuster_1k.npy')[:600],
        "stable_diff_v_1_4": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/stable-diffusion-1-4_synthbuster_1k.npy')[:600],
        "stable_diff_v_1_5": test_stable_diff_v_1_5[:600],
        "VQDM": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/VQDM_2k.npy')[:600],
        "wukong": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/wukong_2k.npy')[:600],
        "glide_50_27": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/glide_50_27_universalfake_1k.npy')[:600],
        "glide_100_10": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/glide_100_10_universalfake_1k.npy')[:600],
        "glide_100_27": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/glide_100_27_universalfake_1k.npy')[:600],
        "guided": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/guided_universalfake_1k.npy')[:600],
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
    validation_data = {"test_Dalle": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/dalle3_synthbuster_1k.npy')[600:800],  
        "ImageNet real": test_real[600:800],
        "ADM": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/ADM_2k.npy')[600:800],
        "BigGAN": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/BigGAN_2k.npy')[600:800],        
        "glide_4B5" : test_glide_4B5[600:800], 
        "midjourney": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/midjourney-v5_synthbuster_1k.npy')[600:800],
        "stable_diff_v_1_4": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/stable-diffusion-1-4_synthbuster_1k.npy')[600:800],
        "stable_diff_v_1_5": test_stable_diff_v_1_5[600:800],
        "VQDM": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/VQDM_2k.npy')[600:800],
        "wukong": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/wukong_2k.npy')[600:800],
        #"glide_50_27": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/glide_50_27_universalfake_1k.npy')[600:800],
        #"glide_100_10": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/glide_100_10_universalfake_1k.npy')[600:800],
        #"glide_100_27": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/glide_100_27_universalfake_1k.npy')[600:800],
        #"guided": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/guided_universalfake_1k.npy')[600:800],
        "firefly_synthbuster": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/firefly_synthbuster_1k.npy')[600:800],
        #"ldm_100": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/ldm_100_universalfake_1k.npy')[600:800],
        #"ldm_200_cfg": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/ldm_200_cfg_universalfake_1k.npy')[600:800],
        #"ldm_200": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/ldm_200_universalfake_1k.npy')[600:800],
        #"stable_diff_v_1_3": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/stable-diffusion-1-3_synthbuster_1k.npy')[600:800],
        #"stable_diff_v_2": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/stable-diffusion-2_synthbuster_1k.npy')[600:800],
        "stable_diff_xl": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/stable-diffusion-xl_synthbuster_1k.npy')[600:800],     
    }
    '''
    

elif backbone == 'mae':
    test_Dalle = np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/dalle3_synthbuster_1k.npy') 

    # Dictionary of test datasets
    test_data = {"ImageNet real": test_real,
        "ADM": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/ADM_2k.npy')[:1000],
        "BigGAN": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/BigGAN_2k.npy')[:1000],
        "glide_4B5" : test_glide_4B5, 
        "midjourney": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/midjourney-v5_synthbuster_1k.npy'),
        "stable_diff_v_1_4": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/stable-diffusion-1-4_synthbuster_1k.npy'),
        "stable_diff_v_1_5": test_stable_diff_v_1_5,
        "VQDM": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/VQDM_2k.npy')[:1000],
        "wukong": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/wukong_2k.npy')[:1000],
        "glide_50_27": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/glide_50_27_universalfake_1k.npy'),
        "glide_100_10": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/glide_100_10_universalfake_1k.npy'),
        "glide_100_27": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/glide_100_27_universalfake_1k.npy'),
        "guided": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/guided_universalfake_1k.npy'),
        "firefly_synthbuster": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/firefly_synthbuster_1k.npy'),
        "ldm_100": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/ldm_100_universalfake_1k.npy'),
        "ldm_200_cfg": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/ldm_200_cfg_universalfake_1k.npy'),
        "ldm_200": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/ldm_200_universalfake_1k.npy'), 
        "stable_diff_v_1_3": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/stable-diffusion-1-3_synthbuster_1k.npy'), 
        "stable_diff_v_2": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/stable-diffusion-2_synthbuster_1k.npy'),
        "stable_diff_xl": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features_mae/test/stable-diffusion-xl_synthbuster_1k.npy')
    }    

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
train_data_labeled = torch.utils.data.TensorDataset(samples, labels)
train_loader_labeled = torch.utils.data.DataLoader(train_data_labeled, batch_size=batch_size, shuffle=False)


train_data_wild = torch.utils.data.TensorDataset(wild_data, labels_wild_data)
train_loader_wild = torch.utils.data.DataLoader(train_data_wild, batch_size=batch_size, shuffle=False)

trials = 10
#lambd_values = np.sort(1 - np.random.uniform(0, 1, size=trials))


for lambd in lambd_values:
    print("SOLVING FOR LAMBDA = ", lambd)
    best_val_loss = float('inf')
    patience = 10
    counter = 0

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0

        # Training phase
        for batch_X_labeled, batch_y_labeled in train_loader_labeled:
            for batch_X_wild, batch_y_wild in train_loader_wild:

                optimizer.zero_grad()
                outputs_labeled = model(batch_X_labeled, mode=mode).squeeze()
                outputs_wild = model(batch_X_wild, mode=mode).squeeze()

                loss = (criterion(outputs_labeled, batch_y_labeled) + lambd * criterion(outputs_wild, batch_y_wild))/2
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()

        # Validation phase (no gradient computation)
        model.eval()
        with torch.no_grad():
            val_outputs_labeled = model(val_labeled_samples, mode=mode).squeeze()
            val_loss_labeled = criterion(val_outputs_labeled, labels_val_labeled_samples)

            val_outputs_wild = model(val_wild_data, mode=mode).squeeze()
            val_loss_wild = criterion(val_outputs_wild, labels_val_wild_data)

            total_val_loss = (val_loss_labeled.item() + lambd * val_loss_wild.item())/2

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
        print("BCE loss on labeled: ", criterion(model(samples), labels.view(-1, 1)).item())
        print("BCE loss on wild: ", criterion(model(wild_data), labels_wild_data.view(-1, 1)).item())

        #test on Dalle 3
        print(f"Evaluating Dalle 3:")
        test_Dalle_set = torch.tensor(test_Dalle, dtype=torch.float32)
        labels_test_Dalle = torch.zeros(test_Dalle_set.size(0)) #Dalle has labels 0
        y_pred_Dalle = model(test_Dalle_set).squeeze()

        t_SNE_X = [y_pred_Dalle.clone()]
        t_SNE_y = [torch.zeros(test_Dalle_set.size(0))]


        all_preds = [y_pred_Dalle.clone()]
        all_labels =[labels_test_Dalle.clone()]

        all_hard_preds = [y_pred_Dalle.clone()]
        all_hard_labels =[labels_test_Dalle.clone()]

        hard_and_semi_hard_preds = [y_pred_Dalle.clone()]
        hard_and_semi_hard_labels = [labels_test_Dalle.clone()]

        no_data_generators_preds = [y_pred_Dalle.clone()]
        no_data_generators_labels = [labels_test_Dalle.clone()]



        #print("Dalle prediction: ", y_pred_Dalle[: 10])
        y_pred_labels_Dalle = (y_pred_Dalle >= 0.5).float() #true is converted to 1, false is converted to 0 in Pytorch
        #print("Dalle prediction after converting: ", y_pred_labels_Dalle[:10])

        true_positive = (y_pred_labels_Dalle == labels_test_Dalle).float().sum()
        false_negative= (y_pred_labels_Dalle != labels_test_Dalle).float().sum()
        #print("True positive: ", int(true_positive.item()), "False negative: ", int(false_negative.item()))
        
        Dalle_accuracy = float( true_positive/ (true_positive + false_negative))
        Dalle_ap = average_precision_score(labels_test_Dalle, y_pred_Dalle, pos_label=0)

        print(" Dalle average precision: ", Dalle_ap)
        result['Dalle'] = [ true_positive, false_negative, None, None, Dalle_accuracy, Dalle_ap]

        total_true_negative = 0
        total_false_positive = 0
        for generator in generator_names:
            print(f"Evaluating {generator}:")
            test_dataset = test_data[generator] 
            test_dataset = torch.tensor(test_dataset, dtype=torch.float32)
            labels_test = torch.ones(test_dataset.size(0)) #other generators have label 1)
            y_pred = model(test_dataset).squeeze()
            #print('raw_prediction', y_pred[:10])
            
            all_preds.append(y_pred)
            all_labels.append(labels_test)

            if generator in hard_generators:
                print("hard generator: ", generator)
                all_hard_preds.append(y_pred)
                all_hard_labels.append(labels_test)

                t_SNE_X.append(y_pred)
                t_SNE_label = torch.full((y_pred.size(0),), 2)
                t_SNE_y.append(t_SNE_label)

            if generator in ID_generators:
                t_SNE_X.append(y_pred)
                t_SNE_label = torch.full((y_pred.size(0),), 1)
                t_SNE_y.append(t_SNE_label)
            
            if generator == "ImageNet real":
                t_SNE_X.append(y_pred)
                t_SNE_label = torch.full((y_pred.size(0),), 3)
                t_SNE_y.append(t_SNE_label)

                


            
            #if generator in hard_generators or generator in semi_hard_generators:
            #    hard_and_semi_hard_preds.append(y_pred)
            #    hard_and_semi_hard_labels.append(labels_test)

            if generator in no_data_generators:
                no_data_generators_preds.append(y_pred)
                no_data_generators_labels.append(labels_test)


            y_pred_labels = (y_pred >= 0.5).float()  # Thresholding at 0.5. if >=0.5 gets labeled = 1, else labeled= 0

            true_negative = (y_pred_labels == labels_test).float().sum() #number of being able to predict not Dalle
            false_positive = (y_pred_labels != labels_test).float().sum()

            total_true_negative += true_negative
            total_false_positive += false_positive

            #print("True negative: ", int(true_negative.item()), "False positive: ", int(false_positive.item()))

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
            roc_auc = roc_auc_score(y_true_np, y_scores_np)

            print( "AP: ", ap, "ROC_AUC: ", roc_auc )
            result[generator] = [None, None, float(true_negative), float(false_positive), Accuracy.item(),  ap]

        combined_preds = (torch.cat(all_preds, dim=0)).cpu().numpy()
        combined_labels = (torch.cat(all_labels, dim =0)).cpu().numpy()

        combined_hard_preds = (torch.cat(all_hard_preds, dim=0)).cpu().numpy()
        combined_hard_labels = (torch.cat(all_hard_labels, dim =0)).cpu().numpy()

        #combined_hard_and_semi_hard_preds = (torch.cat(hard_and_semi_hard_preds, dim=0)).cpu().numpy()
        #combined_hard_and_semi_hard_labels = (torch.cat(hard_and_semi_hard_labels, dim=0)).cpu().numpy()

        combined_no_data_generators_preds = (torch.cat(no_data_generators_preds, dim=0)).cpu().numpy()
        combined_no_data_generators_labels = (torch.cat(no_data_generators_labels, dim=0)).cpu().numpy()
        
        Overall_roc_auc = roc_auc_score(combined_labels, combined_preds)
        Hard_roc_auc = roc_auc_score(combined_hard_labels,combined_hard_preds)
        #Hard_and_semi_hard_roc_auc = roc_auc_score(combined_hard_and_semi_hard_labels, combined_hard_and_semi_hard_preds)
        No_data_generators_roc_auc = roc_auc_score(combined_no_data_generators_labels, combined_no_data_generators_preds)

        print("Overall roc_auc: ", Overall_roc_auc)
        print("hard generators roc_auc: ", Hard_roc_auc)
        #print("hard and semi_hard generators roc_auc: ", Hard_and_semi_hard_roc_auc)
        print("No data generators roc_auc: ", No_data_generators_roc_auc)


        total_ap= average_precision_score(combined_labels, combined_preds, pos_label = 1)
        Hard_ap = average_precision_score(combined_hard_labels,combined_hard_preds, pos_label= 1)
        #Hard_and_semi_hard_ap = average_precision_score(combined_hard_and_semi_hard_labels, combined_hard_and_semi_hard_preds, pos_label= 1)
        No_data_generators_ap = average_precision_score(combined_no_data_generators_labels, combined_no_data_generators_preds, pos_label= 1)

        print("Overall AP: ", total_ap)
        print("hard generators AP: ", Hard_ap)
        #print("hard and semi_hard generators AP: ", Hard_and_semi_hard_ap)
        print("No data generators AP: ", No_data_generators_ap)

        Overall_Accuracy = (true_positive + total_true_negative)/(true_positive + total_false_positive + total_true_negative + false_negative)
        #print("Overall_Accuracy: ", Overall_Accuracy.item())

        t_SNE_X = torch.cat(t_SNE_X, dim=0)
        t_SNE_y = torch.cat(t_SNE_y, dim=0)
        # Convert to numpy
        X = t_SNE_X.numpy()
        y = t_SNE_y.numpy()



