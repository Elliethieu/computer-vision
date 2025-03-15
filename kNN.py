import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV

import torch


backbone = 'mae' #clip or mae
current_model = "kNN" # choose which model: kNN or SVM
kNN_neighbors = 3 # choose number of neighbors for kNN if choose kNN, else it doesn't matter

device = torch.device("cpu")  # Force CPU because of the GPU fight


# Random sampling number
n = 19000  # Number of samples from Dalle matrix

m_1 = 19000  # Number of samples from others matrix
m_2 = 19000
m_3 = 19000
m_4 = 19000
m_5 = 19000
m_6 = 19000
m_7 = 19000
m_8 = 19000
m_9 = 19000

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

# Step 3: Label the training data samples
labels_Dalle = np.zeros(samples_Dalle.shape[0])
labels_others = np.ones(samples_others.shape[0])

# Step 4: Combine the training data
X = np.vstack((samples_Dalle, samples_others))
#print(type(labels_Dalle))
#print(type(labels_others))
print(labels_Dalle.shape, labels_others.shape)

#y = np.concatenate(labels_Dalle, labels_others)
y = np.hstack((labels_Dalle, labels_others))

# Shuffle the training data
shuffle_indices = np.random.permutation(X.shape[0])
X = X[shuffle_indices]
y = y[shuffle_indices]


# Step 5: Build kNN pipeline


if current_model == "kNN": 
    pipeline = Pipeline([
        ('knn', KNeighborsClassifier(n_neighbors=kNN_neighbors))  # kNN classifier
    ])
if current_model == "SVM":
    pipeline = Pipeline([
        ('svm', SVC(kernel='rbf', probability=True))  # SVM classifier with RBF kernel
    ])

# Step 6: Train the kNN model
pipeline.fit(X, y)

# Step 7: Setup the evaluation dataset
if backbone == 'clip':
    test_Dalle = np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/dalle3_synthbuster_1k.npy') 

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

    # Dictionary of test datasets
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


# Step 8: Evaluate the model
# List of generator names
generator_names = list(test_data.keys())



# Evaluate the model
#test on Dalle 3
result={}

#print(f"Evaluating Dalle 3:")
labels_test_Dalle = np.zeros(test_Dalle.shape[0])
y_pred_Dalle = pipeline.predict(test_Dalle)
y_pred_labels_Dalle = (y_pred_Dalle >= 0.5).astype(float)

true_positive = (y_pred_labels_Dalle == labels_test_Dalle).astype(float).sum()
false_negative= (y_pred_labels_Dalle != labels_test_Dalle).astype(float).sum()
#print("True positive: ", int(true_positive), "False negative: ", int(false_negative))

Dalle_accuracy = float( true_positive/ (true_positive + false_negative))
Dalle_ap = average_precision_score(labels_test_Dalle, y_pred_Dalle, pos_label=0)

result['Dalle'] = [ true_positive, false_negative, None, None, Dalle_accuracy, Dalle_ap]


 #test on other generators: 
total_true_negative = 0
total_false_positive = 0
for generator in generator_names:
    #print(f"Evaluating {generator}:")
    test_dataset = test_data[generator]
    labels_test = np.ones(test_dataset.shape[0])
    y_pred = pipeline.predict(test_dataset)
    y_pred_labels = (y_pred >= 0.5).astype(float)  # Thresholding at 0.5

    true_negative = (y_pred_labels == labels_test).astype(float).sum()
    false_positive = (y_pred_labels != labels_test).astype(float).sum()

    total_true_negative += true_negative
    total_false_positive += false_positive

    #print("True negative: ", int(true_negative), "False positive: ", int(false_positive))

    Accuracy = (true_negative)/( false_positive + true_negative )    

    # Combine labels
    y_true_combined = np.concatenate((labels_test_Dalle, labels_test), axis=0)
    # Combine scores
    y_scores_combined = np.concatenate((y_pred_Dalle, y_pred), axis=0)

    ap = average_precision_score(y_true_combined, y_scores_combined, pos_label=1)
    #print("Accuracy: ", Accuracy, "Average Precision: ", ap)

    result[generator] = [None, None, true_negative, false_positive, Accuracy,  ap]

Overall_Accuracy = (true_positive + total_true_negative)/ (true_positive + total_false_positive + total_true_negative + false_negative)
#print("Overall_Accuracy: ", Overall_Accuracy)

print(result)
