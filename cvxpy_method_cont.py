import cvxpy as cp
import numpy as np
import time
from sklearn.metrics import average_precision_score

#this is the relaxation, which is very fast (46 seconds)
backbone = 'clip'
threshold = 0.2  # Adjust this value as needed

# Record the start time
start_time = time.time()

# Random sampling number
n = 1900  # Number of samples from Dalle matrix

m_1 = 190  # Number of samples from others matrix
m_2 = 190
m_3 = 190
m_4 = 190
m_5 = 190
m_6 = 190
m_7 = 190
m_8 = 190
m_9 = 190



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

# Define the optimization variable
x = cp.Variable(samples_Dalle.shape[1])

# Compute predictions
predictions_Dalle = samples_Dalle @ x
predictions_others = samples_others @ x

# Define a smooth approximation for the step function
alpha = 20  # Controls sharpness of approximation

# Hinge-like approximation for misclassification loss
loss_Dalle = cp.sum(cp.pos(predictions_Dalle - 0.5))  # Approximates indicator function

# Soft constraint for samples_others
loss_others = cp.sum(cp.pos(0.5 - predictions_others))  # Counts misclassified "others"

# Normalize loss_others
avg_loss_others = loss_others / len(samples_others)

# Define threshold for the constraint
constraints = [avg_loss_others <= threshold]

# Define the objective function (minimize loss_Dalle)
objective = cp.Minimize(loss_Dalle)

# Solve the optimization problem
prob = cp.Problem(objective, constraints)
prob.solve(solver=cp.ECOS)  # ECOS works with convex problems

# Output the optimal x
#print("Optimal x:", x.value)

# Record the end time and print elapsed time
end_time = time.time()
print("Elapsed time: {:.4f} seconds".format(end_time - start_time))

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

print(f"Evaluating Dalle 3:")
labels_test_Dalle = np.zeros(test_Dalle.shape[0])

#Evaluate Dalle lost
y_pred_Dalle = (cp.abs(test_Dalle@x)).value #I am using the L1  lost # this is a NumPy array
y_pred_labels_Dalle = np.where(y_pred_Dalle< 0.5, 0, 1) # Apply thresholding: if y_pred < 0.5, assign 0, else assign 1

true_positive = (y_pred_labels_Dalle == labels_test_Dalle).sum() # Compute the absolute differences from the ground truth labels_test_Dalle
false_negative= (y_pred_labels_Dalle!= labels_test_Dalle).sum()
print("True positive: ", int(true_positive.item()), "False negative: ", int(false_negative.item()))

Dalle_accuracy = float( true_positive/ (true_positive + false_negative))
Dalle_ap = average_precision_score(labels_test_Dalle, y_pred_Dalle, pos_label=0)

result['Dalle'] = [ true_positive, false_negative, None, None, Dalle_accuracy, Dalle_ap]



#test on other generators: 
total_true_negative = 0
total_false_positive = 0
for generator in generator_names:
    print(f"Evaluating {generator}:")
    test_dataset = test_data[generator]
    labels_test = np.ones(test_dataset.shape[0])
    y_pred = (test_dataset@x).value
    y_pred_labels = (y_pred >= 0.5).astype(float)  # Thresholding at 0.5

    true_negative = (y_pred_labels == labels_test).astype(float).sum()
    false_positive = (y_pred_labels != labels_test).astype(float).sum()

    total_true_negative += true_negative
    total_false_positive += false_positive

    print("True negative: ", int(true_negative), "False positive: ", int(false_positive))

    Accuracy = (true_negative)/( false_positive + true_negative )    

    # Combine labels
    y_true_combined = np.concatenate((labels_test_Dalle, labels_test), axis=0)
    # Combine scores
    y_scores_combined = np.concatenate((y_pred_Dalle, y_pred), axis=0)

    ap = average_precision_score(y_true_combined, y_scores_combined, pos_label=1)
    print("Accuracy: ", Accuracy, "Average Precision: ", ap)

    result[generator] = [None, None, true_negative, false_positive, Accuracy,  ap]

Overall_Accuracy = (true_positive + total_true_negative)/ (true_positive + total_false_positive + total_true_negative + false_negative)
#print("Overall_Accuracy: ", Overall_Accuracy)

print(result)
