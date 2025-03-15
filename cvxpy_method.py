import numpy as np
import cvxpy as cp
from sklearn.metrics import average_precision_score
import time

backbone = 'clip'
threshold = 0.5
wild_data_use = False

# Record the start time
start_time = time.time()

# Random sampling number
#D_in_distribution
n = 1900 # Number of samples from Dalle matrix

m_1 = 190*2  # Number of samples from others matrix
m_2 = 190*2
m_3 = 190*2
m_4 = 190*2
m_5 = 190*2
m_6 = 0
m_7 = 0
m_8 = 0
m_9 = 0

#D_wild
n_2 = 190 # Number of samples from Dalle matrix

m_1_prime = 190  # Number of samples from others matrix
m_2_prime = 190
m_3_prime = 190
m_4_prime = 190
m_5_prime = 190
m_6_prime = 190
m_7_prime = 190
m_8_prime = 190
m_9_prime = 190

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
indices_Dalle = np.random.choice(matrix_Dalle.shape[0], n+n_2, replace=False)

indices_real = np.random.choice(matrix_real.shape[0], m_1+ m_1_prime +1000, replace=False)
indices_ADM = np.random.choice(matrix_ADM.shape[0], m_2 +m_2_prime, replace=False)
indices_BigGAN = np.random.choice(matrix_BigGAN.shape[0], m_3+ m_3_prime, replace=False)
indices_glide = np.random.choice(matrix_glide.shape[0], m_4 + m_4_prime +1000, replace=False)
indices_Midjourney = np.random.choice(matrix_Midjourney.shape[0], m_5 + m_5_prime, replace=False)
indices_stable_diff_v_1_4 = np.random.choice(matrix_stable_diff_v_1_4.shape[0], m_6 + m_6_prime, replace=False)
indices_stable_diff_v_1_5 = np.random.choice(matrix_stable_diff_v_1_5.shape[0], m_7+m_7_prime+ 1000, replace=False)
indices_VQDM = np.random.choice(matrix_VQDM.shape[0], m_8 + m_8_prime, replace=False)
indices_wukong = np.random.choice(matrix_wukong.shape[0], m_9 +m_9_prime, replace=False)

samples_Dalle = matrix_Dalle[indices_Dalle][:n]
Dalle_wild = matrix_Dalle[indices_Dalle][n:]

samples_real = matrix_real[indices_real][:m_1]
real_wild = matrix_real[indices_real][m_1: -1000]
test_real = matrix_real[indices_real][-1000:]


samples_ADM = matrix_ADM[indices_ADM][:m_2]
ADM_wild = matrix_ADM[indices_ADM][m_2:]

samples_BigGAN = matrix_BigGAN[indices_BigGAN][:m_3]
BigGAN_wild = matrix_BigGAN[indices_BigGAN][m_3:]

samples_glide = matrix_glide[indices_glide][:m_4]
glide_wild = matrix_glide[indices_glide][m_4: m_4 + m_4_prime]
test_glide_4B5 = matrix_glide[indices_glide][-1000:]


samples_Midjourney = matrix_Midjourney[indices_Midjourney][:m_5]
Midjourney_wild = matrix_Midjourney[indices_Midjourney][m_5:]

samples_stable_diff_v_1_4 = matrix_stable_diff_v_1_4[indices_stable_diff_v_1_4][:m_6]
stable_diff_v_1_4_wild = matrix_stable_diff_v_1_4[indices_stable_diff_v_1_4][m_6:]

samples_stable_diff_v_1_5 = matrix_stable_diff_v_1_5[indices_stable_diff_v_1_5][:m_7]
stable_diff_v_1_5_wild = matrix_stable_diff_v_1_5[indices_stable_diff_v_1_5][m_7:m_7+m_7_prime]
test_stable_diff_v_1_5 = matrix_stable_diff_v_1_5[indices_stable_diff_v_1_5][-1000:]


samples_VQDM = matrix_VQDM[indices_VQDM][:m_8]
VQDM_wild = matrix_VQDM[indices_VQDM][m_8:]

samples_wukong = matrix_wukong[indices_wukong][:m_9]
wukong_wild = matrix_wukong[indices_wukong][m_9:]

samples_others = np.vstack((samples_real, samples_ADM, samples_BigGAN, samples_glide, \
                samples_Midjourney, samples_stable_diff_v_1_4, samples_stable_diff_v_1_5,\
                samples_VQDM, samples_wukong))

print(samples_real.shape, samples_ADM.shape, samples_BigGAN.shape, samples_glide.shape, \
                samples_Midjourney.shape, samples_stable_diff_v_1_4.shape, samples_stable_diff_v_1_5.shape,\
                samples_VQDM.shape, samples_wukong.shape)

wild_data = np.vstack((Dalle_wild, real_wild, ADM_wild, BigGAN_wild, glide_wild, \
                Midjourney_wild, stable_diff_v_1_4_wild, stable_diff_v_1_5_wild,\
                VQDM_wild, wukong_wild))

print(Dalle_wild.shape, real_wild.shape, ADM_wild.shape, BigGAN_wild.shape, glide_wild.shape, \
                Midjourney_wild.shape, stable_diff_v_1_4_wild.shape, stable_diff_v_1_5_wild.shape,\
                VQDM_wild.shape, wukong_wild.shape)

samples =np.vstack((samples_Dalle, samples_others))

print(samples_Dalle.shape, samples_others.shape)
# Step 3: Label the training data samples
labels_Dalle = np.zeros(samples_Dalle.shape[0])
labels_others = np.ones(samples_others.shape[0])

labels_wild_data = np.ones(wild_data.shape[0])


labels = np.hstack([labels_Dalle, labels_others])

#reshaping the labels
labels = labels.reshape(-1, 1)
labels_wild_data = labels_wild_data.reshape(-1, 1)

print("labels shape: ", labels.shape)
print("wild_data_label shape: ", labels_wild_data.shape)
print("labels type: ", type(labels))

def error(scores, labels):
    scores[scores > 0] = 1
    scores[scores <= 0] = 0
    return np.sum(np.abs(scores - labels)) / float(np.size(labels))


#this is the sum of the 2 losses with lambda iteration
trials = 10
lambda_vals = np.logspace(-2, 0, trials)

lambd = cp.Parameter(nonneg=True)

# Define the optimization problem
x_wild = cp.Variable(768)

number_samples = samples.shape[0]
log_likelihood_loss_labeled = (cp.sum( - cp.multiply(labels, samples @ x_wild) + cp.logistic(samples @ x_wild)))/number_samples

number_wild_data = wild_data.shape[0]
log_likelihood_loss_wild = (cp.sum( - cp.multiply(labels_wild_data, wild_data @ x_wild) + cp.logistic(wild_data @ x_wild)))/number_wild_data

constraints = []
problem_wild_data_lamb = cp.Problem(cp.Minimize(log_likelihood_loss_wild + lambd* log_likelihood_loss_labeled))

'''
x_wild_values_lambda_labeled = []

for i in range(trials):
    lambd.value = lambda_vals[i]
    print("Solving for lambda value: ", lambda_vals[i])
    problem_wild_data_lamb.solve(solver=cp.ECOS, verbose=True)
    print("problem value: ", problem_wild_data_lamb.value)
    x_wild_values_lambda_labeled.append(np.array(x_wild.value))

matrix = np.array(x_wild_values_lambda_labeled)
np.save("constraint_result/constraint_opt_cvxpy_lambda_labeled.npy", matrix)

for  i, x in  enumerate(x_wild_values_lambda_labeled) :
    error_wild = error(wild_data@x, labels_wild_data.flatten())
    error_labeled = error(samples@x, labels.flatten())
    print("checking x_wild ", i)
    print("error_wild: ", error_wild)
    print("error_labeled: ", error_labeled)
'''

#this is the second formulation
# Define the optimization problem

problem_wild_data_lamb_2 = cp.Problem(cp.Minimize(lambd*log_likelihood_loss_wild +  log_likelihood_loss_labeled))

x_wild_values_lambda_wild = []

for i in range(trials):
    lambd.value = lambda_vals[i]
    print("Solving for lambda value: ", lambda_vals[i])
    problem_wild_data_lamb_2.solve(solver=cp.ECOS, verbose=True)
    print("problem value: ", problem_wild_data_lamb.value)
    x_wild_values_lambda_wild.append(np.array(x_wild.value))

matrix_2 = np.array(x_wild_values_lambda_wild)
np.save("constraint_result/constraint_opt_cvxpy_lambda_wild.npy", matrix_2)

for  i, x in  enumerate(x_wild_values_lambda_wild):
    error_wild = error(wild_data@x, labels_wild_data.flatten())
    error_labeled = error(samples@x, labels.flatten())
    print("checking x_wild ", i)
    print("error_wild: ", error_wild)
    print("error_labeled: ", error_labeled)

