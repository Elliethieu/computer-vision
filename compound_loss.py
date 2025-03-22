import numpy as np
from sklearn.metrics import average_precision_score
from sklearn.metrics import roc_auc_score
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

backbone = 'clip'
threshold = 0.5
wild_data_use = False
mode = 'single'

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

#print(samples_real.shape, samples_ADM.shape, samples_BigGAN.shape, samples_glide.shape, \
#                samples_Midjourney.shape, samples_stable_diff_v_1_4.shape, samples_stable_diff_v_1_5.shape,\
#                samples_VQDM.shape, samples_wukong.shape)

wild_data = np.vstack((Dalle_wild, real_wild, ADM_wild, BigGAN_wild, glide_wild, \
                Midjourney_wild, stable_diff_v_1_4_wild, stable_diff_v_1_5_wild,\
                VQDM_wild, wukong_wild))

#print(Dalle_wild.shape, real_wild.shape, ADM_wild.shape, BigGAN_wild.shape, glide_wild.shape, \
#                Midjourney_wild.shape, stable_diff_v_1_4_wild.shape, stable_diff_v_1_5_wild.shape,\
#                VQDM_wild.shape, wukong_wild.shape)

samples =np.vstack((samples_Dalle, samples_others))

#print(samples_Dalle.shape, samples_others.shape)

# Step 3: Label the training data samples
labels_Dalle = np.zeros(samples_Dalle.shape[0])
labels_others = np.ones(samples_others.shape[0])

labels_wild_data = np.ones(wild_data.shape[0])


labels = np.hstack([labels_Dalle, labels_others])

#change to torch tensors for the data loader
samples = torch.tensor(samples, dtype=torch.float32)  # Ensure float32 type
labels = torch.tensor(labels, dtype=torch.float32)

wild_data = torch.tensor(wild_data, dtype=torch.float32)  # Ensure float32 type
labels_wild_data = torch.tensor(labels_wild_data, dtype=torch.float32)

# Step 7: Setup the evaluation dataset
if backbone == 'clip':
    test_Dalle = np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/dalle3_synthbuster_1k.npy') 

    test_data = {"ImageNet real": test_real,
        "ADM": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/ADM_2k.npy')[:1000],
        "BigGAN": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/BigGAN_2k.npy')[:1000],        
        "glide_4B5" : test_glide_4B5, 
        "midjourney": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/midjourney-v5_synthbuster_1k.npy'),
        "stable_diff_v_1_4": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/stable-diffusion-1-4_synthbuster_1k.npy'),
        "stable_diff_v_1_5": test_stable_diff_v_1_5,
        "VQDM": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/VQDM_2k.npy')[:1000],
        "wukong": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/wukong_2k.npy')[:1000],
        "glide_50_27": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/glide_50_27_universalfake_1k.npy'),
        "glide_100_10": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/glide_100_10_universalfake_1k.npy'),
        "glide_100_27": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/glide_100_27_universalfake_1k.npy'),
        "guided": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/guided_universalfake_1k.npy'),
        "firefly_synthbuster": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/firefly_synthbuster_1k.npy'),
        "ldm_100": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/ldm_100_universalfake_1k.npy'),
        "ldm_200_cfg": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/ldm_200_cfg_universalfake_1k.npy'),
        "ldm_200": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/ldm_200_universalfake_1k.npy'),
        "stable_diff_v_1_3": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/stable-diffusion-1-3_synthbuster_1k.npy'),
        "stable_diff_v_2": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/stable-diffusion-2_synthbuster_1k.npy'),
        "stable_diff_xl": np.load('/nobackup/thieu/UniversalFakeDetect/extracted_features/test/stable-diffusion-xl_synthbuster_1k.npy'),     
    }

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
epochs = 100
batch_size = 1900000
train_data_labeled = torch.utils.data.TensorDataset(samples, labels)
train_loader_labeled = torch.utils.data.DataLoader(train_data_labeled, batch_size=batch_size, shuffle=False)


train_data_wild = torch.utils.data.TensorDataset(wild_data, labels_wild_data)
train_loader_wild = torch.utils.data.DataLoader(train_data_wild, batch_size=batch_size, shuffle=False)

trials = 10
#lambd_values = np.sort(1 - np.random.uniform(0, 1, size=trials))
lambd_values = [0]

for lambd in lambd_values:
    print("SOLVING FOR LAMBDA = ", lambd)
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0

        # Training phase
        for batch_X_labeled, batch_y_labeled in train_loader_labeled:
            for batch_X_wild, batch_y_wild in train_loader_wild:
            
                optimizer.zero_grad()  # Clear gradients
                outputs_labeled = model(batch_X_labeled, mode = mode).squeeze()  # Forward pass #change mode between single and multi here
                outputs_wild = model(batch_X_wild, mode = mode).squeeze()  # Forward pass #change mode between single and multi here

                loss = criterion(outputs_labeled, batch_y_labeled) + lambd* criterion(outputs_wild, batch_y_wild) # Compute loss
                loss.backward()  # Backpropagation
                optimizer.step()  # Update weights
                epoch_loss += loss.item()
        
        # print(f"Epoch {epoch + 1}/{epochs}, Loss: {epoch_loss:.4f}")
        if epoch == 99: 
            print(f"Epoch {epoch + 1}/{epochs}, Training Loss: {epoch_loss:.4f}")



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

        all_preds = [y_pred_Dalle.clone()]
        all_labels =[labels_test_Dalle.clone()]

        #print("Dalle prediction: ", y_pred_Dalle[: 10])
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
            #print('raw_prediction', y_pred[:10])
            
            all_preds.append(y_pred)
            all_labels.append(labels_test)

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
            roc_auc = roc_auc_score(y_true_np, y_scores_np)

            print("Accuracy: ", Accuracy.item(), " Precision: ", "Average Precision: ", ap, "ROC_AUC: ", roc_auc )
            result[generator] = [None, None, float(true_negative), float(false_positive), Accuracy.item(),  ap]

        combined_preds = torch.cat(all_preds, dim=0)
        combined_labels = torch.cat(all_labels, dim =0)

        combined_preds_np = combined_preds.cpu().numpy()
        combined_labels_np = combined_labels.cpu().numpy()

        Overall_roc_auc = roc_auc_score(combined_labels_np, combined_preds_np)
        print("Overall roc_auc: ", Overall_roc_auc)

        total_ap= average_precision_score(combined_labels_np, combined_preds_np, pos_label = 1)
        print("Overall average precision: ", total_ap)

        Overall_Accuracy = (true_positive + total_true_negative)/(true_positive + total_false_positive + total_true_negative + false_negative)
        print("Overall_Accuracy: ", Overall_Accuracy.item())

