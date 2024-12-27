import argparse
from ast import arg
import os
import csv
import torch
import torchvision.transforms as transforms
import torch.utils.data
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, accuracy_score
from torch.utils.data import Dataset
import sys
from models import get_model
from PIL import Image 
import pickle
from tqdm import tqdm
from io import BytesIO
from copy import deepcopy
from dataset_paths import DATASET_PATHS
import random
import shutil
from scipy.ndimage.filters import gaussian_filter

SEED = 0
def set_seed():
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)


MEAN = {
    "imagenet":[0.485, 0.456, 0.406],
    "clip":[0.48145466, 0.4578275, 0.40821073]
}

STD = {
    "imagenet":[0.229, 0.224, 0.225],
    "clip":[0.26862954, 0.26130258, 0.27577711]
}





def find_best_threshold(y_true, y_pred):
    "We assume first half is Dalle 0, and the second half is others 1"

    N = y_true.shape[0]

    if y_pred[0:N//2].max() <= y_pred[N//2:N].min(): # perfectly separable case
        return (y_pred[0:N//2].max() + y_pred[N//2:N].min()) / 2 

    best_acc = 0 
    best_thres = 0 
    for thres in y_pred:
        temp = deepcopy(y_pred)
        temp[temp>=thres] = 1 
        temp[temp<thres] = 0 

        acc = (temp == y_true).sum() / N  
        if acc >= best_acc:
            best_thres = thres
            best_acc = acc 
    
    return best_thres
        

 
def png2jpg(img, quality):
    out = BytesIO()
    img.save(out, format='jpeg', quality=quality) # ranging from 0-95, 75 is default
    img = Image.open(out)
    # load from memory before ByteIO closes
    img = np.array(img)
    out.close()
    return Image.fromarray(img)


def gaussian_blur(img, sigma):
    img = np.array(img)

    gaussian_filter(img[:,:,0], output=img[:,:,0], sigma=sigma)
    gaussian_filter(img[:,:,1], output=img[:,:,1], sigma=sigma)
    gaussian_filter(img[:,:,2], output=img[:,:,2], sigma=sigma)

    return Image.fromarray(img)



def calculate_acc(y_true, y_pred, thres):
    r_acc = accuracy_score(y_true[y_true==0], y_pred[y_true==0] > thres)
    f_acc = accuracy_score(y_true[y_true==1], y_pred[y_true==1] > thres)
    acc = accuracy_score(y_true, y_pred > thres)
    return r_acc, f_acc, acc    


def validate(model, loader, loader_v2 ,find_thres=False):

    with torch.no_grad():
        y_true, y_pred = [], []
        # # s
        # image_types = {
        #     'dalle3': [], 'adm': [], 'biggan': [], 'glide': [],
        #     'midjourney': [], 'sd_v14': [], 'sd_v15': [],
        #     'vqdm': [], 'wukong': [], 'real': []
        # }
        # image_type_map = {0: 'dalle3', 1: 'adm', 2: 'biggan', 3: 'glide',
        #                   4: 'midjourney', 5: 'sd_v14', 6: 'sd_v15', 7: 'vqdm',
        #                   8: 'wukong', 9: 'real'}
        # # s
        print ("Length of dataset: %d" %(len(loader)))
        # s
        y_img_type = []
        
        img_types = {'dalle3':{'y_pred':[], 'y_true':[]}, 'ADM':{'y_pred':[], 'y_true':[]}, 'BigGAN':{'y_pred':[], 'y_true':[]},
                     'glide_50_27_universalfake_1k':{'y_pred':[], 'y_true':[]}, 'glide_100_10_universalfake_1k':{'y_pred':[], 'y_true':[]}, 'glide_100_27_universalfake_1k':{'y_pred':[], 'y_true':[]}, 
                     'glide_synthbuster_1k':{'y_pred':[], 'y_true':[]}, 'midjourney':{'y_pred':[], 'y_true':[]}, 'stable-diffusion-1-3_synthbuster_1k':{'y_pred':[], 'y_true':[]},
                     'stable-diffusion-1-4_synthbuster_1k':{'y_pred':[], 'y_true':[]}, 'stable-diffusion-2_synthbuster_1k':{'y_pred':[], 'y_true':[]}, 'stable-diffusion-xl_synthbuster_1k':{'y_pred':[], 'y_true':[]},
                     'VQDM':{'y_pred':[], 'y_true':[]}, 'wukong':{'y_pred':[], 'y_true':[]}, 'real':{'y_pred':[], 'y_true':[]},
                     'firefly':{'y_pred':[], 'y_true':[]}, 'guided':{'y_pred':[], 'y_true':[]}, 'ldm_100_universalfake_1k':{'y_pred':[], 'y_true':[]}, 'ldm_200_cfg_universalfake_1k':{'y_pred':[], 'y_true':[]}, 'ldm_200_universalfake_1k':{'y_pred':[], 'y_true':[]}}
        for img, label, img_type in loader_v2:
            in_tens = img.cuda()
            y_pred.extend(model(in_tens).sigmoid().flatten().tolist())
            y_true.extend(label.flatten().tolist())
            y_img_type.extend(img_type)

        for i in range(len(y_pred)):
            if y_img_type[i] == 'dalle3':
                img_types['dalle3']['y_pred'].append(y_pred[i])
                img_types['dalle3']['y_true'].append(y_true[i])
            elif y_img_type[i] == 'ADM':
                img_types['ADM']['y_pred'].append(y_pred[i])
                img_types['ADM']['y_true'].append(y_true[i])
            elif y_img_type[i] == 'BigGAN':
                img_types['BigGAN']['y_pred'].append(y_pred[i])
                img_types['BigGAN']['y_true'].append(y_true[i])
            elif y_img_type[i] == 'glide_50_27_universalfake_1k':
                img_types['glide_50_27_universalfake_1k']['y_pred'].append(y_pred[i])
                img_types['glide_50_27_universalfake_1k']['y_true'].append(y_true[i])
            elif y_img_type[i] == 'glide_100_10_universalfake_1k':
                img_types['glide_100_10_universalfake_1k']['y_pred'].append(y_pred[i])
                img_types['glide_100_10_universalfake_1k']['y_true'].append(y_true[i])
            elif y_img_type[i] == 'glide_100_27_universalfake_1k':
                img_types['glide_100_27_universalfake_1k']['y_pred'].append(y_pred[i])
                img_types['glide_100_27_universalfake_1k']['y_true'].append(y_true[i])
            elif y_img_type[i] == 'glide_synthbuster_1k':
                img_types['glide_synthbuster_1k']['y_pred'].append(y_pred[i])
                img_types['glide_synthbuster_1k']['y_true'].append(y_true[i])
            elif y_img_type[i] == 'midjourney':
                img_types['midjourney']['y_pred'].append(y_pred[i])
                img_types['midjourney']['y_true'].append(y_true[i])
            elif y_img_type[i] == 'stable-diffusion-1-3_synthbuster_1k':
                img_types['stable-diffusion-1-3_synthbuster_1k']['y_pred'].append(y_pred[i])
                img_types['stable-diffusion-1-3_synthbuster_1k']['y_true'].append(y_true[i])
            elif y_img_type[i] == 'stable-diffusion-1-4_synthbuster_1k':
                img_types['stable-diffusion-1-4_synthbuster_1k']['y_pred'].append(y_pred[i])
                img_types['stable-diffusion-1-4_synthbuster_1k']['y_true'].append(y_true[i])
            elif y_img_type[i] == 'stable-diffusion-2_synthbuster_1k':
                img_types['stable-diffusion-2_synthbuster_1k']['y_pred'].append(y_pred[i])
                img_types['stable-diffusion-2_synthbuster_1k']['y_true'].append(y_true[i])
            elif y_img_type[i] == 'stable-diffusion-xl_synthbuster_1k':
                img_types['stable-diffusion-xl_synthbuster_1k']['y_pred'].append(y_pred[i])
                img_types['stable-diffusion-xl_synthbuster_1k']['y_true'].append(y_true[i])
            elif y_img_type[i] == 'VQDM':
                img_types['VQDM']['y_pred'].append(y_pred[i])
                img_types['VQDM']['y_true'].append(y_true[i])
            elif y_img_type[i] == 'wukong':
                img_types['wukong']['y_pred'].append(y_pred[i])
                img_types['wukong']['y_true'].append(y_true[i])
            elif y_img_type[i] == 'real':
                img_types['real']['y_pred'].append(y_pred[i])
                img_types['real']['y_true'].append(y_true[i])
            elif y_img_type[i] == 'firefly':
                img_types['firefly']['y_pred'].append(y_pred[i])
                img_types['firefly']['y_true'].append(y_true[i])
            elif y_img_type[i] == 'guided':
                img_types['guided']['y_pred'].append(y_pred[i])
                img_types['guided']['y_true'].append(y_true[i])
            elif y_img_type[i] == 'ldm_100_universalfake_1k':
                img_types['ldm_100_universalfake_1k']['y_pred'].append(y_pred[i])
                img_types['ldm_100_universalfake_1k']['y_true'].append(y_true[i])
            elif y_img_type[i] == 'ldm_200_cfg_universalfake_1k':
                img_types['ldm_200_cfg_universalfake_1k']['y_pred'].append(y_pred[i])
                img_types['ldm_200_cfg_universalfake_1k']['y_true'].append(y_true[i])
            elif y_img_type[i] == 'ldm_200_universalfake_1k':
                img_types['ldm_200_universalfake_1k']['y_pred'].append(y_pred[i])
                img_types['ldm_200_universalfake_1k']['y_true'].append(y_true[i])

        # print individual acc
        print('Dalle3 Acc:', accuracy_score(np.array(img_types['dalle3']['y_true']), np.array(img_types['dalle3']['y_pred']) > 0.5))

        print('ADM Acc:', accuracy_score(np.array(img_types['ADM']['y_true']), np.array(img_types['ADM']['y_pred']) > 0.5))

        print('BigGAN Acc:', accuracy_score(np.array(img_types['BigGAN']['y_true']), np.array(img_types['BigGAN']['y_pred']) > 0.5))

        print('glide_50_27_universalfake_1k Acc:', accuracy_score(np.array(img_types['glide_50_27_universalfake_1k']['y_true']), np.array(img_types['glide_50_27_universalfake_1k']['y_pred']) > 0.5))
        print('glide_100_10_universalfake_1k Acc:', accuracy_score(np.array(img_types['glide_100_10_universalfake_1k']['y_true']), np.array(img_types['glide_100_10_universalfake_1k']['y_pred']) > 0.5))
        print('glide_100_27_universalfake_1k Acc:', accuracy_score(np.array(img_types['glide_100_27_universalfake_1k']['y_true']), np.array(img_types['glide_100_27_universalfake_1k']['y_pred']) > 0.5))
        print('glide_synthbuster_1k Acc:', accuracy_score(np.array(img_types['glide_synthbuster_1k']['y_true']), np.array(img_types['glide_synthbuster_1k']['y_pred']) > 0.5))

        print('Midjourney Acc:', accuracy_score(np.array(img_types['midjourney']['y_true']), np.array(img_types['midjourney']['y_pred']) > 0.5))

        print('stable-diffusion-1-3_synthbuster_1k Acc:', accuracy_score(np.array(img_types['stable-diffusion-1-3_synthbuster_1k']['y_true']), np.array(img_types['stable-diffusion-1-3_synthbuster_1k']['y_pred']) > 0.5))
        print('stable-diffusion-1-4_synthbuster_1k Acc:', accuracy_score(np.array(img_types['stable-diffusion-1-4_synthbuster_1k']['y_true']), np.array(img_types['stable-diffusion-1-4_synthbuster_1k']['y_pred']) > 0.5))
        print('stable-diffusion-2_synthbuster_1k Acc:', accuracy_score(np.array(img_types['stable-diffusion-2_synthbuster_1k']['y_true']), np.array(img_types['stable-diffusion-2_synthbuster_1k']['y_pred']) > 0.5))
        print('stable-diffusion-xl_synthbuster_1k Acc:', accuracy_score(np.array(img_types['stable-diffusion-xl_synthbuster_1k']['y_true']), np.array(img_types['stable-diffusion-xl_synthbuster_1k']['y_pred']) > 0.5))

        print('VQDM Acc:', accuracy_score(np.array(img_types['VQDM']['y_true']), np.array(img_types['VQDM']['y_pred']) > 0.5))

        print('Wukong Acc:', accuracy_score(np.array(img_types['wukong']['y_true']), np.array(img_types['wukong']['y_pred']) > 0.5))

        print('Firefly Acc:', accuracy_score(np.array(img_types['firefly']['y_true']), np.array(img_types['firefly']['y_pred']) > 0.5))

        print('Guided Acc:', accuracy_score(np.array(img_types['guided']['y_true']), np.array(img_types['guided']['y_pred']) > 0.5))

        print('ldm_100_universalfake_1k Acc:', accuracy_score(np.array(img_types['ldm_100_universalfake_1k']['y_true']), np.array(img_types['ldm_100_universalfake_1k']['y_pred']) > 0.5))
        print('ldm_200_cfg_universalfake_1k Acc:', accuracy_score(np.array(img_types['ldm_200_cfg_universalfake_1k']['y_true']), np.array(img_types['ldm_200_cfg_universalfake_1k']['y_pred']) > 0.5))
        print('ldm_200_universalfake_1k Acc:', accuracy_score(np.array(img_types['ldm_200_universalfake_1k']['y_true']), np.array(img_types['ldm_200_universalfake_1k']['y_pred']) > 0.5))

        print('Real Acc:', accuracy_score(np.array(img_types['real']['y_true']), np.array(img_types['real']['y_pred']) > 0.5))

        # print individual ap
        print('AP (Dalle3, ADM)', average_precision_score(np.array(img_types['dalle3']['y_true'] + img_types['ADM']['y_true']), np.array(img_types['dalle3']['y_pred'] + img_types['ADM']['y_pred'])))

        print('AP (Dalle3, BigGAN)', average_precision_score(np.array(img_types['dalle3']['y_true'] + img_types['BigGAN']['y_true']), np.array(img_types['dalle3']['y_pred'] + img_types['BigGAN']['y_pred'])))

        print('AP (Dalle3, glide_50_27_universalfake_1k)', average_precision_score(np.array(img_types['dalle3']['y_true'] + img_types['glide_50_27_universalfake_1k']['y_true']), np.array(img_types['dalle3']['y_pred'] + img_types['glide_50_27_universalfake_1k']['y_pred'])))
        print('AP (Dalle3, glide_100_10_universalfake_1k)', average_precision_score(np.array(img_types['dalle3']['y_true'] + img_types['glide_100_10_universalfake_1k']['y_true']), np.array(img_types['dalle3']['y_pred'] + img_types['glide_100_10_universalfake_1k']['y_pred'])))
        print('AP (Dalle3, glide_100_27_universalfake_1k)', average_precision_score(np.array(img_types['dalle3']['y_true'] + img_types['glide_100_27_universalfake_1k']['y_true']), np.array(img_types['dalle3']['y_pred'] + img_types['glide_100_27_universalfake_1k']['y_pred'])))
        print('AP (Dalle3, glide_synthbuster_1k)', average_precision_score(np.array(img_types['dalle3']['y_true'] + img_types['glide_synthbuster_1k']['y_true']), np.array(img_types['dalle3']['y_pred'] + img_types['glide_synthbuster_1k']['y_pred'])))

        print('AP (Dalle3, Midjourney)', average_precision_score(np.array(img_types['dalle3']['y_true'] + img_types['midjourney']['y_true']), np.array(img_types['dalle3']['y_pred'] + img_types['midjourney']['y_pred'])))

        print('AP (Dalle3, stable-diffusion-1-3_synthbuster_1k)', average_precision_score(np.array(img_types['dalle3']['y_true'] + img_types['stable-diffusion-1-3_synthbuster_1k']['y_true']), np.array(img_types['dalle3']['y_pred'] + img_types['stable-diffusion-1-3_synthbuster_1k']['y_pred'])))
        print('AP (Dalle3, stable-diffusion-1-4_synthbuster_1k)', average_precision_score(np.array(img_types['dalle3']['y_true'] + img_types['stable-diffusion-1-4_synthbuster_1k']['y_true']), np.array(img_types['dalle3']['y_pred'] + img_types['stable-diffusion-1-4_synthbuster_1k']['y_pred'])))
        print('AP (Dalle3, stable-diffusion-2_synthbuster_1k)', average_precision_score(np.array(img_types['dalle3']['y_true'] + img_types['stable-diffusion-2_synthbuster_1k']['y_true']), np.array(img_types['dalle3']['y_pred'] + img_types['stable-diffusion-2_synthbuster_1k']['y_pred'])))
        print('AP (Dalle3, stable-diffusion-xl_synthbuster_1k)', average_precision_score(np.array(img_types['dalle3']['y_true'] + img_types['stable-diffusion-xl_synthbuster_1k']['y_true']), np.array(img_types['dalle3']['y_pred'] + img_types['stable-diffusion-xl_synthbuster_1k']['y_pred'])))

        print('AP (Dalle3, VQDM)', average_precision_score(np.array(img_types['dalle3']['y_true'] + img_types['VQDM']['y_true']), np.array(img_types['dalle3']['y_pred'] + img_types['VQDM']['y_pred'])))

        print('AP (Dalle3, Wukong)', average_precision_score(np.array(img_types['dalle3']['y_true'] + img_types['wukong']['y_true']), np.array(img_types['dalle3']['y_pred'] + img_types['wukong']['y_pred'])))

        print('AP (Dalle3, Firefly)', average_precision_score(np.array(img_types['dalle3']['y_true'] + img_types['firefly']['y_true']), np.array(img_types['dalle3']['y_pred'] + img_types['firefly']['y_pred'])))

        print('AP (Dalle3, Guided)', average_precision_score(np.array(img_types['dalle3']['y_true'] + img_types['guided']['y_true']), np.array(img_types['dalle3']['y_pred'] + img_types['guided']['y_pred'])))

        print('AP (Dalle3, ldm_100_universalfake_1k)', average_precision_score(np.array(img_types['dalle3']['y_true'] + img_types['ldm_100_universalfake_1k']['y_true']), np.array(img_types['dalle3']['y_pred'] + img_types['ldm_100_universalfake_1k']['y_pred'])))
        print('AP (Dalle3, ldm_200_cfg_universalfake_1k)', average_precision_score(np.array(img_types['dalle3']['y_true'] + img_types['ldm_200_cfg_universalfake_1k']['y_true']), np.array(img_types['dalle3']['y_pred'] + img_types['ldm_200_cfg_universalfake_1k']['y_pred'])))
        print('AP (Dalle3, ldm_200_universalfake_1k)', average_precision_score(np.array(img_types['dalle3']['y_true'] + img_types['ldm_200_universalfake_1k']['y_true']), np.array(img_types['dalle3']['y_pred'] + img_types['ldm_200_universalfake_1k']['y_pred'])))

        print('AP (Dalle3, Real)', average_precision_score(np.array(img_types['dalle3']['y_true'] + img_types['real']['y_true']), np.array(img_types['dalle3']['y_pred'] + img_types['real']['y_pred'])))

        # print('------')
        # print('Dalle3 Acc:', accuracy_score(np.array(img_types['dalle3']['y_true']), np.array(img_types['dalle3']['y_pred']) > find_best_threshold(np.array(img_types['dalle3']['y_true']), np.array(img_types['dalle3']['y_pred']))))
        # print('ADM Acc:', accuracy_score(np.array(img_types['ADM']['y_true']), np.array(img_types['ADM']['y_pred']) > find_best_threshold(np.array(img_types['ADM']['y_true']), np.array(img_types['ADM']['y_pred']))))
        # print('BigGAN Acc:', accuracy_score(np.array(img_types['BigGAN']['y_true']), np.array(img_types['BigGAN']['y_pred']) > find_best_threshold(np.array(img_types['BigGAN']['y_true']), np.array(img_types['BigGAN']['y_pred']))))
        # print('Glide Acc:', accuracy_score(np.array(img_types['glide']['y_true']), np.array(img_types['glide']['y_pred']) > find_best_threshold(np.array(img_types['glide']['y_true']), np.array(img_types['glide']['y_pred']))))
        # print('Midjourney Acc:', accuracy_score(np.array(img_types['midjourney']['y_true']), np.array(img_types['midjourney']['y_pred']) > find_best_threshold(np.array(img_types['midjourney']['y_true']), np.array(img_types['midjourney']['y_pred']))))
        # print('Stable Diffusion Acc:', accuracy_score(np.array(img_types['stable']['y_true']), np.array(img_types['stable']['y_pred']) > find_best_threshold(np.array(img_types['stable']['y_true']), np.array(img_types['stable']['y_pred']))))
        # print('VQDM Acc:', accuracy_score(np.array(img_types['VQDM']['y_true']), np.array(img_types['VQDM']['y_pred']) > find_best_threshold(np.array(img_types['VQDM']['y_true']), np.array(img_types['VQDM']['y_pred']))))
        # print('Wukong Acc:', accuracy_score(np.array(img_types['wukong']['y_true']), np.array(img_types['wukong']['y_pred']) > find_best_threshold(np.array(img_types['wukong']['y_true']), np.array(img_types['wukong']['y_pred']))))
        # print('Firefly Acc:', accuracy_score(np.array(img_types['firefly']['y_true']), np.array(img_types['firefly']['y_pred']) > find_best_threshold(np.array(img_types['firefly']['y_true']), np.array(img_types['firefly']['y_pred']))))
        # print('Guided Acc:', accuracy_score(np.array(img_types['guided']['y_true']), np.array(img_types['guided']['y_pred']) > find_best_threshold(np.array(img_types['guided']['y_true']), np.array(img_types['guided']['y_pred']))))
        # print('LDM Acc:', accuracy_score(np.array(img_types['ldm']['y_true']), np.array(img_types['ldm']['y_pred']) > find_best_threshold(np.array(img_types['ldm']['y_true']), np.array(img_types['ldm']['y_pred']))))
        # print('Real Acc:', accuracy_score(np.array(img_types['real']['y_true']), np.array(img_types['real']['y_pred']) > find_best_threshold(np.array(img_types['real']['y_true']), np.array(img_types['real']['y_pred']))))
        # y_pred_v2 = np.array(y_pred)
        # y_true_v2 = np.array(y_true)
        # print('Acc:', accuracy_score(y_true_v2, y_pred_v2 > find_best_threshold(y_true_v2, y_pred_v2)))
        # print('------')
        # print('ap:', average_precision_score(y_true_v2, y_pred_v2))
        # print('acc:', calculate_acc(y_true_v2, y_pred_v2, 0.5))
        # print('-----------')
        #s

        y_true = []
        y_pred = []
        for img, label in loader:
            in_tens = img.cuda()

            y_pred.extend(model(in_tens).sigmoid().flatten().tolist())
            y_true.extend(label.flatten().tolist())

    y_true, y_pred = np.array(y_true), np.array(y_pred)

    # print(y_pred.shape)
    # print(y_true.shape)

    # ================== save this if you want to plot the curves =========== # 
    # torch.save( torch.stack( [torch.tensor(y_true), torch.tensor(y_pred)] ),  'baseline_predication_for_pr_roc_curve.pth' )
    # exit()
    # =================================================================== #
    
    # Get AP 
    ap = average_precision_score(y_true, y_pred)

    # Acc based on 0.5
    r_acc0, f_acc0, acc0 = calculate_acc(y_true, y_pred, 0.5)
    if not find_thres:
        return ap, r_acc0, f_acc0, acc0


    # Acc based on the best thres
    best_thres = find_best_threshold(y_true, y_pred)
    r_acc1, f_acc1, acc1 = calculate_acc(y_true, y_pred, best_thres)

    return ap, r_acc0, f_acc0, acc0, r_acc1, f_acc1, acc1, best_thres

    
    



# = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = # 




def recursively_read(rootdir, must_contain, exts=["png", "jpg", "JPEG", "jpeg", "bmp"]):
    out = [] 
    for r, d, f in os.walk(rootdir):
        for file in f:
            if (file.split('.')[1] in exts)  and  (must_contain in os.path.join(r, file)):
                out.append(os.path.join(r, file))
    return out


def get_list(path, must_contain=''):
    if ".pickle" in path:
        with open(path, 'rb') as f:
            image_list = pickle.load(f)
        image_list = [ item for item in image_list if must_contain in item   ]
    else:
        image_list = recursively_read(path, must_contain)
    return image_list





class DalleOthersDataset(Dataset):
    def __init__(self,  Dalle_path, 
                        others_path, 
                        data_mode, 
                        max_sample,
                        arch,
                        jpeg_quality=None,
                        gaussian_sigma=None):

        assert data_mode in ["wang2020", "ours"]
        self.jpeg_quality = jpeg_quality
        self.gaussian_sigma = gaussian_sigma
        
        # = = = = = = data path = = = = = = = = = # 
        if type(Dalle_path) == str and type(others_path) == str:
            Dalle_list, others_list = self.read_path(Dalle_path, others_path, data_mode, max_sample)
        else:
            Dalle_list = []
            others_list = []
            for Dalle_p, others_p in zip(Dalle_path, others_path):
                Dalle_l, others_l = self.read_path(Dalle_p, others_p, data_mode, max_sample)
                Dalle_list += Dalle_l
                others_list += others_l

        self.total_list = Dalle_list + others_list


        # = = = = = =  label = = = = = = = = = # 

        self.labels_dict = {}
        for i in Dalle_list:
            self.labels_dict[i] = 0
        for i in others_list:
            self.labels_dict[i] = 1

        stat_from = "imagenet" if arch.lower().startswith("imagenet") else "clip"
        self.transform = transforms.Compose([
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize( mean=MEAN[stat_from], std=STD[stat_from] ),
        ])


    def read_path(self, Dalle_path, others_path, data_mode, max_sample):

        if data_mode == 'wang2020':
            Dalle_list = get_list(Dalle_path, must_contain='0_Dalle')
            others_list = get_list(others_path, must_contain='1_others')
        else:
            Dalle_list = get_list(Dalle_path)
            others_list = get_list(others_path)


        if max_sample is not None:
            if (max_sample > len(Dalle_list)) or (max_sample > len(others_list)):
                max_sample = 100
                print("not enough images, max_sample falling to 100")
            random.shuffle(Dalle_list)
            random.shuffle(others_list)
            Dalle_list = Dalle_list[0:max_sample]
            others_list = others_list[0:max_sample]

        assert len(Dalle_list) == len(others_list)  

        return Dalle_list, others_list



    def __len__(self):
        return len(self.total_list)

    def __getitem__(self, idx):
        
        img_path = self.total_list[idx]

        label = self.labels_dict[img_path]
        img = Image.open(img_path).convert("RGB")

        if self.gaussian_sigma is not None:
            img = gaussian_blur(img, self.gaussian_sigma) 
        if self.jpeg_quality is not None:
            img = png2jpg(img, self.jpeg_quality)

        img = self.transform(img)
        return img, label





if __name__ == '__main__':


    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    #parser.add_argument('--Dalle_path', type=str, default=None, help='dir name or a pickle')
    #parser.add_argument('--others_paths', type=str, nargs='+', default=None, help='List of paths to folders containing others images or a pickle')
    #parser.add_argument('--Dalle_sample_size', type=int, default=None, help='Number of Dalle images to sample')
    #parser.add_argument('--others_sample_sizes', type=int, nargs='+', help='List of sample sizes for each others path')
    #parser.add_argument('--seed', type=int, default=None, help='Random seed for reproducibility')
    #parser.add_argument('--experiment_name', type=str, required=True, help='Name of the experiment for naming pickle files')
    parser.add_argument('--data_mode', type=str, default=None, help='wang2020 or ours')
    parser.add_argument('--max_sample', type=int, default=1000, help='only check this number of images for both others/Dalle')

    parser.add_argument('--arch', type=str, default='res50')
    parser.add_argument('--ckpt', type=str, default='./pretrained_weights/fc_weights.pth')

    parser.add_argument('--result_folder', type=str, default='result', help='')
    parser.add_argument('--batch_size', type=int, default=128)

    parser.add_argument('--jpeg_quality', type=int, default=None, help="100, 90, 80, ... 30. Used to test robustness of our model. Not apply if None")
    parser.add_argument('--gaussian_sigma', type=int, default=None, help="0,1,2,3,4.     Used to test robustness of our model. Not apply if None")


    opt = parser.parse_args()

    if len(opt.others_paths) != len(opt.others_sample_sizes):
        raise ValueError("The number of others_paths must match the number of others_sample_sizes")
    
    if os.path.exists(opt.result_folder):
        shutil.rmtree(opt.result_folder)
    os.makedirs(opt.result_folder)

    model = get_model(opt.arch)
    state_dict = torch.load(opt.ckpt, map_location='cpu')
    model.fc.load_state_dict(state_dict)
    print ("Model loaded..")
    model.eval()
    model.cuda()

    if (opt.Dalle_path == None) or (opt.others_path == None) or (opt.data_mode == None):
        dataset_paths = DATASET_PATHS
    else:
        dataset_paths = [ dict(Dalle_path=opt.Dalle_path, others_path=opt.others_path, data_mode=opt.data_mode) ]



    for dataset_path in (dataset_paths):
        set_seed()

        dataset = DalleOthersDataset(  dataset_path['Dalle_path'], 
                                    dataset_path['others_path'], 
                                    dataset_path['data_mode'], 
                                    opt.max_sample, 
                                    opt.arch,
                                    jpeg_quality=opt.jpeg_quality, 
                                    gaussian_sigma=opt.gaussian_sigma,
                                    )

        loader = torch.utils.data.DataLoader(dataset, batch_size=opt.batch_size, shuffle=False, num_workers=4)
        ap, r_acc0, f_acc0, acc0, r_acc1, f_acc1, acc1, best_thres = validate(model, loader, find_thres=True)

        with open( os.path.join(opt.result_folder,'ap.txt'), 'a') as f:
            f.write(dataset_path['key']+': ' + str(round(ap*100, 2))+'\n' )

        with open( os.path.join(opt.result_folder,'acc0.txt'), 'a') as f:
            f.write(dataset_path['key']+': ' + str(round(r_acc0*100, 2))+'  '+str(round(f_acc0*100, 2))+'  '+str(round(acc0*100, 2))+'\n' )

