import cv2
import numpy as np
from mscn_coef import calculate_mscn_coefficients
from Downscaling_calculate_glcm import calculate_glcm

def glcm_mscn(img_hr,img_lr,output):
    '''   ===============      MSCN  and  GLCM  '''

    '''hr'''
    gray_target_hr = cv2.cvtColor(np.array(img_hr), cv2.COLOR_BGR2GRAY)
    mscn_coef_out_hr = calculate_mscn_coefficients(gray_target_hr)

    glcm, mean, variance, homogeneity, contrast, dissimilarity, entropy, energy, correlation, Auto_correlation = \
        calculate_glcm(gray_target_hr)

    '''lr'''
    gray_target_lr = cv2.cvtColor(np.array(img_lr), cv2.COLOR_BGR2GRAY)
    mscn_coef_out_lr = calculate_mscn_coefficients(gray_target_lr)

    glcm, mean, variance, homogeneity, contrast, dissimilarity, entropy, energy, correlation, Auto_correlation = \
        calculate_glcm(gray_target_lr)

    '''output'''
    gray_output = cv2.cvtColor(np.array(output), cv2.COLOR_BGR2GRAY)
    mscn_coef_output = calculate_mscn_coefficients(gray_output)

    glcm, mean, variance, homogeneity, contrast, dissimilarity, entropy, energy, correlation, Auto_correlation = \
        calculate_glcm(mscn_coef_output)

    return mscn_coef_out_hr,mscn_coef_out_lr,mscn_coef_output