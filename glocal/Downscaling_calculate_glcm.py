# coding: utf-8
# The code is written by Linghui

import Downsacling_get_glcm
import time
import numpy as np



def calculate_glcm(img):


    start = time.time()

    print('---------------0. Parameter Setting-----------------')
    nbit = 64  # gray levels
    mi, ma = 0, 255  # max gray and min gray
    slide_window = 7  # sliding window
    # step = [2, 4, 8, 16] # step
    # angle = [0, np.pi/4, np.pi/2, np.pi*3/4] # angle or direction
    step = [2]
    angle = [45]
    print('-------------------1. Load Data---------------------')
    # img = np.array(Image.open(path))  # If the image has multi-bands, it needs to be converted to grayscale image
    # img = color.rgb2gray(img)

    img = np.uint8(255.0 * (img - np.min(img)) / (np.max(img) - np.min(img)))  # normalization
    h, w = img.shape
    print('------------------2. Calcu GLCM---------------------')
    glcm = Downsacling_get_glcm.calcu_glcm(img, mi, ma, nbit, slide_window, step, angle)
    print('-----------------3. Calcu Feature-------------------')
    # 64 64 1 1 512 512
    # 64 64 size of GLCM
    # 1 1 (3 3 three steps and three angles )step angle   setp is a list [2 4 8], and you can calculate step are 2 4 8 at a time, so here 3by3
    for i in range(glcm.shape[2]):
        for j in range(glcm.shape[3]):
            glcm_cut = np.zeros((nbit, nbit, h, w), dtype=np.float32)
            glcm_cut = glcm[:, :, i, j, :, :]
            mean = Downsacling_get_glcm.calcu_glcm_mean(glcm_cut, nbit)
            variance = Downsacling_get_glcm.calcu_glcm_variance(glcm_cut, nbit)
            homogeneity = Downsacling_get_glcm.calcu_glcm_homogeneity(glcm_cut, nbit)
            contrast = Downsacling_get_glcm.calcu_glcm_contrast(glcm_cut, nbit)
            dissimilarity = Downsacling_get_glcm.calcu_glcm_dissimilarity(glcm_cut, nbit)
            entropy = Downsacling_get_glcm.calcu_glcm_entropy(glcm_cut, nbit)
            energy = Downsacling_get_glcm.calcu_glcm_energy(glcm_cut, nbit)
            correlation = Downsacling_get_glcm.calcu_glcm_correlation(glcm_cut, nbit)
            Auto_correlation = Downsacling_get_glcm.calcu_glcm_Auto_correlation(glcm_cut, nbit)

    return glcm,mean,variance,homogeneity,contrast,dissimilarity,entropy,energy,correlation,Auto_correlation