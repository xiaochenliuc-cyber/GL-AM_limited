import cv2
import numpy as np


def calculate_mscn_coefficients(image):
    if len(image.shape) == 3:
        # Convert the image to grayscale
        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        gray_image = np.float32(gray_image)

        # Calculate mean
        local_mean = cv2.boxFilter(gray_image, -1, (7, 7))

        # Calculate mean subtracted image
        mean_subtracted_image = gray_image - local_mean

        # Calculate local standard deviation
        local_variance = cv2.boxFilter(mean_subtracted_image ** 2, -1, (7, 7))
        local_std_deviation = np.sqrt(np.maximum(local_variance, 0.1))

        # Normalize the image
        mscn_coefficients = mean_subtracted_image / local_std_deviation

        return mscn_coefficients
    else:
        gray_image = image
        # Convert to float32 for precision
        gray_image = np.float32(gray_image)

        # Calculate mean
        local_mean = cv2.boxFilter(gray_image, -1, (7, 7))

        # Calculate mean subtracted image
        mean_subtracted_image = gray_image - local_mean

        # Calculate local standard deviation
        local_variance = cv2.boxFilter(mean_subtracted_image ** 2, -1, (7, 7))
        local_std_deviation = np.sqrt(np.maximum(local_variance, 0.1))

        # Normalize the image
        mscn_coefficients = mean_subtracted_image / local_std_deviation

        return mscn_coefficients


