
import base64
from typing import List
import cv2
import numpy as np
import zlib
import selectors
import sys
import uuid
from config import X_ROTATION_THRESHOLD,Y_ROTATION_THRESHOLD
import logging
from logging.handlers import TimedRotatingFileHandler
import os
import math


         
def get_max_area_bbox_index(bboxes):
    """
    Finds the index of the bbox with the maximum area.

    :param bboxes: List of bounding boxes, where each bbox is represented as (x_min, y_min, x_max, y_max)
    :return: Index of the bbox with the maximum area
    """
    if not bboxes or len(bboxes) == 0:
        return None  # Return None if the list is empty

    areas = [(x_max - x_min) * (y_max - y_min) for x_min, y_min, x_max, y_max in bboxes]
    return areas.index(max(areas))           

def normalize_bbox(bbox,image):
    h, w = image.shape[:2]
    x1 = min(max(0,(bbox[0] / w)),1)
    y1 = min(max(0,(bbox[1] / h)),1)
    x2 = min(max(0,(bbox[2] / w)),1)
    y2 = min(max(0,(bbox[3] / h)),1)
    return [x1, y1, x2, y2]

def get_average(values_list):
    avg = sum(values_list) / len(values_list)
    return round(avg,4)

def get_bbox_area(bbox: List[float]) -> float:
    """
    calculate the area of a bbox
    """
    return (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])

def get_bbox_overlap_area(bbox1: List[float], bbox2: List[float]) -> float:
    """
    calculate the area of the overlap of two bboxes
    """
    x1, y1, x2, y2 = bbox1
    x3, y3, x4, y4 = bbox2
    x_overlap = max(0, min(x2, x4) - max(x1, x3))
    y_overlap = max(0, min(y2, y4) - max(y1, y3))
    return x_overlap * y_overlap

def calculate_iou(bbox,temp_bbox):
    """
    calculate the iou of two bboxes
    """
    area1=get_bbox_area(bbox)
    area2=get_bbox_area(temp_bbox)
    overlap_area=get_bbox_overlap_area(bbox,temp_bbox)
    iou=overlap_area/(area1+area2-overlap_area)
    return iou

def convert_to_base64(image): 
    success, img_encode = cv2.imencode('.jpg', image)
    # Encode bytes to Base64
    encoded_string = base64.b64encode(img_encode)
    return encoded_string.decode('utf-8')


def base64_to_image(base64_string):
    #base64 to image
    comma_index = base64_string.find(',')
    
    # Remove the prefix if the comma is found
    if comma_index != -1:
        base64_string = base64_string[comma_index + 1:]
    
    image=base64.b64decode(base64_string)
    image=np.frombuffer(image,np.uint8)
    image=cv2.imdecode(image,cv2.IMREAD_COLOR)
    
    return image

def face_to_image_ratio_verification(image_frame, face_bbox):
    img_height, img_width, _ = image_frame.shape
    face_width = int(face_bbox[2]) - int(face_bbox[0])
    face_height = int(face_bbox[3]) - int(face_bbox[1])
    face_width_ratio = face_width / img_width
    face_height_ratio = face_height / img_height
    if face_width_ratio < 0.05 or face_height_ratio < 0.1:
        return False
    else:
        return True
            
def check_blur_face(image_frame,det, threshold = 100):
    try:
        detection = det
        
        face_roi = image_frame[int(detection[1]):int(detection[3]), int(detection[0]):  int(detection[2])]
        
        gausBlur = cv2.GaussianBlur(face_roi, (7,7),0)
        face_blur = cv2.Laplacian(gausBlur, cv2.CV_64F).var()
        
        if face_blur > threshold:
            return False
        else:
            return True
    
    except:
        return False

def check_angle_rotation(kps):
    left_eye_x, left_eye_y = int(kps[0][0]), int(kps[0][1])
    right_eye_x, right_eye_y = int(kps[1][0]), int(kps[1][1])
    nose_x, nose_y = int(kps[2][0]), int(kps[2][1])
    mouth_left_x, mouth_left_y = int(kps[3][0]), int(kps[3][1])
    mouth_right_x, mouth_right_y = int(kps[4][0]), int(kps[4][1])
    
    # Calculate the x, y, and z rotations of the face
    d_y = right_eye_y - left_eye_y
    d_x = right_eye_x - left_eye_x
    yaw = math.atan2(d_y, d_x) * 180 / math.pi
    
    d_z = math.sqrt((d_x ** 2) + (d_y ** 2))
    d_y = nose_y - ((mouth_left_y + mouth_right_y) / 2)
    pitch = -math.atan2(d_y, d_z) * 180 / math.pi
    
    d_x = (nose_x - ((mouth_left_x + mouth_right_x) / 2)) * 1.5
    d_y = nose_y - ((mouth_left_y + mouth_right_y) / 2)
    roll = math.atan2(d_y, d_x) * 180 / math.pi
    
    # Check the face rotation
    if abs(yaw) < 15 and abs(pitch) < 40 and abs(roll) > 55:   
        return True
    else : 
        return False


def encode_to_base64_and_compress(image):
    # Convert NumPy array to bytes
    success, img_encode = cv2.imencode('.jpg', image)
    encoded_data = base64.b64encode(img_encode)
    compressed_data = zlib.compress(encoded_data)
    return compressed_data

def get_input(prompt, timeout=10):
    print(prompt)
    selector = selectors.DefaultSelector()
    selector.register(sys.stdin, selectors.EVENT_READ)
    events = selector.select(timeout)
    if events:
        return sys.stdin.readline().strip()
    else:
        return None
    
def reduce_blur(frame):

    gamma = 1.3
    invGamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** invGamma) * 255
                        for i in np.arange(0, 256)]).astype("uint8")

    frame = cv2.LUT(frame, table)   
    # print(frame.shape)
    return frame


def get_intersection_percentage(bb1, bb2):
    if len(bb2) == 2:
        bb2 = [bb2[0][0], bb2[0][1], bb2[1][0], bb2[1][1]]

    y_top = max(bb1[1], bb2[1])
    y_bottom = min(bb1[3], bb2[3])

    if y_bottom < y_top:
        return 0.0

    overlap_height = y_bottom - y_top + 1
    bb1_height = bb1[3] - bb1[1] + 1
    bb2_height = bb2[3] - bb2[1] + 1

    smaller_bbox_height = min(bb1_height, bb2_height)
    overlap_percentage = overlap_height / float(smaller_bbox_height)

    return round(overlap_percentage, 2)
    
def get_intersection_percentage_(bb1, bb2):
    if len(bb2) == 2:
        bb2 = [bb2[0][0],bb2[0][1],bb2[1][0],bb2[1][1]]
    # print(bb1,bb2)
    x_left = max(bb1[0], bb2[0])
    y_top = max(bb1[1], bb2[1])
    x_right = min(bb1[2], bb2[2])
    y_bottom = min(bb1[3], bb2[3])

    if x_right < x_left or y_bottom < y_top:
        return 0.0

    intersection_area = (x_right - x_left + 1) * (y_bottom - y_top + 1)
    bb1_area = (bb1[2] - bb1[0] + 1) * (bb1[3] - bb1[1] + 1)
    bb2_area = (bb2[2] - bb2[0] + 1) * (bb2[3] - bb2[1] + 1)
    
    smaller_bbox_area = min(bb1_area, bb2_area)
    intersection_percentage = intersection_area / float(smaller_bbox_area)

    return round(intersection_percentage,2)




def get_rotation(points,x_threshold=X_ROTATION_THRESHOLD,y_threshold=Y_ROTATION_THRESHOLD):
    """
    Parameters
    ----------
    points : float32, Size = (5,2)
        coordinates of landmarks for the selected faces.
    Returns
    -------
    float32, float32, float32
    """
    # print("points",points)
    LMx = points[:,0]#points[0:5]# horizontal coordinates of landmarks
    LMy = points[:,1]#[5:10]# vertical coordinates of landmarks
    
    dPx_eyes = max((LMx[1] - LMx[0]), 1)
    dPy_eyes = (LMy[1] - LMy[0])
    angle = np.arctan(dPy_eyes / dPx_eyes) # angle for rotation based on slope
    
    alpha = np.cos(angle)
    beta = np.sin(angle)
    
    # rotated landmarks
    LMxr = (alpha * LMx + beta * LMy + (1 - alpha) * LMx[2] / 2 - beta * LMy[2] / 2) 
    LMyr = (-beta * LMx + alpha * LMy + beta * LMx[2] / 2 + (1 - alpha) * LMy[2] / 2)
    
    # average distance between eyes and mouth
    dXtot = (LMxr[1] - LMxr[0] + LMxr[4] - LMxr[3]) / 2
    dYtot = (LMyr[3] - LMyr[0] + LMyr[4] - LMyr[1]) / 2
    
    # average distance between nose and eyes
    dXnose = (LMxr[1] - LMxr[2] + LMxr[4] - LMxr[2]) / 2
    dYnose = (LMyr[3] - LMyr[2] + LMyr[4] - LMyr[2]) / 2
    
    # relative rotation 0 degree is frontal 90 degree i                                 s profile
    Xfrontal = (-90+90 / 0.5 * dXnose / dXtot) if dXtot != 0 else 0
    Yfrontal = (-90+90 / 0.5 * dYnose / dYtot) if dYtot != 0 else 0
    rotation = {"Z":round(angle * 180 / np.pi,2),"X": round(Xfrontal,2),"Y": round(Yfrontal,2)}
    is_approved = True if (abs(rotation["X"])<70 and abs(rotation["Y"])<70) else False
    is_add = True if (abs(rotation["X"])<x_threshold and abs(rotation["Y"])<y_threshold) else False
    return (is_approved,is_add,rotation)

def is_inside(bbox1,bbox2):
    '''
        Checks if bbox1 is inside bbox2

        Args:
            bbox1: (x1,y1,x2,y2)
            bbox2: (x1,y1,x2,y2)
        Returns:
            bool: True if bbox1 is inside bbox2 else False

    '''
    bbox1_x1,bbox1_y1,bbox1_x2,bbox1_y2 = bbox1
    bbox2_x1,bbox2_y1,bbox2_x2,bbox2_y2 = bbox2

    if bbox1_x1 >= bbox2_x1 and bbox1_y1 >= bbox2_y1 and bbox1_x2 <= bbox2_x2 and bbox1_y2 <= bbox2_y2:
        return True
    return False

def is_in_top_half(bbox1,bbox2):
    '''
        Checks if bbox1 is in top half of bbox2

        Args:
            bbox1: (x1,y1,x2,y2)
            bbox2: (x1,y1,x2,y2)
        Returns:
            bool: True if bbox1 is in top half of bbox2 else False

        Example:
            If bbox1 is above the center of bbox2 then it is in top half
    '''
    bbox1_x1,bbox1_y1,bbox1_x2,bbox1_y2 = bbox1
    bbox2_x1,bbox2_y1,bbox2_x2,bbox2_y2 = bbox2

    bbox2_y_center = (bbox2_y1 + bbox2_y2) // 2

    if bbox1_y2 < bbox2_y_center:
        return True     


def distance_from_center_x(bbox1,bbox2):   
    '''
        Calculates distance between centers of bbox1 and bbox2

        Args:
            bbox1: (x1,y1,x2,y2)
            bbox2: (x1,y1,x2,y2)
        Returns:
            int: distance between centers of bbox1 and bbox2
    '''
    bbox1_x1,bbox1_y1,bbox1_x2,bbox1_y2 = bbox1
    bbox2_x1,bbox2_y1,bbox2_x2,bbox2_y2 = bbox2

    bbox1_x_center = (bbox1_x1 + bbox1_x2) // 2
    bbox2_x_center = (bbox2_x1 + bbox2_x2) // 2

    return abs(bbox1_x_center - bbox2_x_center)


def distance_from_top(bbox1,bbox2):
    '''
        Calculates absolute distance between top of bbox1 and bbox2

        Args:
            bbox1: (x1,y1,x2,y2)
            bbox2: (x1,y1,x2,y2)
        Returns:
            int: distance between top of bbox1 and bbox2
    '''
    bbox1_x1,bbox1_y1,bbox1_x2,bbox1_y2 = bbox1
    bbox2_x1,bbox2_y1,bbox2_x2,bbox2_y2 = bbox2

    return abs(bbox1_y1 - bbox2_y1)

def get_sharpness_score_old(image):
    '''
    Returns the sharpness score of the image, higher the score, sharper the image

    Parameters
    ----------
    img_path : np.array
        
    Returns
    -------
    float


    '''
    sharpness_score = cv2.Laplacian(image, cv2.CV_64F).var()
    return round(sharpness_score,2)

def get_sharpness_score(image):
    """
    Calculate the sharpness of an image using the Laplacian method.
    
    Parameters:
        image (numpy.ndarray): The input image in BGR format.
    
    Returns:
        float: The sharpness measure of the image.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    sharpness_score = laplacian.var()
    return sharpness_score


def get_face_size( image):
    '''
    
    Returns the size of the face in the image

    Parameters
    ----------
    img_path : np.array
        
    Returns
    -------
    int

    '''
    return image.shape[0] * image.shape[1]

def get_contrast_score( image):
    '''
    Returns the contrast score of the image

    Parameters
    ----------
    img_path : np.array
        
    Returns
    -------
    float
    '''
    
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    contrast_score = gray.std()
    return round(contrast_score,5)

def get_exposure_score(image):
    '''
    Returns the exposure score of the image

    Parameters
    ----------
    img_path : np.array

    Returns
    -------
    float
    '''
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    lighting_variance = np.mean(gray)
    return round(lighting_variance,5)

def get_canny_score(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray,50,150)

    # applying a dilation to remove the noise
    kernel = np.ones((3,3),np.uint8)
    edges = cv2.dilate(edges,kernel,iterations = 1)

    # applying a erosion to remove the noise
    kernel = np.ones((3,3),np.uint8)
    edges = cv2.erode(edges,kernel,iterations = 1)
    
    count_white = np.sum(edges == 255)
    return count_white,edges

def get_face_avg_deviation(rotation):

    x_rotation = rotation[2]["X"]
    y_rotation = rotation[2]["Y"]
    z_rotation = rotation[2]["Z"]

    x_deviation = abs(0-x_rotation)
    y_deviation = abs(0-y_rotation)
    z_deviation = abs(0-z_rotation)

    average_deviation = (x_deviation + y_deviation + z_deviation)/3
    return average_deviation


def get_width_ratio(bbox1,bbox2):
    '''
        Calculates width ratio of bbox2 with respect to bbox1

        Args:
            bbox1: (x1,y1,x2,y2)
            bbox2: (x1,y1,x2,y2)
        Returns:
            float: width ratio of bbox2 with respect to bbox1
    '''
    bbox1_x1,bbox1_y1,bbox1_x2,bbox1_y2 = bbox1
    bbox2_x1,bbox2_y1,bbox2_x2,bbox2_y2 = bbox2

    bbox1_width = bbox1_x2 - bbox1_x1
    bbox2_width = bbox2_x2 - bbox2_x1

    return bbox1_width / bbox2_width

def get_area_ratio(bbox1,bbox2):
    '''
        Calculates area ratio of bbox2 with respect to bbox1

        Args:
            bbox1: (x1,y1,x2,y2)
            bbox2: (x1,y1,x2,y2)
        Returns:
            float: area ratio of bbox2 with respect to bbox1

    '''

    bbox1_x1,bbox1_y1,bbox1_x2,bbox1_y2 = bbox1
    bbox2_x1,bbox2_y1,bbox2_x2,bbox2_y2 = bbox2

    bbox1_width = bbox1_x2 - bbox1_x1
    bbox1_height = bbox1_y2 - bbox1_y1
    bbox1_area = bbox1_width * bbox1_height

    bbox2_width = bbox2_x2 - bbox2_x1
    bbox2_height = bbox2_y2 - bbox2_y1
    bbox2_area = bbox2_width * bbox2_height

    return bbox2_area / bbox1_area

def get_rotation_score(points):
    """
    Parameters
    ----------
    points : float32, Size = (5,2)
        coordinates of landmarks for the selected faces.
    Returns
    -------
    float32, float32, float32
    """

    LMx = points[:, 0]  # horizontal coordinates of landmarks
    LMy = points[:, 1]  # vertical coordinates of landmarks

    dPx_eyes = max((LMx[1] - LMx[0]), 1)
    dPy_eyes = (LMy[1] - LMy[0])
    angle = np.arctan(dPy_eyes / dPx_eyes)  # angle for rotation based on slope

    alpha = np.cos(angle)
    beta = np.sin(angle)

    # rotated landmarks
    LMxr = (alpha * LMx + beta * LMy + (1 - alpha) * LMx[2] / 2 - beta * LMy[2] / 2)
    LMyr = (-beta * LMx + alpha * LMy + beta * LMx[2] / 2 + (1 - alpha) * LMy[2] / 2)

    # average distance between eyes and mouth
    dXtot = (LMxr[1] - LMxr[0] + LMxr[4] - LMxr[3]) / 2
    dYtot = (LMyr[3] - LMyr[0] + LMyr[4] - LMyr[1]) / 2

    # average distance between nose and eyes
    dXnose = (LMxr[1] - LMxr[2] + LMxr[4] - LMxr[2]) / 2
    dYnose = (LMyr[3] - LMyr[2] + LMyr[4] - LMyr[2]) / 2

    # relative rotation 0 degree is frontal, 90 degree is profile
    Xfrontal = (-90 + 90 / 0.5 * dXnose / dXtot) if dXtot != 0 else 0
    Yfrontal = (-90 + 90 / 0.5 * dYnose / dYtot) if dYtot != 0 else 0
    Zfrontal = angle * 180 / np.pi

    # Calculate the overall rotation score as the sum of absolute X and Y frontal scores
    rotation_score = (abs(Xfrontal) + abs(Yfrontal) + abs(Zfrontal)) / 3

    return round(rotation_score,2)

def normalized_score(df, col):
    df[col+'_norm'] = (df[col] - df[col].min()) / (df[col].max() - df[col].min())+0.00001           #adding a small error such that the denominator is not zero
    return df


def check_point_within_roi(point,roi):
    """
    Check if a point is within a region of interest

    Parameters:
    point (tuple): Point to be checked.
    roi (list): Region of interest.

    Returns:
    bool: True if point is within the region of interest, else False.
    """
    x, y = point
    x1, y1, x2, y2 = roi
    if x1 <= x <= x2 and y1 <= y <= y2:
        return True
    return False


def delete_files(files_list):
    for file in files_list:
        if os.path.exists(file):
            os.remove(file)


def iou(bbox1, bbox2):
    x1, y1, x2, y2 = bbox1[:4]
    x3, y3, x4, y4 = bbox2[:4]
    intersection = max(0, min(x2, x4) - max(x1, x3)) * max(0, min(y2, y4) - max(y1, y3))
    union = (x2 - x1) * (y2 - y1) + (x4 - x3) * (y4 - y3) - intersection
    return intersection / union




