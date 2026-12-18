import cv2
import dlib
import numpy as np
import torch
from imutils import face_utils

predictor_path = "shape_predictor_68_face_landmarks.dat"
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(predictor_path)

def occlude_lips_with_landmark(face_tensor, i):
    """
    face_tensor: torch.Tensor [T, W, H] or [B, T, W, H]
    returns occluded version (same shape)
    """
    if face_tensor.ndim == 4:  # [B, T, W, H]
        B, T, W, H = face_tensor.shape
        occluded = face_tensor.clone()
        for b in range(B):
            for t in range(T):
                img = face_tensor[b, t].cpu().numpy().astype(np.uint8)
                img = np.stack([img]*3, axis=-1)  # convert to RGB
                mask = apply_mouth_mask(img, i)
                occluded[b, t] = torch.from_numpy(mask[:, :, 0])  # just 1 channel
        return occluded
    else:  # [T, W, H]
        T, W, H = face_tensor.shape
        occluded = face_tensor.clone()
        for t in range(T):
            img = face_tensor[t].cpu().numpy().astype(np.uint8)
            img = np.stack([img]*3, axis=-1)
            mask = apply_mouth_mask(img, i)
            occluded[t] = torch.from_numpy(mask[:, :, 0])
        return occluded

def apply_mouth_mask(img, i):
    """
    Apply black rectangle mask on the lips using dlib landmark detection.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    rects = detector(gray, 1)

    if len(rects) == 0:
        return img  # no face found

    shape = predictor(gray, rects[0])
    shape_np = face_utils.shape_to_np(shape)

    # Mouth region: landmarks 48~67
    mouth = shape_np[48:68]

    # polygon mask → rectangle mask
    x, y, w, h = cv2.boundingRect(mouth)

    # Optional: expand the box slightly (padding)
    pad_w, pad_h = 8, 6  # pixels
    x = max(0, x - pad_w)
    y = max(0, y - pad_h)
    w = min(img.shape[1] - x, w + 2 * pad_w)
    h = min(img.shape[0] - y, h + 2 * pad_h)

    masked_img = img.copy()
    cv2.rectangle(masked_img, (x, y), (x + w, y + h), (0, 0, 0), -1)

    # cv2.imwrite(f"columbia_lip_mask{i}.png", cv2.cvtColor(masked_img, cv2.COLOR_RGB2BGR))

    return masked_img
 