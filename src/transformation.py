import cv2
import numpy as np

def apply_translation(img: np.ndarray, tx: int = 50, ty: int = 50) -> np.ndarray:
    """Translates the image using circular shift (wrap-around) to maintain Fourier magnitude invariance."""
    # np.roll shifts elements along the specified axes.
    # What falls off the bottom/right reappears at the top/left.
    # axis=(0, 1) means we shift rows (Y) then columns (X).
    shifted_img = np.roll(img, shift=(ty, tx), axis=(0, 1))
    return shifted_img

def apply_rotation(img: np.ndarray, angle: float = 45.0) -> np.ndarray:
    """Rotates the image counter-clockwise around its center."""
    rows, cols = img.shape[:2]
    center = (cols // 2, rows // 2)
    # Creates the 2x3 transformation matrix for rotation
    M = cv2.getRotationMatrix2D(center, angle, scale=1.0)
    return cv2.warpAffine(img, M, (cols, rows))

def apply_scaling(img: np.ndarray, scale: float = 0.5) -> np.ndarray:
    """
    Shrinks the image by the scale factor, then pads the borders with black 
    pixels to maintain the original matrix dimensions.
    """
    rows, cols = img.shape[:2]
    
    # 1. Shrink the image
    resized = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    
    # 2. Calculate padding to center the shrunken image
    new_rows, new_cols = resized.shape[:2]
    pad_top = (rows - new_rows) // 2
    pad_bottom = rows - new_rows - pad_top
    pad_left = (cols - new_cols) // 2
    pad_right = cols - new_cols - pad_left
    
    # 3. Add black borders
    padded_img = cv2.copyMakeBorder(
        resized, pad_top, pad_bottom, pad_left, pad_right, 
        cv2.BORDER_CONSTANT, value=0
    )
    return padded_img