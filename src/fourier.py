import numpy as np
import cv2
from typing import Optional

from utils import plot_histogram

def compute_fourier_transform(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Computes the 2D Fourier Transform of an image, centers it, and 
    calculates the logarithmic magnitude spectrum.
    """
    # Normalize the spatial image to [0, 1] BEFORE the FFT
    img_float = image.astype(np.float64) / 255.0

    # Compute FFT and shift the zero-frequency component to the center
    F = np.fft.fft2(img_float)
    F_shifted = np.fft.fftshift(F)
    
    # Calculate magnitude
    magnitude = np.abs(F_shifted)
    
    # Apply logarithmic compression
    log_magnitude = np.log(1 + magnitude)
    
    # Normalize to 0-255 for the output image
    log_magnitude_normalized = cv2.normalize(
        log_magnitude, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U
    )
    
    colored_spectrum = cv2.applyColorMap(log_magnitude_normalized, cv2.COLORMAP_INFERNO)
    
    return F_shifted, colored_spectrum


def compute_angular_histogram(
    F_shifted: np.ndarray,
    num_bins: int = 36,
    radius_threshold: int = 30,
    output_path: Optional[str] = None,
    show: bool = False,
) -> np.ndarray:
    """Calcula o histograma angular de energia e opcionalmente salva a figura."""
    rows, cols = F_shifted.shape
    center_u, center_v = rows // 2, cols // 2
    
    # Create a grid of Cartesian coordinates relative to the center
    # V acts as the X-axis (columns), U acts as the Y-axis (rows)
    U, V = np.indices((rows, cols))
    u_rel = U - center_u
    v_rel = V - center_v
    
    # Convert Cartesian to Polar coordinates
    # np.arctan2 returns values in the range [-pi, pi]
    angles = np.arctan2(u_rel, v_rel)
    radius = np.sqrt(u_rel**2 + v_rel**2)
    
    # Create a mask to filter out the low-frequency center
    # We only keep pixels outside the threshold radius
    mask = radius >= radius_threshold
    
    # Apply the mask to our angles and the raw mathematical magnitude
    valid_angles = angles[mask]
    valid_magnitudes = np.abs(F_shifted)[mask]
    
    # Compute the weighted histogram
    # We divide [-pi, pi] into `num_bins`.
    # 'weights' ensures we sum the energy, not just count pixels.
    histogram, bin_edges = np.histogram(
        valid_angles, 
        bins=num_bins, 
        range=(-np.pi, np.pi), 
        weights=valid_magnitudes
    )
    if output_path:
        plot_histogram(histogram, output_path=output_path, show=show)

    return histogram