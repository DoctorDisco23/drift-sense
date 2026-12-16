import numpy as np
import cv2
from typing import Tuple, Optional

class DegradationPipeline:
    """
    Deterministic, physics-grounded image degradation suite for semiconductor metrology.
    Models SEM detector noise, optical defocus, stage-settling motion blur, non-linear 
    illumination, and lossy transfer.
    """
    
    @staticmethod
    def poisson_shot_noise(image: np.ndarray, dose_parameter: float = 100.0) -> np.ndarray:
        """
        Models SEM electron counting statistics.
        
        Physics: In SEM, secondary electron emission follows a Poisson process.
        By scaling the normalized image by `dose_parameter` (lambda), we simulate 
        the beam dose. Lower dose = fewer electrons = higher relative shot noise.
        """
        img_float = image.astype(np.float32) / 255.0
        # Ensure lambda is strictly positive for Poisson
        lam = np.maximum(img_float * dose_parameter, 1e-6)
        noisy = np.random.poisson(lam) / dose_parameter
        return np.clip(noisy * 255.0, 0, 255).astype(np.uint8)

    @staticmethod
    def defocus_blur(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
        """
        Models z-axis stage drift or optical defocus using an isotropic Gaussian kernel.
        """
        if kernel_size % 2 == 0:
            kernel_size += 1
        # Standard OpenCV sigma calculation for Gaussian blur
        sigma = 0.3 * ((kernel_size - 1) * 0.5 - 1) + 0.8
        return cv2.GaussianBlur(image, (kernel_size, kernel_size), sigma)

    @staticmethod
    def motion_blur(image: np.ndarray, kernel_size: int = 5, angle: float = 0.0) -> np.ndarray:
        """
        Models x-y stage settling times or linear drift during exposure.
        """
        if kernel_size < 1:
            return image
        k = np.zeros((kernel_size, kernel_size), dtype=np.float32)
        k[kernel_size // 2, :] = np.ones(kernel_size)
        k = k / kernel_size
        # Rotate the linear kernel to simulate directional drift
        M = cv2.getRotationMatrix2D((kernel_size / 2, kernel_size / 2), -angle, 1)
        k = cv2.warpAffine(k, M, (kernel_size, kernel_size))
        return cv2.filter2D(image, -1, k)

    @staticmethod
    def gamma(image: np.ndarray, gamma: float = 1.0) -> np.ndarray:
        """
        Non-linear illumination/gamma distortion.

        gamma < 1 brightens the image.
        gamma > 1 darkens the image.
        """
        if gamma == 1.0:
            return image

        arr = image.astype(np.float32) / 255.0
        arr = np.clip(arr, 0.0, 1.0) ** float(gamma)
        return np.clip(arr * 255.0, 0, 255).astype(np.uint8)

    @staticmethod
    def jpeg_artifacts(image: np.ndarray, quality: int = 50) -> np.ndarray:
        """
        Models lossy fab-tool image transfers or compressed archival formats.
        """
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
        _, enc = cv2.imencode('.jpg', image, encode_param)
        return cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)

    @staticmethod
    def apply_sweep(
        image: np.ndarray,
        dose: float = 0.0,
        defocus_k: int = 0,
        motion_k: int = 0,
        motion_angle: float = 0.0,
        gamma: float = 1.0,
        jpeg_q: int = 100
    ) -> np.ndarray:
        """
        Chains degradations in a physically realistic order:

        1. Electron/photon generation noise
        2. Optical/stage blur
        3. Non-linear illumination/gamma response
        4. Digitization/compression
        """
        out = image.copy()

        if dose > 0:
            out = DegradationPipeline.poisson_shot_noise(out, dose)

        if defocus_k > 0:
            out = DegradationPipeline.defocus_blur(out, defocus_k)

        if motion_k > 0:
            out = DegradationPipeline.motion_blur(out, motion_k, motion_angle)

        if gamma != 1.0:
            out = DegradationPipeline.gamma(out, gamma)

        if jpeg_q < 100:
            out = DegradationPipeline.jpeg_artifacts(out, jpeg_q)

        return out