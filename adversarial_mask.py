import numpy as np
import cv2
import time

def apply_adversarial_mask(face_region, threat=False):
    h, w, _ = face_region.shape

    overlay = np.zeros_like(face_region)

    t = int(time.time() * 100) % 255

    if threat:
        strength = 120
        spacing = 6
    else:
        strength = 40
        spacing = 20

    # Random noise
    noise = np.random.randint(0, strength, (h, w, 3), dtype="uint8")

    # Cyberpunk wave pattern
    for i in range(h):
        for j in range(w):
            val = int((np.sin(i * 0.1 + t * 0.05) +
                       np.cos(j * 0.1 + t * 0.05)) * 40)

            overlay[i, j] = [
                val % 255,
                (val * 2) % 255,
                (val * 3) % 255
            ]

    combined = cv2.addWeighted(face_region, 0.6, noise, 0.4, 0)
    combined = cv2.addWeighted(combined, 0.8, overlay, 0.2, 0)

    # Grid overlay
    for i in range(0, h, spacing):
        cv2.line(combined, (0, i), (w, i), (0, 255, 255), 1)

    for j in range(0, w, spacing):
        cv2.line(combined, (j, 0), (j, h), (255, 0, 255), 1)

    return combined