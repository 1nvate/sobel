import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter, convolve


def get_canny_full_process(image):
    steps = []
    titles = []

    steps.append(image)
    titles.append("1. Оригинал")

    s1, s2 = 1.0, 3.0
    g1 = gaussian_filter(image, sigma=s1)
    g2 = gaussian_filter(image, sigma=s2)
    steps.extend([g1, g2])
    titles.extend([f"2. Гаусс (σ={s1})", f"3. Гаусс (σ={s2})"])

    sx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    sy = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])

    img_for_canny = g1
    gx = convolve(img_for_canny, sx)
    gy = convolve(img_for_canny, sy)
    magnitude = np.hypot(gx, gy)
    direction = np.arctan2(gy, gx) * 180 / np.pi
    direction[direction < 0] += 180

    steps.extend([gx, gy, magnitude])
    titles.extend(["4. Собель X (Gx)", "5. Собель Y (Gy)", "6. Мощность (G)"])

    h, w = magnitude.shape
    nms = np.zeros((h, w))
    for i in range(1, h - 1):
        for j in range(1, w - 1):
            angle = direction[i, j]
            if (0 <= angle < 22.5) or (157.5 <= angle <= 180):
                q, r = magnitude[i, j + 1], magnitude[i, j - 1]
            elif (22.5 <= angle < 67.5):
                q, r = magnitude[i + 1, j - 1], magnitude[i - 1, j + 1]
            elif (67.5 <= angle < 112.5):
                q, r = magnitude[i + 1, j], magnitude[i - 1, j]
            else:
                q, r = magnitude[i - 1, j - 1], magnitude[i + 1, j + 1]

            if magnitude[i, j] >= q and magnitude[i, j] >= r:
                nms[i, j] = magnitude[i, j]

    steps.append(nms)
    titles.append("7. После NMS")

    high_t = nms.max() * 0.2
    low_t = high_t * 0.4

    thresh_rgb = np.zeros((h, w, 3))
    strong_mask = nms >= high_t
    weak_mask = (nms >= low_t) & (nms < high_t)

    thresh_rgb[strong_mask] = [0, 1, 0]
    thresh_rgb[weak_mask] = [1, 1, 0]
    # Фон остается черным [0, 0, 0]

    steps.append(thresh_rgb)
    titles.append("8. Пороги (Зел/Желт)")

    final = np.zeros((h, w))
    final[strong_mask] = 1
    for i in range(1, h - 1):
        for j in range(1, w - 1):
            if weak_mask[i, j]:
                if (final[i - 1:i + 2, j - 1:j + 2] == 1).any():
                    final[i, j] = 1
                else:
                    final[i, j] = 0

    steps.append(final)
    titles.append("9. Финал (Canny)")

    return steps, titles


img = np.zeros((200, 200))
img[40:140, 40:100] = 1.0
img[90:160, 80:160] = 0.6

all_images, all_titles = get_canny_full_process(img)

fig, axes = plt.subplots(3, 3, figsize=(15, 14))
axes = axes.flatten()

for i in range(len(all_images)):
    ax = axes[i]
    curr_img = all_images[i]

    if i == 7:
        ax.imshow(curr_img)
    elif i in [3, 4, 5]:
        im = ax.imshow(curr_img, cmap='viridis')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    elif i == 6:
        im = ax.imshow(curr_img, cmap='magma')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    else:
        ax.imshow(curr_img, cmap='gray')

    ax.set_title(all_titles[i], fontsize=12, pad=10)
    ax.axis('off')

plt.tight_layout()
plt.show()
