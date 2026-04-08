import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter, convolve
from mpl_toolkits.axes_grid1 import make_axes_locatable


def get_canny_steps(image, sigma=1.4, low_ratio=0.05, high_ratio=0.15):
    steps = {}
    steps['1. Оригинал'] = image

    img_blurred = gaussian_filter(image, sigma=sigma)
    steps['2. Гаусс (Blur)'] = img_blurred

    sx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    sy = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])
    gx = convolve(img_blurred, sx)
    gy = convolve(img_blurred, sy)
    steps['3. Sobel X'] = gx
    steps['4. Sobel Y'] = gy

    magnitude = np.hypot(gx, gy)
    direction = np.arctan2(gy, gx) * 180 / np.pi
    direction[direction < 0] += 180
    steps['5. Мощность (G)'] = magnitude
    steps['6. Направление (Deg)'] = direction

    h, w = magnitude.shape
    nms = np.zeros((h, w))
    for i in range(1, h - 1):
        for j in range(1, w - 1):
            q, r = 255, 255
            angle = direction[i, j]
            if (0 <= angle < 22.5) or (157.5 <= angle <= 180):
                q, r = magnitude[i, j + 1], magnitude[i, j - 1]
            elif (22.5 <= angle < 67.5):
                q, r = magnitude[i + 1, j - 1], magnitude[i - 1, j + 1]
            elif (67.5 <= angle < 112.5):
                q, r = magnitude[i + 1, j], magnitude[i - 1, j]
            elif (112.5 <= angle < 157.5):
                q, r = magnitude[i - 1, j - 1], magnitude[i + 1, j + 1]
            if magnitude[i, j] >= q and magnitude[i, j] >= r:
                nms[i, j] = magnitude[i, j]
    steps['7. NMS (Тонкие)'] = nms

    high_t = nms.max() * high_ratio
    low_t = high_t * low_ratio
    res = np.zeros((h, w))
    strong, weak = 255, 100
    res[nms >= high_t] = strong
    res[(nms >= low_t) & (nms < high_t)] = weak
    steps['8. Двойной порог'] = res

    final = res.copy()
    for i in range(1, h - 1):
        for j in range(1, w - 1):
            if final[i, j] == weak:
                if (final[i - 1:i + 2, j - 1:j + 2] == strong).any():
                    final[i, j] = strong
                else:
                    final[i, j] = 0
    steps['9. Финал (Canny)'] = final

    return steps


img = np.zeros((200, 200))
img[40:150, 40:100] = 1.0
img[100:160, 80:150] = 0.6
all_steps = get_canny_steps(img)

fig = plt.figure(figsize=(16, 12))
for i, (title, step_img) in enumerate(all_steps.items()):
    ax = plt.subplot(3, 3, i + 1)

    if 'Направление' in title:
        im = ax.imshow(step_img, cmap='hsv', vmin=0, vmax=180)

        divider = make_axes_locatable(ax)
        cax = divider.append_axes("left", size="7%", pad=0.3)
        plt.colorbar(im, cax=cax, orientation='vertical', ticklocation='left')
        cax.set_ylabel('Градусы (0-180)', fontsize=9)
    else:
        ax.imshow(step_img, cmap='gray')

    ax.set_title(title)
    ax.axis('off')

plt.tight_layout()
plt.show()
