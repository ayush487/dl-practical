import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.applications import VGG16
from tensorflow.keras.applications.vgg16 import preprocess_input

# 1. Pre-trained VGG16 model load karo (ImageNet weights)
base_model = VGG16(weights='imagenet', include_top=False)

# Stack 1 ki conv layers
stack_1_layers = ['block1_conv1', 'block1_conv2']

# 2. Sample input image (224x224x3) - apni image bhi load kar sakte hain
img_arr = np.zeros((224, 224, 3), dtype=np.float32)
img_arr[40:180, 40:180, :] = 200.0          # White square (edges)
img_arr[90:130, 90:130, 0] = 255.0          # Red inner square

input_batch = preprocess_input(np.expand_dims(img_arr, axis=0))  # (1, 224, 224, 3)

# Helper: High-pass vs Low-pass classify karne ke liye (2D FFT energy ratio)
def classify_filter(kernel_2d):
    fft_mag = np.abs(np.fft.fftshift(np.fft.fft2(kernel_2d, s=(32, 32))))
    center = 16
    low_energy = np.sum(fft_mag[center-4:center+4, center-4:center+4] ** 2)
    total_energy = np.sum(fft_mag ** 2) + 1e-12
    ratio = low_energy / total_energy
    return ('Low-Pass' if ratio >= 0.4 else 'High-Pass'), fft_mag

# Har conv layer ke liye intermediate model banakar outputs nikalna
layer_outputs = [base_model.get_layer(name).output for name in stack_1_layers]
feat_model = tf.keras.Model(inputs=base_model.input, outputs=layer_outputs)
outputs = feat_model(input_batch, training=False)

rng = np.random.default_rng(42)

for layer_name, feat_tensor in zip(stack_1_layers, outputs):
    layer = base_model.get_layer(layer_name)
    weights, biases = layer.get_weights()   # weights shape: (3, 3, C_in, C_out)
    c_out = weights.shape[-1]

    selected_filters = rng.choice(c_out, size=8, replace=False)
    feat_maps = feat_tensor[0].numpy()      # (H, W, C_out)

    print(f'\n================ {layer_name} (Selected 8 Filters) ================')

    fig, axes = plt.subplots(3, 8, figsize=(20, 7))
    fig.suptitle(
        f'TensorFlow VGG16 {layer_name}: (Row 1) Filter, (Row 2) Feature Map, (Row 3) FFT Freq Response',
        fontsize=14
    )

    for col, f_idx in enumerate(selected_filters):
        # Channel-averaged 2D kernel
        kernel_2d = np.mean(weights[:, :, :, f_idx], axis=2)  # (3, 3)

        f_type, fft_mag = classify_filter(kernel_2d)
        k_sum = np.sum(kernel_2d)

        print(f'Filter {f_idx:2d} | Sum={k_sum:+.4f} | Type={f_type}')
        if col == 0:
            print(f'  Sample 2D Coefficients (mean over channels):\n{np.round(kernel_2d, 4)}')

        # (i) Filter coefficients
        axes[0, col].imshow(kernel_2d, cmap='coolwarm')
        axes[0, col].set_title(f'F{f_idx}\n{f_type}', fontsize=9)
        axes[0, col].axis('off')

        # (ii) Output feature map (previous layer input se aaya hua response)
        axes[1, col].imshow(feat_maps[:, :, f_idx], cmap='viridis')
        axes[1, col].set_title('Output', fontsize=8)
        axes[1, col].axis('off')

        # (iv) Frequency response (2D FFT magnitude)
        axes[2, col].imshow(fft_mag, cmap='inferno')
        axes[2, col].set_title('FFT Mag', fontsize=8)
        axes[2, col].axis('off')

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.show()