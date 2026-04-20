import astra
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import sys

# Parameters
N_ANGLES = 180  # Number of projection angles
det_spacing = 1.0  # Detector pixel spacing

# Get image path from user
if len(sys.argv) > 1:
    image_path = sys.argv[1]
else:
    image_path = "/mnt/c/Users/nakou/OneDrive/Documents/GE HC/Hémorragie.jpg"

# Load the image
try:
    img = Image.open(image_path)
    img_array = np.array(img.convert('L'), dtype=np.float32)  # Convert to grayscale and float
    print(f"Image loaded: {image_path}")
    print(f"Image shape: {img_array.shape}")
except Exception as e:
    print(f"Error loading image: {e}")
    sys.exit(1)

# Resize to square if needed (ASTRA prefers square volumes)
H, W = img_array.shape
N = max(H, W)
img_padded = np.zeros((N, N), dtype=np.float32)
img_padded[:H, :W] = img_array / 255.0  # Normalize to [0, 1]

# Create volume geometry (2D)
vol_geom = astra.create_vol_geom(N, N)

# Create volume data and fill with image
volume_id = astra.data2d.create('-vol', vol_geom, img_padded)

# Plot the original image
plt.imshow(img_padded, cmap='gray')
plt.title('Original Image')
plt.savefig('original_image.png')
plt.close()

# Create parallel beam projection geometry
angles = np.linspace(0, np.pi, N_ANGLES, False)
proj_geom = astra.create_proj_geom('parallel', det_spacing, N, angles)

# Create projector
projector_id = astra.create_projector('linear', proj_geom, vol_geom)  # CPU version

# Create projection data
projection_id = astra.data2d.create('-sino', proj_geom)

# Forward projection
cfg_fp = astra.astra_dict('FP')  # CPU version
cfg_fp['ProjectorId'] = projector_id
cfg_fp['ProjectionDataId'] = projection_id
cfg_fp['VolumeDataId'] = volume_id
alg_id_fp = astra.algorithm.create(cfg_fp)
astra.algorithm.run(alg_id_fp)

# Get the projection (sinogram)
projection = astra.data2d.get(projection_id)
print(projection.dtype)

# Plot the sinogram
plt.imshow(projection, cmap='gray')
plt.title('Sinogram')
plt.savefig('sinogram_real.png')
plt.close()

# Reconstruction using FBP
rec_id_fbp = astra.data2d.create('-vol', vol_geom)
cfg_fbp = astra.astra_dict('FBP')  # CPU version
cfg_fbp['ProjectorId'] = projector_id
cfg_fbp['ProjectionDataId'] = projection_id
cfg_fbp['ReconstructionDataId'] = rec_id_fbp
alg_id_fbp = astra.algorithm.create(cfg_fbp)
astra.algorithm.run(alg_id_fbp)

# Get the FBP reconstructed volume
reconstruction_fbp = astra.data2d.get(rec_id_fbp)
print(reconstruction_fbp.dtype)

# Convert from 12-bit to 8-bit for display
reconstruction_fbp_8bit = np.clip(reconstruction_fbp, 0, 4095) / 4095.0 * 255.0
reconstruction_fbp_8bit = reconstruction_fbp_8bit.astype(np.uint8)

print("FBP reconstruction completed")

# Reconstruction using SIRT (iterative method)
rec_id_sirt = astra.data2d.create('-vol', vol_geom)
cfg_sirt = astra.astra_dict('SIRT')  # CPU version
cfg_sirt['ProjectorId'] = projector_id
cfg_sirt['ProjectionDataId'] = projection_id
cfg_sirt['ReconstructionDataId'] = rec_id_sirt
alg_id_sirt = astra.algorithm.create(cfg_sirt)

# Run iterative reconstruction (e.g., 20 iterations)
n_iterations = 100
for i in range(n_iterations):
    astra.algorithm.run(alg_id_sirt)
    if (i + 1) % 20 == 0:
        print(f"Iteration {i + 1}/{n_iterations} completed")

# Get the SIRT reconstructed volume
reconstruction_sirt = astra.data2d.get(rec_id_sirt)
print(reconstruction_sirt.dtype)

# Convert from 12-bit to 8-bit for display
reconstruction_sirt_8bit = np.clip(reconstruction_sirt, 0, 4095) / 4095.0 * 255.0
reconstruction_sirt_8bit = reconstruction_sirt_8bit.astype(np.uint8)

# Compare all three (original, FBP, SIRT) side-by-side
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
axes[0].imshow(img_padded, cmap='gray')
axes[0].set_title('Original Image')
axes[0].axis('off')
axes[1].imshow(reconstruction_fbp, cmap='gray')
axes[1].set_title('FBP Reconstruction')
axes[1].axis('off')
axes[2].imshow(reconstruction_sirt, cmap='gray')
axes[2].set_title('SIRT Reconstruction')
axes[2].axis('off')
plt.savefig('fbp_vs_sirt_comparison.png', bbox_inches='tight')
plt.close()

# Clean up
astra.data2d.delete([projection_id, volume_id, rec_id_fbp, rec_id_sirt])
astra.projector.delete(projector_id)
astra.algorithm.delete([alg_id_fp, alg_id_fbp, alg_id_sirt])

print("Projection, FBP, and SIRT reconstruction completed.")
print("Generated files:")
print("  - original_image.png")
print("  - sinogram_real.png")
print("  - fbp_reconstruction_real.png")
print("  - sirt_reconstruction_real.png")
print("  - fbp_vs_sirt_comparison.png")
