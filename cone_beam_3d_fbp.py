import astra
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# NOTE: This script requires CUDA-enabled ASTRA for 3D operations.
# CPU-only ASTRA does not support 3D projectors or cone beam.
# If you get errors, reinstall ASTRA with CUDA: conda install astra-toolbox -c astra-toolbox

# Parameters
N = 128  # Volume size (reduced for speed)
N_ANGLES = 180  # Number of projection angles
det_spacing_x = 1.0  # Detector pixel spacing in x
det_spacing_y = 1.0  # Detector pixel spacing in y
det_row_count = N  # Number of detector rows
det_col_count = N  # Number of detector columns
source_origin = 1000.0  # Distance from source to origin
origin_det = 500.0  # Distance from origin to detector

# Angles for cone beam (full circle)
angles = np.linspace(0, 2*np.pi, N_ANGLES, False)

# Create volume geometry (3D for cone beam)
vol_geom = astra.create_vol_geom(N, N, N)

# Create phantom (3D Shepp-Logan phantom)
phantom_id, phantom = astra.data3d.shepp_logan(vol_geom)

# Create cone beam projection geometry
proj_geom = astra.create_proj_geom('cone', det_spacing_x, det_spacing_y, det_row_count, det_col_count, angles, source_origin, origin_det)

# Create projector (requires CUDA for 3D)
projector_id = astra.create_projector('cuda3d', proj_geom, vol_geom)

# Create projection data
projection_id = astra.data3d.create('-sino', proj_geom)

# Forward projection
cfg_fp = astra.astra_dict('FP3D_CUDA')
cfg_fp['ProjectorId'] = projector_id
cfg_fp['ProjectionDataId'] = projection_id
cfg_fp['VolumeDataId'] = phantom_id
alg_id_fp = astra.algorithm.create(cfg_fp)
astra.algorithm.run(alg_id_fp)

# Get the projection (sinogram)
projection = astra.data3d.get(projection_id)

# Plot a slice of the projection
plt.imshow(projection[0, :, :], cmap='gray')  # First angle slice
plt.title('Cone Beam Projection (Slice)')
plt.savefig('cone_projection.png')

# Reconstruction using FBP
rec_id = astra.data3d.create('-vol', vol_geom)
cfg_fbp = astra.astra_dict('FBP3D_CUDA')
cfg_fbp['ProjectorId'] = projector_id
cfg_fbp['ProjectionDataId'] = projection_id
cfg_fbp['ReconstructionDataId'] = rec_id
alg_id_fbp = astra.algorithm.create(cfg_fbp)
astra.algorithm.run(alg_id_fbp)

# Get the reconstructed volume
reconstruction = astra.data3d.get(rec_id)

# Convert from 12-bit to 8-bit for display
reconstruction_8bit = np.clip(reconstruction, 0, 4095) / 4095.0 * 255.0
reconstruction_8bit = reconstruction_8bit.astype(np.uint8)

# Plot a slice of the reconstruction
plt.figure()
plt.imshow(reconstruction_8bit[N//2, :, :], cmap='gray')  # Middle slice
plt.title('FBP Reconstruction (Slice, 8-bit)')
plt.savefig('fbp_reconstruction_3d.png')

# Clean up
astra.data3d.delete([projection_id, phantom_id, rec_id])
astra.projector.delete(projector_id)
astra.algorithm.delete([alg_id_fp, alg_id_fbp])

print("Cone beam projection and FBP reconstruction completed. Check 'cone_projection.png' and 'fbp_reconstruction_3d.png'.")