import astra
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


# Create geometries
N = 256
N_ANGLES = 360
det_spacing = 1.0
angles = np.linspace(0, np.pi, N_ANGLES)

# Fan-beam distances.
source_origin = 500.0
origin_det = 500.0

#Create projector
proj_geom = astra.create_proj_geom('fanflat', det_spacing, N, angles, source_origin, origin_det )
vol_geom = astra.create_vol_geom(N, N)
projector_id = astra.create_projector('line_fanflat', proj_geom, vol_geom)

# Generate phantom image
phantom_id, phantom = astra.data2d.shepp_logan(vol_geom)

plt.imshow(phantom, cmap='gray')
plt.savefig('test_phantom.png')
plt.close()

# Calculate forward projection
projection_id = astra.data2d.create('-sino', proj_geom)
cfg = astra.astra_dict('FP')
cfg['ProjectorId'] = projector_id
cfg['ProjectionDataId'] = projection_id
cfg['VolumeDataId'] = phantom_id
algorithm_id = astra.algorithm.create(cfg)

astra.algorithm.run(algorithm_id)

projection = astra.data2d.get(projection_id)
plt.imshow(projection, cmap='gray')
plt.savefig('test_projection.png')
plt.close()

# Reconstruct from the sinogram using FBP
reconstruction_id = astra.data2d.create('-vol', vol_geom)
cfg_fbp = astra.astra_dict('FBP')
cfg_fbp['ProjectorId'] = projector_id
cfg_fbp['ProjectionDataId'] = projection_id
cfg_fbp['ReconstructionDataId'] = reconstruction_id
algorithm_id_fbp = astra.algorithm.create(cfg_fbp)

astra.algorithm.run(algorithm_id_fbp)

reconstruction = astra.data2d.get(reconstruction_id)
print("Reconstruction array:")
print(reconstruction)

plt.imshow(reconstruction, cmap='gray')
plt.savefig('test_reconstruction_fbp.png')
plt.close()

# Clean up
astra.data2d.delete([projection_id, phantom_id, reconstruction_id])
astra.projector.delete(projector_id)
astra.algorithm.delete([algorithm_id, algorithm_id_fbp])
