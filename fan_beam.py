import astra
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


image_size = 256
num_angles = 180
detector_count = 300
detector_spacing = 1.0
angles = np.sort(np.random.uniform(0.0, np.pi, num_angles))
print("Generated angles (radians):", angles)

vol_geom = astra.create_vol_geom(image_size, image_size)
proj_geom = astra.create_proj_geom(
    "fanflat",
    detector_spacing,
    detector_count,
    angles,
    500,
    0,
)

phantom_id, phantom = astra.data2d.shepp_logan(vol_geom)
projector_id = astra.create_projector("line_fanflat", proj_geom, vol_geom)


sinogram_id, sinogram = astra.create_sino(phantom_id, projector_id)
print("sinogram dtype:", sinogram.dtype)

theta_ext = np.concatenate(([angles[0]], angles, [angles[-1]]))
weights = 0.5 * (theta_ext[2:] - theta_ext[:-2])
sinogram_weighted = sinogram * weights[:, np.newaxis]
sinogram_w_id = astra.data2d.create("-sino", proj_geom, sinogram_weighted)

reconstruction_id = astra.data2d.create("-vol", vol_geom)
cfg = astra.astra_dict("SIRT")
cfg["ProjectorId"] = projector_id
cfg["ProjectionDataId"] = sinogram_id
cfg["ReconstructionDataId"] = reconstruction_id
#cfg["Option"] = {"NormalizeWeights": True}

algorithm_id = astra.algorithm.create(cfg)
astra.algorithm.run(algorithm_id,100)
reconstruction = astra.data2d.get(reconstruction_id)

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
axes[0].imshow(phantom, cmap="gray")
axes[0].set_title("Phantom (HU)")
axes[1].imshow(sinogram, cmap="gray", aspect="auto")
axes[1].set_title("Sinogram")
axes[1].set_xlabel("Detector")
step = 10
yticks = np.arange(0, len(angles), step)
ytick_labels = np.round(angles[yticks], 2)

axes[1].set_yticks(yticks)
axes[1].set_yticklabels(ytick_labels)
axes[1].set_ylabel("Angle (rad)")
axes[2].imshow(reconstruction, cmap="gray")
axes[2].set_title(f"FBP Reconstruction")

axes[0].axis("off")
axes[1].axis("on")
axes[2].axis("off")

fig.tight_layout()
fig.savefig("phantom_fan_beam.png", dpi=150, bbox_inches="tight")
plt.close(fig)

astra.algorithm.delete(algorithm_id)
astra.data2d.delete([phantom_id, sinogram_id, reconstruction_id])
astra.projector.delete(projector_id)

print("Saved phantom_fan_beam.png")
