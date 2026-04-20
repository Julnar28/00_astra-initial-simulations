import astra
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

image_size = 256
detector_count = 256
detector_spacing = 1.0

angle_ranges = [
    (0,   45),
    (45,  90),
    (90,  135),
    (135, 180),
]

vol_geom = astra.create_vol_geom(image_size, image_size)

phantom_id, phantom = astra.data2d.shepp_logan(vol_geom)
phantom_id_data = astra.data2d.create("-vol", vol_geom, phantom)

reconstructions = []

for (deg_start, deg_end) in angle_ranges:
    angles = np.linspace(
        np.deg2rad(deg_start),
        np.deg2rad(deg_end),
        num=45,
        endpoint=False,
    )

    proj_geom = astra.create_proj_geom("parallel", detector_spacing, detector_count, angles)
    projector_id = astra.create_projector("linear", proj_geom, vol_geom)

    sinogram_id, sinogram = astra.create_sino(phantom_id_data, projector_id)

    reconstruction_id = astra.data2d.create("-vol", vol_geom)
    cfg = astra.astra_dict("FBP")
    cfg["ProjectorId"] = projector_id
    cfg["ProjectionDataId"] = sinogram_id
    cfg["ReconstructionDataId"] = reconstruction_id
    cfg["option"] = {"FilterType": "Ram-Lak"}

    algorithm_id = astra.algorithm.create(cfg)
    astra.algorithm.run(algorithm_id)

    reconstructions.append(astra.data2d.get(reconstruction_id))

    astra.algorithm.delete(algorithm_id)
    astra.data2d.delete([sinogram_id, reconstruction_id])
    astra.projector.delete(projector_id)

summed = np.sum(reconstructions, axis=0)

fig, axes = plt.subplots(2, 3, figsize=(18, 12))

axes[0, 0].imshow(phantom, cmap="gray")
axes[0, 0].set_title("Phantom")

positions = [(0, 1), (0, 2), (1, 0), (1, 1)]
for i, ((row, col), (deg_start, deg_end)) in enumerate(zip(positions, angle_ranges)):
    axes[row, col].imshow(reconstructions[i], cmap="gray")
    axes[row, col].set_title(f"FBP {deg_start}°–{deg_end}°")

axes[1, 2].imshow(summed, cmap="gray")
axes[1, 2].set_title("Summed Reconstruction")

for row in axes:
    for ax in row:
        ax.axis("off")

fig.tight_layout()
fig.savefig("phantom_partial_reconstructions.png", dpi=150, bbox_inches="tight")
plt.close(fig)

astra.data2d.delete([phantom_id, phantom_id_data])
print("Saved phantom_partial_reconstructions.png")