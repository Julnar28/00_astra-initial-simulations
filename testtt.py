import astra
import numpy as np

vol_geom = astra.create_vol_geom(256, 256)
angles = np.linspace(0, np.pi, 10)

proj_geom = astra.create_proj_geom(
    "fanflat", 1.0, 128, angles, 200, 200
)

print("fanflat geometry OK")


proj_geom = astra.create_proj_geom(
    "fanflat",
    1,
    256,
    angles,
    500,
    500,
)

phantom_id, phantom = astra.data2d.shepp_logan(vol_geom)

projector_id = astra.create_projector("line_fanflat", proj_geom, vol_geom)

sinogram_id, sinogram = astra.create_sino(phantom_id, projector_id)

recon_id = astra.data2d.create("-vol", vol_geom)

cfg = astra.astra_dict("")
cfg["ProjectorId"] = projector_id
cfg["ProjectionDataId"] = sinogram_id
cfg["ReconstructionDataId"] = recon_id

alg_id = astra.algorithm.create(cfg)
astra.algorithm.run(alg_id)
recon = astra.data2d.get(recon_id)