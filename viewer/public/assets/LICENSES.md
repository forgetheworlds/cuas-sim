# Viewer asset provenance

| File | Source | License | Real / procedural |
|---|---|---|---|
| models/uav_fixed_wing.glb | PX4/PX4-gazebo-models `models/rc_cessna/meshes/*.dae` (body, ailerons, flaps, elevators, rudder, propeller) | BSD-3-Clause (models/PX4_LICENSE_BSD3.txt) | **Real mesh**, rescaled to a 1.6 m fuselage, recoloured, FLU→glTF (+Z fwd) |
| models/uav_quad.glb | PX4/PX4-gazebo-models `models/x500_base/meshes/` (NXP-HGD-CF.dae decimated, 5010Base/Bell.dae, 1345_prop_*.stl) | BSD-3-Clause | **Real mesh**, ×1.4 scale, decimated, recoloured, FLU→glTF |
| models/interceptor.glb, radar.glb, launcher.glb, shorad.glb, bunker.glb, jammer.glb, esm.glb, eo_ir.glb | authored in `viewer/tools/build_assets.py` | project license | **Procedural low-poly stand-ins** |
| textures/aerial_rocks_02_*, snow_02_*, aerial_grass_rock_* (1k diff / nor_gl / rough) | Poly Haven (Rob Tuytel) | CC0 | Real PBR scans |
| textures/asphalt_02_*, concrete_floor_02_* (1k diff / rough), corrugated_iron_02_nor_gl (normal map only; diff file kept for provenance) | Poly Haven | CC0 | Real PBR scans, used on M5 base pavements, concrete structures and metal cladding |
| M5 base geometry (buildings, hangars, HAS, tanks, walls, fences, markings, vehicles, poles) | procedural, `viewer/src/world/baseMeshes.ts` | project license | **Procedural**; structure footprints/heights are sim truth, vehicles/aircraft/poles decorative |
| textures/sky_1k.hdr (kloofendal_48d_partly_cloudy_puresky) | Poly Haven (Greg Zaal, Jarod Guest) | CC0 | Real HDRI, used only as PBR image-based lighting |

All meshes are converted once at ingest (`viewer/tools/build_assets.py`) from the sim body frame FLU to the glTF 2.0
asset frame (+Z forward, +Y up, +X left) with A = [[0,1,0],[0,0,1],[1,0,0]] (det +1); the viewer then applies
R_3js = B R_ENU Bᵀ R_gltf_align (viewer/src/loaders/coords.ts).
