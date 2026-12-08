import pandas as pd
import numpy as np
import scanpy as sc
import anndata
import os
import tifffile
from shapely.geometry import Polygon
import geopandas as gpd
import matplotlib.pyplot as plt
from scipy.spatial import KDTree

pd.set_option("future.no_silent_downcasting", True)


# 4. Calculate Neighbours for Each Cell
### Neighbours cells greater than r=50 units from the HPF edge (Ripley's edge correction).
# E.g.
cell_seg_merged = get_cell_table(in_path, "MES2")

print(cell_seg_merged[cell_seg_merged["HPF_ID"] == 1]["HPF"][0])

plt.plot(*cell_seg_merged["HPF_geom"][0].exterior.xy, c="firebrick")

shrunken_hpf = cell_seg_merged["HPF_geom"][0].buffer(-50.0)

plt.plot(*shrunken_hpf.exterior.xy, c="red", linestyle="--")

points = cell_seg_merged[cell_seg_merged["HPF_ID"] == 1]

centre_cells = points[points["Cell_Pos"].within(shrunken_hpf)]

centre_cells.plot(ax=plt.gca(), markersize=0.1, color="blue")

points[~points["Cell_Pos"].within(shrunken_hpf)].plot(ax=plt.gca(), markersize=0.1, color="dodgerblue")


## 4.1 Compute Neighbours for Cells >50um from HPF Edge
def get_neighbours(gdf, sample, phenos=None, dist=50.0):

    if phenos is None:
        phenos = ["B7H3", "CD155", "COX2", "TGFB", "TIGIT", "TIM3", "VISTA"]
    
    neighbour_dfs = []

    for hpf in gdf["HPF_ID"].unique():

        hpf_gdf = gdf[gdf["HPF_ID"] == hpf].reset_index(drop=True)

        # Load all cells in HPF into points tree
        tree = KDTree(hpf_gdf["Cell_Pos"].apply(lambda x: (x.x, x.y)).tolist())

        # Get cells less than dist microns from HPF boundary
        centre_hpf = hpf_gdf["HPF_geom"][0].buffer(-dist)

        centre_cells = hpf_gdf[hpf_gdf["Cell_Pos"].within(centre_hpf)]

        neighbours = []

        for idx, row in centre_cells.iterrows():

            cellid_1 = row["Cell_ID"]
            cell_pos = row["Cell_Pos"]

            # Get centre cell data
            centre_df = pd.DataFrame({
                "Cell_ID_1": [cellid_1],
                **{f"{pheno}_1": [row[pheno]] for pheno in phenos}
                })
            
            # Get neighbours data
            neighbour_cells = tree.query_ball_point((cell_pos.x, cell_pos.y), dist)

            neighbour_df = hpf_gdf.iloc[neighbour_cells][["Cell_ID"] + phenos]

            distances = hpf_gdf.iloc[neighbour_cells].geometry.distance(cell_pos)

            neighbour_df["Distance_microns"] = distances

            neighbour_df = neighbour_df.rename(columns={f"{pheno}": f"{pheno}_2" for pheno in phenos})

            neighbour_df = neighbour_df.rename(columns={"Cell_ID": "Cell_ID_2"})

            neighbour_df["Cell_ID_1"] = cellid_1

            # Combined data
            merged_df = pd.merge(centre_df, neighbour_df, on="Cell_ID_1", how="right")

            neighbours.append(merged_df)
        
        hpf_neighbours_df = pd.concat(neighbours)

        hpf_neighbours_df["HPF_ID"] = hpf
        hpf_neighbours_df["Sample_ID"] = sample

        neighbour_dfs.append(hpf_neighbours_df)

    neighbours_df = pd.concat(neighbour_dfs).reset_index(drop=True)
    
    return neighbours_df