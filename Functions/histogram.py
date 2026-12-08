"""Histogram functions for single-cell mIF data.

Includes functions to calculate histogram values with optional log2
transformation and to plot the resulting histograms.
"""
import numpy as np
import matplotlib.pyplot as plt


def histogrammer(df,
                 fluor_col,
                 marker,
                 marker_bin=None,
                 log=True,
                 epsilon=0.000001
                 ):
    """Calculate histogram values, applying log transformation if needed.

    Parameters:
    df : pandas.DataFrame
        Input dataframe containing fluorescence intensity and marker columns.
    fluor_col : str
        Column name for fluorescence intensity values.
    marker : str
        Column name for marker values.
    marker_bin : float, optional
        Bin size for histogram. If None, it will be calculated automatically.
    log : bool, default True
        Whether to apply log2 transformation to fluorescence values.
    epsilon : float, default 1e-6
        Small value added to fluorescence values to avoid log(0).

    Returns:
    hist_df : pandas.DataFrame
        DataFrame containing binned histogram counts, proportions, and
        normalized bin values.
    """

    df = df[[fluor_col, marker]].copy()

    if log:
        log_vals = np.log2(df[fluor_col] + epsilon)

        if marker_bin is None:
            marker_bin = (log_vals.max() - log_vals.min()) / 100

        df["bin"] = (log_vals // marker_bin) * marker_bin

    else:
        if marker_bin is None:
            marker_bin = (df[fluor_col].max() - df[fluor_col].min()) / 100

        df["bin"] = (df[fluor_col] // marker_bin) * marker_bin

    hist_df = df.groupby("bin")[fluor_col].size().reset_index()

    hist_df = hist_df.sort_values("bin")

    hist_df = hist_df.rename(columns={fluor_col: f"{marker}_c"})

    hist_df[f"{marker}_p"] = (
        hist_df[f"{marker}_c"] / hist_df[f"{marker}_c"].sum()
    )

    hist_df["bin_minmax"] = (
        (hist_df["bin"] - hist_df["bin"].min()) /
        (hist_df["bin"].max() - hist_df["bin"].min())
    )

    hist_df["bin_meanstd"] = (
        (hist_df["bin"] - hist_df["bin"].mean()) /
        hist_df["bin"].std()
    )

    return hist_df


def plot_hist(df,
              x_vals,
              marker,
              compartment,
              normalize=True,
              colour="dodgerblue",
              label="",
              ):
    """Plot the histogram of marker expression, optionally normalized.

    Parameters:
    df : pandas.DataFrame
        Input dataframe containing histogram data.
    x_vals : str
        Column name for x-axis values (bin values).
    marker : str
        Marker name used for labeling.
    compartment : str
        Compartment name used for labeling.
    normalize : bool, default True
        Whether to indicate normalization in the x-axis label.
    colour : str, default "dodgerblue"
        Line color for the plot.
    label : str, default ""
        Label for the plot legend.

    Returns:
    None
    """

    if normalize:
        norm = "Normalized "
    else:
        norm = ""

    # plt.figure(dpi=300)
    plt.plot(df[x_vals],
             df[f"{marker}_p"],
             color=colour,
             zorder=2,
             label=label
             )
    plt.ylabel("Marker Proportion",
               fontdict={'fontsize': 11,
                         'fontname': 'Arial',
                         "fontweight": "bold"}
               )
    plt.xlabel(f"{norm}{compartment} {marker} Fluorescence Intensity",
               fontdict={
                   "fontsize": 11,
                   "fontname": "Arial",
                   "fontweight": "bold"
                         }
               )

    # plt.xlim((0, max(df["bin"]*1.05)))
    # plt.ylim((0, 1))
    plt.axhline(y=0,
                xmin=0,
                xmax=1,
                linewidth=1,
                linestyle="--",
                color="gainsboro",
                zorder=1
                )
    plt.axvline(x=0,
                ymin=0,
                ymax=1,
                linewidth=1,
                linestyle="--",
                color="gainsboro",
                zorder=1
                )

    ax = plt.gca()

    # ax.set_xticklabels(ax.get_xticks(),
    # fontdict={'fontsize': 11, 'fontname': 'Arial'})
    # ax.set_yticklabels(ax.get_xticks(),
    # fontdict={'fontsize': 11, 'fontname': 'Arial'})
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_linewidth(2)
    ax.spines["left"].set_linewidth(2)

    plt.xticks(fontsize=10, fontname="Arial")
    plt.yticks(fontsize=10, fontname="Arial")

    plt.title(f"Distribution of {marker} Expression on All Cells",
              fontdict={
                  'fontsize': 12,
                  "fontname": "Arial",
                  "fontweight": "bold"
                        }
              )
