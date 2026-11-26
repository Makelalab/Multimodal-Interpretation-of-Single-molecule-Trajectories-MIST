import numpy as np
import pandas as pd
import os
from matplotlib import pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.colors import ListedColormap
from utils.get_features import get_area, to_PC_raw
from scipy.stats import gaussian_kde
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
import matplotlib.font_manager as fm
from skimage.measure import find_contours
from skimage.filters import threshold_otsu
from shapely.geometry import Polygon





def pc_hist2d(
    coords,
    group_cols=("experiment", "mask_uuid", "cell_id_int", "particle"),
    bin_size=0.025,
    xedges=None,
    yedges=None,
    to_pc_func=None,   # pass your to_PC_raw here (optional)
    pixel=None,        # pass your PIXEL value here (optional)
):
    """
    Compute a 2D histogram on PC coordinates (pc0abs, pc1abs) for one dataset.

    Parameters
    - coords: pandas DataFrame with columns used by to_pc_func
    - group_cols: columns to group by before applying to_pc_func
    - bin_size: bin size in data units if edges are not provided
    - xedges, yedges: optional fixed bin edges to align multiple datasets
    - to_pc_func: function like to_PC_raw(df_group, pixel=<PIXEL>, absPC=False) -> (pc0, pc1)
    - pixel: pixel argument forwarded to to_pc_func

    Returns
    - H: 2D histogram (shape: (len(xedges)-1, len(yedges)-1))
    - xedges, yedges: bin edges used
    """
    # Allow falling back to module-level to_PC_raw / PIXEL if not provided
    if to_pc_func is None:
        try:
            to_pc_func = to_PC_raw
        except NameError as e:
            raise ValueError("to_pc_func must be provided or to_PC_raw must exist in scope") from e
    if pixel is None:
        try:
            pixel = PIXEL
        except NameError as e:
            raise ValueError("pixel must be provided or PIXEL must exist in scope") from e

    df = coords.reset_index().copy()

    # Compute per-group PCs and attach as columns
    pcs = (
        df.groupby(list(group_cols), group_keys=False)
          .apply(to_pc_func, pixel=pixel, absPC=False, flip_off=True)
          .reset_index(drop=True)
    )
    df[["pc0abs", "pc1abs"]] = pcs

    x = df["pc0abs"].to_numpy()
    y = df["pc1abs"].to_numpy()

    # Build edges if not supplied
    if xedges is None or yedges is None:
        xmin, xmax = np.min(x), np.max(x)
        ymin, ymax = np.min(y), np.max(y)
        xedges = np.arange(xmin, xmax + bin_size, bin_size)
        yedges = np.arange(ymin, ymax + bin_size, bin_size)

    H, _, _ = np.histogram2d(x, y, bins=[xedges, yedges])
    return H, xedges, yedges

def shared_edges_from_kde(kde_grids, bin_size):
    """
    Build shared histogram edges from KDE grid centers and a scalar bin size.
    Uses both channels' grids to get overall min/max, then aligns edges
    to the bin_size grid. Assumes bin_size is the same for X and Y.

    Parameters
    - kde_grids: dict with entries like {'mask': {'X','Y'}, 'second_channel': {'X','Y'}}
                 where X,Y are 2D meshgrids of centers (shape MxN).
    - bin_size: scalar > 0, same for x and y.

    Returns
    - xedges, yedges: 1D arrays of bin edges aligned to bin_size.
    """
    if not np.isscalar(bin_size) or bin_size <= 0:
        raise ValueError("bin_size must be a positive scalar.")

    # Collect center vectors from both grids
    x_center_lists = []
    y_center_lists = []
    for key, grid in kde_grids.items():
        X = np.asarray(grid['X'])
        Y = np.asarray(grid['Y'])
        x_center_lists.append(X[0, :])   # centers along columns
        y_center_lists.append(Y[:, 0])   # centers along rows

    xmin = min(xc.min() for xc in x_center_lists)
    xmax = max(xc.max() for xc in x_center_lists)
    ymin = min(yc.min() for yc in y_center_lists)
    ymax = max(yc.max() for yc in y_center_lists)

    # Align to the bin grid
    x0 = np.floor(xmin / bin_size) * bin_size
    x1 = np.ceil(xmax / bin_size) * bin_size
    y0 = np.floor(ymin / bin_size) * bin_size
    y1 = np.ceil(ymax / bin_size) * bin_size

    # +bin_size to include the last edge
    xedges = np.arange(x0, x1 + bin_size, bin_size)
    yedges = np.arange(y0, y1 + bin_size, bin_size)
    return xedges, yedges

def build_coloc_images(
    H1, H2, xedges, yedges,
    vmax=None,           # None -> max of both
    hist_is_xy=True,     # True if H from np.histogram2d (nx, ny)
):
    """
    Returns a dict with:
      - v1, v2: normalized (0..1) arrays in image layout (rows=y, cols=x)
      - cyan, magenta: per-channel RGB images
      - overlay: CMYK-style overlay (per-channel max)
      - extent: [xmin, xmax, ymin, ymax]
      - vmax: the normalization cap used
    """
    if vmax is None:
        vmax = max(np.nanmax(H1), np.nanmax(H2))
        if not np.isfinite(vmax) or vmax <= 0:
            vmax = 1.0

    v1 = np.clip(H1.astype(float) / vmax, 0, 1)
    v2 = np.clip(H2.astype(float) / vmax, 0, 1)

    if hist_is_xy:
        v1 = v1.T
        v2 = v2.T

    extent = [xedges[0], xedges[-1], yedges[0], yedges[-1]]

    cyan    = np.stack([0*v1, v1, v1], axis=-1)  # H1 -> Cyan
    magenta = np.stack([v2, 0*v2, v2], axis=-1)  # H2 -> Magenta
    overlay = np.maximum(cyan, magenta)          # per-channel max, no add

    return {
        "v1": v1, "v2": v2,
        "cyan": cyan, "magenta": magenta, "overlay": overlay,
        "extent": extent, "vmax": vmax
    }

def plot_coloc_package(
    pkg,
    titles=("H1 (Cyan)", "H2 (Magenta)", "Overlay"),
    figsize=None,
    stack="horizontal",
    kde_grids=None,
    contour_keys=("second_channel",),  # <- use one or many keys
    contour_levels=0.025,              # float or sequence
    contour_colors=("white",),         # one color or one per key
    contour_lw=0.25,
):
    import numpy as np
    import matplotlib.pyplot as plt

    if stack not in ("horizontal", "vertical"):
        raise ValueError("stack must be 'horizontal' or 'vertical'")

    extent = pkg["extent"]
    images = (pkg["cyan"], pkg["magenta"], pkg["overlay"])

    if figsize is None:
        figsize = (9, 3) if stack == "horizontal" else (6, 6)

    levels = [float(contour_levels)] if np.isscalar(contour_levels) else list(contour_levels)

    # Normalize keys/colors to lists
    contour_keys = (contour_keys,) if isinstance(contour_keys, str) else list(contour_keys)
    if isinstance(contour_colors, str):
        contour_colors = [contour_colors]
    if len(contour_colors) == 1 and len(contour_keys) > 1:
        contour_colors = contour_colors * len(contour_keys)

    def _maybe_contour(ax):
        if kde_grids is None:
            return
        for key, col in zip(contour_keys, contour_colors):
            grid = kde_grids[key]
            ax.contour(grid["X"], grid["Y"], grid["Z"], levels=levels, colors=col, linewidths=contour_lw)

    import matplotlib.pyplot as plt
    if stack == "horizontal":
        fig, axes = plt.subplots(1, 3, figsize=figsize, sharex=True, sharey=True)
        for ax, img, t in zip(axes, images, titles):
            ax.imshow(img, origin="lower", extent=extent, aspect="equal")
            _maybe_contour(ax)
            ax.set_title(t)
            ax.set_xlabel("pc0abs")
        axes[0].set_ylabel("pc1abs")
    else:
        fig, axes = plt.subplots(3, 1, figsize=figsize, sharex=True, sharey=True)
        for ax, img, t in zip(axes, images, titles):
            ax.imshow(img, origin="lower", extent=extent, aspect="equal")
            _maybe_contour(ax)
            ax.set_title(t)
        axes[-1].set_xlabel("pc0abs")
        axes[1].set_ylabel("pc1abs")

    plt.tight_layout()
    # plt.show()
    return fig, axes


def plot_track_example_grid(sample, selected, data_2nd_channel, data_masks,
                       ncols=5, figsize=(15, 15), scalebar_px=10, scalebar_label='', fname='', output_folder=''):
    n = len(sample)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axes = axes.flatten()

    # --- First pass: collect data and compute uniform span ---
    particles = []
    polygons_xy = []
    max_span = 0

    for sampled_idx in sample:
        idx = pd.MultiIndex.from_tuples([sampled_idx], names=sample.names)
        sp = selected.loc[idx]

        # cell outline
        mfl = sp['fov_mask_id'].iloc[0]
        m = show_mask(os.getenv('SMPP_DATA_DIR') + '/analysis/masks_omni/', mfl, imshow=False)
        m = (m == idx.get_level_values('cell_id_int').item())
        contour = find_contours(m)
        polygon = Polygon(contour[0])
        smooth_polygon = taubin_smooth(polygon, factor=0.72, mu=-0.73, steps=20)
        px, py = smooth_polygon.exterior.xy

        # nucleoid
        threshold = threshold_otsu(data_2nd_channel['value_corr_norm_f'].dropna().values)
        above = data_2nd_channel[data_2nd_channel['value_corr_norm_f'] >= threshold]
        polygon_ncl = MultiPoint(list(zip(above['x_t'], above['y_t']))).convex_hull
        smooth_polygon_ncl = taubin_smooth(polygon_ncl, factor=0.72, mu=-0.73, steps=20)
        nx, ny = smooth_polygon_ncl.exterior.xy

        x_vals = sp['x_t_px'].values
        y_vals = sp['y_t_px'].values
        all_x = np.concatenate([x_vals, px])
        all_y = np.concatenate([y_vals, py])
        span = max(all_x.max() - all_x.min(), all_y.max() - all_y.min())
        max_span = max(max_span, span)

        particles.append((sp, px, py, nx, ny))

    max_span *= 1.05  # small padding

    # --- Second pass: plot with uniform span ---
    for i, (sp, px, py, nx, ny) in enumerate(particles):
        x_vals = sp['x_t_px'].values
        y_vals = sp['y_t_px'].values
        frames = sp['frame'].values

        cx = np.mean(px) 
        cy = np.mean(py)

        points = np.array([x_vals, y_vals]).T.reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)
        norm = Normalize(frames.min(), frames.max())
        lc = LineCollection(segments, cmap='viridis', norm=norm, lw=1.25)      # trajectory line
        lc.set_array(frames[:-1])

        ax = axes[i]
        ax.add_collection(lc)
        ax.plot(px, py, color='gray', lw=0.7, ls='--', alpha=0.7)            # cell outline
        ax.plot(nx, ny, color='gray', lw=0.3, ls='--', alpha=0.7)            # nucleoid outline
        ax.set_xlim(cx - max_span / 2, cx + max_span / 2)
        ax.set_ylim(cy - max_span / 2, cy + max_span / 2)
        ax.set_aspect('equal', 'box')
        ax.axis('off')

    # --- Scale bar on last used subplot ---
    last_ax = axes[len(particles) - 1]
    scalebar = AnchoredSizeBar(
        last_ax.transData,
        scalebar_px, scalebar_label, 'lower right',
        # pad=5, 
        color='black', frameon=False,
        # borderpad=0.1,
        size_vertical=max_span * 0.002,                                  # scalebar
        fontproperties=fm.FontProperties(size=8)
    )
    last_ax.add_artist(scalebar)  # [web:171]

    for j in range(len(particles), len(axes)):
        axes[j].set_visible(False)

    fig.tight_layout()
    save_path = os.path.join(output_folder, f'{datetime.today().strftime("%Y-%m-%d")}_track_examples_cluster{fname}.svg')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'Image saved to {save_path}')
    plt.show()



def plot_track_example_grid_nucl(sample, selected, data_2nd_channel, data_masks,
                       ncols=5, figsize=(15, 15), scalebar_px=9.4, scalebar_label='', fname='', output_folder=''):

    from utils.tiff_writer import show_mask
    from shapelysmooth import taubin_smooth # chaikin_smooth 
    from matplotlib.colors import Normalize
    from matplotlib.collections import LineCollection
    from datetime import datetime
    
    n = len(sample)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axes = axes.flatten()

    # --- First pass: collect data and compute uniform span ---
    particles = []
    max_span = 0

    for sampled_idx in sample:
        idx = pd.MultiIndex.from_tuples([sampled_idx], names=sample.names)
        sp = selected.loc[idx]
        sp_2ch = data_2nd_channel.loc[idx]

        # cell outline
        mfl = sp['fov_mask_id'].iloc[0]
        m = show_mask(os.getenv('SMPP_DATA_DIR') + '/analysis/masks_omni/', mfl, imshow=False)
        m = (m == idx.get_level_values('cell_id_int').item())
        contour = find_contours(m)
        polygon = Polygon(contour[0])
        smooth_polygon = taubin_smooth(polygon, factor=0.72, mu=-0.73, steps=20)
        px, py = smooth_polygon.exterior.xy

        # nucleoid outline — per particle
        otsu_threshold = threshold_otsu(sp_2ch['value_corr_norm_f'].dropna().values)
        image_2d = (
            sp_2ch
            .groupby(['y_t', 'x_t'], as_index=False)['value_corr_norm_f']
            .mean()
            .pivot(index='y_t', columns='x_t', values='value_corr_norm_f')
        )
        x_coords = image_2d.columns.values
        y_coords = image_2d.index.values
        image_filled = np.nan_to_num(image_2d.values, nan=0.0)
        ncl_contours = find_contours(image_filled, otsu_threshold)
        ncl_polygon_raw = max(
            (Polygon(c).buffer(0) for c in ncl_contours if len(c) >= 3),
            key=lambda p: p.area, default=None
        )
        if ncl_polygon_raw is not None:
            ncl_polygon_smooth = taubin_smooth(ncl_polygon_raw, factor=0.70, mu=-0.71, steps=15)
            nx_idx, ny_idx = ncl_polygon_smooth.exterior.xy
            nx = np.interp(ny_idx, np.arange(len(x_coords)), x_coords)  # col → x
            ny = np.interp(nx_idx, np.arange(len(y_coords)), y_coords)  # row → y
        else:
            nx, ny = np.array([]), np.array([])

        x_vals = sp['x_t_px'].values
        y_vals = sp['y_t_px'].values
        all_x = np.concatenate([x_vals, px])
        all_y = np.concatenate([y_vals, py])
        span = max(all_x.max() - all_x.min(), all_y.max() - all_y.min())
        max_span = max(max_span, span)

        particles.append((sp, px, py, nx, ny))

    max_span *= 1.05

    # --- Second pass: plot with uniform span ---
    for i, (sp, px, py, nx, ny) in enumerate(particles):
        x_vals = sp['x_t_px'].values
        y_vals = sp['y_t_px'].values
        frames = sp['frame'].values

        cx = np.mean(px)
        cy = np.mean(py)

        points = np.array([x_vals, y_vals]).T.reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)
        norm = Normalize(frames.min(), frames.max())
        lc = LineCollection(segments, cmap='viridis', norm=norm, lw=1.25)
        lc.set_array(frames[:-1])

        ax = axes[i]
        ax.add_collection(lc)
        ax.plot(px, py, color='gray', lw=0.5, alpha=0.7)           # cell outline; ls='--'
        if len(nx) > 0:
            ax.plot(nx, ny, color='blue', lw=0.5, alpha=0.7)       # nucleoid outline
        ax.set_xlim(cx - max_span / 2, cx + max_span / 2)
        ax.set_ylim(cy - max_span / 2, cy + max_span / 2)
        ax.set_aspect('equal', 'box')
        ax.axis('off')

    # --- Scale bar on last used subplot ---
    last_ax = axes[len(particles) - 1]
    scalebar = AnchoredSizeBar(
        last_ax.transData,
        scalebar_px, scalebar_label, 'lower right',
        color='black', frameon=False,
        size_vertical=max_span * 0.002,
        fontproperties=fm.FontProperties(size=8)
    )
    last_ax.add_artist(scalebar)

    for j in range(len(particles), len(axes)):
        axes[j].set_visible(False)

    fig.tight_layout()
    save_path = os.path.join(output_folder, f'{datetime.today().strftime("%Y-%m-%d")}_track_examples_cluster{fname}.svg')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'Image saved to {save_path}')
    plt.show()



def plot_track_single_nucl(sampled_idx, selected, data_2nd_channel,
                           figsize=(3, 3), scalebar_px=9.4, scalebar_label='', fname='', output_folder=''):

    from utils.tiff_writer import show_mask
    from shapelysmooth import taubin_smooth # chaikin_smooth 
    from matplotlib.colors import Normalize
    from matplotlib.collections import LineCollection
    from datetime import datetime    
    
    
    idx = pd.MultiIndex.from_tuples([sampled_idx], names=selected.index.names)
    sp = selected.loc[idx]
    sp_2ch = data_2nd_channel.loc[idx]

    # cell outline
    mfl = sp['fov_mask_id'].iloc[0]
    m = show_mask(os.getenv('SMPP_DATA_DIR') + '/analysis/masks_omni/', mfl, imshow=False)
    m = (m == idx.get_level_values('cell_id_int').item())
    contour = find_contours(m)
    polygon = Polygon(contour[0])
    smooth_polygon = taubin_smooth(polygon, factor=0.72, mu=-0.73, steps=20)
    px, py = smooth_polygon.exterior.xy

    # nucleoid outline
    otsu_threshold = threshold_otsu(sp_2ch['value_corr_norm_f'].dropna().values)
    image_2d = (
        sp_2ch
        .groupby(['y_t', 'x_t'], as_index=False)['value_corr_norm_f']
        .mean()
        .pivot(index='y_t', columns='x_t', values='value_corr_norm_f')
    )
    x_coords = image_2d.columns.values
    y_coords = image_2d.index.values
    image_filled = np.nan_to_num(image_2d.values, nan=0.0)
    ncl_contours = find_contours(image_filled, otsu_threshold)
    ncl_polygon_raw = max(
        (Polygon(c).buffer(0) for c in ncl_contours if len(c) >= 3),
        key=lambda p: p.area, default=None
    )
    if ncl_polygon_raw is not None:
        ncl_polygon_smooth = taubin_smooth(ncl_polygon_raw, factor=0.70, mu=-0.71, steps=15)
        nx_idx, ny_idx = ncl_polygon_smooth.exterior.xy
        nx = np.interp(ny_idx, np.arange(len(x_coords)), x_coords)
        ny = np.interp(nx_idx, np.arange(len(y_coords)), y_coords)
    else:
        nx, ny = np.array([]), np.array([])

    # span
    x_vals = sp['x_t_px'].values
    y_vals = sp['y_t_px'].values
    frames = sp['frame'].values
    all_x = np.concatenate([x_vals, px])
    all_y = np.concatenate([y_vals, py])
    span = max(all_x.max() - all_x.min(), all_y.max() - all_y.min()) * 1.05
    cx, cy = np.mean(px), np.mean(py)

    # plot
    fig, ax = plt.subplots(1, 1, figsize=figsize)

    points = np.array([x_vals, y_vals]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    norm = Normalize(frames.min(), frames.max())
    lc = LineCollection(segments, cmap='viridis', norm=norm, lw=1.25)
    lc.set_array(frames[:-1])

    ax.add_collection(lc)
    ax.plot(px, py, color='gray', lw=0.5, alpha=0.7)
    if len(nx) > 0:
        ax.plot(nx, ny, color='blue', lw=0.5, alpha=0.7)
    ax.set_xlim(cx - span / 2, cx + span / 2)
    ax.set_ylim(cy - span / 2, cy + span / 2)
    ax.set_aspect('equal', 'box')
    ax.axis('off')

    scalebar = AnchoredSizeBar(
        ax.transData,
        scalebar_px, scalebar_label, 'lower right',
        color='black', frameon=False,
        size_vertical=span * 0.002,
        fontproperties=fm.FontProperties(size=8)
    )
    ax.add_artist(scalebar)

    fig.tight_layout()
    save_path = os.path.join(output_folder, f'{datetime.today().strftime("%Y-%m-%d")}_track_single_nucl{fname}.svg')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'Image saved to {save_path}')
    plt.show()


    



