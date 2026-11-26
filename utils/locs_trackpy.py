import tifffile
from io import BytesIO
import trackpy as tp
from matplotlib import pyplot as plt
import numpy as np
from utils.logging import log_args_and_time

import ast
import os
import re
from datetime import datetime

import h5py
import pandas as pd
from scipy.stats import dunnett
from skimage.measure import find_contours

from utils.logging import log_and_print
from utils.tiff_writer import download_img_allas, show_mask

from utils.tp_refine_com_arr_monkey_patch import refine_com_arr_mp, refine_com_mp
tp.refine.center_of_mass.refine_com_arr = refine_com_arr_mp
tp.refine.center_of_mass.refine_com = refine_com_mp
tp.refine.refine_com = refine_com_mp
tp.feature.refine_com = refine_com_mp
# inspect.getsource(tp.refine.center_of_mass.refine_com_arr) # to check code used when calling func



'''
based partly on trackpy 
https://github.com/soft-matter/trackpy/blob/master/trackpy/feature.py


locate(raw_image, diameter, minmass=None, maxsize=None, separation=None,
           noise_size=1, smoothing_size=None, threshold=None, invert=False,
           percentile=64, topn=None, preprocess=True, max_iterations=10,
           filter_before=None, filter_after=None,
           characterize=True, engine='auto')
'''







# def get_locs_trackpy(fluo_from_allas, threshold, tp_d=11, verbose = True, ): 

@log_args_and_time
def get_locs_trackpy(fluo_from_allas, minmass_threshold, bandpass_threshold, tp_d=11, gauss_short=1, boxcar_long=7, verbose=True, h5=False): 
    
    tp.quiet(suppress=True)

    if h5:
        image = fluo_from_allas
        first_frame = 0    # before h5, widefield was stored as 1 frame of tiff

    else:
        image = tifffile.imread(BytesIO(fluo_from_allas))
        first_frame = 1
    
    # used for mask registration 
    proj_sd = np.std(image[first_frame:,:,:], axis = 0)

    plt.imshow(image[0])
    plt.show()
    print('data loaded, processing')
    
    rand_frames = np.random.randint(500, size=3).tolist()
    if minmass_threshold == 'auto':
        
        ts = []
        for rframe in rand_frames:
            f = tp.locate(image[rframe], tp_d, minmass=20)
            t = f['mass'].quantile(0.90)
            ts.append(t)
            print(t)

        minmass_threshold = np.mean(ts)
        print('threshold used: '+str(minmass_threshold))

    data = tp.batch(image, 11, minmass=float(minmass_threshold), noise_size=gauss_short, smoothing_size=boxcar_long, threshold=int(bandpass_threshold))
    data.rename(columns={'x': 'y', 'y': 'x'}, inplace=True)        
    
    # for rframe in rand_frames:
    #     f = tp.locate(image[rframe], 11, minmass=float(minmass_threshold), noise_size=gauss_short, smoothing_size=boxcar_long, threshold=int(bandpass_threshold))
    #     tp.annotate(f, image[rframe])
    #     plt.show()
    
    return data, proj_sd


def get_locs_preview(fluo_from_allas, minmass_threshold, bandpass_threshold, prev_frame, tp_d=11, gauss_short=1, boxcar_long=7, verbose=True): 
    
    tp.quiet(suppress=True)
    image = tifffile.imread(BytesIO(fluo_from_allas))
    

    f = tp.locate(image[prev_frame], 11, minmass=float(minmass_threshold), noise_size=gauss_short, smoothing_size=boxcar_long, threshold=int(bandpass_threshold))
    tp.annotate(f, image[prev_frame])
    plt.show()
    
    return 

def h5_get_locs_preview(fluo_from_allas, minmass_threshold, bandpass_threshold, prev_frame, tp_d=11, gauss_short=1, boxcar_long=7, verbose=True): 
    
    tp.quiet(suppress=True)
 
    f = tp.locate(fluo_from_allas[prev_frame], 11, minmass=float(minmass_threshold), noise_size=gauss_short, smoothing_size=boxcar_long, threshold=int(bandpass_threshold))
    tp.annotate(f, fluo_from_allas[prev_frame])
    plt.show()
    
    return 



MEASURE_LABELS = {
    'spots_per_cell': 'spots per cell',
    'mass': 'mass (integrated brightness)',
    'signal': 'signal (peak brightness)',
    'size': 'size (radius of gyration, px)',
    'ecc': 'eccentricity',
    'signal_to_mass': 'signal / mass',
    'raw_mass': 'raw mass',
}


def _projections(stack, frames=None, chunk=500):
    """Mean and SD projections of a (frame, row, col) stack over frames [first, last)."""
    first, last = (None, None) if frames is None else frames
    first = 0 if first is None else first
    last = stack.shape[0] if last is None else min(last, stack.shape[0])
    s = np.zeros(stack.shape[1:])
    s2 = np.zeros(stack.shape[1:])
    for i in range(first, last, chunk):
        block = stack[i:min(i + chunk, last)].astype(np.float64)
        s += block.sum(axis=0)
        s2 += (block ** 2).sum(axis=0)
    n = last - first
    mean = s / n
    sd = np.sqrt(np.maximum(s2 / n - mean ** 2, 0))
    return {'mean': mean.astype(np.float32), 'sd': sd.astype(np.float32)}


def _registration(locs):
    """Affine map (3 x 2) from image (x, y) to mask (x_t, y_t) pixel coordinates,
    least-squares fit on the localisations of one FOV."""
    src = np.c_[locs['x'].to_numpy(), locs['y'].to_numpy(), np.ones(len(locs))]
    return np.linalg.lstsq(src, locs[['x_t_px', 'y_t_px']].to_numpy(), rcond=None)[0]


def _image_to_mask(xy, A):
    return np.c_[xy, np.ones(len(xy))] @ A


def _mask_to_image(xy, A):
    return (xy - A[2]) @ np.linalg.inv(A[:2])


def _stars(p):
    if not np.isfinite(p):
        return ''
    return '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'


def _short_label(protein):
    m = re.search(r'\((.+)\)', protein)
    return m.group(1).replace(',', ',\n') if m else protein


def _file_tag(text):
    return re.sub(r'[^\w\-]+', '_', str(text)).strip('_')


def _filter_spots(res, spot_query=None):
    """Cells and spots of a detection result; with spot_query, the spots are filtered and
    the spots per cell recounted."""
    cells, spots = res['cells'], res['spots']
    if spot_query:
        spots = spots.query(spot_query)
        counts = spots.groupby(['mask_uuid', 'cell_id_int']).size()
        index = pd.MultiIndex.from_frame(cells[['mask_uuid', 'cell_id_int']])
        cells = cells.assign(n_spots=counts.reindex(index, fill_value=0).to_numpy())
    return cells, spots


def _plot_fov_spots(proj, spots, mask, cell_ids, A, title, save_path, outlines=True, show=False,
                    dot_size=1):
    """Projection with the counted spots (red) and the outlines of the counted cells."""
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(proj, cmap='gray', vmin=np.percentile(proj, 0.5), vmax=np.percentile(proj, 99.5),
              interpolation='nearest')
    if outlines:
        for cell in cell_ids:
            for contour in find_contours(mask == cell):
                xy = _mask_to_image(contour, A)
                ax.plot(xy[:, 1], xy[:, 0], color='cyan', lw=0.4, alpha=0.6)
    ax.scatter(spots['y'], spots['x'], s=dot_size, color='red', linewidths=0)
    ax.set_xlim(-0.5, proj.shape[1] - 0.5)
    ax.set_ylim(proj.shape[0] - 0.5, -0.5)
    ax.set_title(title, fontsize=8)
    ax.set_axis_off()
    fig.savefig(save_path, format='svg', dpi=300, bbox_inches='tight')
    if show:
        plt.show()
    plt.close(fig)


def _unit_panel(ax, units, col, order, control, alternative, labels, unit_label, ylabel, ymin=None):
    """One value per unit (FOV or sample) and protein: box plot, dots, control median line
    and Dunnett test of each protein against the control. Returns the p-values."""
    others = order[1:]
    vals = {p: units.loc[units['protein'] == p, col].dropna().to_numpy(dtype=float) for p in order}

    pvalues = pd.Series(np.nan, index=others, name=col)
    if others and min(len(v) for v in vals.values()) >= 2:
        pvalues[:] = dunnett(*[vals[p] for p in others], control=vals[control],
                             alternative=alternative).pvalue

    x = np.arange(len(order))
    bp = ax.boxplot([vals[p] for p in order], positions=x, widths=0.6, showfliers=False,
                    patch_artist=True, medianprops=dict(color='black'), zorder=1)
    for patch, color in zip(bp['boxes'], ['white'] + ['lightgrey'] * len(others)):
        patch.set_facecolor(color)
        patch.set_edgecolor('black')

    rng = np.random.default_rng()
    for i, p in enumerate(order):
        ax.scatter(i + rng.uniform(-0.2, 0.2, len(vals[p])), vals[p],
                   color='black', s=8, alpha=0.6, zorder=3)

    # reference line at the control median
    if len(vals[control]):
        ax.axhline(np.median(vals[control]), color='grey', ls='--', lw=0.8, zorder=0)

    pooled = np.concatenate(list(vals.values()))
    if len(pooled):
        lo, hi = pooled.min(), pooled.max()
        span = (hi - lo) or 1
        for i, p in enumerate(others, start=1):
            ax.text(i, hi + 0.08 * span, _stars(pvalues[p]), ha='center', va='bottom')
        ax.text(-0.1, hi + 0.08 * span, unit_label, ha='center', va='bottom', fontsize=9)
        ax.set_ylim(lo - 0.05 * span if ymin is None else ymin, hi + 0.2 * span)

    ax.set_xticks(x)
    ax.set_xticklabels([labels.get(p, _short_label(p)) for p in order],
                       rotation=90, ha='center', fontsize=9)
    ax.set_ylabel(ylabel)
    ax.spines[['top', 'right']].set_visible(False)
    return pvalues


def _ecdf_panel(ax, table, col, order, control, labels, xlabel):
    """Cumulative distribution of a per-cell or per-spot value for each protein, control in black."""
    for i, p in enumerate(order):
        v = np.sort(table.loc[table['protein'] == p, col].dropna().to_numpy(dtype=float))
        if len(v):
            ax.step(v, np.arange(1, len(v) + 1) / len(v), where='post', lw=1,
                    color='black' if p == control else plt.cm.tab10(i - 1),
                    label=labels.get(p, _short_label(p)).replace('\n', ' '))
    values = table[col].dropna().to_numpy(dtype=float)
    if len(values):
        ax.set_xlim(*np.percentile(values, [0.5, 99.5]))
    ax.set_xlabel(xlabel)
    ax.set_ylabel('cumulative fraction')
    ax.spines[['top', 'right']].set_visible(False)


def detect_spots_per_cell(proteins, data, protein_names, minmass_threshold, bandpass_threshold,
                          tp_d=11, gauss_short=1, boxcar_long=7, projection='mean', frames=None,
                          tracked_cells_only=True, max_fovs=None, projections=None, db=None,
                          **locate_kwargs):
    """Spots in a projection of the tracking channel, counted per cell.

    For every FOV of the given proteins the tracking stack is downloaded from Allas and projected
    over frames (mean and SD), and spots are detected with trackpy.locate on the chosen projection.
    Spots are assigned to the cells of the Omnipose mask with the registration of the tracking
    data (affine fit of x, y to x_t_px, y_t_px of the localisations of the FOV).
    Figures are drawn from the result with plot_fov_spots and plot_spots_per_cell.

    proteins            protein names as in protein_names, in plotting order
    data                localisation table of 04_MIST_pipeline (uses x, y, x_t_px, y_t_px,
                        cell_id_int, mask_uuid, tiff_uuid, fov_mask_id, fov_uids, rep_label,
                        strain, experiment)
    protein_names       strain to protein name
    minmass_threshold   trackpy minmass, in intensity units of the projection
    bandpass_threshold  trackpy threshold (bandpass), in intensity units of the projection
    tp_d                trackpy diameter, odd integer
    gauss_short         trackpy noise_size
    boxcar_long         trackpy smoothing_size
    projection          'mean' or 'sd'
    frames              (first, last) frame range of the projection, slice convention; None: all
    tracked_cells_only  count only cells with trajectories in data; False: all cells of the mask
    max_fovs            first n FOVs per protein only; None: all
    projections         'projections' of an earlier result; projections found in it are reused
                        instead of downloading the stacks again
    db                  SMPP database; read from $SMPP_DATABASE if None
    **locate_kwargs     further trackpy.locate arguments (separation, percentile, ...)

    Returns a dict:
    cells        one row per cell: n_spots, area_px, protein, strain, rep_label, FOV ids
    spots        counted spots: trackpy columns (x = axis 0), size (mean of size_x and size_y),
                 signal_to_mass, x_t, y_t, cell_id_int, FOV ids
    fovs         one row per processed FOV: ids, n_cells, n_spots, registration (3 x 2 affine)
    projections  mean and SD projections keyed by (mask_uuid, frames)
    params       detection parameters and the protein order
    """
    if projection not in ('mean', 'sd'):
        raise ValueError(f"projection must be 'mean' or 'sd', not {projection!r}")

    tp.quiet(suppress=True)
    frames = None if frames is None else tuple(frames)
    projections = {} if projections is None else projections
    db = pd.read_csv(os.getenv('SMPP_DATABASE'), sep='\t', dtype=str) if db is None else db
    image_files = db[db['uuid_analysis'].isna()]
    mask_dir = os.getenv('SMPP_DATA_DIR') + '/analysis/masks_omni/'

    log_and_print(f'spot detection, {projection} projection, frames {frames or "all"}; trackpy: '
                  f'diameter {tp_d}, minmass {minmass_threshold}, threshold {bandpass_threshold}, '
                  f'noise_size {gauss_short}, smoothing_size {boxcar_long}, {locate_kwargs}')

    # localisations and FOVs of the selected proteins
    proteins = list(dict.fromkeys(proteins))
    strains = [s for s, p in protein_names.items() if p in proteins]
    locs = data.loc[data['strain'].isin(strains),
                    ['experiment', 'mask_uuid', 'tiff_uuid', 'fov_mask_id', 'fov_uids', 'rep_label',
                     'strain', 'cell_id_int', 'x', 'y', 'x_t_px', 'y_t_px']]
    fovs = locs.drop_duplicates('mask_uuid')[['experiment', 'mask_uuid', 'tiff_uuid', 'fov_mask_id',
                                              'fov_uids', 'rep_label', 'strain']].copy()
    fovs['protein'] = fovs['strain'].map(protein_names)

    missing = [p for p in proteins if p not in set(fovs['protein'])]
    if missing:
        log_and_print(f'no FOVs in data, not analysed: {missing}')
    proteins = [p for p in proteins if p not in missing]

    rank = {p: i for i, p in enumerate(proteins)}
    fovs = (fovs.assign(_rank=fovs['protein'].map(rank))
                .sort_values(['_rank', 'rep_label', 'fov_uids'])
                .drop(columns='_rank'))
    if max_fovs is not None:
        fovs = fovs.groupby('protein', sort=False).head(max_fovs)
    log_and_print(f'FOVs per protein: {fovs["protein"].value_counts().reindex(proteins).to_dict()}')

    params = dict(proteins=proteins, projection=projection, frames=frames, tp_d=tp_d,
                  minmass_threshold=minmass_threshold, bandpass_threshold=bandpass_threshold,
                  gauss_short=gauss_short, boxcar_long=boxcar_long,
                  tracked_cells_only=tracked_cells_only, locate_kwargs=locate_kwargs)

    locs_by_fov = locs.groupby('mask_uuid')
    cells_all, spots_all, fov_rows = [], [], []

    for i, (_, fov) in enumerate(fovs.iterrows(), start=1):
        progress = f'[{i}/{len(fovs)}]'
        fov_locs = locs_by_fov.get_group(fov['mask_uuid'])
        meta = fov[['protein', 'strain', 'rep_label', 'experiment', 'mask_uuid', 'fov_uids']].to_dict()

        # projection of the tracking stack, downloaded once per FOV and frame range
        key = (fov['mask_uuid'], frames)
        if key not in projections:
            print(f'{progress} {fov["protein"]}, {fov["fov_uids"]}: downloading the tracking stack')
            paths = image_files.loc[image_files['uuid_file'] == fov['tiff_uuid'], 'path'].unique()
            if len(paths) != 1:
                log_and_print(f'{progress} {fov["fov_uids"]}: {len(paths)} database entries for the '
                              f'tracking file {fov["tiff_uuid"]}, FOV skipped')
                continue
            bucket, name = ast.literal_eval(paths[0])
            with h5py.File(BytesIO(download_img_allas(bucket, name)), 'r') as h5:
                projections[key] = _projections(h5['ImageData'], frames)
        proj = projections[key][projection]

        # spots in the whole FOV, x and y swapped to the pipeline convention (x = axis 0)
        spots = tp.locate(proj, tp_d, minmass=minmass_threshold, threshold=bandpass_threshold,
                          noise_size=gauss_short, smoothing_size=boxcar_long, **locate_kwargs)
        spots = spots.rename(columns={'x': 'y', 'y': 'x'}).reset_index(drop=True)

        # spot to cell assignment through the mask registration of the tracking data
        mask = show_mask(mask_dir, fov['fov_mask_id'], imshow=False)
        A = _registration(fov_locs)
        xy_t = _image_to_mask(spots[['x', 'y']].to_numpy(dtype=float), A)
        r, c = np.floor(xy_t).astype(int).T
        inside = (r >= 0) & (r < mask.shape[0]) & (c >= 0) & (c < mask.shape[1])
        cell = np.zeros(len(spots), dtype=int)
        cell[inside] = mask[r[inside], c[inside]]
        spots = spots.assign(x_t=xy_t[:, 0], y_t=xy_t[:, 1], cell_id_int=cell)

        cell_ids = np.unique(mask[mask > 0])
        if tracked_cells_only:
            cell_ids = np.intersect1d(cell_ids, fov_locs['cell_id_int'].unique())
        spots = spots[np.isin(spots['cell_id_int'], cell_ids)].assign(**meta)

        areas = np.bincount(mask.ravel())
        cells = pd.DataFrame({
            'cell_id_int': cell_ids,
            'n_spots': spots['cell_id_int'].value_counts().reindex(cell_ids, fill_value=0).to_numpy(),
            'area_px': areas[cell_ids],
        }).assign(**meta)

        cells_all.append(cells)
        spots_all.append(spots)
        fov_rows.append({**meta, 'fov_mask_id': fov['fov_mask_id'], 'tiff_uuid': fov['tiff_uuid'],
                         'n_cells': len(cell_ids), 'n_spots': len(spots), 'registration': A})
        log_and_print(f'{progress} {fov["protein"]}, rep {fov["rep_label"]}, {fov["fov_uids"]}: '
                      f'{len(spots)} spots in {len(cell_ids)} cells')

    if not cells_all:
        raise ValueError('no FOV was processed')
    cells = pd.concat(cells_all, ignore_index=True)
    spots = pd.concat(spots_all, ignore_index=True)

    # spot measures as float, size and peak-to-integrated brightness
    numeric = [c for c in ('mass', 'size_x', 'size_y', 'ecc', 'signal', 'raw_mass', 'ep') if c in spots]
    spots[numeric] = spots[numeric].astype(float)
    spots['size'] = (spots['size_x'] + spots['size_y']) / 2
    spots['signal_to_mass'] = spots['signal'] / spots['mass']

    return {'cells': cells, 'spots': spots, 'fovs': pd.DataFrame(fov_rows),
            'projections': projections, 'params': params}


def plot_fov_spots(res, output_dir, proteins=None, max_fovs=None, spot_query=None, outlines=True,
                   dot_size=1, show=False, suffix=''):
    """Projection of each FOV with the counted spots (red) and the outlines of the counted cells,
    from a result of detect_spots_per_cell.

    res          result of detect_spots_per_cell
    output_dir   folder for the figures
    proteins     proteins to draw; None: all
    max_fovs     first n FOVs per protein only; None: all
    spot_query   pandas query on the spots table, e.g. 'mass > 40'; None: all spots
    outlines     draw the outlines of the counted cells
    dot_size     marker area of the spots, points^2
    show         show the images in the notebook; they are saved in any case
    suffix       appended to the file names
    """
    params = res['params']
    cells, spots = _filter_spots(res, spot_query)
    fovs = res['fovs']
    if proteins is not None:
        fovs = fovs[fovs['protein'].isin(proteins)]
    if max_fovs is not None:
        fovs = fovs.groupby('protein', sort=False).head(max_fovs)
    mask_dir = os.getenv('SMPP_DATA_DIR') + '/analysis/masks_omni/'
    today = datetime.today().strftime('%Y-%m-%d')

    for i, (_, fov) in enumerate(fovs.iterrows(), start=1):
        proj = res['projections'][(fov['mask_uuid'], params['frames'])][params['projection']]
        mask = show_mask(mask_dir, fov['fov_mask_id'], imshow=False)
        fov_cells = cells.loc[cells['mask_uuid'] == fov['mask_uuid'], 'cell_id_int'].to_numpy()
        fov_spots = spots[spots['mask_uuid'] == fov['mask_uuid']]

        title = (f'{fov["protein"]}, {fov["fov_uids"]}: '
                 f'{len(fov_spots)} spots in {len(fov_cells)} cells')
        save_path = os.path.join(output_dir,
                                 f'{today}_spots_{params["projection"]}_{_file_tag(fov["protein"])}'
                                 f'_rep{fov["rep_label"]}_{fov["mask_uuid"][:8]}{suffix}.svg')
        _plot_fov_spots(proj, fov_spots, mask, fov_cells, fov['registration'], title, save_path,
                        outlines, show, dot_size)
        log_and_print(f'[{i}/{len(fovs)}] image saved in {save_path}')


def plot_spots_per_cell(res, output_dir, control='MukB_AB1157', unit='fov', alternative='two-sided',
                        measures=('mass', 'signal', 'size', 'ecc', 'signal_to_mass'), labels=None,
                        spot_query=None, suffix=''):
    """Spots per cell and spot measures of each protein against a control, from a result of
    detect_spots_per_cell. One value per FOV or sample (mean spots per cell, median of each
    spot measure) is compared with the control by Dunnett's test, as in the perturbation
    strength quantification of 04_MIST_pipeline.

    res          result of detect_spots_per_cell
    output_dir   folder for the figures
    control      protein the others are compared with
    unit         'fov': one value per FOV; 'sample': one value per biological replicate
                 (rep_label), cells and spots of all its FOVs pooled
    alternative  alternative hypothesis of the Dunnett test
    measures     spot measures next to spots per cell: trackpy columns (mass, signal, ecc,
                 raw_mass, ...), size and signal_to_mass
    labels       protein to tick label; default: text in parentheses, else the name
    spot_query   pandas query on the spots table, e.g. 'mass > 40'; spots per cell are
                 recounted from the remaining spots; None: all spots
    suffix       appended to the file names

    Returns a dict:
    units     one row per FOV or sample: spots_per_cell, n_cells and the median of each measure
    pvalues   Dunnett p-values, one row per protein, one column per value
    summary   median of the unit values per protein, with the numbers of units and cells
    """
    if unit not in ('fov', 'sample'):
        raise ValueError(f"unit must be 'fov' or 'sample', not {unit!r}")

    labels = {} if labels is None else labels
    params = res['params']
    cells, spots = _filter_spots(res, spot_query)
    today = datetime.today().strftime('%Y-%m-%d')
    tag = f'{params["projection"]}_{unit}{suffix}'

    order = [control] + [p for p in params['proteins'] if p != control]
    order = [p for p in order if p in set(cells['protein'])]
    if control not in order:
        raise ValueError(f'no cells of the control {control}')

    # one value per FOV or per sample: mean number of spots per cell, median of each spot measure
    keys, unit_label = {'fov': (['protein', 'rep_label', 'mask_uuid', 'fov_uids'], 'FOV'),
                        'sample': (['protein', 'rep_label'], 'sample')}[unit]
    measures = list(measures)
    units = (cells.groupby(keys, sort=False)
                  .agg(spots_per_cell=('n_spots', 'mean'), n_cells=('n_spots', 'size'))
                  .reset_index()
                  .merge(spots.groupby(keys, sort=False)[measures].median().reset_index(),
                         on=keys, how='left'))
    cols = ['spots_per_cell'] + measures
    per_cell = cells.assign(spots_per_cell=cells['n_spots'])

    settings = (f'{params["projection"]} projection, diameter {params["tp_d"]}, '
                f'minmass {params["minmass_threshold"]}, threshold {params["bandpass_threshold"]}, '
                f'{params["locate_kwargs"]}')
    if spot_query:
        settings += f', spots: {spot_query}'
    log_and_print(f'spots per cell and spot measures, {unit_label} level; {settings}')

    # spots per cell, as in the perturbation strength quantification
    fig, ax = plt.subplots(figsize=(4.5, 5))
    _unit_panel(ax, units, 'spots_per_cell', order, control, alternative, labels, unit_label,
                f'spots per cell, {params["projection"]} projection ({unit_label})', ymin=0)
    plt.tight_layout()
    save_svg = os.path.join(output_dir, f'{today}_spots_per_cell_{tag}.svg')
    plt.savefig(save_svg, format='svg', bbox_inches='tight')
    log_and_print(f'image saved in {save_svg}')
    plt.show()
    plt.close()

    # spot measures next to spots per cell: one value per unit (top), all cells or spots (bottom)
    fig, axes = plt.subplots(2, len(cols), figsize=(3.2 * len(cols), 9), squeeze=False)
    pvalues = {}
    for j, col in enumerate(cols):
        is_count = col == 'spots_per_cell'
        pvalues[col] = _unit_panel(axes[0, j], units, col, order, control, alternative, labels,
                                   unit_label,
                                   f'{MEASURE_LABELS.get(col, col)}\n'
                                   f'({unit_label} {"mean" if is_count else "median"})',
                                   ymin=0 if is_count else None)
        _ecdf_panel(axes[1, j], per_cell if is_count else spots, col, order, control, labels,
                    f'{MEASURE_LABELS.get(col, col)}\n(per {"cell" if is_count else "spot"})')
    axes[1, 0].legend(fontsize=7, frameon=False)
    fig.suptitle(settings, fontsize=9)
    plt.tight_layout()
    save_svg = os.path.join(output_dir, f'{today}_spots_measures_{tag}.svg')
    plt.savefig(save_svg, format='svg', bbox_inches='tight')
    log_and_print(f'image saved in {save_svg}')
    plt.show()
    plt.close()

    pvalues = pd.DataFrame(pvalues)
    summary = units.groupby('protein')[cols].median().reindex(order)
    summary.insert(0, f'n_{unit_label}', units.groupby('protein').size().reindex(order))
    summary.insert(1, 'n_cells', units.groupby('protein')['n_cells'].sum().reindex(order))
    log_and_print(f'medians of the {unit_label} values\n{summary.round(3).to_string()}')
    log_and_print(f'Dunnett p-values against {control}, {unit_label} level\n{pvalues.round(4).to_string()}')

    return {'units': units, 'pvalues': pvalues, 'summary': summary}


    