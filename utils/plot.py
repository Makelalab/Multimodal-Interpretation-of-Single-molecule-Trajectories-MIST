import numpy as np
import pandas as pd
import seaborn as sns
import os
import ipywidgets as widgets

from scipy import stats
from ipywidgets import Button, Layout, interactive, fixed
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.ndimage import label, find_objects
from scipy.stats import gaussian_kde
from skimage import measure
from datetime import datetime
from pathlib import Path
from seaborn.axisgrid import JointGrid

from utils.xml_writer import get_exps_meta_from_xml
from utils.logging import setup_logger, log_and_print, save_as_pickle
from utils.get_features import get_area, to_PC_raw





def show_mask(directory, mask_choice, imshow=True):
    
    if mask_choice[-4:] == '.png':
        #print('png')
        m = Image.open(Path(directory)/mask_choice)  
        m = np.array(m)
        shfld = np.arange(10, np.max(m)+10)
        np.random.shuffle(shfld)

        mm = np.where(m == 0, 0, m)
        for i in range(1, np.max(m)):
            mm = np.where(m == i, shfld[i], mm)

        if imshow:
            plt.imshow(mm, cmap = 'Blues')
            plt.show()    
    
    if mask_choice[-4:] == '.npy':
        #print('npy')
        m_arr = np.load(Path(directory)/mask_choice, allow_pickle=True)
        m = m_arr.item()
        m = m['masks']
        shfld = np.arange(10, np.max(m)+10)
        np.random.shuffle(shfld)

        mm = np.where(m == 0, 0, m)
        for i in range(1, np.max(m)):
            mm = np.where(m == i, shfld[i], mm)

        if imshow:
            plt.imshow(mm, cmap = 'Blues')
            plt.show()    
            
    return m

def locs_preview_contours(locs_y, locs_x, color, mask, title, size=(15, 15)):
    fig, ax = plt.subplots(figsize=size)
    plt.scatter(locs_y, locs_x, 
                c=color, 
                s=1, 
                # alpha=0.7, 
                cmap='viridis')
    plt.axis('scaled')
    # plt.show()

    
    
    # fig, ax = plt.subplots()
    # ax.imshow(m, cmap=plt.cm.gray)
    for i in range(np.max(mask)):
        m = (mask==i)
        contours = measure.find_contours(m, 0.5)
        for contour in contours:
            ax.plot(contour[:, 1], contour[:, 0], linewidth=0.5, color='r')
        ax.axis('image')
        ax.set_xticks([])
        ax.set_yticks([])
    
    plt.title(title)
    plt.show()


def locs_preview_contours_splots(locs_y, locs_x, color, mask, title,
                         ax=None, size=(15, 15), show=True):
    # Create ax only if caller didn't provide one
    if ax is None:
        fig, ax = plt.subplots(figsize=size)  # size only relevant here [web:2]
    else:
        fig = ax.figure

    sc = ax.scatter(locs_y, locs_x, c=color, s=1, cmap='viridis')
    ax.set_aspect('equal', adjustable='box')

    for i in range(int(np.max(mask))):
        m = (mask == i)
        contours = measure.find_contours(m, 0.5)
        for contour in contours:
            ax.plot(contour[:, 1], contour[:, 0], linewidth=0.5, color='r')

    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title)

    if show and ax is not None and fig is not None:
        # If you're in a notebook, this is usually optional; kept to match your pattern.
        plt.show()
        return
    return ax  # always return ax so it can be used in subplots

def locs_preview_contours_sc(locs_y, locs_x, color, mask, title, size=(15, 15), smooth=0):
    from scipy.interpolate import splprep, splev
    fig, ax = plt.subplots(figsize=size)
    plt.scatter(locs_y, locs_x, 
                c=color, 
                s=3, 
                cmap='viridis')
    plt.axis('scaled')

    for i in range(1, np.max(mask) + 1):  # Ensure iteration covers all object indices
        m = (mask == i)
        contours = measure.find_contours(m, 0.5)
        for contour in contours:

            # Smooth the contour using B-spline interpolation
            if len(contour) >= 4:  # Need at least 4 points to perform B-spline interpolation
                x = contour[:, 1]
                y = contour[:, 0]

                # Fit B-spline - Degree of spline (k=3) for cubic spline
                tck, u = splprep([x, y], s=smooth)
                u_new = np.linspace(u.min(), u.max(), len(x) * 2)  # More points for smoothness
                x_new, y_new = splev(u_new, tck)

                ax.plot(x_new, y_new, linewidth=0.5, color='r')
            else:
                # Fallback to non-smoothed plot if not enough points
                ax.plot(contour[:, 1], contour[:, 0], linewidth=0.5, color='r')

        ax.axis('image')
        ax.set_xticks([])
        ax.set_yticks([])

    plt.title(title)
    plt.show()
 



def annotate_mask(mask, size=(15, 15)):
    mask = np.flipud(mask)

    # Get unique non-zero values in the mask
    unique_values = np.unique(mask)
    unique_non_zero_values = unique_values[unique_values != 0]
    
    # Create colormap with shuffled non-zero colors
    cmap = plt.cm.get_cmap('tab20', len(unique_non_zero_values))
    non_zero_colors = cmap(np.arange(cmap.N))
    np.random.shuffle(non_zero_colors)
    
    # Insert black color for zero value at the beginning
    colors = np.vstack([[0, 0, 0, 1], non_zero_colors])
    
    # Create a custom colormap
    custom_cmap = ListedColormap(colors)
    
    # Prepare to plot the mask
    plt.figure(figsize=size)  # Adjust width and height to suit your needs
    plt.imshow(mask, cmap=custom_cmap, interpolation='none')
    
    # Iterate through each unique value to label each specific region connected with the same value
    for unique_value in np.unique(mask):
        if unique_value == 0:
            continue  # Skip background
    
        # Create a binary mask for the current unique value
        current_value_mask = (mask == unique_value)
    
        # Label the connected components in this binary mask
        labeled_array, num_features = label(current_value_mask)
    
        # Process each connected region for the current value
        for region_num in range(1, num_features + 1):
            # Obtain slice object for the connected component
            slice_x, slice_y = find_objects(labeled_array == region_num)[0]
    
            # Calculate the centroid to place the label
            centroid_x = (slice_x.start + slice_x.stop - 1) / 2
            centroid_y = (slice_y.start + slice_y.stop - 1) / 2
    
            # Place the label on the plot at the centroid
            plt.text(centroid_y, centroid_x, unique_value, ha='center', va='center', color='red')
    
    # plt.colorbar()
    plt.axis('off')
    
    plt.show()

def locs_preview_contours_sc_edges(locs_y, locs_x, color, mask, title, size=(15, 15), smooth=0, output_path=''):
    from scipy.interpolate import splprep, splev
    fig, ax = plt.subplots(figsize=size)
    sns.lineplot(x=locs_y, y=locs_x, 
                 sort=False,
                 # hue=color, 
                 legend=False,
                # s=3, 
                # cmap='viridis',
            )
    plt.axis('scaled')

    for i in range(1, np.max(mask) + 1):  # Ensure iteration covers all object indices
        m = (mask == i)
        contours = measure.find_contours(m, 0.5)
        for contour in contours:

            # Smooth the contour using B-spline interpolation
            if len(contour) >= 4:  # Need at least 4 points to perform B-spline interpolation
                x = contour[:, 1]
                y = contour[:, 0]

                # Fit B-spline - Degree of spline (k=3) for cubic spline
                tck, u = splprep([x, y], s=smooth)
                u_new = np.linspace(u.min(), u.max(), len(x) * 2)  # More points for smoothness
                x_new, y_new = splev(u_new, tck)

                ax.plot(x_new, y_new, linewidth=0.5, color='r')
            else:
                # Fallback to non-smoothed plot if not enough points
                ax.plot(contour[:, 1], contour[:, 0], linewidth=0.5, color='r')

        ax.axis('image')
        ax.set_xticks([])
        ax.set_yticks([])

    plt.title(title)
    save_path = os.path.join(output_path, f'{datetime.today().strftime('%Y-%m-%d')}_{title}.svg')
    plt.savefig(save_path)
    print(f'image saved in {save_path}')
    plt.show()




def manual_frame_range(fovs_list, frame_range, fov_n, ranges_tuple):
    
    ranges_dict = ranges_tuple[0]
    # all_fovs_locs 
    
    all_fovs_locs = fovs_list
    file = all_fovs_locs[fov_n][2]#.split('/')[-1]
    print(file)
    s_all_tracks = all_fovs_locs[fov_n][0] 

    by_frame = s_all_tracks.groupby('frame').agg({'frame':'count', 
                                            'mass':'median', 
                                            'size_x':'median', 
                                            'size_y':'median',
                                            'ecc':'median',
                                            'signal':'median', 
                                            'raw_mass':'median', 
                                            'ep':'median',
                                            # 'track_length':'median', 
                                            # 'Dapp_log':'median', 
                                            # 'intensity_2ch_by_track':'median',
                                           }).rename(columns={'frame':'locs_in_frame'})

    # Function to plot data with average and error
    def plot_with_average_and_error(ax, data, column, window_size=10):
        # Compute rolling mean and rolling standard deviation
        rolling_mean = data[column].rolling(window=window_size, center=True).mean()
        rolling_std = data[column].rolling(window=window_size, center=True).std()
        
        # Plot on the given axis
        ax.plot(data.index, rolling_mean, label=f'{column} Average')
        ax.fill_between(data.index, rolling_mean - rolling_std, rolling_mean + rolling_std, alpha=0.3)
        ax.set_title(column)
        ax.set_xlim(data.index[0], data.index[-1])  # Limit x-axis
    
    # Subset the DataFrame to the first n frames
    subset_by_frame = by_frame.iloc[frame_range[0]:frame_range[1]]

    # Create a figure with 10 subplots (adjust rows x columns)
    num_plots = len(subset_by_frame.columns)
    cols = 4
    rows = (num_plots + cols - 1) // cols  # Compute number of rows needed
    
    fig, axes = plt.subplots(rows, cols, figsize=(10, 5))
    axes = axes.flatten()  # Flatten the axes array to easily iterate
    
    # Loop through the columns, plot each one in a different subplot
    for i, column in enumerate(subset_by_frame.columns):
        plot_with_average_and_error(axes[i], subset_by_frame, column, window_size=200)
    
    # Hide any unused subplots
    for i in range(num_plots, len(axes)):
        fig.delaxes(axes[i])
    
    # Adjust layout for better visualization
    
    plt.tight_layout()
    plt.show()
  

    
    button = widgets.Button(description="set frame range")
    output = widgets.Output()
    
    display(button, output)
    
    def on_button_clicked(b):
        with output:
            
            # s_all_tracks = s_all_tracks[s_all_tracks['frame']>=frame_range[0]]
            # s_all_tracks = s_all_tracks[s_all_tracks['frame']<=frame_range[1]]
            ranges_dict[file]=frame_range
            print(f'frame range for FOV {file} is set to: {frame_range}')
    
    button.on_click(on_button_clicked)


def ridges_side_by_side(data, output_directory, width=12, as_svg=False):
    def ridge_tracks_vs_locs_save(df, filename, as_svg):
        df = df.reset_index()
        Temp_data = df[["mask_uuid", "comment", "Dapp_log"]].copy()
        Temp_data["Density_coor_id"] = Temp_data["mask_uuid"] + '_' + Temp_data["comment"]
        for i in range(Temp_data.shape[0]):
            Temp_data.loc[i, "Density_coor_id"] = Temp_data.loc[i, "Density_coor_id"][:8] + '-' + Temp_data.loc[i, "Density_coor_id"][-11:-3]
        Plot_data = Temp_data[["Density_coor_id", "Dapp_log"]].copy()
        pal = sns.cubehelix_palette(10, rot=-.25, light=.7)
        
        g = sns.FacetGrid(Plot_data, row="Density_coor_id", hue="Density_coor_id", aspect=4, height=2, palette=pal)
        g.map_dataframe(sns.histplot, x="Dapp_log", kde=True, stat="density", bins=30, kde_kws={"bw_adjust": .5})
        # g.refline(y=0, linewidth=2, linestyle="-", color=None, clip_on=False)
    
        for ax in g.axes.flat:
            ax.spines['bottom'].set_color('black')
            ax.spines['bottom'].set_linewidth(1)  # normal thickness
        
        def label(x, color, label):
            ax_ = plt.gca()
            ax_.text(.02, .8, label, ha="left", va="top", transform=ax_.transAxes)
    
        g.set(ylim=(0, 1.8))
        g.map(label, "Dapp_log")
        g.figure.subplots_adjust(hspace=0.1)
        g.set_titles("")
        g.despine(bottom=False, left=True)
        
        g.savefig(filename)
        if as_svg:
            save_path = os.path.join(output_directory.selected_path, f"{filename[:-4]}_{datetime.today().strftime('%Y-%m-%d')}.svg")
            plt.savefig(save_path)
            print(f'image saved in {save_path}')

        plt.close(g.fig)
    
    df1 = data
    df2 = data.reset_index().groupby(['mask_uuid', 'cell_id_int', 'particle'], as_index=False).agg({'Dapp_log':'first', 'comment':'first'})

    left_path = os.path.join(output_directory.selected_path, 'ridge_left.png')
    right_path = os.path.join(output_directory.selected_path, 'ridge_right.png')
    
    ridge_tracks_vs_locs_save(df1, left_path, as_svg)
    ridge_tracks_vs_locs_save(df2, right_path, as_svg)
    
    # Now load the saved plots and display side-by-side
    left_img = plt.imread(left_path)
    right_img = plt.imread(right_path)

    # Remove the PNG files
    os.remove(left_path)
    os.remove(right_path)
    
    aspect = left_img.shape[0] / left_img.shape[1]
    w = width 
    
    fig, axs = plt.subplots(1, 2, figsize=(w, w/2*aspect)) #  figsize=()
    axs[0].imshow(left_img)
    axs[0].axis('off')
    axs[0].set_title('Non-aggregated')
    
    axs[1].imshow(right_img)
    axs[1].axis('off')
    axs[1].set_title('Aggregated by particle')
    
    plt.tight_layout()
    plt.show()


def plot_all_locs(data, masks_directory, color = 'Dapp_log'):
    directory = masks_directory
    for i in data['fov_mask_id'].unique():
        m = show_mask(directory, i, imshow=False)
        
        locs_subset = data.loc[data['fov_mask_id']==i]
        locs_y = locs_subset['y_t']
        locs_x = locs_subset['x_t']
        title = locs_subset.loc[:,'comment'][0] if len(locs_subset['comment'].unique())==1 else 'smth went wrong'
        locs_preview_contours(locs_y, locs_x, locs_subset[color], m, title)


def plot_slow_fast(data, masks_directory):
    for i in data['fov_mask_id'].unique():
        m = show_mask(masks_directory, i, imshow=False)
        locs_subset = data[data['fov_mask_id'] == i]
        title = locs_subset['comment'].unique()[0] if len(locs_subset['comment'].unique()) == 1 else 'smth went wrong'
        
        low_dapp_subset = locs_subset[locs_subset['Dapp'] <= locs_subset['Dapp'].quantile(0.3)]
        high_dapp_subset = locs_subset[locs_subset['Dapp'] >= locs_subset['Dapp'].quantile(0.7)]
        
        locs_preview_contours(low_dapp_subset['y_t'], low_dapp_subset['x_t'], low_dapp_subset['Dapp_log'], m, f'Lowest 30% Dapp - {title}')
        locs_preview_contours(high_dapp_subset['y_t'], high_dapp_subset['x_t'], high_dapp_subset['Dapp_log'], m, f'Highest 30% Dapp - {title}')


def plot_track_length(aggregated_by_track):
    for i in aggregated_by_track['comment'].unique():
        aggregated_by_track.loc[(aggregated_by_track['comment']==i), 'track_length'].hist(bins=50, 
                                                                        cumulative=-1, 
                                                                        density=True, 
                                                                        histtype='step', 
                                                                        label=str(i),
                                                                       )
    plt.ylabel('1-CDF')
    plt.xlabel('track length')
    plt.yscale('log')
    plt.legend()
    sns.move_legend(plt.gca(), 'upper left', bbox_to_anchor=(1, 1), title=None)
    plt.show()


def plot_Dapp_vs_tlength(aggregated_by_track):
    from scipy import stats
    for i in aggregated_by_track['comment'].unique():
    
        tl = aggregated_by_track.loc[aggregated_by_track['comment']==i]['track_length']
        dl = aggregated_by_track.loc[aggregated_by_track['comment']==i]['Dapp_log']
        corr = stats.spearmanr(tl, dl)
        
        values = np.vstack([tl, dl])
        kernel = stats.gaussian_kde(values)(values)
        
        sns.scatterplot(
            data=aggregated_by_track.loc[aggregated_by_track['comment']==i],
            x='track_length', y='Dapp_log',
            c=kernel,
            cmap="viridis",
            # kind='kde', fill=True, 
            alpha=0.7,
        )
        
        sns.kdeplot(
            data=aggregated_by_track.loc[aggregated_by_track['comment']==i],
            x='track_length', y='Dapp_log',
            levels=5,
            alpha=0.2,
        )
    
        plt.xlim(right=tl.quantile(0.98), left=8)
        plt.title(f'{i} \n corr={np.round(corr.correlation, 2)}, p={np.round(corr.pvalue, 4)}')
        plt.show()


def plot_D_overlay(aggregated_by_track):
    ax=sns.kdeplot(aggregated_by_track, x='Dapp_log', hue='comment', fill=True, common_norm=False, # palette='crest',
       alpha=.5, linewidth=0,)
    sns.move_legend(ax, 'upper left', bbox_to_anchor=(1, 1), title=None)
    plt.show()



def plot_PC_locs(coords_df, 
                 title='', 
                 color='Blues', 
                 size=1, 
                 fig_size=(10, 10), 
                 transparency=0.7,
                ):
    '''
    - takes PC-transformed coordinates and plots scatter (AKA density map)
    - input df has to contain 'pc0' and 'pc1' columns (output from to_PC_raw)
    - title is any string, empty by default
    - color is matplotlib cmap, 'Blues' by default
        
    '''
    
    values = np.vstack([coords_df['pc0'], coords_df['pc1']])
    kernel = stats.gaussian_kde(values)(values)
    
    fig, ax = plt.subplots(figsize=fig_size)
    sns.scatterplot(
    data=coords_df,
    x='pc0', y='pc1',
    c=kernel,
    cmap=color,
    s=size,
    alpha=transparency,
    )
    
    ax.set_aspect('equal', adjustable='box')
    plt.title(title)
    
    plt.show()
    plt.close()


def density_for_feat_range(path_to_file, feature, lower, upper, pixel_um=0.106):
    """
    Plots density maps for defined ranges of selected feature.
    
    - works with single file
    - currently only support plotting for area or Dapp range 
    - assumes pixel size of 0.106 micron, unless specified 

    
    path_to_file : path to file as a string, or from widgets
                   path_to_file=os.path.join(fc.selected_path, chooser_w.value[0])
                   
    feature      : 'area_um_sq' or 'Dapp_log'

    example call:
    from utils.plot import density_for_feat_range
    density_for_feat_range(path_to_file=os.path.join(fc.selected_path, chooser_w.value[0]),                        
                   feature='Dapp_log', 
                   lower=0,
                   upper=0.4,
                  )

    
    """
   
    df = pd.read_csv(path_to_file)
    df['experiment'] = path_to_file[-19:-11] # assumes "tracks_exp_uid42e42_a_uid42e42.csv"-style naming  
    print(path_to_file)
    print(df['experiment'].unique())
    
    # human readable fov id
    df['fov_uids'] = df['experiment']+'_'+df['comment'] 
    
    df.rename(columns={'x_t':'x_t_px', 'y_t':'y_t_px'}, inplace=True)
    
    
    tracks_gb = df.groupby(['experiment', 'mask_uuid', 'cell_id_int', 'particle'])
    cells_gb = df.groupby(['experiment', 'mask_uuid', 'cell_id_int'])
    log_and_print(f'\n{df.shape[0]} locs loaded')
    log_and_print(f'columns: {df.columns} ')
    
    coords = df[['experiment', 
                 'mask_uuid', 
                 'cell_id_int', 
                 'particle', 
                 'fov_mask_id', 
                 'x_t_px', 
                 'y_t_px', 
                 'comment']].copy()
    coords['fov_uids'] = coords['experiment']+'_'+coords['comment']


    # get features
    space = pd.DataFrame()
    
    space['comment']=tracks_gb.agg({'comment':'first'})
    space['experiment']=tracks_gb.agg({'experiment':'first'})
    space['fov_mask_id']=tracks_gb.agg({'fov_mask_id':'first'})
    space['fov_uids']=tracks_gb.agg({'fov_uids':'first'})
    space['Dapp_log']=tracks_gb.agg({'Dapp_log':'first'})
    
    space['area_um_sq']=cells_gb.apply(get_area, pixel=pixel_um).apply(pd.Series)
    
    coords.set_index(['experiment', 'mask_uuid', 'cell_id_int', 'particle'], inplace=True)
    coords[feature]=space[feature]

    if feature=='area_um_sq':
        plt.hist(coords.groupby(coords.index.droplevel('particle')).agg({'area_um_sq':'first'}), 
                 bins=30, color='skyblue', edgecolor='black')
        plt.title('Cell area distribution')
        plt.xlabel('Area (um²)')
        plt.ylabel('n cells')

        plt.axvline(x=lower, color='blue', linestyle='--')
        plt.axvline(x=upper, color='red', linestyle='--')

        plt.show()

    
    elif feature=='Dapp_log':   
        plt.hist(coords.groupby(coords.index).agg({'Dapp_log':'first'}), 
                 bins=30, color='skyblue', edgecolor='black')
        plt.title(r'D$_{app}$ distribution')
        plt.xlabel(r'D$_{app}$')
        plt.ylabel(r'n tracks')

        plt.axvline(x=lower, color='blue', linestyle='--')
        plt.axvline(x=upper, color='red', linestyle='--')

        plt.show()
        
    proceed = input("is that the range you wanted? press 'y' to proceed with plotting")

    if proceed == 'y':
        # scatter
        coords_fov = coords[(coords[feature]>lower)&(coords[feature]<upper)].copy()

        coords_fov.reset_index(inplace=True)
        pcs = coords_fov.groupby(['experiment', 
                               'mask_uuid', 
                               'cell_id_int']).apply(to_PC_raw, 
                                                  pixel=pixel_um, 
                                                  absPC=False)
        print("coords_fov.groupby(['experiment', 'mask_uuid', 'cell_id_int']).apply(to_PC_raw)")
        
        coords_fov[['pc0', 'pc1']] = pcs.reset_index(drop=True)
        title = f'Locs with {feature} in range ({lower},{upper})'
        plot_PC_locs(coords_fov, title=title, size=5, transparency=1)

        # marginal distributions
        for dim, label in zip(['pc0', 'pc1'], 
                              ['normalized length', 'normalized width']):
            
            plt.hist(coords_fov[dim], 
                     bins=30, color='skyblue', edgecolor='black')
            plt.xlabel(f'{dim}, {label}')
            plt.ylabel('n localizations') 
            plt.show()
        
        print(f'resulting coords: {coords_fov.shape}, {coords_fov.columns}')
        display(coords_fov.head())
        return coords_fov
        
    else:
        print('rerun the function with different range')
        return 



def plot_2nd_ch_FOV_scatter(fluo, 
                            fig_size=(8, 4), 
                            color_data='value_corr_norm_f',
                            color_map ='viridis',
                           ):
    '''
    fluo:           2nd channel data as pandas df
    fig_size:       figure size in inches
    color_data:     one of ['value_norm', 'd_edge', 'check0', 'check1', 'value_corr_norm_f']
    color_map:      matplotlib cmap
    
    '''
    plt.figure(figsize=fig_size)
    sns.scatterplot(data = fluo, 
                x = 'x_t',
                y = 'y_t',
                hue = color_data, # 'value_norm', 'd_edge', 'check0', 'check1', 'value_corr_norm_f'
                s=3, 
                palette=color_map,
                legend=False,
                edgecolor='none',
                )
    plt.axis('scaled')
    plt.show()
    plt.close()



def plot_2nd_ch_overspill_debug(fluo, 
                            fig_size=(8, 12), 
                            color_map='Greys',
                            marker_size=3,
                           ):
    '''
    fluo:           2nd channel data as pandas df
    fig_size:       figure size in inches
    color_map:      matplotlib cmap
    
    '''
    #'value_corr_norm_f'
    fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(fig_size))
    
    sns.scatterplot(data=fluo, x='x_t', y='y_t', hue='value_norm', 
                    s=marker_size, palette=color_map, legend=False, edgecolor='none', ax=ax1)
    ax1.axis('scaled')
    ax1.set_title('norm')
    
    sns.scatterplot(data=fluo, x='x_t', y='y_t', hue='value_corr_norm', 
                    s=marker_size, palette=color_map, legend=False, edgecolor='none', ax=ax2)
    ax2.axis('scaled')
    ax2.set_title('corr_norm')

    sns.scatterplot(data=fluo, x='x_t', y='y_t', hue='value_corr_norm_f', 
                    s=marker_size, palette=color_map, legend=False, edgecolor='none', ax=ax3)
    ax3.axis('scaled')
    ax3.set_title('corr_norm_filtered')

    sns.scatterplot(data=fluo, x='x_t', y='y_t', hue='value', 
                    s=marker_size, palette=color_map, legend=False, edgecolor='none', ax=ax4)
    ax4.axis('scaled')
    ax4.set_title('original')
    
    plt.tight_layout()
    plt.show()
    plt.close()




def plot_pc_scatter_with_alpha(df, df_masks, column_name='value_corr_norm_f', marker_size=10, alpha_scale=0.42):
    """
    Plot PC-transformed 2nd channel as scatter on mask scatter.
    
    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame with fluorescence data (must contain 'pc0_raw', 'pc1_raw', and column_name)
        
    column_name : str, default='value_corr_norm_f'
        Column name to use for alpha transparency and color mapping
        
    marker_size : int, default=10
        Marker size for scatter plots
        
    alpha_scale : float, default=0.42
        Scaling factor for alpha values (multiplied by column values)
    """

    
    fig, ax = plt.subplots()
    
    # plot masks using seaborn with constant alpha
    sns.scatterplot(
        data=df_masks,
        x='pc0_raw', y='pc1_raw',
        color='gray',
        s=marker_size,
        alpha=0.7,
        legend=False,
        edgecolors='none',
        ax=ax
    )
    
    # plot fluos using matplotlib scatter with alpha from column_name
    alphas = np.where(np.isnan(df[column_name]), 0, df[column_name]*alpha_scale)
    # makes pixels where column_name is nan alpha 0 (transparent)
    ax.scatter(
        df['pc0_raw'], df['pc1_raw'],
        c=df[column_name],
        cmap='hot',
        s=marker_size,
        alpha=alphas,
        edgecolors='none'
    )
    
    ax.set_aspect('equal', adjustable='box')
    plt.title('all FOVs together')
    plt.show()
    plt.close()




def plot_pc_scatter_with_kde(
    two_ch_df,
    masks_df,
    column_name='value_corr_norm_f',
    marker_size=20,
    alpha_scatter=0.25,
    cmap='Blues',
    mask_alpha=0.1,
    mask_color='gray',
    kde_levels=7,
    kde_color='blue',
    kde_alpha=0.75,
    kde_linewidth=2.0,
    title=''
    ):
    
    """
    Plot PC-transformed 2nd channel as scatter with masks and weighted KDE isolines.
    
    Parameters
    ----------
    two_ch_df : pandas.DataFrame
        DataFrame with fluorescence data (must contain 'pc0_raw', 'pc1_raw', and column_name)
    masks_df : pandas.DataFrame
        DataFrame with mask data (must contain 'pc0_raw', 'pc1_raw')
    column_name : str, default='value_corr_norm_f'
        Column name to use for coloring and KDE weighting
    marker_size : int, default=20
        Marker size for scatter plots
    alpha_scatter : float, default=0.25
        Alpha transparency for fluorescence scatter plot
    cmap : str, default='Blues'
        Colormap for fluorescence scatter plot
    mask_alpha : float, default=0.1
        Alpha transparency for mask scatter plot
    mask_color : str, default='gray'
        Color for mask scatter plot
    kde_levels : int, default=7
        Number of contour levels for KDE
    kde_color : str, default='blue'
        Color for KDE contours
    kde_alpha : float, default=0.75
        Alpha transparency for KDE contours
    kde_linewidth : float, default=2.0
        Line width for KDE contours
    title : str, default='all FOVs together'
        Plot title
    """

    from scipy.stats import gaussian_kde
    
    fig, ax = plt.subplots()
    
    # plot masks using seaborn with constant alpha
    sns.scatterplot(
        data=masks_df,
        x='pc0_raw', y='pc1_raw',
        color=mask_color,
        s=marker_size,
        alpha=mask_alpha,
        legend=False,
        edgecolors='none',
        ax=ax
    )
    
    # plot fluos using matplotlib scatter
    ax.scatter(
        two_ch_df['pc0_raw'], two_ch_df['pc1_raw'],
        c=two_ch_df[column_name],
        cmap=cmap,
        s=marker_size,
        alpha=alpha_scatter,
        edgecolors='none'
    )
    
    # KDE isolines for column_name
    valid_mask = ~np.isnan(two_ch_df[column_name])
    x_valid = two_ch_df.loc[valid_mask, 'pc0_raw'].values
    y_valid = two_ch_df.loc[valid_mask, 'pc1_raw'].values
    z_valid = two_ch_df.loc[valid_mask, column_name].values
    
    # Prepare grid
    x_min, x_max = x_valid.min(), x_valid.max()
    y_min, y_max = y_valid.min(), y_valid.max()
    xx, yy = np.mgrid[x_min:x_max:100j, y_min:y_max:100j]
    positions = np.vstack([xx.ravel(), yy.ravel()])
    
    # Weighted KDE (requires scipy >= 1.10)
    kde = gaussian_kde(np.vstack([x_valid, y_valid]), weights=z_valid)
    f = np.reshape(kde(positions).T, xx.shape)
    
    # Plot weighted KDE contours
    contours = ax.contour(
        xx, yy, f,
        levels=kde_levels,
        colors=kde_color,
        alpha=kde_alpha,
        linewidths=kde_linewidth
    )
    
    ax.set_aspect('equal', adjustable='box')
    plt.title(title)
    plt.show()
    plt.close()



def plot_heatmap_with_mask_contour(
    two_ch_df,
    masks_df,
    column_name='value_corr_norm_f',
    bins=42,
    cmap='inferno',
    gaussian_sigma=0.84,
    otsu_threshold_scale=0.84,
    contour_color='red',
    title=''
    ):
    """
    Plot averaged values as heatmap with mask contour overlay.
    
    Parameters
    ----------
    two_ch_df : pandas.DataFrame
        DataFrame with fluorescence data (must contain 'pc0_raw', 'pc1_raw', and column_name)
    masks_df : pandas.DataFrame
        DataFrame with mask data (must contain 'pc0_raw', 'pc1_raw')
    column_name : str, default='value_corr_norm_f'
        Column name to use for heatmap weighting
    bins : int, default=42
        Number of bins for 2D histogram
    cmap : str, default='inferno'
        Colormap for heatmap
    gaussian_sigma : float, default=0.84
        Sigma for Gaussian filter applied to mask histogram
    otsu_threshold_scale : float, default=0.84
        Scaling factor for Otsu threshold
    contour_color : str, default='red'
        Color for mask contour
    title : str, default='Heatmap with Mask Contour'
        Plot title
    """
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy.ndimage import gaussian_filter
    from skimage.filters import threshold_otsu
    
    fig, ax = plt.subplots()
    
    # drop nans
    mask_valid = ~np.isnan(two_ch_df[column_name].values)
    x = two_ch_df['pc0_raw'].values[mask_valid]
    y = two_ch_df['pc1_raw'].values[mask_valid]
    values = two_ch_df[column_name].values[mask_valid]
    
    range_x = x.max() - x.min()
    range_y = y.max() - y.min()
    
    max_range = max(range_x, range_y)
    pad = 0.1 * max_range
    
    center_x = (x.max() + x.min()) / 2
    center_y = (y.max() + y.min()) / 2
    
    xmin, xmax = center_x - (max_range / 2 + pad), center_x + (max_range / 2 + pad)
    ymin, ymax = center_y - (max_range / 2 + pad), center_y + (max_range / 2 + pad)
    
    xbins = np.linspace(xmin, xmax, bins)
    ybins = np.linspace(ymin, ymax, bins)
    
    heatmap, xedges, yedges = np.histogram2d(x, y, bins=[xbins, ybins], weights=values)
    heatmap = heatmap.T  # transpose for imshow
    
    ax.imshow(
        heatmap,
        extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]],
        origin='lower',
        cmap=cmap,
        aspect='auto'
    )
    
    # Get mask histogram for contour
    mx = masks_df['pc0_raw'].values
    my = masks_df['pc1_raw'].values
    mask_hist, _, _ = np.histogram2d(mx, my, bins=[xbins, ybins])
    
    mask_hist = gaussian_filter(mask_hist, sigma=gaussian_sigma)
    thresh = threshold_otsu(mask_hist[mask_hist > 0]) * otsu_threshold_scale
    ax.contour(
        (xedges[:-1] + xedges[1:]) / 2,
        (yedges[:-1] + yedges[1:]) / 2,
        mask_hist.T,
        levels=[thresh],
        colors=contour_color
    )
    
    ax.set_aspect('equal', adjustable='box')
    plt.title(title)
    plt.show()
    plt.close()



def plot_kde_profiles(
    two_ch_df,
    x_column='pc0_raw',
    weight_column='value_corr_norm_f',
    group_column='cell_id_int',
    kde_kernel=0.63,
    individual_alpha=0.15,
    average_linewidth=3,
    average_color='steelblue',
    figsize=(8, 4),
    xlabel=None,
    ylabel='Density (weighted by value_norm)',
    title='KDE Profiles'
    ):
    """
    Plot KDE profiles with individual cell lines and weighted average.
    
    Parameters
    ----------
    two_ch_df : pandas.DataFrame
        DataFrame with fluorescence data (must contain x_column, weight_column, and group_column)
    x_column : str, default='pc0_raw'
        Column name for x-axis
    weight_column : str, default='value_corr_norm_f'
        Column name for KDE weighting
    group_column : str, default='cell_id_int'
        Column name for grouping individual lines
    kde_kernel : float, default=0.63
        KDE bandwidth adjustment (bw_adjust parameter)
    individual_alpha : float, default=0.15
        Alpha transparency for individual cell KDE lines
    average_linewidth : float, default=3
        Line width for average KDE line
    average_color : str, default='steelblue'
        Color for average KDE line
    figsize : tuple, default=(8, 4)
        Figure size (width, height)
    xlabel : str, optional
        X-axis label. If None, uses x_column name
    ylabel : str, default='Density (weighted by value_norm)'
        Y-axis label
    title : str, default='KDE Profiles'
        Plot title
    """
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    plt.figure(figsize=figsize)
    
    # Plot KDE lines for each group with alpha
    sns.kdeplot(
        data=two_ch_df,
        x=x_column,
        weights=weight_column,
        hue=group_column,
        bw_adjust=kde_kernel,
        common_norm=False,
        fill=False,
        alpha=individual_alpha,
        legend=False,
    )
    
    # Plot averaged KDE line for all data combined, thicker and alpha 1
    sns.kdeplot(
        data=two_ch_df,
        x=x_column,
        weights=weight_column,
        bw_adjust=kde_kernel,
        common_norm=False,
        fill=False,
        color=average_color,
        linewidth=average_linewidth,
        alpha=1,
        legend=False,
    )
    
    plt.xlabel(xlabel if xlabel is not None else x_column)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.show()



def joint_scatter_kde_with_marginals(
    df: pd.DataFrame,
    x: str,
    y: str,
    hue: str,
    ) -> JointGrid:

    
    """Scatter + 2D KDE + marginal KDEs with legend below the plot."""
    g = sns.JointGrid(
        data=df,
        x=x,
        y=y,
        hue=hue,
        height=7,
        ratio=5,
    )

    # joint: scatter + 2D KDE
    sns.scatterplot(
        data=df,
        x=x,
        y=y,
        hue=hue,
        alpha=0.3,
        ax=g.ax_joint,
    )
    sns.kdeplot(
        data=df,
        x=x,
        y=y,
        hue=hue,
        levels=3,
        alpha=0.5,
        ax=g.ax_joint,
        fill=False,
        warn_singular=False,
        legend=False,
    )

    # marginals: 1D KDEs
    sns.kdeplot(
        data=df,
        x=x,
        hue=hue,
        common_norm=False,
        fill=True,
        alpha=0.3,
        ax=g.ax_marg_x,
        legend=False,
    )
    sns.kdeplot(
        data=df,
        y=y,
        hue=hue,
        common_norm=False,
        fill=True,
        alpha=0.3,
        ax=g.ax_marg_y,
        legend=False,
    )

    # legend below, centered, vertical, no title
    sns.move_legend(
        g.ax_joint,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.1),
        ncol=1,
        title=None,
    )

    plt.tight_layout()
    return g



def plot_embedding(emb_x, emb_y, f_color, figsize=(15, 8), output_folder=''):
    # plots scatter all fovs
    
    plt.style.use('dark_background')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
    sns.scatterplot(x=emb_x, y=emb_y, hue=f_color, s=1, palette='hsv', ax=ax1, alpha=0.5, legend=True, edgecolor='none')
    
    # Fix legend marker size
    handles, labels = ax1.get_legend_handles_labels()
    for handle in handles:
        handle.set_markersize(8)  
    ax1.legend(handles, labels, loc='best')
    
    sns.kdeplot(x=emb_x, y=emb_y, fill=True, ax=ax2, cmap='inferno', levels=10)

    plt.tight_layout()

    save_path = os.path.join(output_folder, f'{datetime.today().strftime('%Y-%m-%d')}_emb_{f_color.name}.svg')
    plt.savefig(save_path)
    print(f'image saved in {save_path}')
    
    plt.show()

def plot_embedding_density_alpha(emb_x, emb_y, f_color, figsize=(15, 8), output_folder='', xlim=None, ylim=None, colormap='gist_rainbow', no_axes=False, markersize=4, density_alpha = (0.1, 0.75)):
    """
    Plot UMAP embeddings with density-dependent alpha transparency.
    
    Parameters:
    -----------
    emb_x : array-like
        X-axis coordinates for embedding
    emb_y : array-like
        Y-axis coordinates for embedding
    f_color : Series or array-like
        Color mapping variable (with .name attribute for filename)
    figsize : tuple
        Figure size (width, height)
    output_folder : str
        Directory to save the output image
    xlim : tuple or None
        X-axis limits (xmin, xmax). If None, uses all data
    ylim : tuple or None
        Y-axis limits (ymin, ymax). If None, uses all data
    """
    
    plt.style.use('dark_background')
    fig, ax = plt.subplots(figsize=figsize)
    
    # Compute point density using kernel density estimation
    from scipy.stats import gaussian_kde
    
    # Create a combined array for density calculation
    xy = np.vstack([emb_x, emb_y])
    kde = gaussian_kde(xy)
    density = kde(xy)**2
    
    # Normalize density to [0.1, 0.75] for alpha values
    density_normalized = (density_alpha[0] + 
                          (density - density.min()) / 
                          (density.max() - density.min()) * 
                          (density_alpha[1] - density_alpha[0]))
    
    # Convert categorical colors to numeric indices
    if pd.api.types.is_categorical_dtype(f_color) or f_color.dtype == 'object':
        color_codes, color_labels = pd.factorize(f_color)
        c_values = color_codes
    else:
        c_values = f_color
    
    # Create scatter plot with density-dependent alpha
    scatter = ax.scatter(emb_x, emb_y, c=c_values, s=markersize, cmap=colormap, 
                        alpha=density_normalized, edgecolor='none')
    
    # Add colorbar with categorical labels
    cbar = plt.colorbar(scatter, ax=ax, pad=0.02, shrink=0.4)
    if pd.api.types.is_categorical_dtype(f_color) or f_color.dtype == 'object':
        # Set colorbar ticks to match categorical values
        cbar.set_ticks(np.arange(len(color_labels)))
        cbar.set_ticklabels(color_labels, fontsize=14)
    cbar.set_label(f_color.name if hasattr(f_color, 'name') else 'Color', rotation=270, labelpad=20)
    
    # Set axis limits if provided
    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)

    if no_axes:
        ax.axis('off')
    plt.tight_layout()
    
    # Save figure
    save_path = os.path.join(output_folder, f'{datetime.today().strftime("%Y-%m-%d")}_emb_{f_color.name if hasattr(f_color, "name") else "plot"}.svg')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'Image saved to {save_path}')
    
    plt.show()


def plot_embedding_da_peaks(
    emb_x, emb_y, f_color=None, protein=None, target=None,
    figsize=(15, 8), output_folder='', xlim=None, ylim=None,
    colormap='gist_rainbow', no_axes=False, markersize=4,
    density_alpha=(0.1, 0.75), peak_marker_size=100,
    peak_marker_alpha=0.8, label_fontsize=8
    ):
    """
    Plot UMAP embeddings with density-dependent alpha transparency.

    If f_color is None, points are colored by the same normalized density
    used for the alpha transparency.

    Parameters
    ----------
    emb_x, emb_y : array-like
        Embedding coordinates.
    f_color : Series, array-like, or None
        Variable used for point colors. If None, point colors represent
        normalized point density.
    protein : Series or None
        Optional protein category used for KDE peak detection.
    target : Series or None
        Optional target labels associated with each protein.
    """

    import os
    from datetime import datetime

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from scipy.stats import gaussian_kde

    plt.style.use("default")
    plt.rcParams["svg.fonttype"] = "none"

    emb_x = np.asarray(emb_x)
    emb_y = np.asarray(emb_y)

    fig, ax = plt.subplots(figsize=figsize)

    # ------------------------------------------------------------------
    # Overall point density
    # ------------------------------------------------------------------
    xy = np.vstack([emb_x, emb_y])
    kde = gaussian_kde(xy)
    density = kde(xy) ** 2

    density_min = density.min()
    density_max = density.max()

    if np.isclose(density_max, density_min):
        density_normalized = np.full_like(density, np.mean(density_alpha))
        density_color = np.zeros_like(density)
    else:
        density_normalized = (
            density_alpha[0]
            + (density - density_min) / (density_max - density_min)
            * (density_alpha[1] - density_alpha[0])
        )
        density_color = (density - density_min) / (density_max - density_min)

    # ------------------------------------------------------------------
    # Color handling
    # ------------------------------------------------------------------
    is_categorical = (
        f_color is not None
        and (
            isinstance(f_color, pd.Series)
            and (
                pd.api.types.is_categorical_dtype(f_color)
                or f_color.dtype == "object"
            )
        )
    )

    if f_color is None:
        c_values = density_color
        colorbar_label = "Normalized density"
        color_labels = None

    elif is_categorical:
        color_codes, color_labels = pd.factorize(f_color)
        c_values = color_codes
        colorbar_label = (
            f_color.name if hasattr(f_color, "name") else "Color"
        )

    else:
        c_values = np.asarray(f_color)
        colorbar_label = (
            f_color.name if hasattr(f_color, "name") else "Color"
        )
        color_labels = None

    # ------------------------------------------------------------------
    # Main scatter
    # ------------------------------------------------------------------
    scatter = ax.scatter(
        emb_x,
        emb_y,
        c=c_values,
        s=markersize,
        cmap=colormap,
        alpha=density_normalized,
        edgecolor="none",
        rasterized=True,
    )

    cbar = plt.colorbar(
        scatter,
        ax=ax,
        pad=0.02,
        shrink=0.4,
    )

    if is_categorical:
        cbar.set_ticks(np.arange(len(color_labels)))
        cbar.set_ticklabels(color_labels, fontsize=14)

    cbar.set_label(
        colorbar_label,
        rotation=270,
        labelpad=20,
    )

    if xlim is not None:
        ax.set_xlim(xlim)

    if ylim is not None:
        ax.set_ylim(ylim)

    if no_axes:
        ax.axis("off")

    # ------------------------------------------------------------------
    # KDE peaks for each protein
    # ------------------------------------------------------------------
    if protein is not None and target is not None:
        df = pd.DataFrame(
            {
                "emb_x": emb_x,
                "emb_y": emb_y,
                "protein": protein,
                "target": target,
            }
        )

        y_range = (
            ylim[1] - ylim[0]
            if ylim is not None
            else df["emb_y"].max() - df["emb_y"].min()
        )

        for prot_val in df["protein"].dropna().unique():
            prot_mask = df["protein"] == prot_val

            prot_x = df.loc[prot_mask, "emb_x"].to_numpy()
            prot_y = df.loc[prot_mask, "emb_y"].to_numpy()

            # gaussian_kde requires enough non-degenerate observations
            if len(prot_x) < 3:
                continue

            prot_xy = np.vstack([prot_x, prot_y])

            try:
                prot_kde = gaussian_kde(prot_xy)
            except np.linalg.LinAlgError:
                continue

            prot_density = prot_kde(prot_xy) ** 2
            peak_idx = np.argmax(prot_density)

            peak_x = prot_x[peak_idx]
            peak_y = prot_y[peak_idx]

            ax.scatter(
                peak_x,
                peak_y,
                s=peak_marker_size,
                c="white",
                marker="o",
                alpha=peak_marker_alpha,
                edgecolors="black",
                linewidth=1.5,
                zorder=10,
            )

            targ_val = df.loc[prot_mask, "target"].iloc[peak_idx]
            label_text = f"{prot_val}\n{targ_val}"

            ax.text(
                peak_x,
                peak_y - 0.02 * y_range,
                label_text,
                ha="center",
                va="top",
                fontsize=label_fontsize,
                fontweight="bold",
            )

    ax.set_aspect('equal', adjustable='box')
    plt.tight_layout()

    color_name = (
        "density"
        if f_color is None
        else f_color.name if hasattr(f_color, "name") else "plot"
    )

    save_path = os.path.join(
        output_folder,
        f"{datetime.today().strftime('%Y-%m-%d')}_emb_{color_name}.svg",
    )

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight",
    )

    print(f"Image saved to {save_path}")
    plt.show()

def plot_embedding_da_dc_peaks(emb_x, emb_y, figsize=(15, 8), 
                           output_folder='', xlim=None, ylim=None, colormap='plasma', 
                           no_axes=False, markersize=4, density_alpha=(0.1, 0.75),
                           raster=False):
    """
    Plot UMAP embeddings with density-dependent alpha transparency.
    Adds big markers at KDE peaks for each 'protein' category with labels (if provided).
    
    Parameters:
    -----------
    emb_x : array-like
        X-axis coordinates for embedding
    emb_y : array-like
        Y-axis coordinates for embedding
    f_color : Series or array-like
        Color mapping variable (with .name attribute for filename)
    protein : Series or None
        Categorical 'protein' column (optional)
    target : Series or None
        'target' column for labels (optional)
    peak_marker_size : float, default 200
    peak_marker_alpha : float, default 0.8
    label_fontsize : int, default 12
    """

    from scipy.stats import gaussian_kde
    
    plt.style.use('default')
    plt.rcParams["svg.fonttype"] = "none"   # keep text as text in SVG

    fig, ax = plt.subplots(figsize=figsize)
    ax.set_aspect('equal', 'box')
    
    # Main density alpha (unchanged)
    xy = np.vstack([emb_x, emb_y])
    kde = gaussian_kde(xy)
    density = kde(xy)**2
    density_normalized = (density_alpha[0] + 
                          (density - density.min()) / 
                          (density.max() - density.min()) * 
                          (density_alpha[1] - density_alpha[0]))
    
    # Main scatter (unchanged)
    scatter = ax.scatter(emb_x, emb_y, c=density, s=markersize, cmap=colormap, 
                         alpha=density_normalized, edgecolor='none', rasterized=raster)
    
    
    plt.tight_layout()
    save_path = os.path.join(output_folder, f'{datetime.today().strftime("%Y-%m-%d")}_emb_cdensity.svg')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'Image saved to {save_path}')
    plt.show()

    

def plot_embedding_da_cluster_labels(
    emb_x, emb_y, f_color, protein=None, target=None, figsize=(15, 8),
    output_folder='', xlim=None, ylim=None, colormap='gist_rainbow',
    no_axes=False, markersize=4, density_alpha=(0.1, 0.75),
    peak_marker_size=100, peak_marker_alpha=0.8, label_fontsize=8,
    label_color_map=None, raster=False,
):
    import matplotlib.pyplot as plt
    import pandas as pd
    import numpy as np
    from scipy.stats import gaussian_kde
    from datetime import datetime
    import os
    from matplotlib.colors import ListedColormap, BoundaryNorm

    plt.style.use('default')
    plt.rcParams["svg.fonttype"] = "none"   # keep text as text in SVG
    fig, ax = plt.subplots(figsize=figsize)

    # Fast binned density proxy
    bins = 300  # adjust (100–300 typical)
    H, xedges, yedges = np.histogram2d(emb_x, emb_y, bins=bins)
    
    # Map each point to its bin
    ix = np.clip(np.digitize(emb_x, xedges) - 1, 0, H.shape[0] - 1)
    iy = np.clip(np.digitize(emb_y, yedges) - 1, 0, H.shape[1] - 1)
    dens = H[ix, iy].astype(float)
    
    # Normalize to alpha safely
    dmin, dmax = dens.min(), dens.max()
    if dmax > dmin:
        density_normalized = density_alpha[0] + (dens - dmin) / (dmax - dmin) * (density_alpha[1] - density_alpha[0])
    else:
        density_normalized = np.full_like(emb_x, (density_alpha[0] + density_alpha[1]) / 2.0, dtype=float)
    

    if label_color_map is not None:
        labels_sorted = sorted(label_color_map.keys())  # e.g. sorted protein names
        label_to_code = {label: i for i, label in enumerate(labels_sorted)}
    
        # map the actual f_color values (protein names) -> integer codes
        c_values = np.asarray([label_to_code[v] for v in f_color])
    
        cmap = ListedColormap([label_color_map[k] for k in labels_sorted])
        bounds = np.arange(-0.5, len(labels_sorted) + 0.5, 1)
        norm = BoundaryNorm(bounds, cmap.N)
    
        scatter = ax.scatter(
            emb_x, emb_y, c=c_values, s=markersize,
            cmap=cmap, norm=norm,
            alpha=density_normalized, edgecolor='none',
            rasterized=raster,
        )
    
        cbar = plt.colorbar(scatter, ax=ax, pad=0.02, shrink=0.4)
        cbar.set_ticks(np.arange(len(labels_sorted)))
        cbar.set_ticklabels(labels_sorted)
    else:
        if pd.api.types.is_categorical_dtype(f_color) or f_color.dtype == 'object':
            color_codes, color_labels = pd.factorize(f_color)
            c_values = color_codes
        else:
            c_values = f_color

        scatter = ax.scatter(
            emb_x, emb_y, c=c_values, s=markersize,
            cmap=colormap, alpha=density_normalized, edgecolor='none'
        )

        cbar = plt.colorbar(scatter, ax=ax, pad=0.02, shrink=0.4)
        if pd.api.types.is_categorical_dtype(f_color) or f_color.dtype == 'object':
            cbar.set_ticks(np.arange(len(color_labels)))
            cbar.set_ticklabels(color_labels)

    cbar.set_label(f_color.name if hasattr(f_color, 'name') else 'Color', rotation=270, labelpad=20)
    ax.set_aspect('equal', adjustable='box')
    plt.tight_layout()
    save_path = os.path.join(output_folder, f'{datetime.today().strftime("%Y-%m-%d")}_emb.svg')
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    print(f'Image saved to {save_path}')
    plt.show()




def plot_emb_single(emb_x, emb_y, 
                    all_emb_x, all_emb_y, 
                    title, 
                    figsize=(5, 5), 
                    output_folder='', 
                    ax=None, 
                    isolines=True, 
                   ):
    # plots by FOV, density over general outlines 
    plt.style.use('default')
    # fig, ax1 = plt.subplots(figsize=figsize)
    owns_fig = ax is None
    if owns_fig:
        fig, ax = plt.subplots(figsize=figsize)
        
    sns.kdeplot(x=emb_x, y=emb_y, ax=ax, fill=True, legend=False, edgecolor='none', color = 'gray') # 'RdYlBu'
    if isolines:
        sns.kdeplot(x=all_emb_x, y=all_emb_y, fill=False, ax=ax, alpha=1, levels = 5, linewidths = 0.75, color='red')
    
    ax.axis('off')
    plt.title(title)
    plt.tight_layout()

    # save_path = os.path.join(output_folder, f'{datetime.today().strftime('%Y-%m-%d')}_semb_{title}.svg')
    # plt.savefig(save_path)
    # print(f'image saved in {save_path}')
    
    
    # plt.show()


def plot_emb_diff(x1, y1, x2, y2,
                   title='',
                   figsize=(5, 5),
                   gridsize=200,
                   bw_method=None,
                   isolines=False, # =(X, Y, Z),
                   isoline_levels=5,
                   isoline_color='gray',
                   isoline_lw=0.75,
                   output_folder='',
                   ax=None,
                   cmap='RdBu_r'):
    plt.style.use('default')
    owns_fig = ax is None
    if owns_fig:
        fig, ax = plt.subplots(figsize=figsize)

    xmin = min(x1.min(), x2.min())
    xmax = max(x1.max(), x2.max())
    ymin = min(y1.min(), y2.min())
    ymax = max(y1.max(), y2.max())

    xx, yy = np.mgrid[xmin:xmax:gridsize*1j, ymin:ymax:gridsize*1j]
    grid = np.vstack([xx.ravel(), yy.ravel()])

    def norm_kde(x, y):
        kde = gaussian_kde(np.vstack([x, y]), bw_method=bw_method)
        z = kde(grid).reshape(xx.shape)
        return z / z.sum()

    z1 = norm_kde(x1, y1)
    z2 = norm_kde(x2, y2)
    diff = z2 - z1

    vmax = np.abs(diff).max()
    im = ax.imshow(diff.T, origin='lower', extent=[xmin, xmax, ymin, ymax],
                   cmap=cmap, vmin=-vmax, vmax=vmax, aspect='auto', rasterized=True,)
    ax.set_aspect('equal', adjustable='box')

    if isolines:
        X, Y, Z = isolines
        ax.contour(X, Y, Z, levels=isoline_levels,
                   colors=isoline_color, linewidths=isoline_lw)

    ax.axis('off')
    ax.set_title(title)

    if owns_fig:
        cax = ax.inset_axes(
            # [1.02, 0.15, 0.03, 0.70],  # left, bottom, width, height in axes fraction
            [0.80, 0.35, 0.025, 0.50],  # left, bottom, width, height in axes fraction
            transform=ax.transAxes
        )
        fig.colorbar(im, cax=cax)
        plt.tight_layout()

    save_svg = os.path.join(
        output_folder,
        f"{datetime.today().strftime('%Y-%m-%d')}_rb_{title}.svg"
            )

    plt.savefig(save_svg, format="svg", bbox_inches="tight")
    
    log_and_print(f"image saved in {save_svg}")
        
    return diff



    

def plot_embedding_iter(emb_x, emb_y, f_color, title='', figsize=(15, 8), save=False):
    plt.style.use('dark_background')
    # saves the plots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
    sns.scatterplot(x=emb_x, y=emb_y, s=2, palette='Set3', hue=f_color, ax=ax1, legend=False, edgecolor='none', alpha=0.75) # 'RdYlBu'
    sns.kdeplot(x=emb_x, y=emb_y, fill=True, ax=ax2, cmap='inferno', alpha=0.75, levels = 10)
    
    ax1.axis('off')
    ax2.axis('off')
    plt.title(title)
    plt.tight_layout()

    if save:
        plt.savefig('/scratch/project_2009817/SMP_python_images/Taras/temp_output/' + title)
    plt.show()


def plot_top10_interactions_upset(inters_symmetric, cluster='', output=''):
    """
    Plot an UpSet plot for the 10 strongest pairwise interactions and return
    feature names ranked by how often they appear in those top 10 interactions.

    Parameters
    ----------
    inters_symmetric : pandas.DataFrame or numpy.ndarray
        Symmetric pairwise interaction matrix. If a DataFrame is provided,
        its index/columns are used as feature names. If a numpy array is provided,
        features are named by integer indices converted to strings.

    Returns
    -------
    ranked_features : list[str]
        Feature names ranked by how often they appear in the top 10 interactions.
    """

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from upsetplot import UpSet, from_memberships

    # Convert to DataFrame if needed
    if isinstance(inters_symmetric, pd.DataFrame):
        M = inters_symmetric.copy()
        M.index = M.index.astype(str)
        M.columns = M.columns.astype(str)
    else:
        M = pd.DataFrame(inters_symmetric)
        M.index = M.index.astype(str)
        M.columns = M.columns.astype(str)

    # Keep only upper triangle to avoid duplicates and diagonal
    upper_mask = np.triu(np.ones(M.shape, dtype=bool), k=1)

    pairs = (
        M.where(upper_mask)
         .stack()
         .rename("interaction")
         .reset_index()
    )

    pairs.columns = ["feature_1", "feature_2", "interaction"]

    # Select top 10 interactions by absolute strength
    top10 = (
        pairs.assign(abs_interaction=pairs["interaction"].abs())
             .sort_values("abs_interaction", ascending=False)
             .head(10)
    )

    # Each row is one pairwise interaction
    memberships = top10[["feature_1", "feature_2"]].values.tolist()

    upset_data = from_memberships(
        memberships,
        data=top10["abs_interaction"].values
    )

    # Plot
    plt.figure(figsize=(10, 6))

    upset = UpSet(
        upset_data,
        subset_size="sum",
        show_counts=False,
        sort_by="cardinality",
    )

    upset.plot()

    plt.suptitle("Top 10 Pairwise Interactions", y=1.02)

    save_svg = os.path.join(
        output,
        f"{datetime.today().strftime('%Y-%m-%d')}_SHAPinters_cl_{cluster}_upset.svg"
    )

    plt.savefig(save_svg, format="svg", bbox_inches="tight")
    
    log_and_print(f"image saved in {save_svg}")
    
    plt.show()

    # Rank features by frequency of appearance in top 10 interactions
    ranked_features = (
        pd.concat([top10["feature_1"], top10["feature_2"]])
          .value_counts()
          .index
          .astype(str)
          .tolist()
    )

    return ranked_features



# Royer graph

def plot_id_vs_acc_minmax(
    x,
    y_mean,
    y_min,
    y_max,
    labels=None,
    xlabel="Intrinsic dimension (TwoNN)",
    ylabel="MLP validation accuracy",
    title=None,
):
    """Plot mean accuracy vs intrinsic dimension with min/max error bars.

    Parameters
    ----------
    x : array-like
        X coordinates (e.g. intrinsic dimensions).
    y_mean : array-like
        Mean accuracy values.
    y_min : array-like
        Minimum accuracy values across splits.
    y_max : array-like
        Maximum accuracy values across splits.
    labels : list of str, optional
        Text labels for each point.
    xlabel, ylabel, title : str, optional
        Axis labels and title.
    """
    x = np.asarray(x)
    y_mean = np.asarray(y_mean)
    y_min = np.asarray(y_min)
    y_max = np.asarray(y_max)

    # asymmetric errors: distance from mean to min/max
    yerr_lower = y_mean - y_min
    yerr_upper = y_max - y_mean
    yerr = np.vstack([yerr_lower, yerr_upper])

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.errorbar(
        x,
        y_mean,
        yerr=yerr,
        fmt="_",
        linestyle="none",
        color="black",
        markersize=5, 
        capsize=0, 
        markerfacecolor="black", 
        markeredgecolor="black",
    )

    if labels is not None:
        for xi, yi, lbl in zip(x, y_mean, labels):
            ax.text(xi, yi, lbl, fontsize=8, ha="left", va="bottom")

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title is not None:
        ax.set_title(title)

    # show only bottom and left axes
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.yaxis.set_ticks_position("left")
    ax.xaxis.set_ticks_position("bottom")

    fig.tight_layout()
    return ax



def precompute_kde_grid(df, x_col, y_col, bw=None, gridsize=200, padding=0.05):
    # Extract data
    x = df[x_col].to_numpy()
    y = df[y_col].to_numpy()
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]; y = y[mask]
    xy = np.vstack([x, y])

    # Fit KDE
    kde = gaussian_kde(xy, bw_method=bw)

    # Grid extents with small padding
    xmin, xmax = x.min(), x.max()
    ymin, ymax = y.min(), y.max()
    xr = xmax - xmin; yr = ymax - ymin
    xmin -= padding * xr; xmax += padding * xr
    ymin -= padding * yr; ymax += padding * yr

    xi = np.linspace(xmin, xmax, gridsize)
    yi = np.linspace(ymin, ymax, gridsize)
    X, Y = np.meshgrid(xi, yi)

    positions = np.vstack([X.ravel(), Y.ravel()])
    Z = kde(positions).reshape(X.shape)

    # Normalize for consistent levels across plots
    Zmax = Z.max()
    if Zmax > 0:
        Z = Z / Zmax

    return X, Y, Z

def default_kde_levels(Z, n_levels=5, method="linear"):
    if method == "linear":
        return np.linspace(0.1, 0.9, n_levels)  # change to taste
    elif method == "quantile":
        z = Z[np.isfinite(Z) & (Z > 0)]
        return np.quantile(z, np.linspace(0.5, 0.95, n_levels))
    else:
        raise ValueError("Unknown method for levels.")


def plot_feature_heatmap_binned(df, x_col="x", y_col="y", value_col="feature",
                                nx=50, ny=50, ax=None, cmap="viridis",
                                alpha=True, overlay_contours=None,
                                contour_levels=None, contour_kwargs=None, show_colorbar=True):
    if ax is None:
        fig, ax = plt.subplots()

    x_bins = np.linspace(df[x_col].min(), df[x_col].max(), nx + 1)
    y_bins = np.linspace(df[y_col].min(), df[y_col].max(), ny + 1)

    df = df.copy()
    df["x_bin"] = pd.cut(df[x_col], bins=x_bins, include_lowest=True)
    df["y_bin"] = pd.cut(df[y_col], bins=y_bins, include_lowest=True)

    grouped = df.groupby(["x_bin", "y_bin"], observed=False)[value_col]
    mean_vals = grouped.mean()
    sem_vals = grouped.sem()
    count_vals = grouped.count()

    # FIX: build a proper 2D grid (ny x nx) indexed by actual bin position,
    # instead of scattering fixed-size markers at bin centers.
    # This guarantees every bin is drawn at its true geometric size,
    # regardless of local point density or outlier-driven bin width.
    mean_grid = np.full((ny, nx), np.nan)
    sem_grid = np.full((ny, nx), np.nan)
    count_grid = np.zeros((ny, nx))

    x_bin_idx = mean_vals.index.get_level_values("x_bin").codes
    y_bin_idx = mean_vals.index.get_level_values("y_bin").codes

    valid = (x_bin_idx >= 0) & (y_bin_idx >= 0)
    mean_grid[y_bin_idx[valid], x_bin_idx[valid]] = mean_vals.values[valid]
    sem_grid[y_bin_idx[valid], x_bin_idx[valid]] = sem_vals.values[valid]
    count_grid[y_bin_idx[valid], x_bin_idx[valid]] = count_vals.values[valid]

    # empty bins -> NaN, rendered as white via set_bad
    mean_grid = np.where(count_grid > 0, mean_grid, np.nan)

    cmap_obj = plt.get_cmap(cmap).copy()
    cmap_obj.set_bad(color="white")

    norm = plt.Normalize(vmin=np.nanmin(mean_grid), vmax=np.nanmax(mean_grid))

    im = ax.imshow(
        mean_grid,
        origin="lower",
        extent=[x_bins[0], x_bins[-1], y_bins[0], y_bins[-1]],
        aspect="equal",
        cmap=cmap_obj,
        norm=norm,
    )

    if alpha:
        # map per-pixel alpha from SEM: higher SEM (less certain) -> more transparent.
        # bins with a single point have SEM = NaN (undefined) -> treat as fully opaque,
        # since a single observation is still real data, just without variance info.
        finite_sem = sem_grid[np.isfinite(sem_grid)]
        sem_min = finite_sem.min() if finite_sem.size else 0.0
        sem_max = finite_sem.max() if finite_sem.size else 1.0
        sem_norm = (sem_grid - sem_min) / (sem_max - sem_min + 1e-12)
        alpha_grid = np.where(count_grid > 0, 1.0 - sem_norm, 0.0)
        alpha_grid = np.nan_to_num(alpha_grid, nan=1.0)
        alpha_grid = np.clip(alpha_grid, 0.0, 1.0)
        im.set_alpha(alpha_grid)

    if show_colorbar:
        plt.colorbar(im, ax=ax, label=f"Mean {value_col}")

    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    ax.set_title(f"Mean {value_col} with alpha from SEM" if alpha
                 else f"Mean {value_col}")

    if overlay_contours is not None:
        X, Y, Z = overlay_contours
        levels = contour_levels if contour_levels is not None else default_kde_levels(Z, n_levels=5)
        ck = dict(colors="red", linewidths=0.75, alpha=1)
        if contour_kwargs:
            ck.update(contour_kwargs)
        ax.contour(X, Y, Z, levels=levels, **ck)

    return ax


def plot_ridge(space, aggregation_idx="target", value="Dapp_log",
               order=None, output_dir=None):
    """Ridge plot of `value` densities, one row per `aggregation_idx` group.

    aggregation_idx: e.g. 'fov_uids', 'strain', 'protein', 'target'
    order: custom row order; defaults to sorted unique groups
    output_dir: if given, the figure is saved there as <date>_ridge.svg
    """
    if order is None:
        order = sorted(space[aggregation_idx].unique())

    pal = sns.cubehelix_palette(len(order), rot=-.25, light=.7)

    with sns.axes_style("white", rc={"axes.facecolor": (0, 0, 0, 0)}):
        g = sns.FacetGrid(space,
                          row=aggregation_idx,
                          hue=aggregation_idx,
                          aspect=10,
                          height=0.9,
                          palette=pal,
                          row_order=order,
                          hue_order=order)

    # Draw the densities: filled curve, then a white outline on top
    g.map(sns.kdeplot, value,
          bw_adjust=.5, clip_on=False,
          fill=True, alpha=1, linewidth=1.5)
    g.map(sns.kdeplot, value, clip_on=False, color="w", lw=2, bw_adjust=.5)

    # Reference line at y=0
    g.refline(y=0, linewidth=2, linestyle="-", color=None, clip_on=False)

    # Label each row in axes coordinates
    def label(x, color, label):
        ax = plt.gca()
        ax.text(0, .2, label, fontweight="bold", color="black",
                ha="left", va="center", transform=ax.transAxes)

    g.map(label, value)

    # Overlap the rows and remove axes details that clash with the overlap
    g.figure.subplots_adjust(hspace=-0.5)
    g.set_titles("")
    g.set(yticks=[], ylabel="")
    g.despine(bottom=True, left=True)

    if output_dir is not None:
        save_path = os.path.join(
            output_dir, f"{datetime.today().strftime('%Y-%m-%d')}_ridge.svg")
        g.savefig(save_path)
        print(f"image saved in {save_path}")

    return g


def cell_scatter_hm(
    coords,
    output_dir,
    pixel,
    kde_grids,
    color="Dapp_log",
    cluster_col="HDBSCAN_2d_KNNexp",
    clusters=(0, 1, 2, 4),
    group_cols=("experiment", "mask_uuid", "cell_id_int", "particle"),
    bin_size=0.025,
    scatter_cmap="rainbow",
    heatmap_cmap="inferno",
    scatter_alpha_min=0.001,
    scatter_alpha_max=0.15,
    contour_levels=0.025, # can be sequence contour_levels=(0.01, 0.05, 0.1, 0.3, 1)
    figsize=(45, 10),
    random_state_sample=42,
    random_state_shuffle=43,
    filename=None,
    transparency=True,
    scatter_marker=3,
):
    plt.style.use("default")
    plt.rcParams["svg.fonttype"] = "none"

    coords_plot = coords.reset_index()

    all_vals = coords_plot.loc[coords_plot[cluster_col].isin(clusters), color]
    norm = plt.Normalize(vmin=all_vals.min(), vmax=all_vals.max())
    cmap = plt.get_cmap(scatter_cmap)

    # Compute PC coordinates per cluster
    cluster_data = {}

    for cluster in clusters:
        df = coords_plot.loc[coords_plot[cluster_col] == cluster].copy()

        pcs = (
            df.groupby(list(group_cols), group_keys=False)
            .apply(to_PC_raw, pixel=pixel, absPC=False)
            .reset_index(drop=True)
        )

        df = df.reset_index(drop=True)
        df[["pc0abs", "pc1abs"]] = pcs.reset_index(drop=True)

        cluster_data[cluster] = df

    # Equal number of dots per cluster
    n_plot = min(len(df) for df in cluster_data.values())

    # Shared square-bin grid in data units
    x_all = np.concatenate([df["pc0abs"].to_numpy() for df in cluster_data.values()])
    y_all = np.concatenate([df["pc1abs"].to_numpy() for df in cluster_data.values()])

    xmin, xmax = x_all.min(), x_all.max()
    ymin, ymax = y_all.min(), y_all.max()

    xedges = np.arange(xmin, xmax + bin_size, bin_size)
    yedges = np.arange(ymin, ymax + bin_size, bin_size)

    bins = [xedges, yedges]
    nx = len(xedges) - 1
    ny = len(yedges) - 1

    plot_data = {}
    max_density = 0

    # Subsample, shuffle, and compute binned densities
    for cluster in clusters:
        df = (
            cluster_data[cluster]
            .sample(n=n_plot, random_state=random_state_sample)
            .sample(frac=1, random_state=random_state_shuffle)
            .reset_index(drop=True)
        )

        x = df["pc0abs"].to_numpy()
        y = df["pc1abs"].to_numpy()

        H, _, _ = np.histogram2d(x, y, bins=bins)
        # H_log = np.log1p(H)
        H_log = H
        
        max_density = max(max_density, H_log.max())

        plot_data[cluster] = {
            "df": df,
            "x": x,
            "y": y,
            "H": H,
            "H_log": H_log,
        }

    fig, axes = plt.subplots(
        2,
        len(clusters),
        figsize=figsize,
        sharex=True,
        sharey=True,
    )

    for col_i, cluster in enumerate(clusters):
        ax_scatter = axes[0, col_i]
        ax_heat = axes[1, col_i]

        df = plot_data[cluster]["df"]
        x = plot_data[cluster]["x"]
        y = plot_data[cluster]["y"]
        H = plot_data[cluster]["H"]
        H_log = plot_data[cluster]["H_log"]
        c = df[color].to_numpy()

        # Reuse same square-bin density for scatter alpha
        xi = np.clip(np.searchsorted(xedges, x, side="right") - 1, 0, nx - 1)
        yi = np.clip(np.searchsorted(yedges, y, side="right") - 1, 0, ny - 1)

        # density = np.log1p(H[xi, yi])
        density = H[xi, yi]
        density = (density - density.min()) / (density.max() - density.min() + 1e-12)

        if transparency:
            alpha = scatter_alpha_min + (scatter_alpha_max - scatter_alpha_min) * density
        else:
            alpha = scatter_alpha_max

        rgba = cmap(norm(c))
        rgba[:, 3] = alpha

        ax_scatter.scatter(
            x,
            y,
            c=rgba,
            s=scatter_marker,
            linewidths=0,
            rasterized=True,
        )

        im = ax_heat.imshow(
            H_log.T,
            origin="lower",
            extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]],
            cmap=heatmap_cmap,
            vmin=0,
            vmax=max_density,
            aspect="equal",
            interpolation="nearest",
            rasterized=True,
        )
        
        levels = [float(contour_levels)] if np.isscalar(contour_levels) else list(contour_levels)
        for ax, (mask_color, second_color) in zip(
            (ax_scatter, ax_heat),
            (("red", "black"), ("white", "white")),
        ):
            ax.contour(kde_grids['mask']['X'],
                       kde_grids['mask']['Y'],
                       kde_grids['mask']['Z'],
                       levels=levels, colors=mask_color, linewidths=0.75)
            ax.contour(kde_grids['second_channel']['X'],
                       kde_grids['second_channel']['Y'],
                       kde_grids['second_channel']['Z'],
                       levels=levels, colors=second_color, linewidths=0.75)
            ax.set_aspect("equal", adjustable="box")


        ax_scatter.set_title(f"Cluster {cluster}")
        ax_heat.set_xlabel("pc0abs")

    axes[0, 0].set_ylabel("pc1abs")
    axes[1, 0].set_ylabel("pc1abs")

    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])

    fig.colorbar(
        sm,
        ax=axes[0, :],
        label=color,
        shrink=0.25,
        fraction=0.015,
        pad=0.01,
    )

    fig.colorbar(
        im,
        ax=axes[1, :],
        label=f"binned density, bin size = {bin_size}",
        shrink=0.25,
        fraction=0.015,
        pad=0.01,
    )

    if filename is None:
        filename = f"{datetime.today().strftime('%Y-%m-%d')}_cluster_maps_with_density.svg"

    fig.savefig(
        os.path.join(output_dir, filename),
        bbox_inches="tight",
    )

    plt.show()
    plt.close()
    return H


def plot_radar_from_df(
    df: pd.DataFrame,
    columns: list[str],
    output_dir: str,
    stats="mean",
    stats_error="SD",
    title='',
    figsize=(7, 7),
    n_yticks=5,
    ylim=None,
):
    """
    Plot a radar/spider plot from selected DataFrame columns and save it as SVG.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe.
    columns : list[str]
        Column names to use as radar chart axes.
    output_dir : str
        Directory where the SVG figure will be saved.
    stats : str or callable, default="mean"
        Statistic to plot.
        Supported strings: "mean", "median".
        Can also be a callable, e.g. np.mean.
    stats_error : str or callable, default="SD"
        Error/shaded area around the statistic.
        Supported strings: "SD", "SEM", "CI95", None.
        Can also be a callable that returns error values per column.
    """

    missing_cols = [col for col in columns if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Columns not found in dataframe: {missing_cols}")

    data = df[columns].apply(pd.to_numeric, errors="coerce")

    # Main statistic
    if isinstance(stats, str):
        stats_lower = stats.lower()

        if stats_lower == "mean":
            values = data.mean(skipna=True).values
            stats_label = "Mean"
        elif stats_lower == "median":
            values = data.median(skipna=True).values
            stats_label = "Median"
        else:
            raise ValueError(
                "Unsupported stats argument. Use 'mean', 'median', or a callable."
            )

    elif callable(stats):
        values = data.apply(stats, axis=0).values
        stats_label = getattr(stats, "__name__", "Custom statistic")

    else:
        raise ValueError("stats must be a string or callable.")

    # Error statistic
    if stats_error is None:
        errors = np.zeros(len(columns))
        error_label = None

    elif isinstance(stats_error, str):
        error_lower = stats_error.lower()

        if error_lower in ["sd", "std", "standard deviation"]:
            errors = data.std(skipna=True, ddof=1).values
            error_label = "SD"

        elif error_lower in ["sem", "standard error"]:
            errors = data.sem(skipna=True, ddof=1).values
            error_label = "SEM"

        elif error_lower in ["ci95", "95ci", "95% ci", "confidence interval"]:
            sem = data.sem(skipna=True, ddof=1).values
            errors = 1.96 * sem
            error_label = "95% CI"

        else:
            raise ValueError(
                "Unsupported stats_error argument. Use 'SD', 'SEM', 'CI95', None, or a callable."
            )

    elif callable(stats_error):
        errors = data.apply(stats_error, axis=0).values
        error_label = getattr(stats_error, "__name__", "Custom error")

    else:
        raise ValueError("stats_error must be a string, callable, or None.")

    lower = values - errors
    upper = values + errors

    # Radar plot requires circular data
    n_vars = len(columns)
    angles = np.linspace(0, 2 * np.pi, n_vars, endpoint=False).tolist()

    values_closed = np.concatenate([values, [values[0]]])
    lower_closed = np.concatenate([lower, [lower[0]]])
    upper_closed = np.concatenate([upper, [upper[0]]])
    angles_closed = angles + [angles[0]]

    fig, ax = plt.subplots(figsize=figsize, subplot_kw={"polar": True})
    ax.spines["polar"].set_visible(False)


    # Main statistic line
    ax.plot(
        angles_closed,
        values_closed,
        linewidth=2,
        color="tab:blue",
        label=stats_label,
    )

    # ax.fill(
    #     angles_closed,
    #     values_closed,
    #     color="tab:blue",
    #     alpha=0.15,
    # )

    # Error/shaded area
    if stats_error is not None:
        ax.fill_between(
            angles_closed,
            lower_closed,
            upper_closed,
            color="tab:blue",
            alpha=0.15,
            label=f"{stats_label} ± {error_label}",
        )

    ax.set_xticks(angles)
    ax.set_xticklabels(columns)

    if ylim is not None:
        y_lower, y_upper = ylim
    else:
        y_min = np.nanmin(lower)
        y_max = np.nanmax(upper)
    
        if y_min == y_max:
            y_min -= 1
            y_max += 1
    
        padding = 0.1 * abs(y_max - y_min)
    
        y_lower = y_min - padding
        y_upper = y_max + padding
    
    ax.set_ylim(y_lower, y_upper)
    
    yticks = np.linspace(y_lower, y_upper, n_yticks)
    ax.set_yticks(yticks)
    ax.set_yticklabels([f"{tick:.1f}" for tick in yticks])

    # ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.1))

    save_svg = os.path.join(
        output_dir,
        f"{datetime.today().strftime('%Y-%m-%d')}_radar_cluster{title}.svg",
    )

    plt.savefig(save_svg, format="svg", bbox_inches="tight")

    try:
        log_and_print(f"image saved in {save_svg}")
    except NameError:
        print(f"image saved in {save_svg}")

    plt.show()
    plt.close()


    
    