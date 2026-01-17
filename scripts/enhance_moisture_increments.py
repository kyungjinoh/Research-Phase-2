"""
Enhance and Clarify Weak Correlations in ERA5 Moisture Increments
===================================================================

This script enhances weak vertical and temporal correlations in Δq data by:
1. Masking dry regions to reduce noise
2. Spatial aggregation (box averaging) to reduce grid-scale noise
3. Temporal smoothing to reduce random temporal fluctuations
4. Layer averaging to strengthen vertical coupling signals
5. Flow-relative analysis to align moving features
6. Focusing on extreme values to highlight strong signals

The goal is to make weak, real signals more visible without inventing correlations.
"""

import xarray as xr
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import os
import warnings
warnings.filterwarnings('ignore')

# Configuration
INPUT_FILE = '../trial_2_outputs/true_moisture_increments.nc'
OUTPUT_DIR = '../enhanced_increments_outputs'

# Parameters
DRY_MASK_THRESHOLD = 0.001  # kg/kg - mask regions where mean q < this
SPATIAL_BOX_SIZE = 3  # 3x3 or 5x5 box for spatial aggregation
TEMPORAL_WINDOW = 3  # Rolling window size for temporal smoothing
EXTREME_PERCENTILE = 5  # Focus on top 5-10% extreme values
USE_FLOW_RELATIVE = False  # Set to True if wind data available


def load_data(filepath):
    """
    Load the moisture increments dataset.
    
    Returns:
        ds: xarray Dataset with Δq variable
    """
    print("Loading moisture increments data...")
    ds = xr.open_dataset(filepath)
    print(f"  Data shape: {ds.dims}")
    print(f"  Variable: {list(ds.data_vars)}")
    print(f"  Coordinates: {list(ds.coords)}")
    return ds


def mask_dry_regions(ds, analysis_file='../data/era5_q_analysis_wus.nc', threshold=DRY_MASK_THRESHOLD):
    """
    Mask dry regions where mean specific humidity is below threshold.
    
    Why: Dry regions have very small q values, so Δq is dominated by numerical
    noise. Masking them reduces noise in correlation calculations.
    
    Args:
        ds: Dataset with Δq
        analysis_file: Path to analysis file to get mean q
        threshold: Threshold for masking (kg/kg)
    
    Returns:
        ds_masked: Dataset with NaN in dry regions
    """
    print(f"\nMasking dry regions (mean q < {threshold} kg/kg)...")
    
    try:
        # Load analysis to get mean q
        ds_ana = xr.open_dataset(analysis_file)
        
        # Compute mean q across time for each grid point
        if 'q' in ds_ana.variables:
            mean_q = ds_ana['q'].mean(dim='valid_time')
            
            # Create mask: True where q is above threshold
            mask = mean_q > threshold
            
            # Apply mask to Δq
            if 'q' in ds.data_vars:
                var_name = 'q'
            elif 'dq' in ds.data_vars:
                var_name = 'dq'
            else:
                # Find first data variable
                var_name = list(ds.data_vars)[0]
            
            # Align dimensions if needed
            if 'pressure_level' in mean_q.dims:
                # Mean q has pressure_level, apply mask for each level
                ds_masked = ds.copy()
                for lev in ds.pressure_level.values:
                    mask_lev = mask.sel(pressure_level=lev)
                    ds_masked[var_name].loc[dict(pressure_level=lev)] = \
                        ds[var_name].sel(pressure_level=lev).where(mask_lev)
            else:
                # Mean q is 2D, apply to all levels
                ds_masked = ds.copy()
                ds_masked[var_name] = ds[var_name].where(mask)
            
            dry_fraction = 1.0 - float(mask.sum() / mask.size)
            print(f"  Masked {dry_fraction*100:.1f}% of grid points")
            
            ds_ana.close()
            return ds_masked
        else:
            print("  Warning: 'q' variable not found in analysis file. Skipping dry mask.")
            return ds
            
    except Exception as e:
        print(f"  Warning: Could not mask dry regions: {e}")
        print("  Continuing without dry mask...")
        return ds


def spatial_aggregation(ds, box_size=SPATIAL_BOX_SIZE):
    """
    Apply spatial box averaging to reduce grid-scale noise.
    
    Why: Grid-scale variations are often dominated by numerical noise.
    Box averaging (e.g., 3×3 or 5×5) smooths out small-scale noise while
    preserving larger-scale coherent patterns, making correlations clearer.
    
    Args:
        ds: Dataset with Δq
        box_size: Size of box for averaging (3 = 3×3, 5 = 5×5)
    
    Returns:
        ds_agg: Dataset with spatially aggregated data
    """
    print(f"\nApplying spatial aggregation ({box_size}×{box_size} box)...")
    
    # Find the variable name
    if 'q' in ds.data_vars:
        var_name = 'q'
    elif 'dq' in ds.data_vars:
        var_name = 'dq'
    else:
        var_name = list(ds.data_vars)[0]
    
    # Apply rolling window in both lat and lon, then take mean
    # This creates a box average
    ds_agg = ds.copy()
    ds_agg[var_name] = (ds[var_name]
                        .rolling(latitude=box_size, center=True, min_periods=1)
                        .mean()
                        .rolling(longitude=box_size, center=True, min_periods=1)
                        .mean())
    
    print(f"  Applied {box_size}×{box_size} box averaging")
    return ds_agg


def temporal_smoothing(ds, window_size=TEMPORAL_WINDOW):
    """
    Apply temporal rolling mean to reduce random temporal fluctuations.
    
    Why: Random temporal noise obscures genuine temporal correlations.
    Smoothing over 2-3 timesteps (12-36 hours) reduces noise while
    preserving real temporal structure, making lagged correlations clearer.
    
    Args:
        ds: Dataset with Δq
        window_size: Size of rolling window
    
    Returns:
        ds_smooth: Dataset with temporally smoothed data
    """
    print(f"\nApplying temporal smoothing ({window_size}-step rolling mean)...")
    
    if 'q' in ds.data_vars:
        var_name = 'q'
    elif 'dq' in ds.data_vars:
        var_name = 'dq'
    else:
        var_name = list(ds.data_vars)[0]
    
    # Get the time dimension name
    time_dim = [d for d in ds[var_name].dims if 'time' in d.lower()][0]
    
    ds_smooth = ds.copy()
    ds_smooth[var_name] = ds[var_name].rolling({time_dim: window_size}, 
                                                center=True, min_periods=1).mean()
    
    print(f"  Applied {window_size}-step rolling mean")
    return ds_smooth


def compute_layer_averages(ds):
    """
    Compute layer-averaged Δq for 850-700 hPa and 700-500 hPa.
    
    Why: Vertical coupling may be weak at individual levels but stronger
    when averaging across layers. Layer averaging enhances the signal
    by reducing level-to-level noise.
    
    Args:
        ds: Dataset with Δq at multiple pressure levels
    
    Returns:
        ds_layers: Dataset with layer-averaged Δq
    """
    print("\nComputing layer-averaged Δq...")
    
    if 'q' in ds.data_vars:
        var_name = 'q'
    elif 'dq' in ds.data_vars:
        var_name = 'dq'
    else:
        var_name = list(ds.data_vars)[0]
    
    # Get pressure levels
    levels = sorted(ds.pressure_level.values)
    print(f"  Available levels: {levels}")
    
    ds_layers = {}
    
    # 850-700 hPa layer (lower troposphere)
    if 850 in levels and 700 in levels:
        lower_layer = ds[var_name].sel(pressure_level=[850, 700]).mean(dim='pressure_level')
        ds_layers['850-700'] = lower_layer
        print(f"  Computed 850-700 hPa layer average")
    
    # 700-500 hPa layer (middle troposphere)
    if 700 in levels and 500 in levels:
        middle_layer = ds[var_name].sel(pressure_level=[700, 500]).mean(dim='pressure_level')
        ds_layers['700-500'] = middle_layer
        print(f"  Computed 700-500 hPa layer average")
    
    return ds_layers


def flow_relative_shifting(ds, wind_file=None):
    """
    Perform flow-relative shifting to align moving features.
    
    Why: Atmospheric features move with the flow. Computing correlations
    in a fixed grid misses correlations in moving features. Flow-relative
    shifting aligns features before computing correlations, revealing
    temporal persistence that would otherwise be missed.
    
    Args:
        ds: Dataset with Δq
        wind_file: Path to file with u and v wind components
    
    Returns:
        ds_shifted: Dataset with flow-relative shifted data
    """
    print("\nFlow-relative shifting...")
    
    if wind_file is None or not os.path.exists(wind_file):
        print("  Wind data not available. Skipping flow-relative shifting.")
        print("  Set USE_FLOW_RELATIVE=True and provide wind_file to enable.")
        return None
    
    # TODO: Implement flow-relative shifting if wind data is available
    # This requires:
    # 1. Load u and v wind components
    # 2. Compute advection velocities
    # 3. Shift fields according to advection
    # 4. Recompute correlations on shifted fields
    
    return None


def compute_vertical_correlations(ds, ds_layers=None):
    """
    Compute vertical correlations between layers and levels.
    
    Why: This quantifies vertical coupling strength. By comparing
    processed data (aggregated, smoothed) to raw data, we can see
    how much enhancement improves the correlation signal.
    
    Args:
        ds: Original dataset
        ds_layers: Layer-averaged datasets (optional)
    
    Returns:
        corr_dict: Dictionary of correlation matrices
    """
    print("\nComputing vertical correlations...")
    
    if 'q' in ds.data_vars:
        var_name = 'q'
    elif 'dq' in ds.data_vars:
        var_name = 'dq'
    else:
        var_name = list(ds.data_vars)[0]
    
    # Get time dimension name
    time_dim = [d for d in ds[var_name].dims if 'time' in d.lower()][0]
    
    # Flatten spatial dimensions for correlation
    def flatten_spatial(data_array):
        """Flatten time, lat, lon to 1D array."""
        spatial_dims = [d for d in data_array.dims if d != time_dim]
        if len(spatial_dims) == 2:
            # Stack lat and lon
            stacked = data_array.stack(space=spatial_dims)
        else:
            stacked = data_array
        return stacked.values.flatten()
    
    # Correlations between individual levels
    levels = sorted(ds.pressure_level.values)
    corr_levels = np.zeros((len(levels), len(levels)))
    
    for i, lev1 in enumerate(levels):
        for j, lev2 in enumerate(levels):
            data1 = ds[var_name].sel(pressure_level=lev1)
            data2 = ds[var_name].sel(pressure_level=lev2)
            
            flat1 = flatten_spatial(data1)
            flat2 = flatten_spatial(data2)
            
            # Remove NaN pairs
            valid = ~(np.isnan(flat1) | np.isnan(flat2))
            if np.sum(valid) > 100:
                corr = np.corrcoef(flat1[valid], flat2[valid])[0, 1]
                corr_levels[i, j] = corr
    
    print(f"  Level-to-level correlations computed ({len(levels)} levels)")
    
    # Layer-to-layer correlations if available
    corr_layers = None
    if ds_layers is not None and len(ds_layers) >= 2:
        layer_names = list(ds_layers.keys())
        layer1 = flatten_spatial(ds_layers[layer_names[0]])
        layer2 = flatten_spatial(ds_layers[layer_names[1]])
        
        valid = ~(np.isnan(layer1) | np.isnan(layer2))
        if np.sum(valid) > 100:
            corr_layers = np.corrcoef(layer1[valid], layer2[valid])[0, 1]
            print(f"  Layer-to-layer correlation ({layer_names[0]} vs {layer_names[1]}): {corr_layers:.4f}")
    
    return {
        'levels': corr_levels,
        'levels_labels': [f'{lev:.0f}' for lev in levels],
        'layers': corr_layers,
        'layer_names': list(ds_layers.keys()) if ds_layers else None
    }


def compute_temporal_correlations(ds, max_lag=5):
    """
    Compute temporal lagged correlations for each layer/level.
    
    Why: Temporal persistence is a key signature of organized structure.
    Computing lagged correlations shows how long features persist,
    revealing whether weak correlations at short lags improve with
    processing or if features truly decay rapidly.
    
    Args:
        ds: Dataset with Δq
        max_lag: Maximum lag to compute (in timesteps)
    
    Returns:
        lag_corrs: Dictionary of lag correlation arrays
    """
    print(f"\nComputing temporal correlations (max lag: {max_lag})...")
    
    if 'q' in ds.data_vars:
        var_name = 'q'
    elif 'dq' in ds.data_vars:
        var_name = 'dq'
    else:
        var_name = list(ds.data_vars)[0]
    
    time_dim = [d for d in ds[var_name].dims if 'time' in d.lower()][0]
    
    # Compute lag correlations for each level/layer
    lag_corrs = {}
    
    # Individual levels
    for lev in ds.pressure_level.values:
        data_lev = ds[var_name].sel(pressure_level=lev)
        
        # Flatten spatial dimensions
        spatial_dims = [d for d in data_lev.dims if d != time_dim]
        data_flat = data_lev.stack(space=spatial_dims) if len(spatial_dims) > 0 else data_lev
        
        # Compute lag correlations for each spatial point, then average
        lags = range(max_lag + 1)
        corrs = []
        
        for lag in lags:
            if lag == 0:
                corrs.append(1.0)
            else:
                # Shift and correlate
                data_shifted = data_flat.isel({time_dim: slice(None, -lag)})
                data_ref = data_flat.isel({time_dim: slice(lag, None)})
                
                # Flatten and correlate
                vals_ref = data_ref.values.flatten()
                vals_shift = data_shifted.values.flatten()
                
                valid = ~(np.isnan(vals_ref) | np.isnan(vals_shift))
                if np.sum(valid) > 100:
                    corr = np.corrcoef(vals_ref[valid], vals_shift[valid])[0, 1]
                    corrs.append(corr)
                else:
                    corrs.append(np.nan)
        
        lag_corrs[f'{lev:.0f}hPa'] = np.array(corrs)
        print(f"  Level {lev:.0f} hPa: lag-1 correlation = {corrs[1]:.4f}" if len(corrs) > 1 else "")
    
    return lag_corrs


def focus_extreme_values(ds, percentile=EXTREME_PERCENTILE):
    """
    Focus analysis on extreme Δq values (top percentile).
    
    Why: Extreme values often contain the strongest signal. Focusing on
    top 5-10% percentile highlights regions with strong increments,
    reducing the influence of noise-dominated weak values in correlations.
    
    Args:
        ds: Dataset with Δq
        percentile: Percentile threshold (5 = top 5%)
    
    Returns:
        ds_extreme: Dataset masked to extreme values only
    """
    print(f"\nFocusing on extreme values (top {percentile}%)...")
    
    if 'q' in ds.data_vars:
        var_name = 'q'
    elif 'dq' in ds.data_vars:
        var_name = 'dq'
    else:
        var_name = list(ds.data_vars)[0]
    
    # Compute threshold as top percentile of absolute values
    abs_dq = np.abs(ds[var_name].values)
    threshold = np.nanpercentile(abs_dq, 100 - percentile)
    
    ds_extreme = ds.copy()
    ds_extreme[var_name] = ds[var_name].where(np.abs(ds[var_name]) >= threshold)
    
    extreme_fraction = np.sum(np.abs(ds[var_name].values) >= threshold) / np.prod(ds[var_name].shape)
    print(f"  Retained {extreme_fraction*100:.1f}% of data (top {percentile}% by magnitude)")
    
    return ds_extreme


def plot_vertical_correlations(corr_dict, output_dir):
    """
    Plot vertical correlation heatmap.
    """
    print("\nPlotting vertical correlations...")
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Level-to-level correlation matrix
    ax = axes[0]
    im = ax.imshow(corr_dict['levels'], cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
    ax.set_xticks(range(len(corr_dict['levels_labels'])))
    ax.set_yticks(range(len(corr_dict['levels_labels'])))
    ax.set_xticklabels(corr_dict['levels_labels'])
    ax.set_yticklabels(corr_dict['levels_labels'])
    ax.set_xlabel('Pressure Level (hPa)')
    ax.set_ylabel('Pressure Level (hPa)')
    ax.set_title('Vertical Correlation Matrix\n(Level-to-Level)')
    plt.colorbar(im, ax=ax, label='Correlation')
    
    # Annotate values
    for i in range(len(corr_dict['levels_labels'])):
        for j in range(len(corr_dict['levels_labels'])):
            text = ax.text(j, i, f'{corr_dict["levels"][i, j]:.2f}',
                          ha="center", va="center", color="black", fontsize=8)
    
    # Layer correlation if available
    ax = axes[1]
    if corr_dict['layers'] is not None:
        layer_names = corr_dict['layer_names']
        corr_val = corr_dict['layers']
        
        # Simple bar or text display
        ax.text(0.5, 0.5, f"Layer Correlation\n{layer_names[0]} vs {layer_names[1]}\n{corr_val:.4f}",
                ha='center', va='center', fontsize=14, 
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')
        ax.set_title('Layer-Averaged Correlation')
    else:
        ax.axis('off')
        ax.text(0.5, 0.5, 'Layer correlations\nnot computed', ha='center', va='center')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'vertical_correlations.png'), dpi=150, bbox_inches='tight')
    print(f"  Saved: {output_dir}/vertical_correlations.png")
    plt.close()


def plot_temporal_correlations(lag_corrs, output_dir):
    """
    Plot temporal correlation decay (lagged correlation).
    """
    print("\nPlotting temporal correlations...")
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    lags = range(len(list(lag_corrs.values())[0]))
    hours_per_step = 12  # ERA5 has 12-hourly data
    
    for level_name, corrs in lag_corrs.items():
        ax.plot([l * hours_per_step for l in lags], corrs, 
                marker='o', label=level_name, linewidth=2, markersize=6)
    
    ax.axhline(0, color='black', linestyle='--', alpha=0.3)
    ax.set_xlabel('Lag (hours)')
    ax.set_ylabel('Correlation')
    ax.set_title('Temporal Correlation Decay\n(Lagged Autocorrelation)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'temporal_correlations.png'), dpi=150, bbox_inches='tight')
    print(f"  Saved: {output_dir}/temporal_correlations.png")
    plt.close()


def main():
    """Main processing pipeline."""
    print("=" * 80)
    print("ENHANCE AND CLARIFY WEAK CORRELATIONS IN MOISTURE INCREMENTS")
    print("=" * 80)
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Step 1: Load data
    ds = load_data(INPUT_FILE)
    
    # Step 2: Process data (in sequence)
    print("\n" + "=" * 80)
    print("DATA PROCESSING")
    print("=" * 80)
    
    # Optionally mask dry regions
    ds_processed = mask_dry_regions(ds, threshold=DRY_MASK_THRESHOLD)
    
    # Apply spatial aggregation
    ds_processed = spatial_aggregation(ds_processed, box_size=SPATIAL_BOX_SIZE)
    
    # Apply temporal smoothing
    ds_processed = temporal_smoothing(ds_processed, window_size=TEMPORAL_WINDOW)
    
    # Step 3: Compute layer averages
    ds_layers = compute_layer_averages(ds_processed)
    
    # Step 4: Flow-relative shifting (optional, currently disabled)
    if USE_FLOW_RELATIVE:
        ds_processed = flow_relative_shifting(ds_processed)
    
    # Step 5: Compute correlations
    print("\n" + "=" * 80)
    print("CORRELATION ANALYSIS")
    print("=" * 80)
    
    # Original correlations (before processing)
    print("\n--- Original Data (No Processing) ---")
    corr_original = compute_vertical_correlations(ds)
    lag_corr_original = compute_temporal_correlations(ds, max_lag=5)
    
    # Processed correlations
    print("\n--- Processed Data (Aggregated + Smoothed) ---")
    corr_processed = compute_vertical_correlations(ds_processed, ds_layers=ds_layers)
    lag_corr_processed = compute_temporal_correlations(ds_processed, max_lag=5)
    
    # Extreme values only
    print("\n--- Extreme Values Only (Top {}%) ---".format(EXTREME_PERCENTILE))
    ds_extreme = focus_extreme_values(ds_processed, percentile=EXTREME_PERCENTILE)
    corr_extreme = compute_vertical_correlations(ds_extreme)
    lag_corr_extreme = compute_temporal_correlations(ds_extreme, max_lag=5)
    
    # Step 6: Visualize results
    print("\n" + "=" * 80)
    print("VISUALIZATION")
    print("=" * 80)
    
    plot_vertical_correlations(corr_original, OUTPUT_DIR)
    plot_temporal_correlations(lag_corr_original, OUTPUT_DIR)
    
    # Save processed datasets
    print("\nSaving processed datasets...")
    ds_processed.to_netcdf(os.path.join(OUTPUT_DIR, 'processed_increments.nc'))
    print(f"  Saved: {OUTPUT_DIR}/processed_increments.nc")
    
    if ds_layers:
        # Create dataset from layers
        ds_layers_out = xr.Dataset()
        for name, layer in ds_layers.items():
            ds_layers_out[name.replace('-', '_')] = layer
        ds_layers_out.to_netcdf(os.path.join(OUTPUT_DIR, 'layer_averages.nc'))
        print(f"  Saved: {OUTPUT_DIR}/layer_averages.nc")
    
    # Summary comparison
    print("\n" + "=" * 80)
    print("CORRELATION COMPARISON SUMMARY")
    print("=" * 80)
    print("\nVertical Correlations (850-700 hPa):")
    if len(corr_original['levels']) >= 2:
        orig_850_700 = corr_original['levels'][0, 1]  # Assuming 850 is index 0, 700 is index 1
        proc_850_700 = corr_processed['levels'][0, 1]
        print(f"  Original:  {orig_850_700:.4f}")
        print(f"  Processed: {proc_850_700:.4f}")
        print(f"  Improvement: {(proc_850_700 - orig_850_700)*100:.2f} percentage points")
    
    print("\nTemporal Correlations (850 hPa, lag-1):")
    if '850hPa' in lag_corr_original:
        orig_lag1 = lag_corr_original['850hPa'][1]
        proc_lag1 = lag_corr_processed['850hPa'][1]
        print(f"  Original:  {orig_lag1:.4f}")
        print(f"  Processed: {proc_lag1:.4f}")
        print(f"  Improvement: {(proc_lag1 - orig_lag1)*100:.2f} percentage points")
    
    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE")
    print("=" * 80)
    print(f"\nAll outputs saved to: {OUTPUT_DIR}/")
    
    # Save text report
    report_file = os.path.join(OUTPUT_DIR, 'enhancement_report.txt')
    with open(report_file, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("ENHANCED MOISTURE INCREMENTS ANALYSIS REPORT\n")
        f.write("=" * 80 + "\n\n")
        
        f.write("PROCESSING PARAMETERS\n")
        f.write("-" * 80 + "\n")
        f.write(f"Dry mask threshold: {DRY_MASK_THRESHOLD} kg/kg\n")
        f.write(f"Spatial box size: {SPATIAL_BOX_SIZE}×{SPATIAL_BOX_SIZE}\n")
        f.write(f"Temporal window: {TEMPORAL_WINDOW} timesteps\n")
        f.write(f"Extreme percentile: Top {EXTREME_PERCENTILE}%\n\n")
        
        f.write("CORRELATION COMPARISON SUMMARY\n")
        f.write("-" * 80 + "\n\n")
        
        f.write("Vertical Correlations (850-700 hPa):\n")
        if len(corr_original['levels']) >= 2:
            orig_850_700 = corr_original['levels'][0, 1]
            proc_850_700 = corr_processed['levels'][0, 1]
            f.write(f"  Original:     {orig_850_700:.4f}\n")
            f.write(f"  Processed:    {proc_850_700:.4f}\n")
            f.write(f"  Improvement:  {(proc_850_700 - orig_850_700)*100:.2f} percentage points\n\n")
        
        if corr_processed['layers'] is not None:
            f.write(f"Layer-averaged correlation (850-700 vs 700-500): {corr_processed['layers']:.4f}\n\n")
        
        f.write("Temporal Correlations (Lag-1, 12-hour lag):\n")
        for level_name in lag_corr_original.keys():
            if level_name in lag_corr_original and level_name in lag_corr_processed:
                orig_lag1 = lag_corr_original[level_name][1] if len(lag_corr_original[level_name]) > 1 else np.nan
                proc_lag1 = lag_corr_processed[level_name][1] if len(lag_corr_processed[level_name]) > 1 else np.nan
                if not np.isnan(orig_lag1) and not np.isnan(proc_lag1):
                    f.write(f"  {level_name}:\n")
                    f.write(f"    Original:     {orig_lag1:.4f}\n")
                    f.write(f"    Processed:    {proc_lag1:.4f}\n")
                    f.write(f"    Improvement:  {(proc_lag1 - orig_lag1)*100:.2f} percentage points\n\n")
        
        f.write("\nExtreme Values (Top 5%):\n")
        for level_name in lag_corr_extreme.keys():
            if len(lag_corr_extreme[level_name]) > 1:
                extreme_lag1 = lag_corr_extreme[level_name][1]
                f.write(f"  {level_name} lag-1 correlation: {extreme_lag1:.4f}\n")
        
        f.write("\n" + "=" * 80 + "\n")
        f.write("All outputs saved to: " + OUTPUT_DIR + "/\n")
        f.write("=" * 80 + "\n")
    
    print(f"  Saved: {report_file}")
    
    ds.close()


if __name__ == "__main__":
    main()
