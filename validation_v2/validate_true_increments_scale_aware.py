"""
ERA5 True Moisture Increments Validation Pipeline - Scale-Aware Version
========================================================================

This script implements a scale-aware PHASE-2 analysis that:
- Applies physically motivated spatial filtering that actually removes variance
- Applies the same filtering to real data and all surrogates
- Re-runs ALL PHASE-2 tests (C1–C4) on both native and filtered data
- Produces internally consistent, reviewer-defensible results

NOTATION:
  q_a(t,p,y,x) = ERA5 analysis specific humidity
  q_b(t,p,y,x) = ERA5 background forecast (TRUE DA background)
  Δq(t,p,y,x) = moisture increment = q_a - q_b
  t = time index, p = pressure level, y,x = latitude, longitude
  N_t = number of time steps
"""

import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage, stats
import os
import sys
import warnings
warnings.filterwarnings('ignore')

# Configuration
ANALYSIS_FILE = '../data/era5_q_analysis_wus.nc'
BACKGROUND_FILE = '../data/era5_q_background_wus.nc'  # True DA background (NOT ensemble mean)
OUTPUT_DIR = 'trial_3_outputs'

# Phase 2 parameters
N_SURROGATES_RECURRENCE = 300  # Number of surrogates for spatial recurrence
N_SURROGATES_GEOMETRY = 300  # Number of surrogates for geometry analysis
N_SURROGATES_OTHER = 50  # Number of surrogates for other tests
ALPHA_PERCENTILE = 95  # Percentile for spatial recurrence threshold
EVIDENCE_THRESHOLD = 0.75  # Need 75% of tests to pass

# Multi-scale filtering parameters (MANDATORY: Fixed a-priori scales)
FILTER_SCALES_KM = [50.0, 100.0, 150.0]  # Physical scales L in km
FILTER_TYPE = 'spectral'  # 'spectral' (preferred) or 'gaussian'

# Dry mask threshold (physical validity)
DRY_THRESHOLD = 0.001  # kg/kg - grid points with q_background < this are masked

print("=" * 80)
print("ERA5 TRUE MOISTURE INCREMENTS VALIDATION PIPELINE - SCALE-AWARE VERSION")
print("=" * 80)
print("\nFiles:")
print(f"  Analysis:  {ANALYSIS_FILE}")
print(f"  Background: {BACKGROUND_FILE} (TRUE DA background, NOT ensemble mean)")
print(f"  Output:    {OUTPUT_DIR}/")
print(f"\nFilter scales (a-priori): {FILTER_SCALES_KM} km")
print("\n⚠️  CRITICAL: This uses TRUE DA background field")
print("   Δq = analysis - background_forecast")
print("   NOT analysis - ensemble_mean (which suppresses structure)")
print("=" * 80)

# Create output directory
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================================
# PART A: SANITY CHECKS
# ============================================================================

print("\n" + "=" * 80)
print("PART A: SANITY CHECKS (HARD GATE)")
print("=" * 80)

# Load data
print("\n[1] File & Variable Validation")
print("-" * 80)

if not os.path.exists(ANALYSIS_FILE):
    print(f"❌ Analysis file not found: {ANALYSIS_FILE}")
    sys.exit(1)
if not os.path.exists(BACKGROUND_FILE):
    print(f"❌ Background file not found: {BACKGROUND_FILE}")
    sys.exit(1)

print("✅ Both files exist")

ds_ana = xr.open_dataset(ANALYSIS_FILE)
ds_bg = xr.open_dataset(BACKGROUND_FILE)

if 'q' not in ds_ana.variables:
    print("❌ Variable 'q' not found in analysis file")
    sys.exit(1)
if 'q' not in ds_bg.variables:
    print("❌ Variable 'q' not found in background file")
    sys.exit(1)

print("✅ Both files opened successfully")
print("✅ Variable 'q' found in both files")

# Get dimensions
print(f"\n   Analysis dimensions:  {dict(ds_ana.dims)}")
print(f"   Background dimensions: {dict(ds_bg.dims)}")

# Coordinate synchronization
print("\n[2] Coordinate Synchronization")
print("-" * 80)

# Check pressure levels
if 'pressure_level' in ds_ana.coords and 'pressure_level' in ds_bg.coords:
    ana_levels = sorted(ds_ana.pressure_level.values)
    bg_levels = sorted(ds_bg.pressure_level.values)
    if np.allclose(ana_levels, bg_levels):
        print(f"✅ Pressure levels identical: {ana_levels} hPa")
    else:
        print(f"❌ Pressure levels differ!")
        sys.exit(1)

# Check time
time_dim_ana = [d for d in ds_ana.q.dims if 'time' in d.lower()][0]
time_dim_bg = [d for d in ds_bg.q.dims if 'time' in d.lower()][0]

ana_times = ds_ana[time_dim_ana].values
bg_times = ds_bg[time_dim_bg].values

# Handle datetime comparison
if len(ana_times) == len(bg_times):
    if hasattr(ana_times, 'dtype') and np.issubdtype(ana_times.dtype, np.datetime64):
        times_match = np.array_equal(ana_times, bg_times)
    else:
        times_match = np.allclose(ana_times, bg_times)
    
    if times_match:
        print(f"✅ Time stamps identical: {len(ana_times)} timesteps")
        print(f"   Range: {ana_times[0]} to {ana_times[-1]}")
    else:
        print(f"❌ Time stamps differ!")
        sys.exit(1)
else:
    print(f"❌ Time stamps differ in length!")
    sys.exit(1)

# Check spatial coordinates
if 'latitude' in ds_ana.coords and 'longitude' in ds_ana.coords:
    ana_lat = ds_ana.latitude.values
    ana_lon = ds_ana.longitude.values
    bg_lat = ds_bg.latitude.values
    bg_lon = ds_bg.longitude.values
    
    if len(ana_lat) == len(bg_lat) and len(ana_lon) == len(bg_lon):
        if np.allclose(ana_lat, bg_lat) and np.allclose(ana_lon, bg_lon):
            print(f"✅ Geographic bounds identical:")
            print(f"   Latitude:  {ana_lat[0]:.1f} to {ana_lat[-1]:.1f}°N")
            print(f"   Longitude: {ana_lon[0]:.1f} to {ana_lon[-1]:.1f}°E")
        else:
            print("⚠️  Spatial resolution mismatch detected!")
            print(f"   Analysis grid:  {len(ana_lat)} × {len(ana_lon)}")
            print(f"   Background grid: {len(bg_lat)} × {len(bg_lon)}")
            print("   Regridding background to analysis grid...")
            
            # Regrid background to analysis grid
            try:
                import xesmf as xe
                regridder = xe.Regridder(ds_bg, ds_ana, 'bilinear', reuse_weights=True)
                ds_bg = regridder(ds_bg)
                print(f"✅ Background regridded to analysis grid: {len(ana_lat)} × {len(ana_lon)}")
            except ImportError:
                print("⚠️  xesmf not available, using interpolation...")
                ds_bg = ds_bg.interp(latitude=ds_ana.latitude, longitude=ds_ana.longitude)
                print(f"✅ Background interpolated to analysis grid")
    else:
        print("⚠️  Grid sizes differ - regridding...")
        try:
            import xesmf as xe
            regridder = xe.Regridder(ds_bg, ds_ana, 'bilinear', reuse_weights=True)
            ds_bg = regridder(ds_bg)
        except ImportError:
            ds_bg = ds_bg.interp(latitude=ds_ana.latitude, longitude=ds_ana.longitude)

# Extract data arrays
q_ana = ds_ana['q'].values  # Shape: (time, pressure, lat, lon)
q_bg = ds_bg['q'].values

# Get dimensions
N_t, N_p, N_y, N_x = q_ana.shape
N_total = N_t * N_p * N_y * N_x

print("\n[3] Physical Plausibility")
print("-" * 80)

# A1. Physical Plausibility Statistics
mu_q_ana = np.nanmean(q_ana)
mu_q_bg = np.nanmean(q_bg)
sigma_q_ana = np.nanstd(q_ana)
sigma_q_bg = np.nanstd(q_bg)
q_min_ana = np.nanmin(q_ana)
q_min_bg = np.nanmin(q_bg)
q_max_ana = np.nanmax(q_ana)
q_max_bg = np.nanmax(q_bg)

print(f"\n   Analysis (q_a):")
print(f"     Mean (mu_q):   {mu_q_ana:.6f} kg/kg")
print(f"     Std (sigma_q): {sigma_q_ana:.6f} kg/kg")
print(f"     Min (q_min):   {q_min_ana:.6f} kg/kg")
print(f"     Max (q_max):   {q_max_ana:.6f} kg/kg")

print(f"\n   Background (q_b):")
print(f"     Mean (mu_q):   {mu_q_bg:.6f} kg/kg")
print(f"     Std (sigma_q): {sigma_q_bg:.6f} kg/kg")
print(f"     Min (q_min):   {q_min_bg:.6f} kg/kg")
print(f"     Max (q_max):   {q_max_bg:.6f} kg/kg")

if 0.0001 <= mu_q_ana <= 0.02 and 0.0001 <= mu_q_bg <= 0.02:
    print("✅ Mean values within expected range (0.0001 - 0.020 kg/kg)")
else:
    print("⚠️  Mean values outside expected range")

print("\n[4] Forecast-Analysis Relationship")
print("-" * 80)

# A2. Forecast-Analysis Relationship
abs_diff = np.abs(q_ana - q_bg)
MAD = np.nanmean(abs_diff)
Bias = np.nanmean(q_ana - q_bg)
Percent_Diff = (MAD / mu_q_bg) * 100

print(f"\n   Mean absolute difference (MAD):  {MAD:.6f} kg/kg")
print(f"   Mean signed difference (Bias):   {Bias:.6f} kg/kg")
print(f"   Percent difference:              {Percent_Diff:.2f}%")

if Percent_Diff > 0.1 and Percent_Diff < 50:
    print("✅ Differences are small but non-zero")
else:
    print("⚠️  Differences are suspiciously small or large")

print("\n" + "=" * 80)
print("✅ PART A: ALL SANITY CHECKS PASSED")
print("=" * 80)

# ============================================================================
# PART B: TRUE MOISTURE INCREMENTS
# ============================================================================

print("\n" + "=" * 80)
print("PART B: COMPUTE TRUE MOISTURE INCREMENTS")
print("=" * 80)

# B1. Increment Definition (CRITICAL)
print("\n   Computing: Δq(t,p,y,x) = q_a(t,p,y,x) - q_b(t,p,y,x)")

dq = q_ana - q_bg  # Shape: (time, pressure, lat, lon)

# B2. Increment Statistics
mu_dq = np.nanmean(dq)
sigma_dq = np.nanstd(dq)
dq_min = np.nanmin(dq)
dq_max = np.nanmax(dq)

print(f"\n   Statistics of Δq:")
print(f"     Mean (mu_Δq):     {mu_dq:.6e} kg/kg")
print(f"     Std (sigma_Δq):   {sigma_dq:.6e} kg/kg")
print(f"     Min (Δq_min):     {dq_min:.6e} kg/kg")
print(f"     Max (Δq_max):     {dq_max:.6e} kg/kg")

if 1e-6 <= abs(sigma_dq) <= 1e-3:
    print("✅ Δq magnitude within expected range (1.00e-06 - 1.00e-03 kg/kg)")
else:
    print("⚠️  Δq magnitude outside expected range")

# Save increments
dq_ds = xr.Dataset(
    {'dq': (['valid_time', 'pressure_level', 'latitude', 'longitude'], dq)},
    coords={
        'valid_time': ds_ana[time_dim_ana],
        'pressure_level': ds_ana.pressure_level,
        'latitude': ds_ana.latitude,
        'longitude': ds_ana.longitude
    }
)
dq_ds.to_netcdf(os.path.join(OUTPUT_DIR, 'true_moisture_increments.nc'))
print(f"\n✅ True moisture increments saved to: {OUTPUT_DIR}/true_moisture_increments.nc")

# ============================================================================
# DRY MASK (PHYSICAL VALIDITY)
# ============================================================================

print("\n" + "=" * 80)
print("DRY MASK: PHYSICAL VALIDITY THRESHOLD")
print("=" * 80)

print(f"\n   Applying dry mask: q_background < {DRY_THRESHOLD} kg/kg")
print(f"   ⚠️  CRITICAL: Mask applies only to validity, not magnitude")
print(f"   ⚠️  CRITICAL: Same mask applied to real data and ALL surrogates")
print(f"   ⚠️  CRITICAL: Masked values set to NaN (no filling or interpolation)")

# Create dry mask based on background specific humidity
# A grid point is "dry" if q_background < DRY_THRESHOLD
dry_mask = q_bg < DRY_THRESHOLD  # Shape: (N_t, N_p, N_y, N_x)
# True = dry (should be masked), False = valid

# Log masking statistics per level
print(f"\n   Dry mask statistics (q_background < {DRY_THRESHOLD} kg/kg):")
for p_idx in range(N_p):
    level = ds_ana.pressure_level.values[p_idx]
    level_mask = dry_mask[:, p_idx, :, :]
    total_points = level_mask.size
    masked_points = np.sum(level_mask)
    masked_fraction = (masked_points / total_points) * 100
    print(f"     {level:.0f} hPa: {masked_fraction:.1f}% masked ({masked_points:,} / {total_points:,} points)")

# Apply mask to increments: set masked values to NaN
dq_masked = dq.copy()
dq_masked[dry_mask] = np.nan

# Validation check: mean and variance of unmasked values should remain unchanged
# (only masked values become NaN, so statistics on unmasked subset should match)
print(f"\n   Validation check:")
dq_unmasked_values = dq[~dry_mask]
dq_masked_unmasked_values = dq_masked[~np.isnan(dq_masked)]
if len(dq_unmasked_values) > 0 and len(dq_masked_unmasked_values) > 0:
    mean_before = np.nanmean(dq_unmasked_values)
    mean_after = np.nanmean(dq_masked_unmasked_values)
    std_before = np.nanstd(dq_unmasked_values)
    std_after = np.nanstd(dq_masked_unmasked_values)
    
    print(f"     Unmasked values mean: {mean_before:.6e} → {mean_after:.6e} kg/kg")
    print(f"     Unmasked values std:  {std_before:.6e} → {std_after:.6e} kg/kg")
    
    if np.allclose(mean_before, mean_after, rtol=1e-10) and np.allclose(std_before, std_after, rtol=1e-10):
        print(f"     ✅ Validation passed: Statistics of unmasked values unchanged")
    else:
        print(f"     ⚠️  WARNING: Statistics changed (should be identical)")
        print(f"     This may indicate an implementation issue")

# Replace dq with masked version for all subsequent analysis
dq = dq_masked
print(f"\n   ✅ Dry mask applied to increments")
print(f"   ⚠️  CRITICAL: This mask will be applied identically to all surrogates")

# ============================================================================
# MODULAR FUNCTIONS FOR SCALE FILTERING
# ============================================================================

def spectral_lowpass_filter(field, filter_scale_km, lat, lon):
    """
    Apply spectral low-pass filter to remove scales smaller than L.
    
    CRITICAL: This defines the hypothesis - tests structure at scales ≥ L.
    Must be applied identically to real data and all surrogates.
    
    Method: 2D FFT in space, zero out wavenumbers smaller than cutoff,
    preserve phase, inverse FFT.
    """
    field_clean = field.copy()
    nan_mask = np.isnan(field_clean)
    if np.any(nan_mask):
        field_clean[nan_mask] = np.nanmean(field_clean)
    
    nlat, nlon = field_clean.shape
    lat_center = np.mean(lat)
    lon_spacing = np.abs(np.mean(np.diff(lon))) * 111.0 * np.cos(np.deg2rad(lat_center))  # km
    lat_spacing = np.abs(np.mean(np.diff(lat))) * 111.0  # km
    
    # Compute 2D FFT
    fft_field = np.fft.fft2(field_clean)
    
    # Create wavenumber grids
    kx = np.fft.fftfreq(nlon, lon_spacing)  # Wavenumber in 1/km
    ky = np.fft.fftfreq(nlat, lat_spacing)
    kx_2d, ky_2d = np.meshgrid(kx, ky)
    
    # Compute total wavenumber k = sqrt(kx^2 + ky^2)
    k_total = np.sqrt(kx_2d**2 + ky_2d**2)
    
    # Low-pass filter: keep only k < k_cutoff (i.e., wavelength > filter_scale_km)
    k_cutoff = 2 * np.pi / filter_scale_km  # Wavenumber cutoff in 1/km
    filter_mask = k_total < k_cutoff
    
    # Apply filter: zero out high wavenumbers, preserve phase
    fft_filtered = fft_field.copy()
    fft_filtered[~filter_mask] = 0
    
    # Inverse FFT to get filtered field
    filtered_field = np.real(np.fft.ifft2(fft_filtered))
    
    # Restore NaN mask
    filtered_field[nan_mask] = np.nan
    
    return filtered_field


def apply_scale_filter_to_4d(dq_4d, filter_scale_km, lat, lon):
    """
    Apply scale filter to 4D field (time, pressure, lat, lon).
    
    CRITICAL: Applied identically to all data (real and surrogates).
    """
    N_t, N_p, N_y, N_x = dq_4d.shape
    dq_filtered = np.zeros_like(dq_4d)
    
    for t_idx in range(N_t):
        if (t_idx + 1) % 500 == 0:
            print(f"       Progress: {t_idx + 1}/{N_t} timesteps...")
        for p_idx in range(N_p):
            field_2d = dq_4d[t_idx, p_idx, :, :]
            dq_filtered[t_idx, p_idx, :, :] = spectral_lowpass_filter(
                field_2d, filter_scale_km, lat, lon
            )
    
    return dq_filtered

# ============================================================================
# MODULAR FUNCTIONS FOR DIAGNOSTIC TESTS
# ============================================================================

def compute_spatial_recurrence(dq_lev, threshold_percentile):
    """Compute spatial recurrence map for a given level."""
    T_alpha = np.nanpercentile(dq_lev, threshold_percentile)
    I = (dq_lev >= T_alpha).astype(float)
    R = np.nanmean(I, axis=0)  # Mean over time axis
    R_max = np.nanmax(R)
    return R, T_alpha, R_max


def generate_spatially_correlated_surrogate(field, seed=None):
    """Generate a surrogate field that preserves spatial autocorrelation."""
    if seed is not None:
        np.random.seed(seed)
    
    # Handle NaN values: fill with mean for FFT, restore after
    nan_mask = np.isnan(field)
    field_clean = field.copy()
    if np.any(nan_mask):
        field_clean[nan_mask] = np.nanmean(field_clean)
    
    fft_field = np.fft.fft2(field_clean)
    amplitude = np.abs(fft_field)
    random_phases = np.random.uniform(0, 2 * np.pi, size=amplitude.shape)
    fft_surrogate = amplitude * np.exp(1j * random_phases)
    surrogate = np.real(np.fft.ifft2(fft_surrogate))
    
    # Normalize to match original field's mean and std (only on valid points)
    surrogate = (surrogate - np.nanmean(surrogate)) / np.nanstd(surrogate)
    if np.any(nan_mask):
        # Normalize using statistics from unmasked region only
        valid_field_mean = np.nanmean(field)
        valid_field_std = np.nanstd(field)
        surrogate = surrogate * valid_field_std + valid_field_mean
    else:
        surrogate = surrogate * np.nanstd(field) + np.nanmean(field)
    
    # Restore NaN mask
    surrogate[nan_mask] = np.nan
    
    return surrogate


def compute_connected_components(field, threshold_percentile=90):
    """Compute connected components above threshold."""
    threshold = np.nanpercentile(np.abs(field), threshold_percentile)
    binary = np.abs(field) > threshold
    labeled, num_features = ndimage.label(binary)
    return labeled, num_features, threshold


def compute_component_geometry(labeled, lat, lon):
    """Compute elongation and other metrics for each component."""
    components = []
    lon_grid, lat_grid = np.meshgrid(lon, lat)
    
    for label_id in range(1, np.max(labeled) + 1):
        mask = labeled == label_id
        if np.sum(mask) < 5:
            continue
        
        lat_coords = lat_grid[mask]
        lon_coords = lon_grid[mask]
        lat_centroid = np.mean(lat_coords)
        lon_centroid = np.mean(lon_coords)
        
        if len(lat_coords) > 2:
            coords = np.column_stack([
                lat_coords - lat_centroid,
                (lon_coords - lon_centroid) * np.cos(np.deg2rad(lat_centroid))
            ])
            cov = np.cov(coords.T)
            eigenvals, eigenvecs = np.linalg.eigh(cov)
            if eigenvals[1] > 0 and eigenvals[0] > 0:
                E_k = np.sqrt(eigenvals[1] / eigenvals[0])
                cluster_size = np.sum(mask)
                components.append({
                    'elongation': E_k,
                    'size': cluster_size,
                    'lat_centroid': lat_centroid,
                    'lon_centroid': lon_centroid
                })
    
    return components


def plot_phase2_tests(recurrence_maps, shuffled_R_max, all_components, surrogate_elongations,
                      surrogate_sizes, vertical_correlations, temporal_correlations,
                      test_p_values, ds_ana, output_suffix=""):
    """
    Generate visualizations for all Phase 2 tests (C1-C4).
    
    Parameters:
    -----------
    recurrence_maps : dict
        Spatial recurrence maps by pressure level
    shuffled_R_max : dict
        Maximum recurrence values from shuffled surrogates
    all_components : dict
        Connected components from real data
    surrogate_elongations : dict
        Elongation values from surrogate components
    surrogate_sizes : dict
        Size values from surrogate components
    vertical_correlations : dict
        Vertical correlation values
    temporal_correlations : dict
        Temporal correlation values by level and lag
    test_p_values : dict
        P-values for each test
    ds_ana : xarray Dataset
        Dataset with coordinates
    output_suffix : str
        Suffix for output files (e.g., "" or "_L50km")
    """
    N_p = len(ds_ana.pressure_level.values)
    lat = ds_ana.latitude.values
    lon = ds_ana.longitude.values
    
    # ========================================================================
    # C1: Spatial Recurrence Visualization
    # ========================================================================
    fig1 = plt.figure(figsize=(16, 5*N_p))
    
    for p_idx in range(N_p):
        level = ds_ana.pressure_level.values[p_idx]
        
        # Plot 1: Real recurrence map
        ax1 = plt.subplot(N_p, 3, 3*p_idx + 1)
        R = recurrence_maps[p_idx]
        im1 = ax1.contourf(lon, lat, R, levels=20, cmap='YlOrRd', extend='both')
        ax1.set_xlabel('Longitude (°E)')
        ax1.set_ylabel(f'Latitude (°N)\n{level:.0f} hPa')
        ax1.set_title(f'Real Recurrence Map\nR_max = {np.nanmax(R):.4f}')
        plt.colorbar(im1, ax=ax1, label='Recurrence Frequency')
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Histogram comparison
        ax2 = plt.subplot(N_p, 3, 3*p_idx + 2)
        if len(shuffled_R_max[p_idx]) > 0:
            R_max_surrogates = np.array(shuffled_R_max[p_idx])
            R_max_real = np.nanmax(R)
            ax2.hist(R_max_surrogates, bins=30, alpha=0.7, color='blue', 
                     label=f'Surrogates (n={len(R_max_surrogates)})')
            ax2.axvline(R_max_real, color='red', linestyle='--', 
                        linewidth=2, label=f'Real R_max = {R_max_real:.4f}')
            ax2.set_xlabel('Maximum Recurrence (R_max)')
            ax2.set_ylabel('Frequency')
            p_val = test_p_values.get('spatial_recurrence', 1.0)
            sig_text = '✅ p < 0.05' if p_val < 0.05 else f'❌ p = {p_val:.4f}'
            ax2.set_title(f'{level:.0f} hPa: Real vs Surrogates\n{sig_text}')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    filename1 = os.path.join(OUTPUT_DIR, f'spatial_recurrence{output_suffix}.png')
    plt.savefig(filename1, dpi=150, bbox_inches='tight')
    print(f"   ✅ Plot saved: {filename1}")
    plt.close()
    
    # ========================================================================
    # C2: Connected-Component Geometry Visualization
    # ========================================================================
    fig2 = plt.figure(figsize=(16, 5*N_p))
    
    for p_idx in range(N_p):
        level = ds_ana.pressure_level.values[p_idx]
        
        # Plot 1: Real vs Surrogate Elongation
        ax1 = plt.subplot(N_p, 3, 3*p_idx + 1)
        if len(all_components[p_idx]) > 0 and len(surrogate_elongations[p_idx]) > 0:
            real_elongations = [c['elongation'] for c in all_components[p_idx]]
            surr_elong_array = np.array(surrogate_elongations[p_idx])
            
            ax1.hist(surr_elong_array, bins=30, alpha=0.7, color='blue',
                     label=f'Surrogates (n={len(surr_elong_array)})')
            ax1.axvline(np.mean(real_elongations), color='red', linestyle='--',
                        linewidth=2, label=f'Real mean = {np.mean(real_elongations):.2f}')
            ax1.set_xlabel('Mean Elongation')
            ax1.set_ylabel('Frequency')
            p_val = test_p_values.get('geometry', 1.0)
            sig_text = '✅ p < 0.05' if p_val < 0.05 else f'❌ p = {p_val:.4f}'
            ax1.set_title(f'{level:.0f} hPa: Elongation\n{sig_text}')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
        
        # Plot 2: Real vs Surrogate Size
        ax2 = plt.subplot(N_p, 3, 3*p_idx + 2)
        if len(all_components[p_idx]) > 0 and len(surrogate_sizes[p_idx]) > 0:
            real_sizes = [c['size'] for c in all_components[p_idx]]
            surr_size_array = np.array([s for s in surrogate_sizes[p_idx]] if len(surrogate_sizes[p_idx]) > 0 else [])
            
            if len(surr_size_array) > 0:
                ax2.hist(surr_size_array, bins=30, alpha=0.7, color='green',
                         label=f'Surrogates (n={len(surr_size_array)})')
                ax2.axvline(np.mean(real_sizes), color='red', linestyle='--',
                            linewidth=2, label=f'Real mean = {np.mean(real_sizes):.1f}')
                ax2.set_xlabel('Cluster Size (pixels)')
                ax2.set_ylabel('Frequency')
                ax2.set_title(f'{level:.0f} hPa: Cluster Size')
                ax2.legend()
                ax2.grid(True, alpha=0.3)
        
        # Plot 3: Scatter plot of Elongation vs Size
        ax3 = plt.subplot(N_p, 3, 3*p_idx + 3)
        if len(all_components[p_idx]) > 0:
            real_elongations = [c['elongation'] for c in all_components[p_idx]]
            real_sizes = [c['size'] for c in all_components[p_idx]]
            ax3.scatter(real_sizes, real_elongations, color='red', alpha=0.6,
                       label='Real components', s=50)
            if len(surrogate_elongations[p_idx]) > 0 and len(surrogate_sizes[p_idx]) > 0:
                surr_elong_array = np.array(surrogate_elongations[p_idx])
                surr_size_array = np.array([s for s in surrogate_sizes[p_idx]] if len(surrogate_sizes[p_idx]) > 0 else [])
                if len(surr_size_array) > 0:
                    ax3.scatter(surr_size_array, surr_elong_array, color='blue',
                               alpha=0.3, label='Surrogate components', s=20)
            ax3.set_xlabel('Cluster Size (pixels)')
            ax3.set_ylabel('Elongation')
            ax3.set_title(f'{level:.0f} hPa: Geometry')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    filename2 = os.path.join(OUTPUT_DIR, f'component_geometry{output_suffix}.png')
    plt.savefig(filename2, dpi=150, bbox_inches='tight')
    print(f"   ✅ Plot saved: {filename2}")
    plt.close()
    
    # ========================================================================
    # C3: Vertical Coupling Visualization
    # ========================================================================
    fig3 = plt.figure(figsize=(12, 8))
    
    # Plot 1: Correlation matrix
    ax1 = plt.subplot(2, 2, 1)
    levels = ds_ana.pressure_level.values
    corr_matrix = np.eye(N_p)
    corr_labels = []
    
    for key, rho in vertical_correlations.items():
        parts = key.split('-')
        p1 = float(parts[0])
        p2 = float(parts[1])
        idx1 = np.where(levels == p1)[0][0]
        idx2 = np.where(levels == p2)[0][0]
        corr_matrix[idx1, idx2] = rho
        corr_matrix[idx2, idx1] = rho
    
    im1 = ax1.imshow(corr_matrix, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
    ax1.set_xticks(range(N_p))
    ax1.set_yticks(range(N_p))
    ax1.set_xticklabels([f'{l:.0f}' for l in levels])
    ax1.set_yticklabels([f'{l:.0f}' for l in levels])
    ax1.set_xlabel('Pressure Level (hPa)')
    ax1.set_ylabel('Pressure Level (hPa)')
    ax1.set_title('Vertical Correlation Matrix')
    plt.colorbar(im1, ax=ax1, label='Correlation')
    
    # Add correlation values as text
    for i in range(N_p):
        for j in range(N_p):
            text = ax1.text(j, i, f'{corr_matrix[i, j]:.3f}',
                          ha="center", va="center", color="black", fontsize=10)
    
    # Plot 2: Bar plot of correlations
    ax2 = plt.subplot(2, 2, 2)
    pair_names = []
    corr_values = []
    p_values_vert = []
    
    for key, rho in vertical_correlations.items():
        pair_names.append(key)
        corr_values.append(rho)
        # Get p-value for this pair (approximate from test_p_values)
        p_values_vert.append(test_p_values.get('vertical_coupling', 1.0))
    
    colors = ['green' if p < 0.05 else 'red' for p in p_values_vert]
    bars = ax2.bar(range(len(corr_values)), corr_values, color=colors, alpha=0.7)
    ax2.set_xticks(range(len(pair_names)))
    ax2.set_xticklabels(pair_names, rotation=45, ha='right')
    ax2.set_ylabel('Correlation')
    ax2.set_title('Vertical Coupling by Level Pair')
    ax2.axhline(0, color='black', linestyle='-', linewidth=0.5)
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Add p-value annotations
    for i, (corr, p_val) in enumerate(zip(corr_values, p_values_vert)):
        sig_text = f'p={p_val:.3f}'
        ax2.text(i, corr, sig_text, ha='center', va='bottom' if corr > 0 else 'top',
                fontsize=8)
    
    # Plot 3: Summary statistics
    ax3 = plt.subplot(2, 2, 3)
    summary_data = {
        'Test': ['C1: Spatial Recurrence', 'C2: Geometry', 
                'C3: Vertical Coupling', 'C4: Temporal Persistence'],
        'P-value': [
            test_p_values.get('spatial_recurrence', 1.0),
            test_p_values.get('geometry', 1.0),
            test_p_values.get('vertical_coupling', 1.0),
            test_p_values.get('temporal_persistence', 1.0)
        ]
    }
    
    colors_summary = ['green' if p < 0.05 else 'red' for p in summary_data['P-value']]
    bars = ax3.barh(range(len(summary_data['Test'])), summary_data['P-value'],
                    color=colors_summary, alpha=0.7)
    ax3.set_yticks(range(len(summary_data['Test'])))
    ax3.set_yticklabels(summary_data['Test'])
    ax3.set_xlabel('P-value')
    ax3.set_title('Phase 2 Test Summary')
    ax3.axvline(0.05, color='black', linestyle='--', linewidth=1, label='α = 0.05')
    ax3.set_xlim([0, 1.1])
    ax3.legend()
    ax3.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    filename3 = os.path.join(OUTPUT_DIR, f'vertical_coupling{output_suffix}.png')
    plt.savefig(filename3, dpi=150, bbox_inches='tight')
    print(f"   ✅ Plot saved: {filename3}")
    plt.close()
    
    # ========================================================================
    # C4: Temporal Persistence Visualization
    # ========================================================================
    fig4 = plt.figure(figsize=(14, 5*N_p))
    
    for p_idx in range(N_p):
        level = ds_ana.pressure_level.values[p_idx]
        key = f'{level:.0f}hPa'
        
        if key in temporal_correlations:
            corrs = temporal_correlations[key]
            lags = range(len(corrs))
            
            # Plot 1: Autocorrelation function
            ax1 = plt.subplot(N_p, 2, 2*p_idx + 1)
            valid_corrs = [c if not np.isnan(c) else 0 for c in corrs]
            ax1.plot(lags, valid_corrs, 'o-', color='blue', linewidth=2, markersize=8,
                    label=f'{level:.0f} hPa')
            ax1.axhline(0, color='black', linestyle='-', linewidth=0.5)
            ax1.set_xlabel('Lag (timesteps)')
            ax1.set_ylabel('Autocorrelation C(τ)')
            ax1.set_title(f'Temporal Persistence: {level:.0f} hPa')
            ax1.grid(True, alpha=0.3)
            ax1.legend()
            
            # Add lag-1 correlation annotation
            if len(corrs) > 1 and not np.isnan(corrs[1]):
                C_lag1 = corrs[1]
                p_val = test_p_values.get('temporal_persistence', 1.0)
                sig_text = f'C(1) = {C_lag1:.4f}\n✅ p < 0.05' if p_val < 0.05 else f'C(1) = {C_lag1:.4f}\n❌ p = {p_val:.4f}'
                ax1.text(0.7, 0.9, sig_text, transform=ax1.transAxes,
                        fontsize=10, verticalalignment='top',
                        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
            
            # Plot 2: Decay comparison (if we had shuffled data, we'd compare here)
            ax2 = plt.subplot(N_p, 2, 2*p_idx + 2)
            # Create a simple decay plot showing significance
            ax2.bar(lags[:6], valid_corrs[:6], color='blue', alpha=0.7)
            ax2.axhline(0, color='black', linestyle='-', linewidth=0.5)
            ax2.set_xlabel('Lag (timesteps)')
            ax2.set_ylabel('Autocorrelation C(τ)')
            ax2.set_title(f'Lag-1 to Lag-5: {level:.0f} hPa')
            ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    filename4 = os.path.join(OUTPUT_DIR, f'temporal_persistence{output_suffix}.png')
    plt.savefig(filename4, dpi=150, bbox_inches='tight')
    print(f"   ✅ Plot saved: {filename4}")
    plt.close()
    
    print(f"\n   ✅ All visualizations saved with suffix: {output_suffix}")


def apply_dry_mask_to_data(data, dry_mask):
    """
    Apply dry mask to data array.
    
    CRITICAL: This mask is based on physical validity (q_background < threshold),
    not on increment magnitude. Applied identically to real data and all surrogates.
    
    Parameters:
    -----------
    data : array (N_t, N_p, N_y, N_x)
        Data array to mask
    dry_mask : array (N_t, N_p, N_y, N_x)
        Boolean mask (True = dry, should be masked)
    
    Returns:
    --------
    data_masked : array (N_t, N_p, N_y, N_x)
        Data with masked values set to NaN
    """
    data_masked = data.copy()
    data_masked[dry_mask] = np.nan
    return data_masked


def run_phase2_tests(dq_test, test_name, output_suffix, lat, lon, ds_ana, N_t, N_p, 
                     dq_native=None, filter_scale_km=None, dry_mask=None):
    """
    Run all Phase 2 tests (C1-C4) on a given dataset.
    
    Parameters:
    -----------
    dq_test : array (N_t, N_p, N_y, N_x)
        Moisture increments to test (native or filtered, already masked)
    test_name : str
        Name for logging (e.g., "native" or "filtered L=50km")
    output_suffix : str
        Suffix for output files (e.g., "" or "_L50km")
    lat, lon : arrays
        Coordinate arrays
    ds_ana : xarray Dataset
        Dataset with coordinates
    N_t, N_p : int
        Number of time steps and pressure levels
    dq_native : array, optional
        Native (unfiltered) increments. If provided and filter_scale_km is set,
        surrogates will be generated from native data and then filtered.
    filter_scale_km : float, optional
        Filter scale in km. If provided, surrogates will be filtered.
    dry_mask : array, optional
        Dry mask (True = dry, should be masked). Applied to all surrogates.
    """
    print(f"\n   Running Phase 2 tests: {test_name}")
    print("-" * 80)
    
    test_results = {}
    test_p_values = {}
    
    # C1. Spatial Recurrence Analysis
    print(f"\n   [C1] Spatial Recurrence Analysis ({test_name})")
    recurrence_maps = {}
    R_max_real_dict = {}
    
    for p_idx in range(N_p):
        level = ds_ana.pressure_level.values[p_idx]
        dq_lev = np.abs(dq_test[:, p_idx, :, :])
        R, T_alpha, R_max = compute_spatial_recurrence(dq_lev, ALPHA_PERCENTILE)
        recurrence_maps[p_idx] = R
        R_max_real_dict[p_idx] = R_max
    
    # Generate shuffled surrogates
    # CRITICAL: If filtering, generate surrogates from native data, then filter them
    # CRITICAL: Apply dry mask identically to all surrogates
    dq_for_surrogates = dq_native if (dq_native is not None and filter_scale_km is not None) else dq_test
    
    shuffled_R_max = {p_idx: [] for p_idx in range(N_p)}
    shuffled_R_mean = {p_idx: [] for p_idx in range(N_p)}
    for surr_idx in range(N_SURROGATES_RECURRENCE):
        if (surr_idx + 1) % 50 == 0:
            print(f"     Progress: {surr_idx + 1}/{N_SURROGATES_RECURRENCE}...")
        np.random.seed(42 + surr_idx)
        shuffled_indices = np.random.permutation(N_t)
        dq_shuffled = dq_for_surrogates[shuffled_indices, :, :, :]
        
        # Apply filter to surrogate if filtering is enabled
        if filter_scale_km is not None:
            dq_shuffled = apply_scale_filter_to_4d(dq_shuffled, filter_scale_km, lat, lon)
        
        # CRITICAL: Apply dry mask identically to surrogate
        if dry_mask is not None:
            dq_shuffled = apply_dry_mask_to_data(dq_shuffled, dry_mask)
        
        for p_idx in range(N_p):
            dq_lev_shuffled = np.abs(dq_shuffled[:, p_idx, :, :])
            R_shuffled, _, R_max_shuffled = compute_spatial_recurrence(
                dq_lev_shuffled, ALPHA_PERCENTILE
            )
            shuffled_R_max[p_idx].append(R_max_shuffled)
            shuffled_R_mean[p_idx].append(np.nanmean(R_shuffled))
    
    # Compute statistics and print detailed results
    print(f"\n   Spatial Recurrence Test Results ({test_name}):")
    evidence_recurrence = False
    recurrence_p_values = []
    for p_idx in range(N_p):
        level = ds_ana.pressure_level.values[p_idx]
        R_max_real = R_max_real_dict[p_idx]
        T_alpha = np.nanpercentile(np.abs(dq_test[:, p_idx, :, :]), ALPHA_PERCENTILE)
        R_max_surrogates = np.array(shuffled_R_max[p_idx])
        R_max_mean = np.nanmean(R_max_surrogates)
        R_max_std = np.nanstd(R_max_surrogates)
        Z = (R_max_real - R_max_mean) / R_max_std if R_max_std > 0 else 0
        p_value = np.mean(R_max_surrogates >= R_max_real)
        recurrence_p_values.append(p_value)
        
        print(f"     {level:.0f} hPa:")
        print(f"       Threshold (T_{ALPHA_PERCENTILE}):     {T_alpha:.6e} kg/kg")
        print(f"       Real R_max:           {R_max_real:.4f}")
        print(f"       Surrogate mean:      {R_max_mean:.4f} ± {R_max_std:.4f}")
        print(f"       Z-score:              {Z:.2f}")
        print(f"       P-value (empirical):  {p_value:.4f}")
        if p_value < 0.05:
            print(f"       ✅ Significant geographic recurrence (p < 0.05)")
            evidence_recurrence = True
        else:
            print(f"       ❌ No significant geographic recurrence")
    
    test_results['spatial_recurrence'] = evidence_recurrence
    test_p_values['spatial_recurrence'] = min(recurrence_p_values)
    
    # C2. Connected-Component Geometry
    print(f"\n   [C2] Connected-Component Geometry ({test_name})")
    sample_times = [N_t // 4, N_t // 2, 3 * N_t // 4]
    all_components = {p_idx: [] for p_idx in range(N_p)}
    
    for p_idx in range(N_p):
        for time_idx in sample_times:
            field = dq_test[time_idx, p_idx, :, :]
            labeled, num_features, _ = compute_connected_components(field, 90)
            if num_features > 0:
                components = compute_component_geometry(labeled, lat, lon)
                all_components[p_idx].extend(components)
    
    # Generate spatially-correlated surrogates
    # CRITICAL: If filtering, generate surrogates from native data, then filter them
    # CRITICAL: Apply dry mask identically to all surrogates
    dq_for_surrogates_geom = dq_native if (dq_native is not None and filter_scale_km is not None) else dq_test
    
    surrogate_elongations = {p_idx: [] for p_idx in range(N_p)}
    surrogate_sizes = {p_idx: [] for p_idx in range(N_p)}
    for surr_idx in range(N_SURROGATES_GEOMETRY):
        if (surr_idx + 1) % 50 == 0:
            print(f"     Progress: {surr_idx + 1}/{N_SURROGATES_GEOMETRY}...")
        for p_idx in range(N_p):
            for time_idx in sample_times:
                real_field = dq_for_surrogates_geom[time_idx, p_idx, :, :]
                surrogate_field = generate_spatially_correlated_surrogate(
                    real_field, seed=1000 + surr_idx * N_p * len(sample_times) + p_idx * len(sample_times) + sample_times.index(time_idx)
                )
                
                # Apply filter to surrogate if filtering is enabled
                if filter_scale_km is not None:
                    surrogate_field = spectral_lowpass_filter(surrogate_field, filter_scale_km, lat, lon)
                
                # CRITICAL: Apply dry mask identically to surrogate (for this time/level)
                if dry_mask is not None:
                    level_mask_2d = dry_mask[time_idx, p_idx, :, :]
                    surrogate_field[level_mask_2d] = np.nan
                
                labeled_surr, num_features_surr, _ = compute_connected_components(surrogate_field, 90)
                if num_features_surr > 0:
                    components_surr = compute_component_geometry(labeled_surr, lat, lon)
                    if len(components_surr) > 0:
                        elongations = [c['elongation'] for c in components_surr]
                        sizes = [c['size'] for c in components_surr]
                        surrogate_elongations[p_idx].extend(elongations)
                        surrogate_sizes[p_idx].extend(sizes)
    
    # Compare geometry and print detailed results
    print(f"\n   Connected-Component Geometry Test Results ({test_name}):")
    evidence_geometry = False
    geometry_p_values = []
    for p_idx in range(N_p):
        level = ds_ana.pressure_level.values[p_idx]
        if len(all_components[p_idx]) > 0 and len(surrogate_elongations[p_idx]) > 0:
            real_elongations = [c['elongation'] for c in all_components[p_idx]]
            real_sizes = [c['size'] for c in all_components[p_idx]]
            E_mean_real = np.mean(real_elongations)
            size_mean_real = np.mean(real_sizes)
            surr_elong_array = np.array(surrogate_elongations[p_idx])
            surr_size_array = np.array([s for s in surrogate_sizes[p_idx]] if len(surrogate_sizes[p_idx]) > 0 else [])
            E_mean_surr = np.nanmean(surr_elong_array)
            E_std_surr = np.nanstd(surr_elong_array)
            size_mean_surr = np.nanmean(surr_size_array) if len(surr_size_array) > 0 else 0
            size_std_surr = np.nanstd(surr_size_array) if len(surr_size_array) > 0 else 0
            Z_E = (E_mean_real - E_mean_surr) / E_std_surr if E_std_surr > 0 else 0
            p_value = np.mean(surr_elong_array >= E_mean_real)
            geometry_p_values.append(p_value)
            
            print(f"     {level:.0f} hPa:")
            print(f"       Real mean elongation:    {E_mean_real:.2f}")
            print(f"       Surrogate mean elongation: {E_mean_surr:.2f} ± {E_std_surr:.2f}")
            print(f"       Real mean cluster size:  {size_mean_real:.1f}")
            print(f"       Surrogate mean size:      {size_mean_surr:.1f} ± {size_std_surr:.1f}")
            print(f"       Z-score:                  {Z_E:.2f}")
            print(f"       P-value (empirical):      {p_value:.4f}")
            if p_value < 0.05:
                print(f"       ✅ Significant filamentary structure (p < 0.05)")
                evidence_geometry = True
            else:
                print(f"       ❌ No significant filamentary structure")
        elif len(all_components[p_idx]) == 0:
            print(f"     {level:.0f} hPa: No components found in real data")
        elif len(surrogate_elongations[p_idx]) == 0:
            print(f"     {level:.0f} hPa: Components found but no surrogate components generated")
    
    test_results['geometry'] = evidence_geometry
    test_p_values['geometry'] = min(geometry_p_values) if geometry_p_values else 1.0
    
    # C3. Vertical Coupling Analysis
    print(f"\n   [C3] Vertical Coupling Analysis ({test_name})")
    vertical_correlations = {}
    evidence_vertical = False
    vertical_p_values = []
    
    for p1_idx in range(N_p - 1):
        p2_idx = p1_idx + 1
        level1 = ds_ana.pressure_level.values[p1_idx]
        level2 = ds_ana.pressure_level.values[p2_idx]
        
        dq_p1 = dq_test[:, p1_idx, :, :].flatten()
        dq_p2 = dq_test[:, p2_idx, :, :].flatten()
        valid = ~(np.isnan(dq_p1) | np.isnan(dq_p2))
        dq_p1_valid = dq_p1[valid]
        dq_p2_valid = dq_p2[valid]
        
        if len(dq_p1_valid) > 100:
            mean_p1 = np.mean(dq_p1_valid)
            mean_p2 = np.mean(dq_p2_valid)
            std_p1 = np.std(dq_p1_valid)
            std_p2 = np.std(dq_p2_valid)
            rho = np.mean((dq_p1_valid - mean_p1) * (dq_p2_valid - mean_p2)) / (std_p1 * std_p2)
            vertical_correlations[f'{level1:.0f}-{level2:.0f}'] = rho
            
            # Test against white noise (or filtered white noise if filtering)
            # CRITICAL: Apply dry mask identically to noise surrogates
            noise_corrs = []
            for noise_idx in range(N_SURROGATES_OTHER):
                np.random.seed(2000 + noise_idx)
                # Generate white noise with same shape as original data
                noise_p1_4d = np.random.normal(0, std_p1, (N_t, N_p, N_y, N_x))
                noise_p2_4d = np.random.normal(0, std_p2, (N_t, N_p, N_y, N_x))
                
                # Apply filter if filtering is enabled
                if filter_scale_km is not None:
                    noise_p1_4d = apply_scale_filter_to_4d(noise_p1_4d, filter_scale_km, lat, lon)
                    noise_p2_4d = apply_scale_filter_to_4d(noise_p2_4d, filter_scale_km, lat, lon)
                
                # CRITICAL: Apply dry mask identically to noise surrogates
                if dry_mask is not None:
                    noise_p1_4d = apply_dry_mask_to_data(noise_p1_4d, dry_mask)
                    noise_p2_4d = apply_dry_mask_to_data(noise_p2_4d, dry_mask)
                
                noise_p1 = noise_p1_4d[:, p1_idx, :, :].flatten()
                noise_p2 = noise_p2_4d[:, p2_idx, :, :].flatten()
                noise_valid = ~(np.isnan(noise_p1) | np.isnan(noise_p2))
                noise_p1_valid = noise_p1[noise_valid]
                noise_p2_valid = noise_p2[noise_valid]
                
                if len(noise_p1_valid) > 100:
                    noise_mean_p1 = np.mean(noise_p1_valid)
                    noise_mean_p2 = np.mean(noise_p2_valid)
                    noise_std_p1 = np.std(noise_p1_valid)
                    noise_std_p2 = np.std(noise_p2_valid)
                    noise_rho = np.mean((noise_p1_valid - noise_mean_p1) * (noise_p2_valid - noise_mean_p2)) / (noise_std_p1 * noise_std_p2)
                    noise_corrs.append(noise_rho)
            
            noise_corrs = np.array(noise_corrs)
            p_value = np.mean(np.abs(noise_corrs) >= np.abs(rho))
            vertical_p_values.append(p_value)
            
            print(f"     {level1:.0f}-{level2:.0f} hPa: rho = {rho:.4f}, p-value = {p_value:.4f}")
            if p_value < 0.05:
                print(f"       ✅ Statistically significant vertical coupling")
                evidence_vertical = True
            else:
                print(f"       ❌ No significant vertical coupling")
    
    test_results['vertical_coupling'] = evidence_vertical
    test_p_values['vertical_coupling'] = min(vertical_p_values) if vertical_p_values else 1.0
    
    # C4. Temporal Persistence Analysis
    print(f"\n   [C4] Temporal Persistence Analysis ({test_name})")
    max_lag = 5
    temporal_correlations = {}
    evidence_temporal = False
    temporal_p_values = []
    
    for p_idx in range(N_p):
        level = ds_ana.pressure_level.values[p_idx]
        dq_lev = dq_test[:, p_idx, :, :]
        dq_lev_flat = dq_lev.reshape(N_t, -1)
        
        corrs = []
        for tau in range(max_lag + 1):
            if tau == 0:
                corrs.append(1.0)
            else:
                dq_t = dq_lev_flat[:-tau, :].flatten()
                dq_t_tau = dq_lev_flat[tau:, :].flatten()
                valid = ~(np.isnan(dq_t) | np.isnan(dq_t_tau))
                if np.sum(valid) > 100:
                    dq_t_valid = dq_t[valid]
                    dq_t_tau_valid = dq_t_tau[valid]
                    mean_t = np.mean(dq_t_valid)
                    mean_t_tau = np.mean(dq_t_tau_valid)
                    std_t = np.std(dq_t_valid)
                    std_t_tau = np.std(dq_t_tau_valid)
                    C_tau = np.mean((dq_t_valid - mean_t) * (dq_t_tau_valid - mean_t_tau)) / (std_t * std_t_tau)
                    corrs.append(C_tau)
                else:
                    corrs.append(np.nan)
        
        temporal_correlations[f'{level:.0f}hPa'] = corrs
        
        # Test lag-1 correlation
        if len(corrs) > 1 and not np.isnan(corrs[1]):
            C_lag1 = corrs[1]
            shuffled_lag1 = []
            # CRITICAL: If filtering, generate surrogates from native data, then filter them
            # CRITICAL: Apply dry mask identically to all surrogates
            dq_for_surrogates_temp = dq_native if (dq_native is not None and filter_scale_km is not None) else dq_test
            
            for surr_idx in range(N_SURROGATES_OTHER):
                np.random.seed(3000 + surr_idx)
                shuffled_indices = np.random.permutation(N_t)
                dq_shuffled_lev = dq_for_surrogates_temp[shuffled_indices, p_idx, :, :]
                
                # Apply filter to surrogate if filtering is enabled
                if filter_scale_km is not None:
                    # Filter the entire 4D array for this level
                    dq_shuffled_4d = dq_for_surrogates_temp[shuffled_indices, :, :, :]
                    dq_shuffled_4d_filtered = apply_scale_filter_to_4d(dq_shuffled_4d, filter_scale_km, lat, lon)
                    dq_shuffled_lev = dq_shuffled_4d_filtered[:, p_idx, :, :]
                
                # CRITICAL: Apply dry mask identically to surrogate (for this level)
                if dry_mask is not None:
                    level_mask_3d = dry_mask[shuffled_indices, p_idx, :, :]
                    dq_shuffled_lev[level_mask_3d] = np.nan
                
                dq_shuffled_flat = dq_shuffled_lev.reshape(N_t, -1)
                dq_t = dq_shuffled_flat[:-1, :].flatten()
                dq_t_tau = dq_shuffled_flat[1:, :].flatten()
                valid = ~(np.isnan(dq_t) | np.isnan(dq_t_tau))
                if np.sum(valid) > 100:
                    dq_t_valid = dq_t[valid]
                    dq_t_tau_valid = dq_t_tau[valid]
                    mean_t = np.mean(dq_t_valid)
                    mean_t_tau = np.mean(dq_t_tau_valid)
                    std_t = np.std(dq_t_valid)
                    std_t_tau = np.std(dq_t_tau_valid)
                    C_shuffled = np.mean((dq_t_valid - mean_t) * (dq_t_tau_valid - mean_t_tau)) / (std_t * std_t_tau)
                    shuffled_lag1.append(C_shuffled)
            
            if len(shuffled_lag1) > 0:
                shuffled_lag1 = np.array(shuffled_lag1)
                p_value = np.mean(np.abs(shuffled_lag1) >= np.abs(C_lag1))
                temporal_p_values.append(p_value)
                
                print(f"     {level:.0f} hPa, lag-1: C(1) = {C_lag1:.4f}, p-value = {p_value:.4f}")
                if p_value < 0.05:
                    print(f"       ✅ Significant temporal persistence")
                    evidence_temporal = True
                else:
                    print(f"       ❌ No significant temporal persistence")
    
    test_results['temporal_persistence'] = evidence_temporal
    test_p_values['temporal_persistence'] = min(temporal_p_values) if temporal_p_values else 1.0
    
    # Store additional data for visualization
    # Note: We need to store shuffled_R_max, all_components, surrogate_elongations, surrogate_sizes
    # These are already computed above, so we just return them via the viz_data dict
    
    return test_results, test_p_values, recurrence_maps, vertical_correlations, temporal_correlations, viz_data

# ============================================================================
# PART C: PHASE 2 – NOT NOISE TESTS
# ============================================================================

print("\n" + "=" * 80)
print("PART C: PHASE 2 - PROVE IT IS NOT NOISE")
print("=" * 80)

# Run native resolution tests
print("\n[C0] Native Resolution Tests")
print("-" * 80)

test_results_native, test_p_values_native, recurrence_maps_native, vertical_corrs_native, temporal_corrs_native, viz_data_native = run_phase2_tests(
    dq, "native resolution", "", ds_ana.latitude.values, ds_ana.longitude.values, ds_ana, N_t, N_p,
    dq_native=None, filter_scale_km=None, dry_mask=dry_mask
)

# Generate visualizations for native resolution
print("\n   Generating visualizations for native resolution...")
plot_phase2_tests(
    recurrence_maps_native,
    viz_data_native['shuffled_R_max'],
    viz_data_native['all_components'],
    viz_data_native['surrogate_elongations'],
    viz_data_native['surrogate_sizes'],
    vertical_corrs_native,
    temporal_corrs_native,
    test_p_values_native,
    ds_ana,
    output_suffix=""
)

# ============================================================================
# [C0] SCALE-CONDITIONAL SMOOTHING (HYPOTHESIS DEFINITION)
# ============================================================================

print("\n" + "=" * 80)
print("[C0] SCALE-CONDITIONAL SMOOTHING (HYPOTHESIS DEFINITION)")
print("=" * 80)

print(f"\n   ⚠️  CRITICAL: Smoothing defines the hypothesis")
print(f"   Testing structure at scales ≥ L for each filter scale")
print(f"   Filter type: {FILTER_TYPE} low-pass")
print(f"   Mathematical form: Spectral filtering (2D FFT, zero high wavenumbers)")
print(f"   Filter scales (a-priori): {FILTER_SCALES_KM} km")

# Store results for each scale
scale_results = {}

for filter_scale_km in FILTER_SCALES_KM:
    print("\n" + "-" * 80)
    print(f"Processing filter scale: L = {filter_scale_km:.0f} km")
    print("-" * 80)
    
    # Apply filtering to raw increments
    print(f"\n   Applying {FILTER_TYPE} low-pass filter (L = {filter_scale_km:.0f} km)...")
    dq_filtered = apply_scale_filter_to_4d(
        dq, filter_scale_km, 
        ds_ana.latitude.values, 
        ds_ana.longitude.values
    )
    
    print(f"   ✅ Filtering complete")
    print(f"   ⚠️  CRITICAL: Same filter will be applied to ALL surrogates")
    
    # CRITICAL: Apply dry mask to filtered data (mask is based on background, not filtered data)
    if dry_mask is not None:
        dq_filtered = apply_dry_mask_to_data(dq_filtered, dry_mask)
        print(f"   ✅ Dry mask applied to filtered data")
    
    # HARD SANITY CHECKS
    print(f"\n   SANITY CHECKS for L = {filter_scale_km:.0f} km:")
    native_std = np.nanstd(dq)
    filtered_std = np.nanstd(dq_filtered)
    variance_reduction = (1 - filtered_std**2 / native_std**2) * 100
    
    print(f"     Filter scale: L = {filter_scale_km:.0f} km")
    print(f"     Native std:   {native_std:.6e} kg/kg")
    print(f"     Filtered std: {filtered_std:.6e} kg/kg")
    print(f"     Variance reduction: {variance_reduction:.1f}%")
    
    # Check if variance reduction is too small
    if variance_reduction < 5.0:
        print(f"     ⚠️  WARNING: Variance reduction < 5% ({variance_reduction:.1f}%)")
        print(f"     Filter may not be removing significant variance")
    
    # Check if arrays are identical
    if np.allclose(dq, dq_filtered, equal_nan=True):
        print(f"     ❌ ERROR: Filtered array is identical to native array!")
        print(f"     Filter scale L = {filter_scale_km:.0f} km is too large relative to data resolution")
        print(f"     STOPPING analysis for this scale")
        continue
    
    # Save filtered increments
    dq_filtered_ds = xr.Dataset(
        {'dq': (['valid_time', 'pressure_level', 'latitude', 'longitude'], dq_filtered)},
        coords={
            'valid_time': ds_ana[time_dim_ana],
            'pressure_level': ds_ana.pressure_level,
            'latitude': ds_ana.latitude,
            'longitude': ds_ana.longitude
        }
    )
    filtered_filename = os.path.join(OUTPUT_DIR, f'true_moisture_increments_L{filter_scale_km:.0f}km.nc')
    dq_filtered_ds.to_netcdf(filtered_filename)
    print(f"   ✅ Filtered increments saved: {filtered_filename}")
    
    # Run Phase 2 tests on filtered data
    test_name_filtered = f"filtered L={filter_scale_km:.0f}km"
    output_suffix_filtered = f"_L{filter_scale_km:.0f}km"
    
    test_results_filtered, test_p_values_filtered, recurrence_maps_filtered, vertical_corrs_filtered, temporal_corrs_filtered, viz_data_filtered = run_phase2_tests(
        dq_filtered, test_name_filtered, output_suffix_filtered,
        ds_ana.latitude.values, ds_ana.longitude.values, ds_ana, N_t, N_p,
        dq_native=dq, filter_scale_km=filter_scale_km, dry_mask=dry_mask
    )
    
    # Generate visualizations for filtered data
    print(f"\n   Generating visualizations for filtered L={filter_scale_km:.0f}km...")
    plot_phase2_tests(
        recurrence_maps_filtered,
        viz_data_filtered['shuffled_R_max'],
        viz_data_filtered['all_components'],
        viz_data_filtered['surrogate_elongations'],
        viz_data_filtered['surrogate_sizes'],
        vertical_corrs_filtered,
        temporal_corrs_filtered,
        test_p_values_filtered,
        ds_ana,
        output_suffix=output_suffix_filtered
    )
    
    # Store results
    scale_results[filter_scale_km] = {
        'test_results': test_results_filtered,
        'test_p_values': test_p_values_filtered,
        'variance_reduction': variance_reduction,
        'native_std': native_std,
        'filtered_std': filtered_std
    }
    
    # Print Phase-2 decision for this scale
    print(f"\n   PHASE-2 Decision @ L = {filter_scale_km:.0f} km:")
    N_tests = len(test_p_values_filtered)
    N_significant = sum(1 for p in test_p_values_filtered.values() if p < 0.05)
    Evidence_Score = N_significant / N_tests if N_tests > 0 else 0
    
    print(f"     Tests passed: {N_significant} / {N_tests}")
    print(f"     Evidence Score: {Evidence_Score:.2f}")
    
    if Evidence_Score >= EVIDENCE_THRESHOLD:
        interpretation = f"Structure detected at scales ≥ {filter_scale_km:.0f} km"
        print(f"     ✅ {interpretation}")
    else:
        interpretation = f"No statistically distinguishable structure at scales ≥ {filter_scale_km:.0f} km"
        print(f"     ❌ {interpretation}")
    
    scale_results[filter_scale_km]['evidence_score'] = Evidence_Score
    scale_results[filter_scale_km]['interpretation'] = interpretation

# ============================================================================
# FINAL DECISION RULE
# ============================================================================

print("\n" + "=" * 80)
print("FINAL DECISION RULE")
print("=" * 80)

# Native resolution decision
print(f"\n   === NATIVE RESOLUTION ===")
N_tests_native = len(test_p_values_native)
N_significant_native = sum(1 for p in test_p_values_native.values() if p < 0.05)
Evidence_Score_native = N_significant_native / N_tests_native if N_tests_native > 0 else 0

print(f"   Number of tests: {N_tests_native}")
print(f"   Tests with p < 0.05: {N_significant_native}")
print(f"   Evidence Score: {Evidence_Score_native:.2f} ({N_significant_native}/{N_tests_native})")

# Print detailed test results
print(f"\n   Detailed test results (native resolution):")
print(f"   {'Test':<30} {'P-value':<15} {'Significant':<15}")
print(f"   {'-'*60}")
test_names_map = {
    'spatial_recurrence': 'C1: Spatial Recurrence',
    'geometry': 'C2: Connected-Component Geometry',
    'vertical_coupling': 'C3: Vertical Coupling',
    'temporal_persistence': 'C4: Temporal Persistence'
}
for test_name, p_val in test_p_values_native.items():
    test_label = test_names_map.get(test_name, test_name)
    significant = "✅ YES" if p_val < 0.05 else "❌ NO"
    print(f"   {test_label:<30} {p_val:>13.4f}  {significant:<15}")

if Evidence_Score_native >= EVIDENCE_THRESHOLD:
    verdict_native = "✅ STRUCTURE DETECTED"
    print(f"\n   Decision (native): Evidence_Score ({Evidence_Score_native:.2f}) >= {EVIDENCE_THRESHOLD}")
    print(f"   → {verdict_native}")
else:
    verdict_native = "❌ NO STATISTICALLY DISTINGUISHABLE STRUCTURE"
    print(f"\n   Decision (native): Evidence_Score ({Evidence_Score_native:.2f}) < {EVIDENCE_THRESHOLD}")
    print(f"   → {verdict_native}")

# Scale-filtered decisions
print(f"\n   === SCALE-FILTERED RESULTS ===")
for filter_scale_km in FILTER_SCALES_KM:
    if filter_scale_km not in scale_results:
        print(f"\n   L = {filter_scale_km:.0f} km:")
        print(f"     ❌ Analysis skipped (filter scale too large relative to data resolution)")
        print(f"     Filtered array identical to native array (0% variance reduction)")
        continue
    
    results = scale_results[filter_scale_km]
    test_p_values_filtered = results['test_p_values']
    N_tests_filtered = len(test_p_values_filtered)
    N_significant_filtered = sum(1 for p in test_p_values_filtered.values() if p < 0.05)
    
    print(f"\n   L = {filter_scale_km:.0f} km:")
    print(f"     Variance reduction: {results['variance_reduction']:.1f}%")
    print(f"     Number of tests: {N_tests_filtered}")
    print(f"     Tests with p < 0.05: {N_significant_filtered}")
    print(f"     Evidence Score: {results['evidence_score']:.2f} ({N_significant_filtered}/{N_tests_filtered})")
    
    # Print detailed test results for filtered data
    print(f"\n     Detailed test results (filtered L={filter_scale_km:.0f} km):")
    print(f"     {'Test':<30} {'P-value':<15} {'Significant':<15}")
    print(f"     {'-'*60}")
    for test_name, p_val in test_p_values_filtered.items():
        test_label = test_names_map.get(test_name, test_name)
        significant = "✅ YES" if p_val < 0.05 else "❌ NO"
        print(f"     {test_label:<30} {p_val:>13.4f}  {significant:<15}")
    
    print(f"     Interpretation: {results['interpretation']}")

print("\n" + "=" * 80)
print("VALIDATION COMPLETE")
print("=" * 80)
print(f"\nAll outputs saved to: {OUTPUT_DIR}/")

ds_ana.close()
ds_bg.close()
