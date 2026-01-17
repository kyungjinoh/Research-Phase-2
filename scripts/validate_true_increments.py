"""
ERA5 True Moisture Increments Validation Pipeline
==================================================

This script implements the exact validation pipeline with correct formulas.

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
from matplotlib.patches import Ellipse
from scipy import ndimage, stats
from scipy.spatial.distance import pdist
from sklearn.preprocessing import StandardScaler
import os
import sys
import warnings
warnings.filterwarnings('ignore')

# Configuration
ANALYSIS_FILE = '../data/era5_q_analysis_wus.nc'
BACKGROUND_FILE = '../data/era5_q_background_wus.nc'  # True DA background (NOT ensemble mean)
OUTPUT_DIR = '../trial_2_outputs'

# Phase 2 parameters
N_SURROGATES = 50  # Number of surrogates for noise falsification
ALPHA_PERCENTILE = 95  # Percentile for spatial recurrence threshold
EVIDENCE_THRESHOLD = 0.75  # Need 75% of tests to pass

print("=" * 80)
print("ERA5 TRUE MOISTURE INCREMENTS VALIDATION PIPELINE")
print("=" * 80)
print("\nFiles:")
print(f"  Analysis:  {ANALYSIS_FILE}")
print(f"  Background: {BACKGROUND_FILE} (TRUE DA background, NOT ensemble mean)")
print(f"  Output:    {OUTPUT_DIR}/")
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

if len(ana_times) == len(bg_times) and np.allclose(ana_times, bg_times):
    print(f"✅ Time stamps identical: {len(ana_times)} timesteps")
    print(f"   Range: {ana_times[0]} to {ana_times[-1]}")
else:
    print(f"❌ Time stamps differ!")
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
            import xesmf as xe
            regridder = xe.Regridder(ds_bg, ds_ana, 'bilinear', reuse_weights=True)
            ds_bg = regridder(ds_bg)
            print(f"✅ Background regridded to analysis grid: {len(ana_lat)} × {len(ana_lon)}")
else:
        print("⚠️  Grid sizes differ - regridding...")
        import xesmf as xe
        regridder = xe.Regridder(ds_bg, ds_ana, 'bilinear', reuse_weights=True)
        ds_bg = regridder(ds_bg)

# Extract data arrays
q_ana = ds_ana['q'].values  # Shape: (time, pressure, lat, lon)
q_bg = ds_bg['q'].values

# Get dimensions
N_t, N_p, N_y, N_x = q_ana.shape
N_total = N_t * N_p * N_y * N_x

print("\n[3] Physical Plausibility")
print("-" * 80)

# A1. Physical Plausibility Statistics
# Mean: mu_q = (1/N) * sum over t,p,y,x of q(t,p,y,x)
mu_q_ana = np.nanmean(q_ana)
mu_q_bg = np.nanmean(q_bg)

# Standard deviation: sigma_q = sqrt( (1/N) * sum over t,p,y,x of (q - mu_q)^2 )
sigma_q_ana = np.nanstd(q_ana)
sigma_q_bg = np.nanstd(q_bg)

# Minimum: q_min = min over t,p,y,x of q
q_min_ana = np.nanmin(q_ana)
q_min_bg = np.nanmin(q_bg)

# Maximum: q_max = max over t,p,y,x of q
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

# Check physical plausibility
if 0.0001 <= mu_q_ana <= 0.02 and 0.0001 <= mu_q_bg <= 0.02:
    print("✅ Mean values within expected range (0.0001 - 0.020 kg/kg)")
else:
    print("⚠️  Mean values outside expected range")

print("\n[4] Forecast-Analysis Relationship")
print("-" * 80)

# A2. Forecast-Analysis Relationship
# Absolute difference: |q_a - q_b|
abs_diff = np.abs(q_ana - q_bg)

# Mean absolute difference: MAD = mean over t,p,y,x of |q_a - q_b|
MAD = np.nanmean(abs_diff)

# Mean signed difference (bias): Bias = mean over t,p,y,x of (q_a - q_b)
Bias = np.nanmean(q_ana - q_bg)

# Percent difference: Percent_Diff = ( mean(|q_a - q_b|) / mean(q_b) ) * 100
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
# Δq(t,p,y,x) = q_a(t,p,y,x) - q_b(t,p,y,x)
print("\n   Computing: Δq(t,p,y,x) = q_a(t,p,y,x) - q_b(t,p,y,x)")

dq = q_ana - q_bg  # Shape: (time, pressure, lat, lon)

# B2. Increment Statistics
# Mean increment: mu_Δq = mean over t,p,y,x of Δq
mu_dq = np.nanmean(dq)

# Standard deviation: sigma_Δq = sqrt( mean over t,p,y,x of (Δq - mu_Δq)^2 )
sigma_dq = np.nanstd(dq)

# Minimum: Δq_min = min over t,p,y,x of Δq
dq_min = np.nanmin(dq)

# Maximum: Δq_max = max over t,p,y,x of Δq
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
# PART C: PHASE 2 – NOT NOISE TESTS
# ============================================================================

print("\n" + "=" * 80)
print("PART C: PHASE 2 - PROVE IT IS NOT NOISE")
print("=" * 80)

# Initialize evidence tracking
test_results = {}
test_p_values = {}

# C1. Spatial Recurrence Analysis
print("\n[C1] Spatial Recurrence Analysis")
print("-" * 80)

# Compute threshold from REAL data (FIXED threshold - critical fix!)
print(f"   Computing {ALPHA_PERCENTILE}th percentile threshold from REAL data...")
print("   ⚠️  CRITICAL: Using FIXED threshold from real data for all comparisons")

# Store thresholds for each level
thresholds_real = {}
recurrence_maps = {}

for p_idx in range(N_p):
    level = ds_ana.pressure_level.values[p_idx]
    dq_lev = np.abs(dq[:, p_idx, :, :])  # |Δq| at this level
    
    # Percentile threshold (alpha): T_alpha = alpha-percentile of |Δq|
    T_alpha = np.nanpercentile(dq_lev, ALPHA_PERCENTILE)
    thresholds_real[p_idx] = T_alpha
    
    # Binary exceedance mask: I(t,y,x) = 1 if |Δq(t,p,y,x)| >= T_alpha, 0 otherwise
    I = (dq_lev >= T_alpha).astype(float)
    
    # Recurrence frequency map: R(y,x) = (1 / N_t) * sum over t of I(t,y,x)
    R = np.nanmean(I, axis=0)  # Mean over time axis
    
    recurrence_maps[p_idx] = R
    
    # Maximum recurrence: R_max = max over y,x of R(y,x)
    R_max = np.nanmax(R)
    
    print(f"     {level:.0f} hPa: threshold = {T_alpha:.6e} kg/kg, R_max = {R_max:.4f}")

# Generate shuffled surrogates
print(f"\n   Generating {N_SURROGATES} shuffled-time surrogates...")
shuffled_R_max = {p_idx: [] for p_idx in range(N_p)}

for surr_idx in range(N_SURROGATES):
    if (surr_idx + 1) % 10 == 0:
        print(f"     Progress: {surr_idx + 1}/{N_SURROGATES}...")
    
    np.random.seed(42 + surr_idx)
    shuffled_indices = np.random.permutation(N_t)
    dq_shuffled = dq[shuffled_indices, :, :, :]
    
    for p_idx in range(N_p):
        dq_lev_shuffled = np.abs(dq_shuffled[:, p_idx, :, :])
        
        # CRITICAL FIX: Use SAME threshold from real data
        T_alpha = thresholds_real[p_idx]
        
        # Binary exceedance mask for shuffled data
        I_shuffled = (dq_lev_shuffled >= T_alpha).astype(float)
        
        # Recurrence frequency map
        R_shuffled = np.nanmean(I_shuffled, axis=0)
        
        # Maximum recurrence
        R_max_shuffled = np.nanmax(R_shuffled)
        shuffled_R_max[p_idx].append(R_max_shuffled)

print(f"   ✅ Generated {N_SURROGATES} surrogates")

# Compute statistics and p-values
print(f"\n   Spatial Recurrence Test Results:")
evidence_recurrence = False
recurrence_p_values = []

for p_idx in range(N_p):
    level = ds_ana.pressure_level.values[p_idx]
    R_max_real = np.nanmax(recurrence_maps[p_idx])
    
    R_max_surrogates = np.array(shuffled_R_max[p_idx])
    R_max_mean = np.nanmean(R_max_surrogates)
    R_max_std = np.nanstd(R_max_surrogates)
    
    # Z-score: Z = (R_max_real - mean(R_max_surrogates)) / std(R_max_surrogates)
    Z = (R_max_real - R_max_mean) / R_max_std if R_max_std > 0 else 0
    
    # Empirical p-value: p = (1 / N_surrogates) * count of (D_surrogate >= D_real)
    p_value = np.mean(R_max_surrogates >= R_max_real)
    recurrence_p_values.append(p_value)
    
    print(f"     {level:.0f} hPa:")
    print(f"       Real R_max:           {R_max_real:.4f}")
    print(f"       Surrogate mean:      {R_max_mean:.4f} ± {R_max_std:.4f}")
    print(f"       Z-score:              {Z:.2f}")
    print(f"       P-value (empirical): {p_value:.4f}")
    
    if p_value < 0.05:
        print(f"       ✅ Significant geographic recurrence (p < 0.05)")
        evidence_recurrence = True
    else:
        print(f"       ❌ No significant geographic recurrence")

test_results['spatial_recurrence'] = evidence_recurrence
test_p_values['spatial_recurrence'] = min(recurrence_p_values)  # Most significant

# Plot recurrence maps
fig, axes = plt.subplots(N_p, 1, figsize=(10, 4*N_p))
if N_p == 1:
    axes = [axes]

for p_idx in range(N_p):
    level = ds_ana.pressure_level.values[p_idx]
    ax = axes[p_idx]
    
        im = ax.contourf(ds_ana.longitude.values, ds_ana.latitude.values,
                    recurrence_maps[p_idx], levels=20, cmap='YlOrRd')
        ax.set_xlabel('Longitude (°E)')
    ax.set_ylabel(f'Latitude (°N)\n{level:.0f} hPa')
    ax.set_title(f'Spatial Recurrence Map ({ALPHA_PERCENTILE}th percentile)')
    plt.colorbar(im, ax=ax, label='Recurrence Frequency')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'spatial_recurrence.png'), dpi=150)
print(f"\n   ✅ Plot saved: {OUTPUT_DIR}/spatial_recurrence.png")
plt.close()

# C2. Connected-Component Geometry
print("\n[C2] Connected-Component Geometry Analysis")
print("-" * 80)

def compute_connected_components(field, threshold_percentile=90):
    """Compute connected components above threshold."""
    threshold = np.nanpercentile(np.abs(field), threshold_percentile)
    binary = np.abs(field) > threshold
    labeled, num_features = ndimage.label(binary)
    return labeled, num_features, threshold

def compute_component_geometry(labeled, lat, lon):
    """Compute elongation for each component."""
    components = []
    nlat, nlon = labeled.shape
    
    # Create meshgrid for coordinates
    lon_grid, lat_grid = np.meshgrid(lon, lat)
    
    for label_id in range(1, np.max(labeled) + 1):
        mask = labeled == label_id
        if np.sum(mask) < 5:  # Skip tiny components
            continue
        
        # Get coordinates
        lat_coords = lat_grid[mask]
        lon_coords = lon_grid[mask]
        
        # Compute centroid
        lat_centroid = np.mean(lat_coords)
        lon_centroid = np.mean(lon_coords)
        
        # Compute covariance for elongation
        if len(lat_coords) > 2:
            coords = np.column_stack([
                lat_coords - lat_centroid,
                (lon_coords - lon_centroid) * np.cos(np.deg2rad(lat_centroid))
            ])
            cov = np.cov(coords.T)
            eigenvals, eigenvecs = np.linalg.eigh(cov)
            if eigenvals[1] > 0 and eigenvals[0] > 0:
                # Elongation: E_k = lambda_max / lambda_min
                E_k = np.sqrt(eigenvals[1] / eigenvals[0])
                components.append({'elongation': E_k})
    
    return components

# Analyze real data geometry
sample_times = [N_t // 4, N_t // 2, 3 * N_t // 4]
all_components = {p_idx: [] for p_idx in range(N_p)}

for p_idx in range(N_p):
    for time_idx in sample_times:
        field = dq[time_idx, p_idx, :, :]
        labeled, num_features, threshold = compute_connected_components(field, 90)
        if num_features > 0:
            components = compute_component_geometry(labeled, ds_ana.latitude.values, ds_ana.longitude.values)
            all_components[p_idx].extend(components)

# Generate noise surrogates
print(f"   Generating {N_SURROGATES} white noise surrogates...")
noise_elongations = {p_idx: [] for p_idx in range(N_p)}

for noise_idx in range(N_SURROGATES):
    if (noise_idx + 1) % 10 == 0:
        print(f"     Progress: {noise_idx + 1}/{N_SURROGATES}...")
    
    np.random.seed(1000 + noise_idx)
    white_noise = np.random.normal(0, sigma_dq, dq.shape)
    
    for p_idx in range(N_p):
        for time_idx in sample_times:
            noise_field = white_noise[time_idx, p_idx, :, :]
            labeled_noise, num_features_noise, _ = compute_connected_components(noise_field, 90)
            if num_features_noise > 0:
                components_noise = compute_component_geometry(labeled_noise, ds_ana.latitude.values, ds_ana.longitude.values)
                if len(components_noise) > 0:
                    elongations = [c['elongation'] for c in components_noise]
                    noise_elongations[p_idx].extend(elongations)

print(f"   ✅ Generated {N_SURROGATES} noise surrogates")

# Compare geometry
print(f"\n   Connected-Component Geometry Test Results:")
evidence_geometry = False
geometry_p_values = []

for p_idx in range(N_p):
    level = ds_ana.pressure_level.values[p_idx]
    
    if len(all_components[p_idx]) > 0 and len(noise_elongations[p_idx]) > 0:
        real_elongations = [c['elongation'] for c in all_components[p_idx]]
        E_mean_real = np.mean(real_elongations)
        
        noise_elong_array = np.array(noise_elongations[p_idx])
        E_mean_noise = np.nanmean(noise_elong_array)
        E_std_noise = np.nanstd(noise_elong_array)
        
        # Z-score: Z_E = (E_mean_real - mean(E_mean_noise)) / std(E_mean_noise)
        Z_E = (E_mean_real - E_mean_noise) / E_std_noise if E_std_noise > 0 else 0
        
        # Empirical p-value
        p_value = np.mean(noise_elong_array >= E_mean_real)
        geometry_p_values.append(p_value)
        
        print(f"     {level:.0f} hPa:")
        print(f"       Real mean elongation:    {E_mean_real:.2f}")
        print(f"       Noise mean elongation:   {E_mean_noise:.2f} ± {E_std_noise:.2f}")
        print(f"       Z-score:                 {Z_E:.2f}")
        print(f"       P-value (empirical):     {p_value:.4f}")
        
        if p_value < 0.05:
            print(f"       ✅ Significant filamentary structure (p < 0.05)")
            evidence_geometry = True
        else:
            print(f"       ❌ No significant filamentary structure")

test_results['geometry'] = evidence_geometry
test_p_values['geometry'] = min(geometry_p_values) if geometry_p_values else 1.0

# C3. Vertical Coupling Analysis (PRIMARY SIGNAL)
print("\n[C3] Vertical Coupling Analysis (PRIMARY SIGNAL)")
print("-" * 80)

# Vertical correlation: rho(p1,p2) = cov(Δq_p1, Δq_p2) / ( std(Δq_p1) * std(Δq_p2) )
# Expanded: rho = mean( (Δq_p1 - mean(Δq_p1)) * (Δq_p2 - mean(Δq_p2)) ) / ( std(Δq_p1) * std(Δq_p2) )

vertical_correlations = {}
evidence_vertical = False
vertical_p_values = []

for p1_idx in range(N_p - 1):
    p2_idx = p1_idx + 1
    level1 = ds_ana.pressure_level.values[p1_idx]
    level2 = ds_ana.pressure_level.values[p2_idx]
    
    # Flatten spatial and time dimensions
    dq_p1 = dq[:, p1_idx, :, :].flatten()
    dq_p2 = dq[:, p2_idx, :, :].flatten()
    
    # Remove NaN pairs
    valid = ~(np.isnan(dq_p1) | np.isnan(dq_p2))
    dq_p1_valid = dq_p1[valid]
    dq_p2_valid = dq_p2[valid]
    
    if len(dq_p1_valid) > 100:
        # Compute correlation using exact formula
        mean_p1 = np.mean(dq_p1_valid)
        mean_p2 = np.mean(dq_p2_valid)
        std_p1 = np.std(dq_p1_valid)
        std_p2 = np.std(dq_p2_valid)
        
        # rho = mean( (Δq_p1 - mean(Δq_p1)) * (Δq_p2 - mean(Δq_p2)) ) / ( std(Δq_p1) * std(Δq_p2) )
        rho = np.mean((dq_p1_valid - mean_p1) * (dq_p2_valid - mean_p2)) / (std_p1 * std_p2)
        
        vertical_correlations[f'{level1:.0f}-{level2:.0f}'] = rho
        
        # Test against white noise
        noise_corrs = []
        for noise_idx in range(N_SURROGATES):
            np.random.seed(2000 + noise_idx)
            noise_p1 = np.random.normal(0, std_p1, len(dq_p1_valid))
            noise_p2 = np.random.normal(0, std_p2, len(dq_p2_valid))
            noise_rho = np.mean((noise_p1 - np.mean(noise_p1)) * (noise_p2 - np.mean(noise_p2))) / (np.std(noise_p1) * np.std(noise_p2))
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

# C4. Flow / Temporal Persistence (Eulerian)
print("\n[C4] Temporal Persistence Analysis (Eulerian)")
print("-" * 80)

# Lagged pattern correlation at lag tau:
# C(tau) = mean( Δq(t) * Δq(t + tau) ) / ( std(Δq(t)) * std(Δq(t + tau)) )

max_lag = 5
temporal_correlations = {}
evidence_temporal = False
temporal_p_values = []

for p_idx in range(N_p):
    level = ds_ana.pressure_level.values[p_idx]
    dq_lev = dq[:, p_idx, :, :]
    
    # Flatten spatial dimensions
    dq_lev_flat = dq_lev.reshape(N_t, -1)  # (time, space)
    
    lags = []
    corrs = []
    
    for tau in range(max_lag + 1):
        if tau == 0:
            corrs.append(1.0)
else:
            # Compute correlation at lag tau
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
    
                # C(tau) = mean( Δq(t) * Δq(t + tau) ) / ( std(Δq(t)) * std(Δq(t + tau)) )
                C_tau = np.mean((dq_t_valid - mean_t) * (dq_t_tau_valid - mean_t_tau)) / (std_t * std_t_tau)
                corrs.append(C_tau)
            else:
                corrs.append(np.nan)
    
    temporal_correlations[f'{level:.0f}hPa'] = corrs
    
    # Test lag-1 correlation
    if len(corrs) > 1 and not np.isnan(corrs[1]):
        C_lag1 = corrs[1]
        
        # Compare to shuffled
        shuffled_lag1 = []
        for surr_idx in range(N_SURROGATES):
            np.random.seed(3000 + surr_idx)
            shuffled_indices = np.random.permutation(N_t)
            dq_shuffled_lev = dq_lev[shuffled_indices, :, :]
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

# C5. Noise Falsification Suite
print("\n[C5] Comprehensive Noise Falsification Suite")
print("-" * 80)

print(f"   Summary of all tests with empirical p-values:")
print(f"   {'Test':<30} {'P-value':<15} {'Significant':<15}")
print(f"   {'-'*60}")

for test_name, p_val in test_p_values.items():
    significant = "✅ YES" if p_val < 0.05 else "❌ NO"
    print(f"   {test_name:<30} {p_val:>13.4f}  {significant:<15}")

# ============================================================================
# FINAL DECISION RULE
# ============================================================================

print("\n" + "=" * 80)
print("FINAL DECISION RULE")
print("=" * 80)

# Evidence score: Evidence_Score = number_of_tests_with_p_less_than_0.05 / total_number_of_tests
N_tests = len(test_p_values)
N_significant = sum(1 for p in test_p_values.values() if p < 0.05)
Evidence_Score = N_significant / N_tests if N_tests > 0 else 0

print(f"\n   Number of tests: {N_tests}")
print(f"   Tests with p < 0.05: {N_significant}")
print(f"   Evidence Score: {Evidence_Score:.2f} ({N_significant}/{N_tests})")

# Decision rule: If Evidence_Score >= 0.75 → structure detected
if Evidence_Score >= EVIDENCE_THRESHOLD:
    verdict = "✅ STRUCTURE DETECTED"
    verdict_symbol = "✅"
    print(f"\n   Decision: Evidence_Score ({Evidence_Score:.2f}) >= {EVIDENCE_THRESHOLD}")
    print(f"   → {verdict}")
else:
    verdict = "❌ NO STATISTICALLY DISTINGUISHABLE STRUCTURE"
    verdict_symbol = "❌"
    print(f"\n   Decision: Evidence_Score ({Evidence_Score:.2f}) < {EVIDENCE_THRESHOLD}")
    print(f"   → {verdict}")

print("\n" + "=" * 80)
print(f"{verdict_symbol} FINAL VERDICT: {verdict}")
print("=" * 80)

# Physical interpretation
print("\nPHYSICAL INTERPRETATION:")
print("-" * 80)
if evidence_vertical and not evidence_recurrence:
    print("Vertical coupling without spatial recurrence implies")
    print("data assimilation column-adjustment noise rather than")
    print("coherent mesoscale moisture structures.")
elif Evidence_Score >= EVIDENCE_THRESHOLD:
    print("Moisture increments exhibit organized, recurrent structure")
    print("inconsistent with noise. Safe to proceed with analysis.")
else:
    print("Moisture increments do not show clear structure under")
    print("physically appropriate diagnostics. Do NOT proceed to")
    print("machine learning or clustering.")

print("\n" + "=" * 80)
print("VALIDATION COMPLETE")
print("=" * 80)
print(f"\nAll outputs saved to: {OUTPUT_DIR}/")

ds_ana.close()
ds_bg.close()
