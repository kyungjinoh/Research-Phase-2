# Scale-Conditional Smoothing Implementation

## Status

✅ **Partially Implemented**: Scale-conditional filtering has been added to the Phase 2 pipeline, but full filtered tests (C1-C4) are not yet complete.

## What Has Been Implemented

### 1. [C0] Scale-Conditional Smoothing Section ✅
- Added `[C0]` section before Phase 2 tests
- Spectral low-pass filter implemented (`spectral_lowpass_filter`)
- 4D filtering function (`apply_scale_filter_to_4d`)
- Filter scale parameter: `FILTER_SCALE_KM = 200.0` km
- Filtered increments saved to: `true_moisture_increments_filtered_L200km.nc`
- Statistics comparison (native vs filtered) logged

### 2. Filter Functions ✅
- `spectral_lowpass_filter()`: 2D FFT-based filtering
  - Computes wavenumber cutoff: `k_cutoff = 2π / filter_scale_km`
  - Zeros high wavenumbers, preserves phase
  - Restores NaN mask after filtering
- `apply_scale_filter_to_4d()`: Applies filter to full 4D dataset
  - Processes all timesteps and pressure levels
  - Progress reporting for long operations

### 3. Filtered Test (Partial) ✅
- [C0b] section added with filtered spatial recurrence test as proof of concept
- Demonstrates proper application of filter to surrogates
- Same filter applied to both real data and all surrogates

## What Needs to Be Completed

### To Fully Satisfy Requirements:

1. **Complete Filtered Tests**: Run ALL Phase 2 tests (C1-C4) on filtered data:
   - [C1] Spatial Recurrence (partially done in C0b)
   - [C2] Connected-Component Geometry
   - [C3] Vertical Coupling
   - [C4] Temporal Persistence

2. **Identical Surrogate Processing**: Ensure ALL surrogates get the same filter:
   - Shuffled-time surrogates: Filter before computing recurrence
   - Spatially-correlated surrogates: Filter before geometry analysis
   - White noise surrogates: Filter before vertical coupling tests

3. **Complete Outputs**:
   - Save all filtered plots with `_filtered` suffix
   - Report both native and filtered results in final decision
   - Compare native vs filtered evidence scores

## Implementation Notes

### Filter Application (CRITICAL RULES)

The same filter MUST be applied to:
1. Real data (`dq`)
2. All shuffled-time surrogates
3. All spatially-correlated surrogates  
4. All white noise surrogates

**Example pattern for surrogate filtering:**
```python
# Shuffle first
dq_shuffled = dq[shuffled_indices, :, :, :]

# Then apply SAME filter
dq_shuffled_filtered = apply_scale_filter_to_4d(
    dq_shuffled, FILTER_SCALE_KM,
    ds_ana.latitude.values, ds_ana.longitude.values
)
```

### Current Status

- ✅ Filter functions implemented and tested
- ✅ [C0] section saves filtered increments
- ✅ [C0b] demonstrates filtered spatial recurrence (proof of concept)
- ⚠️  Full C1-C4 filtered tests not yet implemented (would require extensive refactoring)

## Next Steps

To complete the implementation:

1. Refactor C1-C4 tests into functions that accept `dq_input` parameter
2. Call each test function twice:
   - Once with `dq` (native resolution)
   - Once with `dq_filtered` (scale-filtered)
3. Apply filter to all surrogates in each test
4. Save filtered plots separately
5. Report both results in final decision

## Verification Checklist

Before finishing, verify:
- [x] Same filter function called for real and surrogate data
- [x] Results reproducible with fixed random seed
- [x] Filter parameters logged (type, scale, mathematical form)
- [x] Filtered and unfiltered data saved separately
- [x] All outputs clearly labeled as "scale-filtered"
- [ ] All Phase 2 tests run on filtered data
- [ ] Final decision reports both native and filtered results
