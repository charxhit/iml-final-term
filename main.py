# ============================================================
# FINAL MONTH-WISE EXTRACTION SCRIPT
# RANDOM VALID LAND POINTS + STATIC FEATURES ONCE + WIDE CHUNK FETCH
# BUILDS MONTH CSVs LOCALLY
#
# SPEED PATCH:
#   1) Each chunk is sampled as ONE wide image instead of many daily FCs
#   2) Earth Engine returns ~NUM_SAMPLE_POINTS rows per chunk, not
#      NUM_SAMPLE_POINTS * num_days rows
#   3) Pandas reshapes wide -> long locally
#   4) No parallelism used
#
# FIXES:
#   1) Plain top-level properties for merge keys
#   2) Keep masked rows via unmask(-9999), then convert to NaN
#
# RESUME / REUSE FEATURES:
#   3) Reuse same sampled points from disk if present
#   4) Reuse static features if they match those same points
#   5) Skip month CSVs already written so extraction can continue
#
# WEATHER PATCH:
#   6) Uses ECMWF/ERA5_LAND/DAILY_AGGR
#   7) Uses ERA5-Land band names:
#        temperature_2m
#        dewpoint_temperature_2m
#        total_precipitation_sum
#        surface_pressure
#        u_component_of_wind_10m
#        v_component_of_wind_10m
#   8) mean_sea_level_pressure is NOT available in ERA5-Land Daily Aggregated,
#      so an always-missing placeholder band "mslp" is added to preserve schema
#
# STATIC PATCH:
#   9) static image uses unmask(-9999) before sampleRegions
#  10) static pandas cleanup converts -9999 back to missing
#  11) auto-refetch static features if an old/broken static CSV is found
#
# POINT PATCH:
#  12) sampled points are now drawn only from valid land pixels:
#        valid ERA5-Land surface_pressure
#        valid elevation
#        valid population density
#      This avoids permanently invalid points.
# ============================================================

import ee
import pandas as pd
import time
from pathlib import Path

# ============================================================
# 0) AUTH
# ============================================================
ee.Authenticate()
ee.Initialize(project='seventh-server-484615-i3')

# ============================================================
# 1) CONFIG
# ============================================================
LOCAL_OUT_DIR = Path("india_no2_monthwise")
LOCAL_OUT_DIR.mkdir(parents=True, exist_ok=True)

NUM_SAMPLE_POINTS = 3000
RANDOM_SEED = 42

STATIC_SCALE_M = 1000
DYNAMIC_SCALE_M = 25000
POINT_SAMPLING_SCALE_M = 5000   # used only when drawing valid random land points

START_DATE = "2020-01-01"
END_DATE   = "2026-01-01"   # end is exclusive

# With wide chunks, this pause is usually unnecessary.
# Increase slightly if Earth Engine throttles you.
SLEEP_BETWEEN_CHUNKS_SEC = 1.0

# sentinel used for both dynamic and static unmask
MISSING_SENTINEL = -9999

# ------------------------------------------------------------
# RESUME / REUSE OPTIONS
# ------------------------------------------------------------
# Safe to keep True. If the files do not exist, the script will create them.
REUSE_EXISTING_POINTS = False
REUSE_EXISTING_STATIC = False
SKIP_EXISTING_MONTHS = False

POINTS_CSV = LOCAL_OUT_DIR / "sample_points.csv"
STATIC_CSV = LOCAL_OUT_DIR / "static_features.csv"

# ============================================================
# 2) INDIA GEOMETRY
# ============================================================
countries = ee.FeatureCollection("FAO/GAUL/2015/level0")
india_fc = countries.filter(ee.Filter.eq('ADM0_NAME', 'India'))
india = india_fc.geometry()

# ============================================================
# 3) STATIC / WEATHER DATA NEEDED EARLY FOR VALID-POINT MASK
# ============================================================
# static layers
elev = ee.Image("CGIAR/SRTM90_V4").select('elevation').rename('elevation')
slope = ee.Terrain.slope(elev).rename('slope')

pop = (
    ee.ImageCollection("CIESIN/GPWv411/GPW_Population_Density")
    .filterDate('2020-01-01', '2021-01-01')
    .first()
    .select('population_density')
    .rename('pop_density')
)

# raw stacked static image
static_img_raw = elev.addBands(slope).addBands(pop)

# IMPORTANT PATCH:
# preserve all points even if a static band is masked
static_img = static_img_raw.unmask(MISSING_SENTINEL)

# dynamic datasets
NO2_COLLECTION = "COPERNICUS/S5P/OFFL/L3_NO2"
NO2_BAND = "tropospheric_NO2_column_number_density"

ERA5_COLLECTION = "ECMWF/ERA5_LAND/DAILY_AGGR"
ERA5_BANDS = [
    'temperature_2m',
    'dewpoint_temperature_2m',
    'total_precipitation_sum',
    'surface_pressure',
    'u_component_of_wind_10m',
    'v_component_of_wind_10m',
]
ERA5_RENAME = [
    'temp',
    'dewpoint',
    'precip',
    'surface_pressure',
    'wind_u',
    'wind_v',
]
EXTRA_PLACEHOLDER_BANDS = ['mslp']

# Final dynamic band order in the Earth Engine stacked image.
# This must match no2_img.addBands(era5_img), where era5_img contains:
# temp, dewpoint, precip, surface_pressure, wind_u, wind_v, mslp
DYNAMIC_BANDS = [
    'no2',
    'temp',
    'dewpoint',
    'precip',
    'surface_pressure',
    'wind_u',
    'wind_v',
    'mslp',
]

# Output order preserved to match your earlier CSV schema.
OUTPUT_DYNAMIC_ORDER = [
    'no2',
    'temp',
    'dewpoint',
    'precip',
    'surface_pressure',
    'mslp',
    'wind_u',
    'wind_v',
]

# prefilter later for extraction
# but we also need a reference ERA5-Land mask now to ensure valid points
era5_land_ref = (
    ee.ImageCollection(ERA5_COLLECTION)
    .filterDate(START_DATE, END_DATE)
    .select(['surface_pressure'])
    .first()
)

# ============================================================
# 4) BUILD RANDOM VALID LAND POINTS INSIDE INDIA
#    OR REUSE PREVIOUSLY SAVED POINTS
# ============================================================
def build_valid_random_points(region, n_points, seed=42):
    """
    Draw points only from pixels that are valid in:
      - ERA5-Land surface_pressure
      - elevation
      - population density

    This avoids points that are permanently invalid for extraction.
    """
    # valid if all of these masks are valid
    valid_mask = (
        ee.Image.constant(1).rename('valid').toInt()
        .updateMask(elev.mask())
        .updateMask(pop.mask())
        .updateMask(era5_land_ref.mask())
        .clip(region)
    )

    # stratifiedSample on a constant valid=1 image gives random valid points
    pts = valid_mask.stratifiedSample(
        numPoints=n_points,
        classBand='valid',
        region=region,
        scale=POINT_SAMPLING_SCALE_M,
        seed=seed,
        geometries=True,
        dropNulls=True
    )

    # keep only class==1 just in case
    pts = pts.filter(ee.Filter.eq('valid', 1))

    pts_list = pts.toList(n_points)

    def add_props(i):
        i = ee.Number(i)
        f = ee.Feature(pts_list.get(i))
        coords = f.geometry().coordinates()
        return ee.Feature(f.geometry(), {
            'grid_id': ee.String('pt_').cat(i.format('%04d')),
            'row': i,
            'col': 0,
            'lon': coords.get(0),
            'lat': coords.get(1),
        })

    out = ee.FeatureCollection(
        ee.List.sequence(0, n_points - 1).map(add_props)
    )

    # sanity check on server side
    count = out.size()
    return ee.FeatureCollection(
        ee.Algorithms.If(
            count.eq(n_points),
            out,
            ee.FeatureCollection([])
        )
    )


def load_points_df(points_csv):
    df = pd.read_csv(points_csv)
    required = ['grid_id', 'row', 'col', 'lon', 'lat']
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Points CSV missing columns: {missing}")
    return df[required].copy()


def points_df_to_ee(points_df):
    features = []
    for _, r in points_df.iterrows():
        lon = float(r['lon'])
        lat = float(r['lat'])
        feat = ee.Feature(
            ee.Geometry.Point([lon, lat]),
            {
                'grid_id': str(r['grid_id']),
                'row': int(r['row']),
                'col': int(r['col']),
                'lon': lon,
                'lat': lat,
            }
        )
        features.append(feat)
    return ee.FeatureCollection(features)


def save_points_df_from_grid(grid_fc, out_csv):
    points_fc = grid_fc.map(
        lambda f: ee.Feature(None, {
            'grid_id': f.get('grid_id'),
            'row': f.get('row'),
            'col': f.get('col'),
            'lon': f.get('lon'),
            'lat': f.get('lat'),
        })
    )

    points_df = ee.data.computeFeatures({
        'expression': points_fc,
        'fileFormat': 'PANDAS_DATAFRAME',
        'pageSize': 5000,
    })

    points_df = points_df.drop(columns=['geo_x', 'geo_y'], errors='ignore')
    points_df.to_csv(out_csv, index=False)
    return points_df


t0 = time.time()

if REUSE_EXISTING_POINTS and POINTS_CSV.exists():
    print("Loading existing sampled points from:", POINTS_CSV.resolve())
    points_df = load_points_df(POINTS_CSV)
    grid = points_df_to_ee(points_df)
    print("Loaded point count:", len(points_df))
else:
    print("Building random valid land points...")
    grid = build_valid_random_points(india, NUM_SAMPLE_POINTS, RANDOM_SEED)
    point_count = grid.size().getInfo()

    if point_count != NUM_SAMPLE_POINTS:
        raise ValueError(
            f"Could not build the requested number of valid points. "
            f"Got {point_count}, expected {NUM_SAMPLE_POINTS}."
        )

    print("Point count:", point_count)

    print("Saving sampled points to:", POINTS_CSV.resolve())
    points_df = save_points_df_from_grid(grid, POINTS_CSV)

print("Random/reused point grid ready in", round(time.time() - t0, 2), "sec")

# Small bbox around sampled points
grid_region = grid.geometry().bounds(1000)

# ============================================================
# 5) STATIC FEATURES (FETCH ONCE OR REUSE)
# ============================================================
def clean_static_missing_values(df):
    cols = ['elevation', 'slope', 'pop_density']
    for c in cols:
        if c in df.columns:
            df[c] = df[c].replace(MISSING_SENTINEL, pd.NA)
    return df


def validate_static_against_points(static_df, points_df):
    import numpy as np

    point_keys = ['grid_id', 'row', 'col', 'lon', 'lat']
    static_required = point_keys + ['elevation', 'slope', 'pop_density']

    missing = [c for c in static_required if c not in static_df.columns]
    if missing:
        raise ValueError(f"Static CSV missing columns: {missing}")

    # must contain all sampled points
    if static_df['grid_id'].nunique() != points_df['grid_id'].nunique():
        raise ValueError(
            f"Static CSV does not contain all sampled points: "
            f"static={static_df['grid_id'].nunique()} vs points={points_df['grid_id'].nunique()}"
        )

    a = static_df[point_keys].copy().sort_values('grid_id').reset_index(drop=True)
    b = points_df[point_keys].copy().sort_values('grid_id').reset_index(drop=True)

    if len(a) != len(b):
        raise ValueError(
            f"Static/points row mismatch: static={len(a)} vs points={len(b)}"
        )

    if not a['grid_id'].equals(b['grid_id']):
        raise ValueError("grid_id mismatch between static CSV and sampled points CSV")

    for c in ['row', 'col']:
        if not a[c].equals(b[c]):
            raise ValueError(f"{c} mismatch between static CSV and sampled points CSV")

    for c in ['lon', 'lat']:
        if not np.allclose(
            a[c].to_numpy(dtype=float),
            b[c].to_numpy(dtype=float),
            rtol=0,
            atol=1e-6
        ):
            max_diff = np.max(np.abs(
                a[c].to_numpy(dtype=float) - b[c].to_numpy(dtype=float)
            ))
            raise ValueError(
                f"{c} mismatch between static CSV and sampled points CSV "
                f"(max abs diff = {max_diff})"
            )


def fetch_static_features():
    print("\nFetching static features...")
    static_fc = static_img.sampleRegions(
        collection=grid,
        properties=['grid_id', 'row', 'col', 'lon', 'lat'],
        scale=STATIC_SCALE_M,
        geometries=False,
        tileScale=2
    )

    static_df_local = ee.data.computeFeatures({
        'expression': static_fc,
        'fileFormat': 'PANDAS_DATAFRAME',
        'pageSize': 5000,
    })

    static_df_local = static_df_local.drop(columns=['geo_x', 'geo_y'], errors='ignore')
    static_df_local = clean_static_missing_values(static_df_local)

    # sanity check: we must keep all points
    n_unique = static_df_local['grid_id'].nunique()
    if n_unique != len(points_df):
        raise ValueError(
            f"Fetched static features missing sampled points: "
            f"{n_unique} unique points vs expected {len(points_df)}"
        )

    static_df_local.to_csv(STATIC_CSV, index=False)

    print("Static rows:", len(static_df_local))
    print("Unique static points:", static_df_local['grid_id'].nunique())
    print("Saved static features to:", STATIC_CSV.resolve())

    return static_df_local


t0 = time.time()

if REUSE_EXISTING_STATIC and STATIC_CSV.exists():
    print("\nLoading existing static features from:", STATIC_CSV.resolve())
    static_df = pd.read_csv(STATIC_CSV)
    static_df = static_df.drop(columns=['geo_x', 'geo_y'], errors='ignore')
    static_df = clean_static_missing_values(static_df)

    try:
        validate_static_against_points(static_df, points_df)
        print("Static rows:", len(static_df))
        print("Unique static points:", static_df['grid_id'].nunique())
        print("Reused static features successfully.")
    except Exception as e:
        print("Existing static CSV is invalid / outdated:", e)
        print("Refetching static features...")
        static_df = fetch_static_features()
else:
    static_df = fetch_static_features()

print("Static step completed in", round(time.time() - t0, 2), "sec")

# ============================================================
# 6) DYNAMIC DATASETS (PREFILTER ONCE)
# ============================================================
no2_ic_base = (
    ee.ImageCollection(NO2_COLLECTION)
    .filterDate(START_DATE, END_DATE)
    .filterBounds(grid_region)
    .select([NO2_BAND], ['no2'])
)

era5_ic_base = (
    ee.ImageCollection(ERA5_COLLECTION)
    .filterDate(START_DATE, END_DATE)
    .select(ERA5_BANDS, ERA5_RENAME)
    .filterBounds(grid_region)
)

# ============================================================
# 7) SAFE DAILY IMAGES
# ============================================================
def masked_constant_image(band_names):
    img = ee.Image.constant([0] * len(band_names)).rename(band_names)
    return img.updateMask(ee.Image.constant(0))


def constant_image(value, band_names):
    return ee.Image.constant([value] * len(band_names)).rename(band_names)


def safe_no2_day(day):
    next_day = day.advance(1, 'day')
    day_ic = no2_ic_base.filterDate(day, next_day)

    return ee.Image(
        ee.Algorithms.If(
            day_ic.size().gt(0),
            day_ic.mean(),
            masked_constant_image(['no2'])
        )
    )


def safe_era5_day(day):
    next_day = day.advance(1, 'day')
    day_ic = era5_ic_base.filterDate(day, next_day)

    era5_core = ee.Image(
        ee.Algorithms.If(
            day_ic.size().gt(0),
            day_ic.first(),
            masked_constant_image(ERA5_RENAME)
        )
    )

    # Add an always-missing mslp placeholder so later code keeps the same schema
    mslp_placeholder = constant_image(MISSING_SENTINEL, EXTRA_PLACEHOLDER_BANDS)
    return era5_core.addBands(mslp_placeholder)

# ============================================================
# 8) CLEAN MISSING SENTINELS IN PANDAS
# ============================================================
def clean_missing_values(df):
    cols = [
        'no2', 'temp', 'dewpoint', 'precip',
        'surface_pressure', 'mslp', 'wind_u', 'wind_v'
    ]
    for c in cols:
        if c in df.columns:
            df[c] = df[c].replace(MISSING_SENTINEL, pd.NA)
    return df

# ============================================================
# 9) FAST WIDE CHUNK EXTRACTION
# ============================================================
def daily_img_wide(date_str, idx):
    """
    Build one day's dynamic image, but rename bands with a day prefix:
      d00_no2, d00_temp, ...
      d01_no2, d01_temp, ...

    This lets us sample many days with one sampleRegions call.
    """
    day = ee.Date(date_str)

    no2_img = safe_no2_day(day).unmask(MISSING_SENTINEL)
    era5_img = safe_era5_day(day).unmask(MISSING_SENTINEL)

    stacked = no2_img.addBands(era5_img)

    new_names = [f"d{idx:02d}_{b}" for b in DYNAMIC_BANDS]
    return stacked.rename(new_names)


def fetch_days_chunk(date_strs, max_retries=4, retry_sleep=5):
    """
    Faster single-threaded chunk fetch.

    Old behavior:
      - Build one FeatureCollection per day.
      - Flatten into NUM_SAMPLE_POINTS * days rows on Earth Engine.
      - Pull all long rows back to Python.

    New behavior:
      - Build one wide Image for the whole chunk.
      - sampleRegions once.
      - Pull only NUM_SAMPLE_POINTS rows back to Python.
      - Reshape wide -> long locally using pandas.
    """
    base_cols = ['grid_id', 'row', 'col', 'lon', 'lat']

    for attempt in range(max_retries):
        try:
            # One image with all days as separate prefixed bands.
            imgs = [daily_img_wide(ds, i) for i, ds in enumerate(date_strs)]
            chunk_img = ee.Image.cat(imgs)

            sampled = chunk_img.sampleRegions(
                collection=grid,
                properties=base_cols,
                scale=DYNAMIC_SCALE_M,
                geometries=False,
                tileScale=2
            )

            df_wide = ee.data.computeFeatures({
                'expression': sampled,
                'fileFormat': 'PANDAS_DATAFRAME',
                'pageSize': 5000,
            })

            df_wide = df_wide.drop(columns=['geo_x', 'geo_y'], errors='ignore')

            # Reshape locally:
            #   wide: NUM_SAMPLE_POINTS rows
            #   long: NUM_SAMPLE_POINTS * number_of_days rows
            parts = []

            for i, ds in enumerate(date_strs):
                rename_map = {
                    f"d{i:02d}_{b}": b
                    for b in DYNAMIC_BANDS
                }

                needed = base_cols + list(rename_map.keys())

                missing_cols = [c for c in needed if c not in df_wide.columns]
                if missing_cols:
                    print("df_wide columns:", df_wide.columns.tolist())
                    raise ValueError(
                        f"Wide chunk output is missing expected columns: {missing_cols}"
                    )

                part = df_wide[needed].rename(columns=rename_map).copy()

                day_ts = pd.Timestamp(ds)

                part['date'] = ds
                part['year'] = day_ts.year
                part['month'] = day_ts.month
                part['doy'] = day_ts.dayofyear

                ordered_cols = (
                    base_cols
                    + ['date', 'year', 'month', 'doy']
                    + OUTPUT_DYNAMIC_ORDER
                )

                part = part[ordered_cols]
                parts.append(part)

            df_chunk = pd.concat(parts, ignore_index=True)
            df_chunk = clean_missing_values(df_chunk)

            return df_chunk

        except Exception as e:
            msg = str(e)
            print(f"    wide chunk attempt {attempt + 1}/{max_retries} failed: {msg}")

            if attempt == max_retries - 1:
                raise

            time.sleep(retry_sleep)

# ============================================================
# 10) FETCH RANGE ADAPTIVELY: 31 -> 20 -> 10 -> 5 -> 1
# ============================================================
def fetch_range_adaptive(start_date, end_date):
    dates = pd.date_range(start_date, end_date, freq='D', inclusive='left')
    all_parts = []

    i = 0
    while i < len(dates):
        remaining = len(dates) - i
        tried = False

        # With wide extraction, larger chunks are usually much faster.
        # 31 days = 31 * 8 = 248 dynamic bands, which is usually fine
        # for 1000 sampled points.
        for chunk_size in [31, 20, 10, 5, 1]:
            if remaining < chunk_size:
                continue

            chunk_dates = dates[i:i + chunk_size]
            chunk_strs = [d.strftime('%Y-%m-%d') for d in chunk_dates]

            print(f"  trying wide chunk size {chunk_size}: {chunk_strs[0]} -> {chunk_strs[-1]}")

            try:
                t0 = time.time()
                df_chunk = fetch_days_chunk(chunk_strs)
                print("    rows:", len(df_chunk), "| took:", round(time.time() - t0, 2), "sec")
                all_parts.append(df_chunk)
                i += chunk_size
                tried = True
                break

            except Exception as e:
                print(f"    wide chunk size {chunk_size} failed: {e}")

        if not tried:
            raise RuntimeError(f"Could not fetch data starting at {dates[i]}")

        if SLEEP_BETWEEN_CHUNKS_SEC > 0:
            time.sleep(SLEEP_BETWEEN_CHUNKS_SEC)

    return pd.concat(all_parts, ignore_index=True)

# ============================================================
# 11) FETCH A WHOLE MONTH AND MERGE STATIC FEATURES
# ============================================================
def fetch_month_df_adaptive(month_start_str, month_end_str):
    df_month = fetch_range_adaptive(month_start_str, month_end_str)

    merge_keys = ['grid_id', 'row', 'col', 'lon', 'lat']

    # guard against malformed output
    missing_left = [c for c in merge_keys if c not in df_month.columns]
    missing_right = [c for c in merge_keys if c not in static_df.columns]

    if missing_left:
        print("df_month columns:", df_month.columns.tolist())
        raise ValueError(f"df_month missing merge keys: {missing_left}")

    if missing_right:
        print("static_df columns:", static_df.columns.tolist())
        raise ValueError(f"static_df missing merge keys: {missing_right}")

    df_month = df_month.merge(static_df, on=merge_keys, how='left')
    df_month = df_month.drop(columns=['geo_x', 'geo_y'], errors='ignore')

    # Optional stable sort for reproducible output
    df_month = df_month.sort_values(['date', 'grid_id']).reset_index(drop=True)

    return df_month

# ============================================================
# 12) MONTH LOOP
#    - can skip months already written
# ============================================================
def save_monthwise(start_date, end_date, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    month_starts = pd.date_range(start_date, end_date, freq='MS', inclusive='left')

    for m_start in month_starts:
        m_end = min(m_start + pd.offsets.MonthBegin(1), pd.Timestamp(end_date))

        m_start_str = m_start.strftime('%Y-%m-%d')
        m_end_str = m_end.strftime('%Y-%m-%d')

        out_csv = out_dir / f"month_{m_start:%Y_%m}.csv"

        if SKIP_EXISTING_MONTHS and out_csv.exists():
            print(f"\nSkipping existing month file: {out_csv.resolve()}")
            continue

        print(f"\n==============================")
        print(f"Fetching month {m_start_str} -> {m_end_str}")
        print(f"==============================")

        t0 = time.time()

        df_month = fetch_month_df_adaptive(m_start_str, m_end_str)
        df_month.to_csv(out_csv, index=False)

        print("Saved:", out_csv.resolve())
        print("Rows:", len(df_month))
        print("Took:", round(time.time() - t0, 2), "sec")

# ============================================================
# 13) RUN
# ============================================================
month_dir = LOCAL_OUT_DIR / "monthly_csvs"

save_monthwise(
    START_DATE,
    END_DATE,
    month_dir
)

print("\nDone.")
print("Points file:", POINTS_CSV.resolve())
print("Static file:", STATIC_CSV.resolve())
print("Monthly folder:", month_dir.resolve())