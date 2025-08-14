import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

def na_to_nan(df):
    """ Convert 'NA' strings in a DataFrame to NaN values."""
    return df.replace('NA', np.nan)

def merge_data(per_game_df, advanced_df):
    merge_cols = ['seas_id', 'season', 'player_id', 'player', 'birth_year', 'pos', 'age', 'experience', 'lg', 'tm', 'g']
    df_merged = pd.merge(per_game_df, advanced_df, on=merge_cols, suffixes=('_pg', '_adv'))
    
    # Drop duplicate columns after merge
    df_merged = df_merged.loc[:, ~df_merged.columns.duplicated()]
    return df_merged


def era_position_impute_auto(df: pd.DataFrame,
                             season_col: str = "season",
                             pos_col: str = "pos",
                             lookahead_years: int = 5) -> pd.DataFrame:
    """
    Automatically imputes missing values for stats that have historical gaps,
    respecting era (season) and position.
    This function fills missing values for stats that were introduced in specific seasons

    The registry below encodes first recorded seasons (start_year) for common stats.

    Parameters
    df : pd.DataFrame
    season_col : str
        Name of the season column (numeric year, e.g., 1973, 1980, ...).
    pos_col : str
        Name of the position column.
    lookahead_years : int
        How many seasons after start_year to use for baseline estimation.

    Returns
    pd.DataFrame
        DataFrame with imputed values for registered stats (when columns exist).
    """

    if season_col not in df.columns:
        raise KeyError(f"'{season_col}' column not found in DataFrame.")
    if pos_col not in df.columns:
        raise KeyError(f"'{pos_col}' column not found in DataFrame.")

    out = df.copy()

    # Registry of stats with known first recorded seasons
    # (NBA: steals/blocks/ORB/DRB split in 1973-74 ~ use 1973; 3PT in 1979-80 ~ use 1979)
    registry = [
        # Advanced % stats
        {"col": "stl_percent", "start_year": 1973},
        {"col": "blk_percent", "start_year": 1973},
        {"col": "orb_percent", "start_year": 1973},
        {"col": "drb_percent", "start_year": 1973},
        {"col": "x3p_ar",      "start_year": 1979},

        # Per-game stats (if used downstream)
        {"col": "stl_per_game","start_year": 1973},
        {"col": "blk_per_game","start_year": 1973},
        {"col": "orb_per_game","start_year": 1973},
        {"col": "drb_per_game","start_year": 1973},
        {"col": "x3p_per_game","start_year": 1979},
        {"col": "x3pa_per_game","start_year": 1979},
        {"col": "x3p_percent", "start_year": 1979},
    ]

    # Helper: robust groupwise fill with fallbacks
    def _fill_groupwise_median(frame: pd.DataFrame, feature: str,
                               group_cols: list) -> pd.Series:
        filled = frame[feature].copy()
        # Primary: (season, pos) median
        med1 = frame.groupby(group_cols)[feature].transform("median")
        filled = filled.fillna(med1)
        # Fallback 1: position-wide median
        med2 = frame.groupby(pos_col)[feature].transform("median")
        filled = filled.fillna(med2)
        # Fallback 2: global median
        glob = frame[feature].median()
        filled = filled.fillna(glob)
        return filled

    for item in registry:
        col = item["col"]
        start = item["start_year"]

        if col not in out.columns:
            continue  # Skip stats not present in the dataset

        # PRE‑INTRO seasons
        pre_mask = out[season_col] < start
        if pre_mask.any():
            # Build per-position baseline from first few seasons after intro
            post_window = (out[season_col] >= start) & (out[season_col] < start + lookahead_years)
            baseline_src = out.loc[post_window & out[col].notna(), [pos_col, col]]

            # If window is too small, widen to all post-intro
            if baseline_src.empty:
                baseline_src = out.loc[(out[season_col] >= start) & out[col].notna(), [pos_col, col]]

            # Position baselines
            pos_baseline = baseline_src.groupby(pos_col)[col].median()

            # Map baseline to pre-intro rows by position
            out.loc[pre_mask, col] = out.loc[pre_mask, col].fillna(
                out.loc[pre_mask, pos_col].map(pos_baseline)
            )

            # Final fallback for any remaining pre‑intro NaNs
            if out.loc[pre_mask, col].isna().any():
                out.loc[pre_mask, col] = _fill_groupwise_median(out.loc[pre_mask], col, [season_col, pos_col])

        # POST‑INTRO seasons: use (season, pos) median, then fallbacks
        post_mask = out[season_col] >= start
        if post_mask.any():
            out.loc[post_mask, col] = _fill_groupwise_median(out.loc[post_mask], col, [season_col, pos_col])

    return out

#def era_zscore_normalize(df, features_to_scale):
    df_scaled = df.copy()
    df_scaled_list = []

    for season, group in df_scaled.groupby('season'):
        scaler = StandardScaler()
        group_scaled = group.copy()
        group_scaled[features_to_scale] = scaler.fit_transform(group[features_to_scale])
        df_scaled_list.append(group_scaled)

    return pd.concat(df_scaled_list, ignore_index=True)

def era_zscore_normalize(df: pd.DataFrame, features_to_scale: list) -> pd.DataFrame:
    """
    Z-score normalize numeric features within each season, skipping columns
    that are entirely NaN for that season.

    Parameters
    df : pd.DataFrame
        DataFrame with a 'season' column.
    features_to_scale : list
        List of numeric columns to normalize.

    Returns
    pd.DataFrame
        Season-wise standardized DataFrame, preserving NaNs for non-existent stats.
    """
    df_scaled = df.copy()
    df_scaled_list = []

    for season, group in df_scaled.groupby('season'):
        group_scaled = group.copy()

        # Only scale columns with at least one valid value for this season
        cols_to_scale = [
            col for col in features_to_scale
            if col in group.columns and group[col].notna().any()
        ]

        if cols_to_scale:
            scaler = StandardScaler()
            group_scaled[cols_to_scale] = scaler.fit_transform(group[cols_to_scale])

        df_scaled_list.append(group_scaled)

    return pd.concat(df_scaled_list, ignore_index=True)