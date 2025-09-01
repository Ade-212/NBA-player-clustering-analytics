import numpy as np
import pandas as pd
from typing import List, Tuple
from sklearn.feature_selection import RFE, mutual_info_regression
from sklearn.linear_model import LassoCV
from sklearn.ensemble import RandomForestRegressor
from tensorflow.keras import layers, models

# Feature selection — classic top-k helpers
def select_rfe(X: pd.DataFrame, y: pd.Series, n_features: int) -> pd.Series:
    """
    Perform Recursive Feature Elimination (RFE) with RandomForest.
    Returns a pd.Series of all features ranked (1 = best),
    with the top n_features clearly marked.
    """
    estimator = RandomForestRegressor(n_estimators=100, random_state=42)
    selector = RFE(estimator, n_features_to_select=n_features, step=0.1)
    selector = selector.fit(X, y)
    return pd.Series(selector.ranking_, index=X.columns).sort_values().head(n_features)

def select_mutual_info(X: pd.DataFrame, y: pd.Series, n_features: int) -> pd.Series:
    """Compute Mutual Information and return the top n_features by score."""
    mi = mutual_info_regression(X, y, random_state=42)
    return pd.Series(mi, index=X.columns).sort_values(ascending=False).head(n_features)

def select_lasso(X: pd.DataFrame, y: pd.Series, n_features: int) -> pd.Series:
    """Use LassoCV to rank features by absolute coefficients and return top-k."""
    lasso = LassoCV(cv=5, random_state=42, max_iter=5000).fit(X, y)
    coefs = pd.Series(np.abs(lasso.coef_), index=X.columns)
    return coefs.sort_values(ascending=False).head(n_features)


# Rank-based helpers: converts all methods to ranks
def _to_rank(series: pd.Series, higher_is_better: bool = True) -> pd.Series:
    """Convert a score series into ranks (1 = best). Handles ties via average rank."""
    s = series.copy()
    if higher_is_better:
        # higher score -> better rank
        return (-s).rank(method='average')
    else:
        # lower score -> better rank
        return s.rank(method='average')
    
def rfe_ranks(X: pd.DataFrame, y: pd.Series) -> pd.Series:
    """Return full-length RFE ranks (1 = best) using a RandomForest estimator."""
    est = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    # Select ~30% as a working subset during fitting; RFE still yields full ranks
    n_select = max(1, int(0.3 * X.shape[1]))
    sel = RFE(estimator=est, n_features_to_select=n_select, step=0.1)
    sel.fit(X, y)
    ranks = pd.Series(sel.ranking_, index=X.columns, name='RFE_rank').astype(float)
    return ranks

def mi_ranks(X: pd.DataFrame, y: pd.Series) -> pd.Series:
    """Return full-length Mutual Information ranks (1 = best)."""
    mi = mutual_info_regression(X, y, random_state=42)
    scores = pd.Series(mi, index=X.columns)
    return _to_rank(scores, higher_is_better=True).rename('MI_rank')

def lasso_ranks(X: pd.DataFrame, y: pd.Series) -> pd.Series:
    """Return full-length Lasso coefficient ranks (1 = best)."""
    lasso = LassoCV(cv=5, random_state=42, max_iter=5000, n_alphas=100).fit(X, y)
    scores = pd.Series(np.abs(lasso.coef_), index=X.columns)
    return _to_rank(scores, higher_is_better=True).rename('LASSO_rank')

def consensus_from_ranks(*rank_series: pd.Series) -> pd.DataFrame:
    """
    Combine multiple same-index rank series into a consensus table of ranks.
    Lower mean_rank is better. Returns a DataFrame with each method's rank and
    a `mean_rank` column, sorted ascending.
    """
    df = pd.concat(rank_series, axis=1)
    df['mean_rank'] = df.mean(axis=1)
    return df.sort_values('mean_rank')


# Autoencoder feature extraction (for nonlinear embeddings before clustering)

def build_autoencoder(input_dim: int, encoding_dim: int = 10) -> Tuple[models.Model, models.Model]:
    """Return a compiled autoencoder and its encoder sub-model."""
    inp = layers.Input(shape=(input_dim,))
    # Encoder
    x = layers.Dense(encoding_dim * 2, activation='relu')(inp)
    encoded = layers.Dense(encoding_dim, activation='relu')(x)
    # Decoder
    x = layers.Dense(encoding_dim * 2, activation='relu')(encoded)
    decoded = layers.Dense(input_dim, activation='linear')(x)


    autoenc = models.Model(inputs=inp, outputs=decoded)
    autoenc.compile(optimizer='adam', loss='mse')


    encoder = models.Model(inputs=inp, outputs=encoded)
    return autoenc, encoder

def extract_autoencoder_features(models_tuple: Tuple[models.Model, models.Model], X: pd.DataFrame, epochs: int = 50, batch_size: int = 32) -> pd.DataFrame:
    """Train an autoencoder on X and return the encoded features as a DataFrame."""
    autoenc, enc = models_tuple
    autoenc.fit(X, X, epochs=epochs, batch_size=batch_size, shuffle=True, verbose=0)
    emb = enc.predict(X, verbose=0)
    return pd.DataFrame(emb, index=X.index)


# Convinience to persist embeddings and top-k selections
def save_embeddings(embeddings: pd.DataFrame, path: str) -> None:
    embeddings.to_csv(path, index=False)
    
def topk_from_consensus(consensus_df: pd.DataFrame, k: int) -> List[str]:
    """Return the list of top-k feature names by consensus mean_rank."""
    return consensus_df.index[:k].tolist()