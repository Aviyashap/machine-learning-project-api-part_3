import pandas as pd
import numpy as np
import re
import ast
import joblib
from datetime import datetime
from collections import Counter, defaultdict
from sklearn.base import BaseEstimator, TransformerMixin

class GenreEncoder(BaseEstimator, TransformerMixin):
    def __init__(self, top_genres=None):
        self.top_genres = top_genres or []

    def fit(self, X, y=None):
        return self

    def transform(self, X, y=None):
        series = pd.Series(X.flatten()) if not hasattr(X, 'iloc') else X.iloc[:,0]
        result = {}
        for genre in self.top_genres:
            result[f'genre_{genre}'] = series.apply(
                lambda v: int(genre in [w.lower() for w in re.findall(r'[a-zA-Z\-]+', str(v))]) if pd.notna(v) else 0
            )
        df_res = pd.DataFrame(result)
        df_res['genre_counts'] = df_res.sum(axis=1)
        df_res['genre_other']  = series.apply(
            lambda v: int(any(
                w.lower() not in self.top_genres
                for w in re.findall(r'[a-zA-Z\-]+', str(v))
                if w.lower() != 'n'
            )) if pd.notna(v) else 0
        )
        return df_res.values

    def get_feature_names_out(self, input_features=None):
        return np.array([f'genre_{g}' for g in self.top_genres] + ['genre_counts', 'genre_other'])


class LanguageEncoder(BaseEstimator, TransformerMixin):
    def __init__(self, n_top=10):
        self.n_top = n_top
        self.top_languages_ = None

    def _clean(self, val):
        if pd.isna(val): return 'english'
        s = str(val).strip().lower()
        return 'english' if s in ('', 'not found', 'nan', 'none') else s

    def fit(self, X, y=None):
        series = pd.Series(X.flatten()) if not hasattr(X, 'iloc') else X.iloc[:,0]
        self.top_languages_ = [l for l,_ in Counter(series.apply(self._clean)).most_common(self.n_top)]
        return self

    def transform(self, X, y=None):
        series  = pd.Series(X.flatten()) if not hasattr(X, 'iloc') else X.iloc[:,0]
        cleaned = series.apply(self._clean)
        result  = {f'lang_{l}': (cleaned == l).astype(int) for l in self.top_languages_}
        result['lang_other'] = cleaned.apply(lambda v: int(v not in self.top_languages_))
        return pd.DataFrame(result).values

    def get_feature_names_out(self, input_features=None):
        return np.array([f'lang_{l}' for l in self.top_languages_] + ['lang_other'])


class MovieAgeImputer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        series = pd.Series(X.flatten() if hasattr(X, 'flatten') else X.iloc[:, 0]).dropna()
        decades = (series // 10) * 10
        most_common_decade = decades.mode()[0]
        in_decade = series[(series >= most_common_decade) & (series < most_common_decade + 10)]
        self.fill_value_ = in_decade.mode()[0]
        return self

    def transform(self, X, y=None):
        series = pd.Series(X.flatten() if hasattr(X, 'flatten') else X.iloc[:, 0])
        return series.fillna(self.fill_value_).values.reshape(-1, 1)

    def get_feature_names_out(self, input_features=None):
        return np.array(['movie_age'])


class RuntimeImputer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        series = pd.to_numeric(
            pd.Series(X.flatten() if hasattr(X, 'flatten') else X.iloc[:, 0]),
            errors='coerce'
        )
        self.median_ = series.median()
        return self

    def transform(self, X, y=None):
        series = pd.to_numeric(
            pd.Series(X.flatten() if hasattr(X, 'flatten') else X.iloc[:, 0]),
            errors='coerce'
        )
        return series.fillna(self.median_).clip(60, 300).values.reshape(-1, 1)

    def get_feature_names_out(self, input_features=None):
        return np.array(['runtimeMinutes'])


class RuntimeCategoryTransformer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        series = pd.to_numeric(
            pd.Series(X.flatten() if hasattr(X, 'flatten') else X.iloc[:, 0]),
            errors='coerce'
        )
        self.median_ = series.median()
        return self

    def transform(self, X, y=None):
        series = pd.to_numeric(
            pd.Series(X.flatten() if hasattr(X, 'flatten') else X.iloc[:, 0]),
            errors='coerce'
        )
        filled = series.fillna(self.median_).clip(60, 300)
        return filled.apply(
            lambda m: 'short' if m <= 75 else ('long' if m > 120 else 'medium')
        ).values.reshape(-1, 1)

    def get_feature_names_out(self, input_features=None):
        return np.array(['runtime_category'])


# ─────────────────────────────────────────────
# קבועים
# ─────────────────────────────────────────────

AKAS_DEFAULTS = {
    'total_versions_count': 0, 'total_regions_count': 0, 'total_languages_count': 0,
    'is_dvd_release': 0, 'is_festival_movie': 0,
    'is_video_release': 0,
}

COUNTRY_MAP = {
    r'\bunited states of america\b|\bthe united states\b|\bunited states\b|\bu\.s\.a\.?\b|\bu\.s\.?\b': 'usa',
    r'\bunited kingdom\b|\bgreat britain\b|\bbritain\b|\bengland\b|\bu\.k\.?\b': 'uk',
    r'\bsouth korea\b|\brepublic of korea\b': 'south_korea',
    r'\bhong kong\b': 'hong_kong',
    r'\bsoviet union\b|\bussr\b': 'russia',
    r'\bwest germany\b|\beast germany\b': 'germany',
    r'\bnew zealand\b': 'new_zealand',
}

# ─────────────────────────────────────────────
# פונקציות עזר
# ─────────────────────────────────────────────

def parse_actors(val):
    if pd.isna(val) or str(val).strip() == '': return []
    try: return ast.literal_eval(str(val))
    except: return []

def parse_genres(val):
    if pd.isna(val): return []
    return [w.lower() for w in re.findall(r'[a-zA-Z\-]+', str(val)) if w.lower() != 'n']

def _clean_country(val):
    if pd.isna(val): return 'unknown'
    s = str(val).lower().strip()
    s = re.sub(r'\[\s*[a-zA-Z0-9]+\s*\]', '', s).strip()
    for pattern, repl in COUNTRY_MAP.items():
        s = re.sub(pattern, repl, s)
    return s.strip() or 'unknown'

# ─────────────────────────────────────────────
# שליפת נתוני IMDb
# ─────────────────────────────────────────────

def fetch_akas(relevant_titles):
    collected = []
    for chunk in pd.read_csv(
        'https://datasets.imdbws.com/title.akas.tsv.gz',
        sep='\t', na_values='\\N',
        usecols=['titleId','ordering','region','language','types','attributes'],
        chunksize=250_000, low_memory=False
    ):
        chunk = chunk[chunk['titleId'].isin(relevant_titles)]
        if not chunk.empty:
            collected.append(chunk)
    akas = pd.concat(collected, ignore_index=True)
    akas['types'] = akas['types'].fillna('').str.lower()
    for col, kw in [('is_dvd_release','dvd'),('is_festival_movie','festival'),('is_video_release','video')]:
        akas[col] = akas['types'].str.contains(kw, na=False).astype(int)
    result = (
        akas.groupby('titleId').agg(
            total_versions_count=('ordering','max'),
            total_regions_count=('region','nunique'),
            total_languages_count=('language','nunique'),
            is_dvd_release=('is_dvd_release','max'),
            is_festival_movie=('is_festival_movie','max'),
            is_video_release=('is_video_release','max'),
        ).reset_index().rename(columns={'titleId': 'tconst'})
    )
    int_cols = [c for c in result.columns if c != 'tconst']
    result[int_cols] = result[int_cols].fillna(0).astype(int)
    return result

def fetch_is_adult(relevant_titles):
    collected = []
    for chunk in pd.read_csv(
        'https://datasets.imdbws.com/title.basics.tsv.gz',
        sep='\t', na_values='\\N',
        usecols=['tconst','isAdult'],
        chunksize=100_000, low_memory=False
    ):
        chunk = chunk[chunk['tconst'].isin(relevant_titles)]
        if not chunk.empty:
            collected.append(chunk)
    result = pd.concat(collected, ignore_index=True)
    result['isAdult'] = result['isAdult'].fillna(0).astype(int)
    return result

def fetch_directors(relevant_titles):
    collected = []
    for chunk in pd.read_csv(
        'https://datasets.imdbws.com/title.crew.tsv.gz',
        sep='\t', na_values='\\N',
        usecols=['tconst','directors'],
        chunksize=100_000, low_memory=False
    ):
        chunk = chunk[chunk['tconst'].isin(relevant_titles)]
        if not chunk.empty:
            collected.append(chunk)
    result = pd.concat(collected, ignore_index=True)
    result['director_id'] = result['directors'].fillna('').apply(
        lambda v: v.split(',')[0].strip() if v else None
    )
    result = result[['tconst','director_id']].dropna(subset=['director_id'])
    return result[result['director_id'] != '']

# ─────────────────────────────────────────────
# ותק שחקנים ובמאים
# ─────────────────────────────────────────────

def add_cast_experience(df, actor_lkp):
    df = df.copy()
    def _row(row):
        actors = parse_actors(row['lead_actors_ids'])
        year   = row['startYear']
        if not actors or pd.isna(year): return 0, 0, 0
        counts = [sum(1 for y in actor_lkp.get(a,[]) if y < year) for a in actors]
        max_c  = max(counts)
        best   = actors[counts.index(max_c)]
        past   = [y for y in actor_lkp.get(best,[]) if y < year]
        yrs    = (year - min(past)) if past else 0
        return max_c, sum(counts), yrs
    res = df.apply(_row, axis=1)
    df['max_actor_past_experience'] = res.apply(lambda x: x[0])
    df['sum_actor_past_experience'] = res.apply(lambda x: x[1])
    df['actor_years_active']        = res.apply(lambda x: x[2])
    df['actor_movies_per_year']     = df['max_actor_past_experience'] / (df['actor_years_active'] + 1)
    return df

def add_director_experience(df, dir_lkp, dir_genre_lkp, top_genres):
    df = df.copy()
    def _row(row):
        did, year = row.get('director_id'), row['startYear']
        if pd.isna(did) or pd.isna(year): return [0, 0] + [0] * len(top_genres)
        past       = [y for y in dir_lkp.get(did,[]) if y < year]
        past_count = len(past)
        yrs_active = (year - min(past)) if past else 0
        genre_c    = [sum(1 for y in dir_genre_lkp.get(did,{}).get(g,[]) if y < year) for g in top_genres]
        return [past_count, yrs_active] + genre_c
    res  = df.apply(_row, axis=1, result_type='expand')
    cols = ['director_past_movies','director_years_active'] + [f'director_exp_{g}' for g in top_genres]
    for i, c in enumerate(cols): df[c] = res[i]
    df['director_movies_per_year'] = df['director_past_movies'] / (df['director_years_active'] + 1)
    df['director_x_actor_rate']    = df['director_movies_per_year'] * df['actor_movies_per_year']
    return df

# ─────────────────────────────────────────────
# prepare_data
# ─────────────────────────────────────────────

def prepare_data(df):
    df = df.copy()
    curr_year = datetime.today().year

    artifacts        = joblib.load('artifacts.pkl')
    actor_lookup     = artifacts['actor_lookup']
    director_lookup  = artifacts['director_lookup']
    dir_genre_lookup = artifacts['dir_genre_lookup']
    top_genres       = artifacts['top_genres']
    akas_df          = artifacts['akas_df']
    is_adult_df      = artifacts['is_adult_df']
    directors_df     = artifacts['directors_df']

    df = df.drop(columns=[c for c in ['averageRating','numVotes','BoxOffice'] if c in df.columns])

    relevant = set(df['tconst'].astype(str))
    known    = set(akas_df['tconst'].astype(str))
    if not relevant.issubset(known):
        akas_df      = fetch_akas(relevant)
        is_adult_df  = fetch_is_adult(relevant)
        directors_df = fetch_directors(relevant)

    if 'max_actor_past_experience' not in df.columns:
        df = add_cast_experience(df, actor_lookup)

    if 'director_past_movies' not in df.columns:
        df = df.merge(directors_df[['tconst','director_id']], on='tconst', how='left')
        df = add_director_experience(df, director_lookup, dir_genre_lookup, top_genres)
    df = df.drop(columns=['director_id'], errors='ignore')

    df['startYear'] = pd.to_numeric(df['startYear'], errors='coerce')
    valid = df['startYear'].between(1895, curr_year)
    df['movie_age']      = np.where(valid, curr_year - df['startYear'], np.nan)
    df['release_decade'] = 'unknown'
    decade = ((df.loc[valid, 'startYear'] // 10) * 10).astype(int)
    df.loc[valid, 'release_decade'] = decade.astype(str) + 's'

    df['runtimeMinutes'] = pd.to_numeric(df['runtimeMinutes'], errors='coerce').clip(60, 300)
    df['runtime_category'] = df['runtimeMinutes'].apply(
        lambda m: 'short' if pd.notna(m) and m <= 75 else ('long' if pd.notna(m) and m > 120 else 'medium')
    )

    if 'budget' in df.columns:
        df['has_budget'] = df['budget'].apply(
            lambda v: 0 if pd.isna(v) or str(v).strip() in ('', 'nan') else 1
        )
        df = df.drop(columns=['budget'])
    else:
        df['has_budget'] = 0

    if 'primaryTitle' in df.columns:
        df['title_word_count'] = df['primaryTitle'].astype(str).str.strip().str.split().str.len()
    else:
        df['title_word_count'] = np.nan

    if 'Country' in df.columns:
        cleaned = df['Country'].apply(_clean_country)
        parts   = cleaned.str.split()
        df['primary_country'] = parts.apply(lambda x: 'unknown' if not x or x[0] == 'unknown' else x[0])
        df['country_count']   = parts.apply(lambda x: 0 if not x or x[0] == 'unknown' else len(x))
        df = df.drop(columns=['Country'])
    else:
        df['primary_country'] = 'unknown'
        df['country_count']   = np.nan

    if 'Language' not in df.columns:
        df['Language'] = np.nan

    df = df.merge(akas_df,    on='tconst', how='left')
    df = df.merge(is_adult_df, on='tconst', how='left')
    for col, default in AKAS_DEFAULTS.items():
        df[col] = df.get(col, pd.Series(default, index=df.index)).fillna(default).astype(int)
    df['isAdult'] = df['isAdult'].fillna(0).astype(int)

    df['distribution_score'] = (
        np.log1p(df['total_regions_count']) * np.log1p(df['total_languages_count'])
    )

    df = df.drop(columns=['tconst','lead_actors_ids','startYear','plot','primaryTitle'], errors='ignore')

    return df
