from flask import Flask, request, jsonify, send_from_directory
import joblib
import assets_data_prep
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from assets_data_prep import (
    prepare_data,
    GenreEncoder, LanguageEncoder,
    MovieAgeImputer, RuntimeImputer, RuntimeCategoryTransformer
)

app = Flask(__name__, static_folder='.')

import sklearn.impute
if not hasattr(sklearn.impute.SimpleImputer, '_fill_dtype'):
    sklearn.impute.SimpleImputer._fill_dtype = property(lambda self: self.statistics_.dtype)
model     = joblib.load('model.pkl')
artifacts = joblib.load('artifacts.pkl')
TOP_GENRES = artifacts['top_genres']

all_features = (
    ['country_count', 'title_word_count'] +
    [
        'max_actor_past_experience', 'sum_actor_past_experience',
        'actor_years_active', 'actor_movies_per_year',
        'director_past_movies', 'director_years_active',
        'director_movies_per_year', 'director_x_actor_rate',
        'total_versions_count', 'total_regions_count', 'total_languages_count',
        'distribution_score',
    ] + [f'director_exp_{g}' for g in TOP_GENRES] +
    ['has_budget', 'isAdult', 'is_dvd_release', 'is_festival_movie', 'is_video_release'] +
    ['genres', 'Language', 'primary_country', 'release_decade', 'runtimeMinutes', 'movie_age']
)

REQUIRED_FIELDS = ['tconst', 'primaryTitle', 'startYear', 'runtimeMinutes', 'genres']

@app.route('/background.png')
def background():
    return send_from_directory('.', 'background.png')
    
@app.route('/')
def index():
    return send_from_directory('.', 'index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'לא התקבל JSON'}), 400

        missing = [f for f in REQUIRED_FIELDS if not str(data.get(f, '')).strip()]
        if missing:
            return jsonify({'error': f'שדות חסרים: {", ".join(missing)}'}), 400

        try:
            start_year     = float(data['startYear'])
            runtime_minutes = float(data['runtimeMinutes'])
        except (ValueError, TypeError):
            return jsonify({'error': 'שנת יציאה ומשך הסרט חייבים להיות מספרים'}), 400

        df = pd.DataFrame([{
            'tconst':           str(data.get('tconst', '')),
            'primaryTitle':     str(data.get('primaryTitle', '')),
            'startYear':        start_year,
            'runtimeMinutes':   runtime_minutes,
            'genres':           str(data.get('genres', '')),
            'Language':         data.get('Language') or None,
            'Country':          data.get('Country') or None,
            'lead_actors_ids':  data.get('lead_actors_ids') or None,
            'budget':           data.get('budget') or None,
        }])

        X = prepare_data(df)
        available = [f for f in all_features if f in X.columns]
        X = X[available]

        prediction = model['model'].predict(X)[0]
        prediction = round(float(np.clip(prediction, 1, 10)), 2)

        return jsonify({'predicted_rating': prediction})

    except KeyError as e:
        return jsonify({'error': f'שדה חסר: {str(e)}'}), 400
    except ValueError as e:
        return jsonify({'error': f'ערך לא תקין: {str(e)}'}), 400
    except Exception as e:
        return jsonify({'error': f'שגיאה פנימית: {str(e)}'}), 500


if __name__ == '__main__':
    app.run(debug=True, port=5000)
