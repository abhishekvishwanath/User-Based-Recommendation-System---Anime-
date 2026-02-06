import pandas as pd
import numpy as np
import scipy as sp
from sklearn.metrics.pairwise import cosine_similarity

anime_df = pd.read_csv('anime.csv')
rating_df = pd.read_csv('rating.csv')
rating_df = rating_df[rating_df.user_id <= 10000]
rating_df['rating'] = rating_df['rating'].replace(-1, pd.NA)
rating_df = rating_df.drop_duplicates(['user_id', 'anime_id'])
user_item_matrix = rating_df.pivot(index='user_id', columns='anime_id', values='rating')
user_similarity = cosine_similarity(user_item_matrix.fillna(0))

def get_similar_users(user_id, user_item_matrix, user_similarity, n=5):
    """Get top n similar users with their similarity scores"""
    user_scores = user_similarity[user_id - 1]
    similar_users = sorted(enumerate(user_scores), key=lambda x: x[1], reverse=True)
    # Skip the first one (user themselves) and get top n
    top_similar = []
    for idx, score in similar_users[1:n+1]:
        actual_user_id = user_item_matrix.index[idx]
        top_similar.append((actual_user_id, score))
    return top_similar

def user_based_recommendations(user_id, user_item_matrix, user_similarity, n=5):
    user_scores = user_similarity[user_id - 1]
    similar_users = sorted(enumerate(user_scores), key=lambda x: x[1], reverse=True)
    recommended_anime = []
    for user, score in similar_users[1:]:
        rated_anime = user_item_matrix.loc[user_item_matrix.index[user - 1]]
        positively_rated_anime = rated_anime[rated_anime >= 6].index
        target_user_rated_anime = user_item_matrix.loc[user_id].dropna().index
        recommended_anime.extend(set(positively_rated_anime) - set(target_user_rated_anime))
        if len(recommended_anime) >= n:
            break
    return recommended_anime[:n]

user_id = 9
user_recommendations = user_based_recommendations(user_id, user_item_matrix, user_similarity, n=5)

import streamlit as st

st.set_page_config(page_title='Anime Recommender', layout='wide')
st.title('🎎 Anime Recommendation System - User Based Collaborative Filtering')

with st.sidebar:
    st.header('Configuration')
    ui_user_id = st.number_input('User ID', min_value=1, value=int(user_id) if isinstance(user_id, int) else 9, step=1)
    n_recs = st.number_input('Number of recommendations', min_value=1, value=5, step=1)
    run_btn = st.button('Run Recommendation')

if run_btn:
    try:
        recs = user_based_recommendations(int(ui_user_id), user_item_matrix, user_similarity, n=int(n_recs))
        similar_users = get_similar_users(int(ui_user_id), user_item_matrix, user_similarity, n=5)
    except Exception as e:
        st.error('Error while generating recommendations using your notebook functions.')
        st.exception(e)
        recs = []
        similar_users = []

    st.subheader('Recommendations')
    if not recs:
        st.info('No recommendations for the selected user/settings.')
    else:
        for aid in recs:
            try:
                name = anime_df.loc[anime_df['anime_id'] == aid, 'name'].values[0]
            except Exception:
                name = f'Anime ID {aid}'
            st.write(f'- {name}')
    
    st.subheader('Top 5 Similar Users')
    if similar_users:
        for user_id_sim, similarity_score in similar_users:
            st.write(f'- User ID: {user_id_sim}, Similarity Score: {similarity_score:.4f}')
    else:
        st.info('No similar users found.')

st.caption('Streamlit UI only; your original notebook logic above remains unchanged.')
