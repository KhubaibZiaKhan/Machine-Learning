import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

ratings_df = pd.read_csv('ratings.csv')
print("Ratings Data:")
print(ratings_df.head(), "\n")

movies_df = pd.read_csv('movies.csv')
print("Movies Data:")
print(movies_df.head(), "\n")

movies_df['year']= movies_df['title'].str.extract(r'\((\d{4})\)', expand=False)
movies_df['title'] = movies_df['title'].str.replace(r'\(\d{4}\)', '', regex=True)

print("Cleaned Movies Data:")
print(movies_df.head(), "\n")

movies_df['genres'] = movies_df['genres'].str.split('|')

movies_copy = movies_df.copy()
for index, row in movies_df.iterrows():
    for genre in row['genres']:
        movies_copy.at[index, genre] = 1

genre_cols = movies_copy.columns.difference(['movieId', 'title', 'genres', 'year'])
movies_copy[genre_cols] = movies_copy[genre_cols].fillna(0)

print("One-Hot Encoded Movies:")
print(movies_copy.head(), "\n")

ratings_df = ratings_df.drop(['timestamp'], axis=1)
print("Ratings Without Timestamps:")
print(ratings_df.head(), "\n")

genre_columns = movies_copy.drop(['movieId', 'title', 'genres', 'year'], axis=1)
genre_counts = genre_columns.sum().sort_values(ascending=False)

plt.figure(figsize=(10, 5))
plt.bar(genre_counts.index, genre_counts.values, color='#4C9AFF')
plt.title('Movies Per Genre')
plt.xlabel('Genre')
plt.ylabel('Numbers Of Movies')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

user_input = [
    {'title': 'Grand Slam','Rating': 5.6},
    {'title': 'Jumanji', 'Rating': 8.5},
    {'title': 'Zero', 'Rating': 7},
    {'title':'Toy Story', 'Rating': 4.5},
]

movies_input = pd.DataFrame(user_input)
movies_input

input_id = movies_df[movies_df['title'].isin(movies_input['title'].tolist())]
movies_input = pd.merge(input_id, movies_input)
movies_input = movies_input.drop(['genres', 'year'], axis=1)

movies_user = movies_copy[movies_copy['movieId'].isin(movies_input['movieId'].tolist())]
movies_user = movies_user.reset_index(drop=True)

UserGenreTable = movies_user.drop(['movieId', 'title', 'genres', 'year'], axis=1)

UserProfile = UserGenreTable.transpose().dot(movies_input['Rating'])
UserProfile

plt.figure(figsize=(10, 5))
plt.bar(UserProfile.index, UserProfile.values, color='#FF6B6B')
plt.title('Your Taste Profile')
plt.xlabel('Genre')
plt.ylabel('Weight')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

GenreTable = movies_copy.set_index(movies_copy['movieId'])
GenreTable = GenreTable.drop(['movieId', 'title', 'genre', 'year'], axis=1)

Recommendation_df = ((GenreTable * UserProfile).sum(axis=1)) / UserProfile.sum()
Recommendation_df = Recommendation_df.sort_values(ascending=False)
Recommendation_df.head()

RecommendationTable = movies_df.loc[movies_df['movieId'].isin(Recommendation_df.head(20).keys())]
RecommendationTable

top10_scores = Recommendation_df.head(10)
top10_title = movies_df.set_index('movieId').loc[top10_scores.index]['title']

plt.figure(figsize=(8, 6))
plt.barh(top10_title[::-1], top10_scores.values[::-1], color='#51CF66')
plt.title('Top 10 Picks')
plt.xlabel('Match Score')
plt.tight_layout()
plt.show()