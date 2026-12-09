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