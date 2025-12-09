import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import os

# Add src to path
sys.path.append(os.path.abspath('../src'))

from data_loader import load_and_clean_data, select_top_index, temporal_split
from feature_engineering import create_lag_features, prepare_ml_features
from evaluation import calculate_metrics, print_metrics

# Plot settings
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)

DATA_PATH = '../../Data/financial_news_events.csv'
df = load_and_clean_data(DATA_PATH)
print(f"Total records loaded: {len(df)}")
df.head()

df_index, index_name = select_top_index(df)
print(f"\nData range for {index_name}: {df_index['Date'].min()} to {df_index['Date'].max()}")

plt.figure(figsize=(10, 5))
sns.histplot(df_index['Index_Change_Percent'], kde=True, bins=30)
plt.title(f'Distribution of Daily Returns ({index_name})')
plt.xlabel('Index Change (%)')
plt.savefig('graphs/EDA/target_variable_distribution.png')
plt.show()
plt.savefig('my_plot.png')


plt.figure(figsize=(14, 6))
plt.plot(df_index['Date'], df_index['Index_Change_Percent'], label='Daily Return', alpha=0.7)
plt.title(f'Time Series of Returns ({index_name})')
plt.xlabel('Date')
plt.ylabel('Return (%)')
plt.legend()
plt.savefig('graphs/EDA/time_series_returns.png')
plt.show()


plt.figure(figsize=(8, 5))
sns.countplot(x='Sentiment', data=df_index, order=['Negative', 'Neutral', 'Positive'])
plt.title('Sentiment Distribution')
plt.show()

plt.figure(figsize=(10, 6))
sns.boxplot(x='Sentiment', y='Index_Change_Percent', data=df_index, order=['Negative', 'Neutral', 'Positive'])
plt.title('Returns by Sentiment Category')
plt.show()

from statsmodels.tsa.seasonal import seasonal_decompose

# Ensure Date is index for decomposition
ts_data = df_index.groupby('Date')['Index_Change_Percent'].mean().asfreq('D').fillna(method='ffill')

try:
    decomposition = seasonal_decompose(ts_data, model='additive', period=30)
    fig = decomposition.plot()
    fig.set_size_inches(14, 10)
    plt.suptitle(f'Time Series Decomposition of Returns ({index_name})', y=1.02)
    plt.show()
except Exception as e:
    print(f"Could not perform decomposition: {e}")

# from wordcloud import WordCloud
# # All Headlines
# text = " ".join(headline for headline in df['Headline'].dropna())
# wordcloud = WordCloud(width=800, height=400, background_color='white', font_path=r'C:\Windows\Fonts\arial.ttf').generate(text)
# plt.figure(figsize=(10, 5))
# plt.imshow(wordcloud, interpolation='bilinear')
# plt.axis('off')
# plt.title('Word Cloud of All Headlines')
# plt.savefig('graphs/EDA/word_cloud.png')
plt.show()
# # Positive Headlines
# pos_text = " ".join(headline for headline in df[df['Sentiment'] == 'Positive']['Headline'].dropna())
# if pos_text:
#     wordcloud_pos = WordCloud(width=800, height=400, background_color='white', colormap='viridis').generate(pos_text)
#     plt.figure(figsize=(10, 5))
#     plt.imshow(wordcloud_pos, interpolation='bilinear')
#     plt.axis('off')
#     plt.title('Word Cloud of Positive Headlines')
#     plt.savefig('graphs/EDA/word_cloud.png')
plt.show()
# # Negative Headlines
# neg_text = " ".join(headline for headline in df[df['Sentiment'] == 'Negative']['Headline'].dropna())
# if neg_text:
#     wordcloud_neg = WordCloud(width=800, height=400, background_color='white', colormap='magma').generate(neg_text)
#     plt.figure(figsize=(10, 5))
#     plt.imshow(wordcloud_neg, interpolation='bilinear')
#     plt.axis('off')
#     plt.title('Word Cloud of Negative Headlines')
#     plt.savefig('graphs/EDA/word_cloud.png')
plt.show()


if 'Sector' in df_index.columns:
    plt.figure(figsize=(12, 6))
    sector_returns = df_index.groupby('Sector')['Index_Change_Percent'].mean().sort_values()
    sns.barplot(x=sector_returns.index, y=sector_returns.values, palette='coolwarm')
    plt.title(f'Average {index_name} Return by News Sector')
    plt.xlabel('Sector')
    plt.ylabel('Average Return (%)')
    plt.xticks(rotation=45)
    plt.show()

df_lags = create_lag_features(df_index, lags=[1, 2, 3])
print(f"Columns after lag generation: {df_lags.columns}")
df_lags.head()

train_df, val_df, test_df = temporal_split(df_lags)
print(f"Train size: {len(train_df)}")
print(f"Val size: {len(val_df)}")
print(f"Test size: {len(test_df)}")

from sklearn.ensemble import RandomForestRegressor

# Define features (only lags)
feature_cols = ['lag_1', 'lag_2', 'lag_3', 'lag_3day_avg', 'lag_7day_avg']
target_col = 'Index_Change_Percent'

X_train, y_train = prepare_ml_features(train_df, feature_cols, target_col)
X_val, y_val = prepare_ml_features(val_df, feature_cols, target_col)
X_test, y_test = prepare_ml_features(test_df, feature_cols, target_col)

# Train Model
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

# Evaluate
y_pred_val = rf_model.predict(X_val)
metrics_val = calculate_metrics(y_val, y_pred_val)
print_metrics(metrics_val, "Baseline RF (Validation)")

y_pred_test = rf_model.predict(X_test)
metrics_test = calculate_metrics(y_test, y_pred_test)
print_metrics(metrics_test, "Baseline RF (Test)")

importances = rf_model.feature_importances_
indices = np.argsort(importances)[::-1]
plt.figure(figsize=(10, 6))
plt.title("Feature Importances (Baseline)")
plt.bar(range(X_train.shape[1]), importances[indices], align="center")
plt.xticks(range(X_train.shape[1]), [feature_cols[i] for i in indices], rotation=45)
plt.tight_layout()
plt.savefig('graphs/EDA/feature_importance_baseline.png')
plt.show()


# # Headline Length Distribution
# df_index['Headline_Length'] = df_index['Headline'].apply(len)
# plt.figure(figsize=(10, 6))
# sns.histplot(df_index['Headline_Length'], bins=30, kde=True)
# plt.title('Distribution of Headline Lengths')
# plt.xlabel('Length')
# plt.savefig('graphs/EDA/headline_length_distribution.png')
plt.show()


# Top Bigrams
from sklearn.feature_extraction.text import CountVectorizer
def get_top_n_gram(corpus, n=None, top_k=10):
    vec = CountVectorizer(ngram_range=(n, n), stop_words='english').fit(corpus)
    bag_of_words = vec.transform(corpus)
    sum_words = bag_of_words.sum(axis=0) 
    words_freq = [(word, sum_words[0, idx]) for word, idx in vec.vocabulary_.items()]
    words_freq = sorted(words_freq, key = lambda x: x[1], reverse=True)
    return words_freq[:top_k]
top_bigrams = get_top_n_gram(df_index['Headline'].dropna(), n=2, top_k=15)
x, y = map(list, zip(*top_bigrams))
plt.figure(figsize=(10, 6))
sns.barplot(x=y, y=x)
plt.title('Top 15 Bigrams in Headlines')
plt.savefig('graphs/EDA/top_15_bigrams.png')
plt.show()


# Rolling Mean and Volatility
window_size = 30
rolling_mean = df_index.groupby('Date')['Index_Change_Percent'].mean().rolling(window=window_size).mean()
rolling_std = df_index.groupby('Date')['Index_Change_Percent'].mean().rolling(window=window_size).std()
plt.figure(figsize=(14, 7))
plt.plot(rolling_mean, label=f'{window_size}-Day Rolling Mean')
plt.plot(rolling_std, label=f'{window_size}-Day Rolling Volatility (Std)', linestyle='--')
plt.title(f'Rolling Mean and Volatility of Returns ({index_name})')
plt.legend()
plt.savefig('graphs/EDA/rolling_mean_volatility.png')
plt.show()
