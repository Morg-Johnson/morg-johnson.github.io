# Morgan Johnson - code transcribed from report appendix (pages 12-13).
# Requires LAD_batting.csv from the dataset linked on the project page.
import pandas as pd

df = pd.read_csv('LAD_batting.csv')
print(df.head())
print(df.shape)
print(df.columns)
df.info()
print(df.isnull().sum())
print(df[['Plate_Appearances', 'Strikeouts', 'Home_Runs']].describe())
print(df[df['Plate_Appearances'] >= 100].shape)
df_clean = df[df['Plate_Appearances'] >= 100].copy()
print(df_clean.shape)
df_clean['Strikeout_Rate'] = (df_clean['Strikeouts'] / df_clean['Plate_Appearances']) * 100
df_clean['Home_Run_Rate'] = (df_clean['Home_Runs'] / df_clean['Plate_Appearances']) * 100
print(df_clean[['Strikeout_Rate', 'Home_Run_Rate']].describe())
print(df_clean.shape)
print(df_clean[['Strikeout_Rate', 'Home_Run_Rate']].corr())

import statsmodels.api as sm
iv = df_clean[['Strikeout_Rate']]
dv = df_clean['Home_Run_Rate']
iv = sm.add_constant(iv)
model = sm.OLS(dv, iv).fit()
print(model.summary())

import matplotlib.pyplot as plt
plt.scatter(df_clean['Strikeout_Rate'], df_clean['Home_Run_Rate'])
plt.xlabel('Strikeout Rate (%)')
plt.ylabel('Home Run Rate (%)')
plt.title('Relationship Between Strikeout Rate and Home Run Rate')
plt.show()
