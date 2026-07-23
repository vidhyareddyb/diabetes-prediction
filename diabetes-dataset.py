#!/usr/bin/env python
# coding: utf-8

# In[1]:


# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load

import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All" 
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session


# In[2]:


df = pd.read_csv('/kaggle/input/diabetes-prediction/Diabetes_prediction.csv')


# In[3]:


df.head(5)


# In[4]:


df.info()


# In[5]:


df.describe()


# # histogram

# In[6]:


import matplotlib.pyplot as plt

# Plot histograms for all variables
df.hist(figsize=(10, 10))
plt.tight_layout()
plt.show()


# The histograms show that most variables are positively (right) skewed, with the majority of observations concentrated at lower values, a few high-value outliers (especially in Insulin and DiabetesPedigreeFunction), while BloodPressure and BMI are relatively normally distributed, and the dataset contains slightly more non-diabetic than diabetic cases.

# # correlation heatmap

# In[7]:


import seaborn as sns
plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Heatmap')
plt.show()


# The correlation heatmap shows that most features have weak to moderate correlations, with Glucose having the strongest positive correlation with Diabetes Diagnosis, while the remaining variables exhibit relatively low inter-feature correlations, indicating minimal multicollinearity.

# # Boxplot

# In[8]:


plt.figure(figsize=(12, 8))
sns.boxplot(x='Diagnosis', y='Glucose', data=df)
plt.title('Glucose levels by Diagnosis')
plt.show()


# The boxplot shows that diabetic patients (Diagnosis = 1) generally have higher glucose levels and greater variability than non-diabetic patients (Diagnosis = 0), with a few outliers present in both groups.

# # Scatterplot

# In[9]:


plt.figure(figsize=(10, 6))
sns.scatterplot(x='Glucose', y='BMI', hue='Diagnosis', data=df)
plt.title('Glucose vs BMI')
plt.xlabel('Glucose')
plt.ylabel('BMI')
plt.show()


# The scatter plot shows a slight positive relationship between Glucose and BMI, with diabetic patients (Diagnosis = 1) generally clustered at higher glucose levels, while non-diabetic patients (Diagnosis = 0) are mostly concentrated at lower glucose values.

# # Barplot

# In[10]:


plt.figure(figsize=(8, 6))
sns.barplot(x='Diagnosis', y='Glucose', data=df)
plt.title('Average Glucose Level by Diagnosis')
plt.xlabel('Diagnosis')
plt.ylabel('Average Glucose Level')
plt.show()


# The bar plot shows that the average glucose level is significantly higher for diabetic patients (Diagnosis = 1) than for non-diabetic patients (Diagnosis = 0), indicating that higher glucose levels are strongly associated with diabetes.
# 

# # heatmap

# In[11]:


plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(), annot=True, cmap='cividis', fmt=".2f")
plt.title('Correlation Heatmap')
plt.show()


# The correlation heatmap indicates that Glucose has the strongest positive correlation with Diabetes Diagnosis, while most other features have weak to moderate correlations, suggesting low multicollinearity among the variables.
# 

# # Lineplot

# In[12]:


# Assuming you want to plot Glucose levels over Age for each Diagnosis category

plt.figure(figsize=(10, 6))
sns.lineplot(x='Age', y='Glucose', hue='Diagnosis', data=df, palette='husl')
plt.title('Glucose Levels over Age by Diagnosis')
plt.xlabel('Age')
plt.ylabel('Glucose')
plt.legend(title='Diagnosis')
plt.grid(True)
plt.tight_layout()
plt.show()


# The line plot shows that diabetic patients (Diagnosis = 1) consistently have higher glucose levels across different age groups than non-diabetic patients (Diagnosis = 0), although glucose values fluctuate with age.

# In[ ]:




