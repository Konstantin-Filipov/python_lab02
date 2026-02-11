import numpy as np
import pandas as pd 
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

df = pd.read_csv("04-data.csv")

# print(df.head())
# print(df.tail())

# Sub-task 1: distribution close to normal distribution -----------------------------------------------------------------------

# original distributuion of the data
plt.figure(figsize=(12,4))
plt.subplot(1,2,1)
plt.hist(df['calories'], bins=30, color='skyblue', edgecolor='black')
plt.title(f"Original\nSkew: {df['calories'].skew():.2f}")
plt.xlabel("Calories")

# log transformation
df['calories_log'] = np.log(df['calories'] + 1)
plt.subplot(1,2,2)
plt.hist(df['calories_log'], bins=30, color='orange', edgecolor='black')
plt.title(f"Log\nSkew: {df['calories_log'].skew():.2f}")
plt.xlabel("Log Calories")

plt.tight_layout()
# plt.show()
#-------------------------------------------------------------------------------------------------------------------------------

# Sub-task 2: keep 1 sample per participant ------------------------------------------------------------------------------------
df_49 = df.copy()

# create id from "age","gender","height","weight"
df_49['id'] = df_49['age'].astype(str) + "_" + df_49['gender'].astype(str) + "_" + df_49['height'].astype(str) + "_" + df_49['weight'].astype(str)
#drop the duplicated ids
df_49 = df_49.drop_duplicates(subset=['id'])

# print(f"Original dataset size: {len(df)}")
# print(f"Dataset size after keeping 1 sample per participant: {len(df_49)}")
#--------------------------------------------------------------------------------------------------------------------------------

# Sub-task 3: visualize  "steps", "heart_rate", and "calories" for 3 participants -----------------------------------------------

df_copy = df.copy()

# create id in the copied dataframe as well
df_copy['id'] = df_copy['age'].astype(str) + "_" + df_copy['gender'].astype(str) + "_" + df_copy['height'].astype(str) + "_" + df_copy['weight'].astype(str)

#get all records for each participant
df_3_all_records = df_copy[df_copy['id'].isin(df_49.head(3)['id'])]

# make all 3 participant with same amount of records by truncating to the minimum length of records among them
sizes = df_3_all_records.groupby('id')['steps'].size()
min_len = sizes.min()
df_3_cut = (df_3_all_records.groupby('id', as_index=False).head(min_len))

#add a day column tracing for each participant
df_3_cut['day'] = df_3_cut.groupby('id').cumcount() + 1

#define metrics for stackedplot visualization
metrics = ['steps', 'hear_rate', 'calories'] 

# Automatically create participant names
unique_ids = sorted(df_3_cut['id'].unique())
participant_labels = {id_: f'Participant {i+1}' for i, id_ in enumerate(unique_ids)}

# visualize stackplots
fig, axs = plt.subplots(1, 3, figsize=(16, 4))
for i, metric in enumerate(metrics):
    pivot_df = df_3_cut.pivot(index='day', columns='id', values=metric)
    axs[i].stackplot(pivot_df.index, pivot_df.T, labels=pivot_df.columns)
    axs[i].set_title(metric.capitalize())
    axs[i].set_xlabel('Day')
    axs[i].set_ylabel(metric.capitalize())
    
    # Map ids to participant names
    labels = [participant_labels[id_] for id_ in pivot_df.columns]
    axs[i].legend(labels=labels, title='Participant', loc='upper right')
    
plt.tight_layout()
plt.show()
#----------------------------------------------------------------------------------------------------------------------------

# Sub-task 4: Normalize "age", "height", "weight" & Standardize "steps" and "heart rate"-------------------------------------

# normalize 
for col in ['age', 'height', 'weight']:
    df[f'{col}_norm'] = (df[col] - df[col].min()) / (df[col].max() - df[col].min())

# standardize
for col in ['steps', 'hear_rate']:
    df[f'{col}_std'] = (df[col] - df[col].mean()) / df[col].std()

# check normalization & standarization
# for col in ['age_norm', 'height_norm', 'weight_norm']:
#     print(f"{col}: min={df[col].min()}, max={df[col].max()}")
# for col in ['steps_std', 'hear_rate_std']:
#     print(f"{col}: mean={df[col].mean():.6f}, std={df[col].std():.6f}")
#----------------------------------------------------------------------------------------------------------------------------

# Sub-task 5: Train (70%), Validation (15%), and Test (15%)------------------------------------------------------------------

# first split: train(70%) and temp(30%)
train_df, temp_df = train_test_split(df, test_size=0.3, random_state=42, shuffle=True)

# second split: validation (15%) and test (15%) from temp
# temp is 30% of data → split 50/50 to get 15% each
val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42, shuffle=True)

# check sizes
print("Train size:", len(train_df))
print("Validation size:", len(val_df))
print("Test size:", len(test_df))

df.to_csv('04-data-processed.csv', index=False)
#----------------------------------------------------------------------------------------------------------------------------