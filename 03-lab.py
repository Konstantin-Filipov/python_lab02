import pandas as pd 
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

df = pd.read_csv('03-data.csv')

#parse the 'noted_date' column as datetime objects
df['noted_date'] = pd.to_datetime(df['noted_date'], format="%d-%m-%Y %H:%M")

# Select last week (02-12-2018 → 08-12-2018)
mask = ((df['noted_date'] >= '2018-12-02') & (df['noted_date'] < '2018-12-09'))
df_week = df.loc[mask]

# split indoor & outdoor
df_in  = df_week[df_week['out/in'] == 'In']
df_out = df_week[df_week['out/in'] == 'Out']

plt.figure()
plt.plot(df_in['noted_date'], df_in['temp'], label='Indoor Temperature', color='orange')
plt.plot(df_out['noted_date'], df_out['temp'], label='Outdoor Temperature', color='blue')
plt.xlabel('Time')
plt.ylabel('Temperature (°C)')
plt.title('Indoor vs Outdoor Temperature (02-12-2018 to 08-12-2018)')
plt.grid(True)

# format x-axis to show one tick per day
ax = plt.gca()  # get current axes
ax.xaxis.set_major_locator(mdates.DayLocator())          # one tick per day
ax.xaxis.set_major_formatter(mdates.DateFormatter('%d-%m'))  # format as day-month
plt.xticks(rotation=45)  # rotate labels so they don’t overlap

plt.show()

# change In or Out to 1 or 0
df['out/in'] = df['out/in'].map({'In': 0, 'Out': 1})

# separate noted_date into date and time
df['date'] = df['noted_date'].dt.date
df['time'] = df['noted_date'].dt.time
df.drop(columns=['noted_date'], inplace=True) # drop the original noted_date column

#keep latest date & filter out the rest of dates
last_day = df['date'].max()
df_last_day = df[df['date'] == last_day]

# print(df_last_day.head())
# print(df_last_day.tail())
# print(df.info())

# export processed data to a new csv file
df_last_day.to_csv('03-data-processed.csv', index=False)