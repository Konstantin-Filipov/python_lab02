import pandas as pd 
import matplotlib.pyplot as plt

df = pd.read_csv('01-data.csv')

print(df.head())
print(df.tail(), "\n")

plt.plot(df['timesteps'], df['temperature'], color='orange')

plt.xlabel('time seconds')
plt.ylabel('temperature degrees (celsius)')

plt.grid(True) # add grid for better readability
plt.legend(['temperature']) # add legend to identify the line

plt.show()