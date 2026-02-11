import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# motion log data
df = pd.read_csv('02-data.csv')

# II- Visualize the data with a line graph--------------------------------------------------------------------------------------------------------
df["datetime"] = pd.to_datetime(df["Date"] + " " + df["Time"])
df["time_sec"] = (df["datetime"] - df["datetime"].iloc[0]).dt.total_seconds()

signals = ["Ax", "Ay", "Az", "Gx", "Gy", "Gz"]

for sig in signals:
    plt.plot(df["time_sec"], df[sig], label=sig)

plt.xlabel("Time (seconds)")
plt.ylabel("Acceleration (m/s²) / Gyroscope (rad/s)")
plt.title("IMU Sensor Data")

plt.grid(True)
plt.legend(loc="upper right")

# plt.show()
# ---------------------------------------------------------------------------------------------------------------------------------------------------

# III- Delete acceleration rows close to 0 ---------------------------------------------------------------------------------------------------

#compute magnitude |ax,ay,az|
df["acc_mag"] = np.sqrt(df["Ax"]**2 + df["Ay"]**2 + df["Az"]**2)
print(df["acc_mag"].describe())

#set threshold & gravity
tolerance = 0.1
gravity = 1.0

#select rows with magnitude > than tolerance
mask = abs(df["acc_mag"] - gravity) > tolerance
df_rowsDeleted = df[mask]

print(f"before data deletion", len(df))
print(f"after data deletion", len(df_rowsDeleted))

#verify threshold
plt.figure(figsize=(12,4))
plt.plot(df["time_sec"], df["acc_mag"], color="gray", label="All Samples", alpha=0.6)

#idle bounds
plt.axhline(1.0 + tolerance, color="red", linestyle="--", label="Idle threshold")
plt.axhline(1.0 - tolerance, color="red", linestyle="--")

#non-idle samples
plt.scatter(df.loc[mask, "time_sec"], df.loc[mask, "acc_mag"], color="red", s=10, label="Non-idle samples")

plt.xlabel("Time (seconds)")
plt.ylabel("Acceleration Magnitude (g)")
plt.title("Verification of Idle Threshold Selection")
plt.grid(True)
plt.legend()
# plt.show()

#visualize non-idle data 
plt.figure(figsize=(12,4))
for sig in signals:
    plt.plot(df_rowsDeleted["time_sec"], df_rowsDeleted[sig], label=sig)

plt.xlabel("Time (seconds)")
plt.ylabel("Acceleration (m/s²) / Gyroscope (rad/s)")
plt.title("IMU Sensor Data")

plt.grid(True)
plt.legend(loc="upper right")

plt.show()
#---------------------------------------------------------------------------------------------------------------------------------------------