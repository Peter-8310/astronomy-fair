import obspy

# Read the mseed file into a Stream object
st = obspy.read("fdsnws-dataselect_2026-11-22t18_55_06z.mseed")

# Print a summary of the traces inside the file
print(st)

# Access the first trace in the stream
tr = st[0]

# View metadata (station, channel, sampling rate, start/end times)
print(tr.stats)

# Access the raw waveform data as a NumPy array
data = tr.data
print(data[:10])

# Quickly plot the waveform
st.plot()