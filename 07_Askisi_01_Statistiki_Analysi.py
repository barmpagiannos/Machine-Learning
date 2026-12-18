import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

# Χρόνοι απόκρισης (ms) για Server A (15 μετρήσεις)
server_a_latency = [42, 45, 44, 46, 45, 85, 43, 45, 47, 44, 42, 90, 45, 46, 43]

# Χρόνοι απόκρισης (ms) για Server B (15 μετρήσεις)
server_b_latency = [20, 95, 15, 110, 30, 88, 12, 105, 40, 75, 18, 92, 25, 80, 35]

# Πλήθος ταυτόχρονων αιτημάτων που αντιστοιχούν στις μετρήσεις του Server A
concurrent_requests = [12, 18, 15, 20, 17, 65, 14, 19, 22, 16, 11, 70, 18, 21, 13]

# 1.
meanA = np.mean(server_a_latency)
medianA = np.median(server_a_latency)
modeA = stats.mode(server_a_latency)

print("--- Server A ---")
print(f"Μέση τιμή: {meanA}")
print(f"Διάμεσος: {medianA}")
print(f"Επικρατούσα τιμή: {modeA}")

# 2.
stdA = np.std(server_a_latency)
varA = np.var(server_a_latency)
stdB = np.std(server_b_latency)
varB = np.var(server_b_latency)

print()
print("--- Τυπική Απόκλιση και Διακύμανση")
print(f"Server A:")
print(f"std: {stdA}")
print(f"var: {varA}")
print(f"Server B:")
print(f"std: {stdB}")
print(f"var: {varB}")
print(f"Επειδή {stdA} < {stdB} και {varA} < {varB}, ο Server B παρουσιάζει μεγαλύτερη αστάθεια στους χρόνους απόκρισης.")

# 3.
perc = 80 # 80-στο εκατοστημόριο.
percentile = np.percentile(server_a_latency, perc)
print()
print(f"Το {perc}% των χρόνων απόκρισης του Server A είναι <= {percentile}ms")
print(sorted(server_a_latency))

# 4.
print()
plt.scatter(concurrent_requests, server_a_latency)
plt.xlabel("Concurrent Requests")
plt.ylabel("Server Latency")
plt.title("Server A")
plt.show()

# 5.
x = np.random.uniform(0.0, 10.0, 50000)
print()
plt.hist(x, 20) # Ιστόγραμμα με 20 bins.
plt.show()

# 6.
y = np.random.normal(45.0, 5.0, 100000)
print()
plt.hist(y, 50)
plt.show()

# 7.
x1 = np.random.normal(20.0, 3.0, 1000)
y1 = np.random.normal(50.0, 8.0, 1000)
print()
plt.scatter(x1, y1)
plt.show()
