import re
import matplotlib.pyplot as plt

# Path to your training log file
log_file = "loss_log_cond_concat_all_2.txt"

iterations = []
losses = []

# Read the file and extract iteration and loss values
with open(log_file, "r") as f:
    for line in f:
        match = re.search(r"Iteration \[(\d+)/(\d+)\], Loss: ([0-9.]+)", line)
        if match:
            iteration = int(match.group(1))
            loss = float(match.group(3))
            iterations.append(iteration)
            losses.append(loss)

# Plot the loss curve
plt.figure(figsize=(10, 6))
plt.plot(iterations, losses, label="Training Loss", linewidth=1.5, color='red')
plt.xlabel("Iteration")
plt.ylabel("BPD")
#plt.title("Training Loss Curve")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.6)
plt.show()
plt.savefig("training_loss_glow_concat_original.png")
plt.close()