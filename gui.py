import csv
import os
import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
from training import train
from evaluation import evaluate
from neural_network import predict

class PenguinMLPGUI:
    def __init__(self, root, data):
        (self.X_train, self.X_test, self.Y_train, self.Y_test,
         self.classes, self.locations, self.mean, self.std) = data
        self.root = root
        self.root.title("Penguin Classification - MLP")
        self.root.geometry("1000x750")
        self.weights = self.biases = self.config = None
        self.experiments = []
        self.build()

    def build(self):
        frame = ttk.Frame(self.root, padding=12)
        frame.pack(fill="both", expand=True)
        cfg = ttk.LabelFrame(frame, text="Network settings", padding=10)
        cfg.pack(fill="x")
        self.hidden = tk.StringVar(value="12")
        self.lr = tk.StringVar(value="0.01")
        self.epochs = tk.StringVar(value="1000")
        self.activation = tk.StringVar(value="sigmoid")
        self.bias = tk.BooleanVar(value=True)
        rows = [
            ("Hidden layers (neurons, comma separated)", self.hidden),
            ("Learning rate", self.lr),
            ("Epochs", self.epochs)
        ]
        for r, (label, var) in enumerate(rows):
            ttk.Label(cfg, text=label).grid(row=r, column=0, sticky="w", padx=5, pady=4)
            ttk.Entry(cfg, textvariable=var, width=24).grid(row=r, column=1, padx=5, pady=4)
        ttk.Label(cfg, text="Activation").grid(row=0, column=2, padx=5)
        ttk.Combobox(cfg, textvariable=self.activation, values=["sigmoid", "tanh"],
                     state="readonly", width=14).grid(row=0, column=3, padx=5)
        ttk.Checkbutton(cfg, text="Use bias", variable=self.bias).grid(row=1, column=2, padx=5)
        buttons = ttk.Frame(frame)
        buttons.pack(fill="x", pady=8)
        ttk.Button(buttons, text="Train and Evaluate", command=self.run_training).pack(side="left", padx=4)
        ttk.Button(buttons, text="Save latest experiment CSV", command=self.save_csv).pack(side="left", padx=4)
        self.output = tk.Text(frame, height=20)
        self.output.pack(fill="both", expand=True)
        one = ttk.LabelFrame(frame, text="Single sample prediction (original feature values)", padding=8)
        one.pack(fill="x", pady=8)
        self.inputs = {}
        labels = ["CulmenLength", "CulmenDepth", "FlipperLength", "BodyMass"]
        for i, name in enumerate(labels):
            ttk.Label(one, text=name).grid(row=0, column=2*i, padx=3)
            e = ttk.Entry(one, width=11)
            e.grid(row=0, column=2*i+1, padx=3)
            self.inputs[name] = e
        self.loc = tk.StringVar(value=list(self.locations)[0])
        ttk.Label(one, text="Origin").grid(row=1, column=0)
        ttk.Combobox(one, textvariable=self.loc, values=list(self.locations), state="readonly", width=12).grid(row=1, column=1)
        ttk.Button(one, text="Predict", command=self.predict_one).grid(row=1, column=2, padx=5)
        self.prediction = ttk.Label(one, text="Train a model first")
        self.prediction.grid(row=1, column=3, columnspan=4, sticky="w")

    def run_training(self):
        try:
            hidden = [int(x.strip()) for x in self.hidden.get().split(",") if x.strip()]
            if not hidden or any(n <= 0 for n in hidden):
                raise ValueError("Enter hidden neurons like 12 or 8,6,4.")
            cfg = dict(hidden_layers=hidden, learning_rate=float(self.lr.get()),
                       epochs=int(self.epochs.get()), activation=self.activation.get(),
                       use_bias=self.bias.get())
            self.output.delete("1.0", tk.END)
            self.output.insert(tk.END, "Training...")
            self.root.update()
            self.weights, self.biases, losses, _ = train(self.X_train, self.Y_train, **cfg)
            tr, tr_cm, _ = evaluate(self.X_train, self.Y_train, self.weights, self.biases, cfg["activation"], cfg["use_bias"])
            te, te_cm, _ = evaluate(self.X_test, self.Y_test, self.weights, self.biases, cfg["activation"], cfg["use_bias"])
            self.config = cfg
            self.latest = {"hidden_layers": ",".join(map(str, hidden)), "learning_rate": cfg["learning_rate"],
                           "epochs": cfg["epochs"], "activation": cfg["activation"], "use_bias": cfg["use_bias"],
                           "train_accuracy": tr, "test_accuracy": te, "final_loss": losses[-1]}
            self.experiments.append(self.latest)
            self.output.delete("1.0", tk.END)
            self.output.insert(tk.END, f"Configuration: {cfg}\nFinal loss: {losses[-1]:.6f}\n")
            self.output.insert(tk.END, f"Training accuracy: {tr:.2f}%\nTraining confusion matrix:\n{tr_cm}\n\n")
            self.output.insert(tk.END, f"Testing accuracy: {te:.2f}%\nTesting confusion matrix:\n{te_cm}\n")
        except Exception as e:
            messagebox.showerror("Training error", str(e))

    def predict_one(self):
        if self.weights is None:
            messagebox.showwarning("No model", "Train a model first.")
            return
        try:
            vals = [float(self.inputs[k].get()) for k in ["CulmenLength", "CulmenDepth", "FlipperLength"]]
            vals += [float(self.locations[self.loc.get()]), float(self.inputs["BodyMass"].get())]
            x = (np.array(vals).reshape(1, -1) - self.mean) / self.std
            idx = int(predict(x, self.weights, self.biases, self.config["activation"], self.config["use_bias"])[0])
            name = {v:k for k,v in self.classes.items()}[idx]
            self.prediction.config(text=f"Predicted: {name} (Class ID {idx})")
        except ValueError:
            messagebox.showerror("Input error", "Enter valid numeric measurements.")

    def save_csv(self):
        if not self.experiments:
            messagebox.showwarning("No experiments", "Train at least one model first.")
            return
        path = "experiment_results.csv"
        exists = os.path.exists(path)
        with open(path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(self.latest))
            if not exists:
                writer.writeheader()
            writer.writerows(self.experiments[-1:])
        messagebox.showinfo("Saved", f"Saved latest experiment to {path}")

def create_gui(data):
    root = tk.Tk()
    PenguinMLPGUI(root, data)
    root.mainloop()
