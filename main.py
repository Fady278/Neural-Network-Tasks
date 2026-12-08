from data_loader import load_data, preprocess_data
from gui import create_gui

def main():
    df = load_data("penguins.csv")
    data = preprocess_data(df)
    print("Training samples:", len(data[0]))
    print("Testing samples:", len(data[1]))
    create_gui(data)

if __name__ == "__main__":
    main()
