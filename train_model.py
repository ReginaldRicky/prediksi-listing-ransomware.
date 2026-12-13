from src.ransomware_ml import train_project

if __name__ == "__main__":
    result = train_project()
    print("Model terpilih:", result["model_name"])
    print("\nCross-validation:")
    print(result["cv"].to_string(index=False))
    print("\nEvaluasi testing:")
    print(result["metrics"].round(4).to_string(index=False))
    print("\nFile model dan CSV disimpan di folder results/.")
