import kagglehub

# Download latest version
path = kagglehub.dataset_download("stepanyarullin/interior-design-styles")

print("Path to dataset files:", path)