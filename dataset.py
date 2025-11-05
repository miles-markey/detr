from torch.utils.data import Dataset
import torch

class Dataset(Dataset):
    def __init__(self, data_dir, transform=None, aggregation_method='none'):
        self.data_dir = data_dir
        self.transform = transform
        self.aggregation_method = aggregation_method
        self.images = []
        self.labels = []
        self.featuremaps = []
        self._load_data()
    
    def _load_data(self):
        image_dir = os.path.join(self.data_dir, 'images')
        label_dir = os.path.join(self.data_dir, 'labels')
        featuremap_dir = os.path.join(self.data_dir, 'featuremaps', self.aggregation_method)
        image_dict = {}
        label_dict = {}
        featuremap_dict = {}
        
        for file in os.listdir(image_dir):
            if file.endswith('.jpg'):
                file_name = file.split('.')[0]
                image_dict[file_name] = os.path.join(image_dir, file)
        
        for file in os.listdir(label_dir):
            if file.endswith('.txt'):
                file_name = file.split('.')[0]
                label_dict[file_name] = os.path.join(label_dir, file)
        
        for file in os.listdir(featuremap_dir):
            if file.endswith('.pt'):
                file_name = file.split('.')[0]
                featuremap_dict[file_name] = os.path.join(featuremap_dir, file)
        
        for file_name in image_dict.keys():
            if file_name in label_dict.keys():
                self.images.append(image_dict[file_name])
                self.labels.append(label_dict[file_name])
                self.featuremaps.append(featuremap_dict[file_name])
            else:
                print(f"Warning: {file_name} has no label file")
        

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image_path = self.images[idx]
        label_path = self.labels[idx]
        image = Image.open(image_path)
        with open(label_path, 'r') as f:
            lines = f.readlines()
            for line in lines:
                line = line.strip().split()
                class_id = int(line[0])
                x = float(line[1])
                y = float(line[2])
                w = float(line[3])
                h = float(line[4])
                bbox = [x, y, w, h]

def build_dataset(data_dir):
    return Dataset(data_dir)


if __name__ == "__main__":
    data_dir = 'data/train'
    dataset = Dataset(data_dir)
    print(len(dataset))