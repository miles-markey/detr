import torch
from PIL import Image
import os
import torchvision.transforms as transforms

class FeatureMap:
    def __init__(self, img_path, embedding_model, transform=None, aggregation_method='none'):
        self.img_path = img_path
        img_name = img_path.split('/')[-1]
        img_dir = '/'.join(img_path.split('/')[0:2])
        self.featuremap_path = os.path.join(img_dir, 'featuremaps', img_name.replace('.jpg', ''), aggregation_method, 'featuremap.pt')
        os.makedirs(os.path.dirname(self.featuremap_path), exist_ok=True)
        self.embedding_model = embedding_model
        self.transform = transform if transform is not None else transforms.Compose([
            transforms.Resize(224),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        self.featuremap = self.extract_img_embedding()

    def get_full_featuremap(self):
        return self.featuremap
    
    def resize_image(self, img, tile_size):
        # Resize image to the nearest multiple of tile_size so that we can tile the image evenly
        width, height = img.size
        new_width = (width // tile_size) * tile_size
        new_height = (height // tile_size) * tile_size
        return img.resize((new_width, new_height))
    
    def tile_image_for_embedding(self, img):
        # Tile image into 224x224 tiles for model forward pass
        resized_img = self.resize_image(img, 224)
        tile_size = 224
        tiles = []
        for y in range(0, resized_img.height, tile_size):
            for x in range(0, resized_img.width, tile_size):
                tile = resized_img.crop((x, y, x + tile_size, y + tile_size))
                tiles.append(tile)
        return tiles
    
    def extract_img_embedding(self):
        # First, check if the featuremap already exists and load it if so

        if os.path.exists(self.featuremap_path):
            featuremap = torch.load(self.featuremap_path)
            return featuremap
        
        # Tile the image into 224x224 patches (tile_image_for_embedding handles resizing internally)
        img = Image.open(self.img_path)
        img_tiles = self.tile_image_for_embedding(img)
    
        # Calculate grid dimensions from the tiling pattern
        # Tiles are generated in row-major order (y outer loop, x inner loop)
        tile_size = 224
        resized_width = (img.width // tile_size) * tile_size
        resized_height = (img.height // tile_size) * tile_size
        num_tiles_height = resized_height // tile_size
        num_tiles_width = resized_width // tile_size
    
        # Generate embeddings for each tile patch
        embeddings = []
        for tile in img_tiles:
            tile_tensor = self.transform(tile).unsqueeze(0)
            tile_embedding = embedding_model(tile_tensor)
            # Handle potential batch dimension or extra dimensions
            if tile_embedding.dim() > 1:
                tile_embedding = tile_embedding.squeeze(0)
            embeddings.append(tile_embedding)
    
        # Stack all embeddings: [num_tiles, embedding_dim]
        embeddings = torch.stack(embeddings)
    
        # Reshape to match tile grid layout (row-major order from tiling loop)
        # First reshape to [num_tiles_height, num_tiles_width, embedding_dim]
        featuremap = embeddings.reshape(num_tiles_height, num_tiles_width, -1)
    
        # Transpose to align with PIL's (width, height) convention
        # Result: [num_tiles_width, num_tiles_height, embedding_dim]
        # This allows indexing by PIL convention: featuremap[x_tile, y_tile]
        featuremap = featuremap.transpose(0, 1)

        # Save the featuremap to featuremap_path
        torch.save(featuremap, self.featuremap_path)
        return featuremap
    

def generate_img_embeddings(data_dir, embedding_model):
    for img_name in os.listdir(os.path.join(data_dir, 'images')):
        img_path = os.path.join(data_dir, 'images', img_name)
        #img = Image.open(os.path.join(data_dir, 'images', img_path))
        featuremap = FeatureMap(img_path, embedding_model, aggregation_method='none').get_full_featuremap()
        #featuremap = extract_img_embedding(img, embedding_model, transform)
        print(f"Featuremap shape: {featuremap.shape}")  # [num_tiles_width, num_tiles_height, embedding_dim]
        # Index by PIL convention (width, height): featuremap[x_tile, y_tile]
        # Example: embedding_at_tile = featuremap[0, 0]  # Top-left tile embedding

if __name__ == "__main__":
    data_dir = 'data/train'
    embedding_model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14_reg')

    generate_img_embeddings(data_dir, embedding_model)