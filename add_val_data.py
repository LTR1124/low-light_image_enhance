import os

def add_validation_data(val_file_path, train_folder, start_index=401, count=485):
    """
    向验证集文件添加更多数据对
    
    Args:
        val_file_path: 验证集文件路径
        train_folder: 训练数据文件夹路径
        start_index: 起始索引
        count: 要添加的数据对数量
    """
    # 检查训练数据文件夹是否存在
    low_folder = os.path.join(train_folder, 'low')
    high_folder = os.path.join(train_folder, 'high')
    
    if not os.path.exists(low_folder) or not os.path.exists(high_folder):
        print(f"Error: Training data folders not found at {train_folder}")
        return
    
    # 生成新的数据对路径
    new_entries = []
    added_count = 0
    
    for i in range(count):
        index = start_index + i
        low_img_path = f"D:/traeProjects/LightenDiffusion-main/data/Image_restoration/LSRW_dataset/lane\\train\\low\\{index}.png"
        high_img_path = f"D:/traeProjects/LightenDiffusion-main/data/Image_restoration/LSRW_dataset/lane\\train\\high\\{index}.png"
        
        # 检查文件是否存在
        if os.path.exists(low_img_path) and os.path.exists(high_img_path):
            new_entries.append(f"{low_img_path} {high_img_path}\n")
            added_count += 1
        else:
            print(f"Warning: File not found for index {index}, skipping...")
    
    # 将新条目追加到验证集文件
    with open(val_file_path, 'a', encoding='utf-8') as f:
        f.writelines(new_entries)
    
    print(f"Added {added_count} new data pairs to validation set.")
    print(f"Total lines in validation file: {400 + added_count}")

if __name__ == "__main__":
    val_file = "D:/traeProjects/LightenDiffusion-main/data/Image_restoration/LSRW_dataset/lane_train.txt"
    train_folder = "D:/traeProjects/LightenDiffusion-main/data/Image_restoration/LSRW_dataset/lane/train"
    
    # 添加485对数据，从索引401开始
    add_validation_data(val_file, train_folder, start_index=401, count=485)