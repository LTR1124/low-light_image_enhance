import os
import argparse

def rename_images_in_folder(folder_path, start_number=401):
    """
    重命名文件夹中的图片文件，从指定数字开始编号
    
    Args:
        folder_path (str): 图片文件夹路径
        start_number (int): 起始编号，默认为401
    """
    # 支持的图片格式
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}
    
    # 获取文件夹中的所有文件
    files = os.listdir(folder_path)
    
    # 筛选出图片文件并按名称排序
    image_files = [f for f in files if os.path.splitext(f.lower())[1] in image_extensions]
    image_files.sort()
    
    # 如果没有图片文件，直接返回
    if not image_files:
        print("No image files found in the folder.")
        return
    
    # 创建临时文件名映射，避免重命名冲突
    temp_mapping = []
    final_mapping = []
    
    # 第一步：生成临时文件名映射
    for i, filename in enumerate(image_files):
        # 获取文件扩展名
        _, ext = os.path.splitext(filename)
        
        # 生成临时文件名和最终文件名
        temp_filename = f"temp_{i:06d}{ext}"  # 使用临时前缀和6位数字确保唯一性
        final_filename = f"{start_number + i}{ext}"
        
        # 原文件路径、临时文件路径和最终文件路径
        old_path = os.path.join(folder_path, filename)
        temp_path = os.path.join(folder_path, temp_filename)
        final_path = os.path.join(folder_path, final_filename)
        
        temp_mapping.append((old_path, temp_path))
        final_mapping.append((temp_path, final_path))
    
    # 第二步：先重命名为临时文件名
    for old_path, temp_path in temp_mapping:
        os.rename(old_path, temp_path)
        print(f"Temp renamed: {os.path.basename(old_path)} -> {os.path.basename(temp_path)}")
    
    # 第三步：再重命名为最终文件名
    for temp_path, final_path in final_mapping:
        os.rename(temp_path, final_path)
        print(f"Final renamed: {os.path.basename(temp_path)} -> {os.path.basename(final_path)}")
    
    print(f"Renamed {len(image_files)} images in total.")

# TODO: 在这里修改文件夹路径
FOLDER_PATH = "D:/traeProjects/LightenDiffusion-main/data/Image_restoration/LSRW_dataset/lane_sup/high"  # 修改为你的文件夹路径
START_NUMBER = 401  # 起始编号

if __name__ == "__main__":
    # 检查是否提供了命令行参数，如果没有则使用代码中的默认值
    import sys
    if len(sys.argv) > 1:
        parser = argparse.ArgumentParser(description="Rename images in a folder with sequential numbers starting from 401")
        parser.add_argument("folder_path", help="Path to the folder containing images")
        parser.add_argument("--start", type=int, default=401, help="Starting number for renaming (default: 401)")
        
        args = parser.parse_args()
        folder_path = args.folder_path
        start_number = args.start
    else:
        # 使用代码中指定的默认值
        folder_path = FOLDER_PATH
        start_number = START_NUMBER
    
    if not os.path.exists(folder_path):
        print(f"Error: Folder '{folder_path}' does not exist.")
    else:
        rename_images_in_folder(folder_path, start_number)