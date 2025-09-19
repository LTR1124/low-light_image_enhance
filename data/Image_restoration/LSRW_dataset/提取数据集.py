import os


def generate_pair_txt(dataset_root, output_file):
    low_dir = os.path.join(dataset_root, 'val', 'low')
    normal_dir = os.path.join(dataset_root, 'val', 'high')

    # 创建输出目录（如果不存在）
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    with open(output_file, 'w') as f:
        for img_name in os.listdir(low_dir):
            if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                # 检查正常光图片是否存在
                normal_path = os.path.join(normal_dir, img_name)
                if not os.path.exists(normal_path):
                    print(f"警告：缺失配对文件 {normal_path}")
                    continue

                # 写入相对路径（相对于dataset_root）
                rel_low_path = os.path.join('val', 'low', img_name)
                rel_normal_path = os.path.join('val', 'high', img_name)
                f.write(f"{rel_low_path} {rel_normal_path}\n")


# 使用示例
generate_pair_txt('D:/traeProjects/LightenDiffusion-main/data/Image_restoration/LSRW_dataset/lane', 'D:/traeProjects/LightenDiffusion-main/data/Image_restoration/LSRW_dataset/lane_val.txt')