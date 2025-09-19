import os


def prepend_root_dir_to_txt(input_txt_path, root_dir, output_txt_path=None):
    """
    在 txt 文件的每行路径前拼接根目录路径

    Args:
        input_txt_path (str): 输入的 txt 文件路径
        root_dir (str): 要拼接的根目录（如 'data/AllWeather'）
        output_txt_path (str, optional): 输出的 txt 文件路径，默认覆盖原文件
    """
    if output_txt_path is None:
        output_txt_path = input_txt_path  # 默认覆盖原文件

    with open(input_txt_path, 'r') as f_in:
        lines = f_in.readlines()  # 读取所有行

    new_lines = []
    for line in lines:
        line = line.strip()  # 去除换行符
        if line:  # 跳过空行
            # 分割低光/正常光路径
            low_path, high_path = line.split(' ')
            # 拼接根目录
            new_low = os.path.join(root_dir, low_path)
            new_high = os.path.join(root_dir, high_path)
            new_lines.append(f"{new_low} {new_high}\n")

    # 写入新文件（或覆盖原文件）
    with open(output_txt_path, 'w') as f_out:
        f_out.writelines(new_lines)


# 使用示例：
prepend_root_dir_to_txt(
    input_txt_path='D:/traeProjects/LightenDiffusion-main/data/Image_restoration/LSRW_dataset/lane_val.txt',
    root_dir='D:/traeProjects/LightenDiffusion-main/data/Image_restoration/LSRW_dataset/lane'
)