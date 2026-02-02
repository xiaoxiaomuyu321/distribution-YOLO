from ultralytics import YOLO
import torch
import gc
import os
import psutil
import time
import csv

# ================== Global Configuration ==================
# Set CUDA visible devices (uncomment if needed)
# os.environ["CUDA_VISIBLE_DEVICES"] = "0"

def clear_memory():
    """Core function to clear GPU memory and CPU RAM"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()  # Ensure GPU operations complete, prevent memory leakage
    gc.collect()

def print_memory_usage():
    """Print current memory usage (reserved for future use, keep for completeness)"""
    process = psutil.Process(os.getpid())
    cpu_mem = process.memory_info().rss / 1024 ** 2  # MB
    gpu_mem = torch.cuda.memory_allocated() / 1024 ** 2 if torch.cuda.is_available() else 0
    print(f"📊 CPU Memory: {cpu_mem:.1f} MB | GPU Memory: {gpu_mem:.1f} MB")

def save_metrics_to_csv(save_path, metrics_data, header_flag=False):
    """
    Save experimental metrics and conditions to CSV file
    :param save_path: full path of save csv file
    :param metrics_data: dict of all metrics and experimental conditions
    :param header_flag: whether to write csv header
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=metrics_data.keys())
        if header_flag:
            writer.writeheader()
        writer.writerow(metrics_data)

# ================== Core: Single-thread Training Execution Function ==================
def train_single_task(task):
    """
    Single-thread execution for a single training task
    :param task: tuple of single training task parameters
    """
    # 仅保留核心参数：数据集、模型、gamma_dis、gaussian_dis、任务索引、总任务数
    ds_name, ds_cfg, model_name, model_cfg, gamma_dis, gaussian_dis, task_idx, total_task = task

    # 构建任务名（仅包含核心参数标识）
    task_name = f"{ds_name}_{model_name}_gammaDis_{gamma_dis}_gaussianDis_{gaussian_dis}"

    print(f"\n{'=' * 90}")
    print(f"🚀 [{task_idx}/{total_task}] Start training task: {task_name}")
    print(f"Dataset: {ds_name} | Model: {model_name}")
    print(f"gamma_dis: {gamma_dis} | gaussian_dis: {gaussian_dis}")
    print(f"{'=' * 90}")

    model = None
    results = None
    try:
        # Load model + execute training
        model = YOLO(model_cfg, gamma_dis=gamma_dis, gaussian_dis=gaussian_dis)

        # 训练参数：仅保留核心配置
        train_kwargs = {
            "data": ds_cfg,
            "epochs": epochs,
            "imgsz": img_size,
            "pretrained": pretrained,
            "project": project_name,
            "name": task_name,
            "device": device,
            # "batch": 128,
            "verbose": False,
        }

        results = model.train(**train_kwargs)

        print(f"\n✅ Task {task_name} training completed!")
        print(f"✅ Result path: {os.path.join(project_name, task_name)}")

        # ========== Extract metrics (保留原有核心指标) ==========
        mp = results.box.mp  # Precision
        mr = results.box.mr  # Recall
        map50 = results.box.map50  # mAP50
        map75 = results.box.map75  # mAP75
        map50_95 = results.box.map  # mAP50-95

        # ========== Save metrics (仅保留核心参数相关字段) ==========
        metrics_data = {
            "task_idx": task_idx,
            "dataset_name": ds_name,
            "model_name": model_name,
            "gamma_dis": gamma_dis,
            "gaussian_dis": gaussian_dis,
            "epochs": epochs,
            "img_size": img_size,
            "batch_size": 128,
            "pretrained": pretrained,
            "Precision": round(mp, 4),
            "Recall": round(mr, 4),
            "mAP50": round(map50, 4),
            "mAP75": round(map75, 4),
            "mAP50-95": round(map50_95, 4),
            "save_dir": os.path.join(project_name, task_name),
            "train_time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        }

        # Save file path: same project folder, unified metrics file
        metrics_save_path = os.path.join(project_name, "training_metrics_all_tasks.csv")
        # 仅在全局第一个任务写入CSV表头（通过判断全局任务索引是否为1）
        global_global_task_idx
        header_flag = True if global_global_task_idx == 1 else False
        save_metrics_to_csv(metrics_save_path, metrics_data, header_flag)

        print(f"\n📈 Metrics saved successfully -> {metrics_save_path}")
        print(f"📊 Metrics: P={mp:.4f} | R={mr:.4f} | mAP50={map50:.4f} | mAP75={map75:.4f} | mAP50-95={map50_95:.4f}")

    except Exception as e:
        print(f"\n❌ Task {task_name} training failed: {str(e)}")
    finally:
        print(f"\n🧹 Clearing memory...")
        # 1. Delete objects to release memory
        if model is not None:
            del model
        if results is not None:
            del results
        # 2. Clear cache + garbage collection
        clear_memory()
        print(f"✅ Memory cleared completely\n")

# ================== Main Program Entry ==================
if __name__ == "__main__":
    # ================== Basic Training Config (保留必要配置) ==================
    epochs = 15
    img_size = 640
    pretrained = False
    project_name = "distribution"
    device = [0]  # Your GPU ID, modify as needed

    # ================== Core Task Configuration (自动依次训练所有dis组合) ==================
    # 1. 模型配置（可扩展）
    model_configs = {
        "YOLOv10": "ultralytics/cfg/models/v10/yolov10n.yaml",
    }

    # 2. 数据集配置（可扩展）
    datasets_configs = {
        "VOC": "ultralytics/cfg/datasets/VOC.yaml",
        # Add other datasets as needed
    }

    # 3. 定义所有要依次训练的dis参数组合（按列表顺序执行）
    dis_combinations = [
        {"gamma_dis": False, "gaussian_dis": True},  # 组合1（先执行）
        {"gamma_dis": True, "gaussian_dis": False}   # 组合2（后执行）
    ]

    # 4. 全局任务索引（用于控制CSV表头仅写入一次）
    global_global_task_idx = 1
    # 计算全局总任务数（dis组合数 × 数据集数 × 模型数）
    total_global_tasks = len(dis_combinations) * len(datasets_configs) * len(model_configs)

    print(f"\n🔥 Start [Full Auto Serial Training], total {total_global_tasks} training tasks in all!")
    print(
        f"""🔥 Will train dis combinations in order: {[f'gamma_dis={c["gamma_dis"]}, gaussian_dis={c["gaussian_dis"]}' for c in dis_combinations]}""")

    # ================== 自动依次遍历所有dis组合，执行训练 ==================
    for combo_idx, dis_params in enumerate(dis_combinations, 1):
        print(f"\n{'=' * 100}")
        print(f"🔹 Start training {combo_idx}/{len(dis_combinations)} dis combination: gamma_dis={dis_params['gamma_dis']}, gaussian_dis={dis_params['gaussian_dis']}")
        print(f"{'=' * 100}")

        # 生成当前dis组合对应的训练任务
        current_combo_tasks = []
        for ds_name, ds_cfg in datasets_configs.items():
            for model_name, model_cfg in model_configs.items():
                current_combo_tasks.append((
                    ds_name, ds_cfg, model_name, model_cfg,
                    dis_params["gamma_dis"], dis_params["gaussian_dis"],
                    global_global_task_idx, total_global_tasks
                ))
                global_global_task_idx += 1

        # 执行当前dis组合的所有任务
        for single_task in current_combo_tasks:
            train_single_task(single_task)

    print("\n🎉🎉🎉 All dis combinations and all training tasks have been completed successfully! 🎉🎉🎉")