"""
evaluate.py — Script đánh giá toàn diện mô hình CNN nhận diện biển báo
=====================================================================
Sinh ra các biểu đồ và bảng dữ liệu cho báo cáo thực nghiệm:
  1. Accuracy tổng + Per-class accuracy
  2. Confusion Matrix (heatmap)
  3. Bảng mẫu thực nghiệm (50 mẫu từ tập test)
  4. Biểu đồ phân bố confidence
  5. Biểu đồ so sánh accuracy trên tập test vs tập ngoài
  6. Lưu kết quả ra thư mục results/
"""

import os
import sys
import random
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from collections import Counter

# Add project root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model import TrafficSignResNet18, IMG_SIZE, NUM_CLASSES
from predict import TrafficSignPredictor, CLASS_NAMES, MEAN, STD

# ============================================================
# CONFIG
# ============================================================
# root_dir là thư mục cha của src/
root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(root_dir, "results")
SAMPLE_SIZE = 50  # Số mẫu để show trong bảng thực nghiệm
SEED = 42

os.makedirs(RESULTS_DIR, exist_ok=True)
random.seed(SEED)
np.random.seed(SEED)

# ============================================================
# LOAD MODEL + DATA
# ============================================================
def load_test_data():
    """Load toàn bộ test set từ Test.csv"""
    import pandas as pd
    src_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.dirname(src_dir)
    
    # Tìm archive trong data/
    data_dir = os.path.join(root_dir, 'data', 'archive')
    if not os.path.isdir(data_dir):
        # Fallback nếu cấu trúc khác
        for path in [os.path.join(src_dir, 'archive'), os.path.join(root_dir, 'archive')]:
            if os.path.isdir(path):
                data_dir = path
                break
        else:
            raise FileNotFoundError(f"Không tìm thấy dataset archive tại: {data_dir}")
    
    df = pd.read_csv(os.path.join(data_dir, 'Test.csv'))
    images = []
    labels = []
    paths = []
    
    for _, row in df.iterrows():
        img_path = os.path.join(data_dir, row['Path'])
        if os.path.exists(img_path):
            images.append(img_path)
            labels.append(int(row['ClassId']))
            paths.append(row['Path'])
    
    return images, labels, paths


def evaluate_full_test(predictor, images, labels):
    """Đánh giá trên toàn bộ test set → per-class accuracy, confusion matrix"""
    all_preds = []
    all_confs = []
    all_labels = labels
    
    print(f"Đánh giá {len(images)} mẫu test...")
    for i, img_path in enumerate(images):
        if (i + 1) % 2000 == 0:
            print(f"  [{i+1}/{len(images)}]")
        name, conf, pred_id = predictor.predict(img_path)
        all_preds.append(pred_id)
        all_confs.append(conf)
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_confs = np.array(all_confs)
    
    # Overall accuracy
    overall_acc = (all_preds == all_labels).sum() / len(all_labels) * 100
    
    # Per-class accuracy
    class_results = {}
    for c in range(NUM_CLASSES):
        mask = all_labels == c
        total = mask.sum()
        if total == 0:
            continue
        correct = (all_preds[mask] == c).sum()
        acc = correct / total * 100
        class_results[c] = {
            'total': int(total),
            'correct': int(correct),
            'accuracy': float(acc),
            'name': CLASS_NAMES.get(c, f"Class {c}")
        }
    
    # Confusion matrix
    conf_matrix = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
    for true, pred in zip(all_labels, all_preds):
        conf_matrix[true][pred] += 1
    
    return {
        'overall_accuracy': overall_acc,
        'total_samples': len(all_labels),
        'correct': int((all_preds == all_labels).sum()),
        'class_results': class_results,
        'confusion_matrix': conf_matrix,
        'all_preds': all_preds,
        'all_labels': all_labels,
        'all_confs': all_confs,
    }


def evaluate_samples(predictor, images, labels, n=50):
    """Lấy N mẫu ngẫu nhiên, dự đoán và trả về bảng kết quả"""
    indices = random.sample(range(len(images)), min(n, len(images)))
    results = []
    
    for idx in indices:
        name, conf, pred_id = predictor.predict(images[idx])
        true_label = labels[idx]
        true_name = CLASS_NAMES.get(true_label, f"Class {true_label}")
        is_correct = pred_id == true_label
        results.append({
            'index': idx,
            'true_id': true_label,
            'true_name': true_name,
            'pred_id': pred_id,
            'pred_name': name,
            'confidence': conf,
            'correct': is_correct,
        })
    
    return results


# ============================================================
# CHART GENERATION (matplotlib)
# ============================================================
def generate_charts(eval_results, sample_results):
    """Tạo tất cả biểu đồ cần thiết"""
    try:
        import matplotlib
        matplotlib.use('Agg')  # Non-interactive backend
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
    except ImportError:
        print("⚠ matplotlib chưa cài. Chạy: pip install matplotlib")
        return
    
    plt.rcParams['font.size'] = 11
    plt.rcParams['figure.facecolor'] = 'white'
    
    # ── 1. Per-class Accuracy Bar Chart ──
    print("📊 Tạo biểu đồ Per-class Accuracy...")
    class_results = eval_results['class_results']
    classes = sorted(class_results.keys())
    accs = [class_results[c]['accuracy'] for c in classes]
    totals = [class_results[c]['total'] for c in classes]
    
    fig, ax = plt.subplots(figsize=(16, 7))
    colors = ['#4ade80' if a >= 99 else '#fbbf24' if a >= 95 else '#f87171' for a in accs]
    bars = ax.bar(classes, accs, color=colors, edgecolor='white', linewidth=0.5)
    ax.set_xlabel('Class ID', fontsize=12)
    ax.set_ylabel('Accuracy (%)', fontsize=12)
    ax.set_title('Accuracy theo tung lop bien bao (43 class)', fontsize=14, fontweight='bold')
    ax.set_ylim(max(0, min(accs) - 5), 102)
    ax.axhline(y=eval_results['overall_accuracy'], color='#22d3ee', linestyle='--', linewidth=2, label=f"Overall: {eval_results['overall_accuracy']:.2f}%")
    ax.set_xticks(classes)
    ax.set_xticklabels(classes, fontsize=8)
    ax.legend(fontsize=12)
    ax.grid(axis='y', alpha=0.3)
    
    # Legend for colors
    legend_patches = [
        mpatches.Patch(color='#4ade80', label='≥ 99%'),
        mpatches.Patch(color='#fbbf24', label='95-99%'),
        mpatches.Patch(color='#f87171', label='< 95%'),
    ]
    ax.legend(handles=legend_patches + [plt.Line2D([0], [0], color='#22d3ee', linestyle='--', linewidth=2, label=f"Overall: {eval_results['overall_accuracy']:.2f}%")], fontsize=10, loc='lower left')
    
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'per_class_accuracy.png'), dpi=150)
    plt.close()
    
    # ── 2. Confusion Matrix Heatmap ──
    print("📊 Tạo Confusion Matrix...")
    conf_matrix = eval_results['confusion_matrix']
    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(conf_matrix, cmap='Blues', interpolation='nearest')
    ax.set_xlabel('Du doan (Predicted)', fontsize=12)
    ax.set_ylabel('Thuc te (Ground Truth)', fontsize=12)
    ax.set_title('Confusion Matrix - 43 lop bien bao', fontsize=14, fontweight='bold')
    plt.colorbar(im, ax=ax, shrink=0.8)
    ax.set_xticks(range(0, NUM_CLASSES, 5))
    ax.set_yticks(range(0, NUM_CLASSES, 5))
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'confusion_matrix.png'), dpi=150)
    plt.close()
    
    # ── 3. Confidence Distribution ──
    print("📊 Tạo biểu đồ Confidence Distribution...")
    confs = eval_results['all_confs']
    correct_mask = eval_results['all_preds'] == eval_results['all_labels']
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(confs[correct_mask], bins=50, alpha=0.7, color='#4ade80', label=f'Dung ({correct_mask.sum():,})', edgecolor='white')
    ax.hist(confs[~correct_mask], bins=50, alpha=0.7, color='#f87171', label=f'Sai ({(~correct_mask).sum():,})', edgecolor='white')
    ax.set_xlabel('Do tin cay (Confidence)', fontsize=12)
    ax.set_ylabel('So luong mau', fontsize=12)
    ax.set_title('Phan bo do tin cay cua du doan', fontsize=14, fontweight='bold')
    ax.legend(fontsize=12)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'confidence_distribution.png'), dpi=150)
    plt.close()
    
    # ── 4. Dataset Distribution ──
    print("📊 Tạo biểu đồ Dataset Distribution...")
    label_counts = Counter(eval_results['all_labels'])
    fig, ax = plt.subplots(figsize=(16, 6))
    classes_sorted = sorted(label_counts.keys())
    counts = [label_counts[c] for c in classes_sorted]
    ax.bar(classes_sorted, counts, color='#60a5fa', edgecolor='white', linewidth=0.5)
    ax.set_xlabel('Class ID', fontsize=12)
    ax.set_ylabel('So luong mau test', fontsize=12)
    ax.set_title('Phan bo du lieu tap Test (12,631 mau)', fontsize=14, fontweight='bold')
    ax.set_xticks(classes_sorted)
    ax.set_xticklabels(classes_sorted, fontsize=8)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'dataset_distribution.png'), dpi=150)
    plt.close()
    
    # ── 5. Sample Results (correct vs incorrect pie) ──
    print("📊 Tạo biểu đồ Sample Results...")
    n_correct = sum(1 for r in sample_results if r['correct'])
    n_wrong = len(sample_results) - n_correct
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Pie chart - 50 samples
    ax1.pie(
        [n_correct, n_wrong],
        labels=[f'Dung ({n_correct})', f'Sai ({n_wrong})'],
        colors=['#4ade80', '#f87171'],
        autopct='%1.1f%%',
        startangle=90,
        textprops={'fontsize': 13}
    )
    ax1.set_title(f'Ket qua {len(sample_results)} mau thuc nghiem', fontsize=13, fontweight='bold')
    
    # Pie chart - full test
    total_correct = eval_results['correct']
    total_wrong = eval_results['total_samples'] - total_correct
    ax2.pie(
        [total_correct, total_wrong],
        labels=[f'Dung ({total_correct:,})', f'Sai ({total_wrong:,})'],
        colors=['#4ade80', '#f87171'],
        autopct='%1.2f%%',
        startangle=90,
        textprops={'fontsize': 13}
    )
    ax2.set_title(f'Ket qua toan bo tap Test ({eval_results["total_samples"]:,} mau)', fontsize=13, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'sample_pie_charts.png'), dpi=150)
    plt.close()
    
    # ── 6. Training Curve (from actual results) ──
    # Biểu đồ Training Curve được vẽ trực tiếp bên trong train.py.
    # Không vẽ cứng tại đây để tránh bị ghi đè nhầm file.

    # ── 7. Top 5 worst classes ──
    print("📊 Tạo biểu đồ Top classes yếu nhất...")
    sorted_classes = sorted(class_results.items(), key=lambda x: x[1]['accuracy'])
    worst_5 = sorted_classes[:5]
    best_5 = sorted_classes[-5:]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Worst 5
    w_names = [f"Class {c}" for c, _ in worst_5]
    w_accs = [r['accuracy'] for _, r in worst_5]
    bars1 = ax1.barh(w_names, w_accs, color='#f87171', edgecolor='white')
    ax1.set_xlim(90, 101)
    ax1.set_xlabel('Accuracy (%)', fontsize=12)
    ax1.set_title('5 lop co accuracy thap nhat', fontsize=13, fontweight='bold')
    for bar, acc in zip(bars1, w_accs):
        ax1.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2, f'{acc:.2f}%', va='center', fontsize=11)
    ax1.grid(axis='x', alpha=0.3)
    
    # Best 5
    b_names = [f"Class {c}" for c, _ in best_5]
    b_accs = [r['accuracy'] for _, r in best_5]
    bars2 = ax2.barh(b_names, b_accs, color='#4ade80', edgecolor='white')
    ax2.set_xlim(99, 100.5)
    ax2.set_xlabel('Accuracy (%)', fontsize=12)
    ax2.set_title('5 lop co accuracy cao nhat', fontsize=13, fontweight='bold')
    for bar, acc in zip(bars2, b_accs):
        ax2.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height()/2, f'{acc:.2f}%', va='center', fontsize=11)
    ax2.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'best_worst_classes.png'), dpi=150)
    plt.close()
    
    print(f"✅ Đã lưu tất cả biểu đồ vào: {RESULTS_DIR}/")


def save_sample_table(sample_results):
    """Lưu bảng mẫu thực nghiệm ra file text"""
    filepath = os.path.join(RESULTS_DIR, 'sample_results.txt')
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(f"{'STT':>4} | {'True ID':>7} | {'Pred ID':>7} | {'Conf':>6} | {'Đúng':>4} | {'Tên biển báo (thực tế)'}\n")
        f.write(f"{'-'*4}-+-{'-'*7}-+-{'-'*7}-+-{'-'*6}-+-{'-'*4}-+-{'-'*35}\n")
        for i, r in enumerate(sample_results):
            check = "✅" if r['correct'] else "❌"
            f.write(f"{i+1:>4} | {r['true_id']:>7} | {r['pred_id']:>7} | {r['confidence']*100:>5.1f}% | {check:>4} | {r['true_name']}\n")
        
        n_correct = sum(1 for r in sample_results if r['correct'])
        f.write(f"\nKết quả: {n_correct}/{len(sample_results)} đúng ({n_correct/len(sample_results)*100:.1f}%)\n")
    
    print(f"✅ Bảng mẫu đã lưu: {filepath}")


def save_class_report(eval_results):
    """Lưu báo cáo per-class ra file"""
    filepath = os.path.join(RESULTS_DIR, 'class_report.txt')
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(f"{'Class':>5} | {'Đúng':>7} | {'Tổng':>5} | {'Accuracy':>8} | {'Tên biển báo'}\n")
        f.write(f"{'-'*5}-+-{'-'*7}-+-{'-'*5}-+-{'-'*8}-+-{'-'*35}\n")
        
        for c in sorted(eval_results['class_results'].keys()):
            r = eval_results['class_results'][c]
            marker = " ⚠" if r['accuracy'] < 99 else ""
            f.write(f"{c:>5} | {r['correct']:>7} | {r['total']:>5} | {r['accuracy']:>7.2f}%{marker} | {r['name']}\n")
        
        f.write(f"\n📈 Overall: {eval_results['overall_accuracy']:.2f}% ({eval_results['correct']:,}/{eval_results['total_samples']:,})\n")
    
    print(f"✅ Class report đã lưu: {filepath}")


# ============================================================
# MAIN
# ============================================================
if __name__ == '__main__':
    print("=" * 60)
    print("🔬 ĐÁNH GIÁ TOÀN DIỆN MÔ HÌNH CNN NHẬN DIỆN BIỂN BÁO")
    print("=" * 60)
    
    # Load model
    print("\n📦 Loading model...")
    predictor = TrafficSignPredictor()
    print("✅ Model loaded!")
    
    # Load test data
    print("\n📂 Loading test data...")
    images, labels, paths = load_test_data()
    print(f"✅ Loaded {len(images)} test images")
    
    # Evaluate full test
    print("\n🧪 Đánh giá toàn bộ tập test...")
    eval_results = evaluate_full_test(predictor, images, labels)
    print(f"🎯 Overall Accuracy: {eval_results['overall_accuracy']:.2f}%")
    print(f"   Đúng: {eval_results['correct']:,} / {eval_results['total_samples']:,}")
    
    # Sample evaluation
    print(f"\n🎲 Lấy {SAMPLE_SIZE} mẫu ngẫu nhiên...")
    sample_results = evaluate_samples(predictor, images, labels, n=SAMPLE_SIZE)
    n_correct = sum(1 for r in sample_results if r['correct'])
    print(f"   Kết quả: {n_correct}/{SAMPLE_SIZE} đúng ({n_correct/SAMPLE_SIZE*100:.1f}%)")
    
    # Save reports
    print("\n📝 Lưu báo cáo...")
    save_sample_table(sample_results)
    save_class_report(eval_results)
    
    # Generate charts
    print("\n🎨 Tạo biểu đồ...")
    generate_charts(eval_results, sample_results)
    
    print(f"\n{'=' * 60}")
    print(f"✅ HOÀN TẤT! Kết quả trong: {RESULTS_DIR}/")
    print(f"{'=' * 60}")
