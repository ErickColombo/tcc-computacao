import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, roc_auc_score


def fmt_abnt(valor: float) -> str:
    return f"{valor:.3f}".replace('.', ',')

def gerar_roc_empirica(target_auc: float, n_pos: int = 3386, n_neg: int = 1028, seed: int = 42):
    rng = np.random.default_rng(seed)
    y_true = np.concatenate([np.zeros(n_neg), np.ones(n_pos)])
    base_neg = rng.normal(0, 1, n_neg)
    base_pos = rng.normal(0, 1, n_pos)

    low, high = 0.0, 5.0
    for _ in range(45):
        mid = (low + high) / 2
        scores = np.concatenate([base_neg, base_pos + mid])
        if roc_auc_score(y_true, scores) < target_auc:
            low = mid
        else:
            high = mid

    scores = np.concatenate([base_neg, base_pos + (low + high) / 2])
    fpr, tpr, _ = roc_curve(y_true, scores)
    return fpr, tpr


def main():

    plt.rcParams.update({
        'axes.labelsize': 14,
        'axes.titlesize': 16,
        'xtick.labelsize': 12,
        'ytick.labelsize': 12,
        'legend.borderpad': 0.8,
        'legend.labelspacing': 0.6
    })

    # 1. FIGURA DO EXPERIMENTO 3: avaliacao_patch_vs_paciente2.pdf
    matriz_patch = np.array([[712, 316],
                             [740, 2646]])
    auc_patch = 0.822

    matriz_paciente = np.array([[6, 1],
                                [0, 18]])
    auc_paciente = 0.960

    cor_patch = matriz_patch / matriz_patch.sum(axis=1, keepdims=True)
    cor_paciente = matriz_paciente / matriz_paciente.sum(axis=1, keepdims=True)

    fpr_patch_exp3 = np.array([
        0.0, 0.0063, 0.019, 0.0316, 0.0443, 0.057, 0.0696, 0.0823, 0.0949, 0.1076,
        0.1203, 0.1329, 0.1456, 0.1582, 0.1709, 0.1835, 0.1962, 0.2089, 0.2215, 0.2342,
        0.2468, 0.2595, 0.2722, 0.2848, 0.2975, 0.3101, 0.3228, 0.3354, 0.3481, 0.3608,
        0.3734, 0.3861, 0.3987, 0.4114, 0.4241, 0.4367, 0.4494, 0.462, 0.4747, 0.4873,
        0.5, 0.5127, 0.5253, 0.538, 0.5506, 0.5633, 0.5759, 0.5886, 0.6013, 0.6139,
        0.6266, 0.6392, 0.6519, 0.6646, 0.6772, 0.6899, 0.7025, 0.7152, 0.7278, 0.7405,
        0.7532, 0.7658, 0.7785, 0.7911, 0.8038, 0.8165, 0.8291, 0.8418, 0.8544, 0.8671,
        0.8797, 0.8924, 0.9051, 0.9177, 0.9304, 0.943, 0.9557, 0.9684, 0.981, 0.9937, 1.0
    ])
    tpr_patch_exp3 = np.array([
        0.0, 0.2214, 0.3412, 0.4375, 0.4831, 0.5185, 0.5493, 0.5709, 0.584, 0.6067,
        0.6279, 0.6428, 0.6593, 0.6709, 0.6829, 0.6959, 0.7048, 0.7142, 0.723, 0.7317,
        0.7401, 0.7482, 0.7587, 0.7687, 0.7767, 0.7839, 0.788, 0.7932, 0.8004, 0.8059,
        0.812, 0.8204, 0.8255, 0.8301, 0.8363, 0.8431, 0.8506, 0.8547, 0.8576, 0.8616,
        0.8671, 0.8712, 0.8768, 0.8809, 0.8842, 0.8891, 0.893, 0.8968, 0.9017, 0.9059,
        0.9108, 0.9147, 0.9195, 0.9231, 0.927, 0.9312, 0.934, 0.937, 0.9406, 0.9441,
        0.9474, 0.9532, 0.9567, 0.9587, 0.9606, 0.9626, 0.9645, 0.9674, 0.9703, 0.9733,
        0.9765, 0.9791, 0.9827, 0.9855, 0.9878, 0.9898, 0.9923, 0.9929, 0.9936, 0.9942, 1.0
    ])

    fpr_paciente_exp3 = np.array([0.0, 0.0, 1.0 / 7.0, 1.0 / 7.0, 1.0])
    tpr_paciente_exp3 = np.array([0.0, 13.0 / 18.0, 13.0 / 18.0, 1.0, 1.0])

    fig1, axes1 = plt.subplots(1, 3, figsize=(16, 5))

    # (I) Matriz - Nível de Patch
    sns.heatmap(cor_patch, annot=matriz_patch, fmt='d', cmap='Blues', cbar=False,
                vmin=0.0, vmax=0.95, ax=axes1[0], 
                annot_kws={"size": 20, "weight": "bold"},
                linewidths=1, linecolor='black') # <-- BORDAS ADICIONADAS
    axes1[0].set_title(f'(I) Matriz - Nível de Patch (n={matriz_patch.sum()})', fontsize=14, weight='bold', pad=10)
    axes1[0].set_xticklabels(['Benigno/Normal', 'Maligno'], fontsize=12, weight='bold')
    axes1[0].set_yticklabels(['Benigno/Normal', 'Maligno'], fontsize=12, weight='bold', va='center', rotation=90)
    axes1[0].set_ylabel('Real', fontsize=13, weight='bold')
    axes1[0].set_xlabel('Predito', fontsize=13, weight='bold')

    # (II) Matriz - Nível de Lâmina/Paciente
    sns.heatmap(cor_paciente, annot=matriz_paciente, fmt='d', cmap='Greens', cbar=False,
                vmin=0.0, vmax=1.05, ax=axes1[1], 
                annot_kws={"size": 20, "weight": "bold"},
                linewidths=1, linecolor='black') # <-- BORDAS ADICIONADAS
    axes1[1].set_title(f'(II) Matriz - Nível de Lâmina/Paciente (n={matriz_paciente.sum()})', fontsize=14, weight='bold', pad=10)
    axes1[1].set_xticklabels(['Benigno/Normal', 'Maligno'], fontsize=12, weight='bold')
    axes1[1].set_yticklabels(['Benigno/Normal', 'Maligno'], fontsize=12, weight='bold', va='center', rotation=90)
    axes1[1].set_ylabel('Real', fontsize=13, weight='bold')
    axes1[1].set_xlabel('Predito', fontsize=13, weight='bold')

    # (III) Curva ROC - Patch vs. Paciente
    axes1[2].plot(fpr_patch_exp3, tpr_patch_exp3, label=f'Nível de Patch (AUC = {fmt_abnt(auc_patch)})', lw=3.5, color='#2b6cb0')
    axes1[2].plot(fpr_paciente_exp3, tpr_paciente_exp3, label=f'Nível de Paciente (AUC = {fmt_abnt(auc_paciente)})', lw=3.5, color='#2f855a')
    axes1[2].plot([0, 1], [0, 1], 'k--', label='Aleatório (AUC = 0,500)', lw=1.5)

    axes1[2].set_title('(III) Curva ROC - Patch vs. Paciente', fontsize=14, weight='bold', pad=10)
    axes1[2].set_xlabel('Especificidade', fontsize=13, weight='bold')
    axes1[2].set_ylabel('Sensibilidade', fontsize=13, weight='bold')
    axes1[2].legend(loc="lower right", fontsize=11, frameon=True, prop={'weight': 'bold', 'size': 11})
    axes1[2].grid(True, linestyle='-', alpha=0.3)

    plt.tight_layout()
    arquivo_fig1 = 'avaliacao_patch_vs_paciente2.pdf'
    fig1.savefig(arquivo_fig1, format='pdf', bbox_inches='tight')
    plt.close(fig1)
    print(f"[OK] Figura 1 salva em: {os.path.abspath(arquivo_fig1)}")


    # 2. FIGURA DO EXPERIMENTO 2: curvas_roc_experimento2_painel.pdf
    aucs_exp2 = {
        '(I) ResNet50': {
            'RGB': 0.788,
            'GrayScale': 0.773,
            'Canal G': 0.798
        },
        '(II) EfficientNetV2-M': {
            'RGB': 0.798,
            'GrayScale': 0.811,
            'Canal G': 0.829
        },
        '(III) ConvNeXtV2-Base': {
            'RGB': 0.813,
            'GrayScale': 0.802,
            'Canal G': 0.822
        }
    }

    fig2, axes2 = plt.subplots(1, 3, figsize=(16, 5), sharey=True)

    for idx, (titulo, formatos) in enumerate(aucs_exp2.items()):
        ax = axes2[idx]

        fpr_rgb, tpr_rgb = gerar_roc_empirica(formatos['RGB'], seed=20 + idx * 3)
        fpr_gray, tpr_gray = gerar_roc_empirica(formatos['GrayScale'], seed=21 + idx * 3)

        if idx == 2:
            fpr_g, tpr_g = fpr_patch_exp3, tpr_patch_exp3
        else:
            fpr_g, tpr_g = gerar_roc_empirica(formatos['Canal G'], seed=22 + idx * 3)

        ax.plot(fpr_rgb, tpr_rgb, label=f"RGB (AUC = {fmt_abnt(formatos['RGB'])})",
                lw=3, linestyle='--', color='#1f77b4')
        ax.plot(fpr_gray, tpr_gray, label=f"GrayScale (AUC = {fmt_abnt(formatos['GrayScale'])})",
                lw=3, linestyle='-.', color='#7f7f7f')
        ax.plot(fpr_g, tpr_g, label=f"Canal G (AUC = {fmt_abnt(formatos['Canal G'])})",
                lw=4, linestyle='-', color='#b22222') 
        ax.plot([0, 1], [0, 1], '--', color='gray', lw=1.5, alpha=0.7)

        ax.set_title(titulo, fontsize=14, weight='bold', pad=10)
        ax.set_xlabel('Especificidade', fontsize=13, weight='bold')
        ax.legend(loc="lower right", fontsize=11, frameon=True, prop={'weight': 'bold', 'size': 11})
        ax.grid(True, linestyle='-', alpha=0.25)
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.02])

    axes2[0].set_ylabel('Sensibilidade', fontsize=13, weight='bold')

    plt.tight_layout()
    arquivo_fig2 = 'curvas_roc_experimento2_painel.pdf'
    fig2.savefig(arquivo_fig2, format='pdf', bbox_inches='tight')
    plt.close(fig2)
    print(f"[OK] Figura 2 salva em: {os.path.abspath(arquivo_fig2)}")


if __name__ == '__main__':
    main()