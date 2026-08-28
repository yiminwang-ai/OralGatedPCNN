import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision
from matplotlib.ticker import MultipleLocator

from util.vis import VanillaBackprop, GuidedBackprop
from util.vis.misc_functions import (
    convert_to_grayscale,
    save_gradient_images,
    get_positive_negative_saliency
)

def plot_conf_matrix(classes, matrix, title="", show=True, save_file=None, diag_number=False):
    norm = matplotlib.colors.Normalize(vmin=0, vmax=1.0)
    matrix = matrix.astype(np.float)
    linesum = matrix.sum(1)
    linesum = np.dot(linesum.reshape(-1, 1), np.ones((1, matrix.shape[1])))
    matrix /= linesum

    plt.switch_backend('agg')
    fig = plt.figure(figsize=(25, 25))
    ax = fig.add_subplot(111)
    cax = ax.matshow(matrix, norm=norm)
    fig.colorbar(cax)
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.yaxis.set_major_locator(MultipleLocator(1))

    if diag_number:
        for i in range(matrix.shape[0]):
            ax.text(i, i, str('%.2f' % (matrix[i, i] * 100)), va='center', ha='center')

    ax.set_xticklabels([''] + classes, rotation=90)
    ylabel = []
    for i in range(len(classes)):
        ylabel.append(classes[i])
    ax.set_yticklabels([''] + ylabel)
    ax.set_title(title)
    plt.grid(axis='x', linestyle='-')
    plt.grid(axis='y', linestyle='-')
    if save_file is not None:
        plt.savefig(save_file)
        print('Save confusion matrix to: {}'.format(save_file))
    if show:
        plt.show()

def visualize(pretrained_model, prep_img, target_class, file_name_to_export="test.png"):
    GBP = GuidedBackprop(pretrained_model)
    guided_grads = GBP.generate_gradients(prep_img, target_class)
    save_gradient_images(guided_grads, file_name_to_export + '_Guided_BP_color')
    grayscale_guided_grads = convert_to_grayscale(guided_grads)
    save_gradient_images(grayscale_guided_grads, file_name_to_export + '_Guided_BP_gray')
    pos_sal, neg_sal = get_positive_negative_saliency(guided_grads)
    save_gradient_images(pos_sal, file_name_to_export + '_pos_sal')
    save_gradient_images(neg_sal, file_name_to_export + '_neg_sal')
    print('Guided backprop completed')

def visualize2(pretrained_model, prep_img, target_class, file_name_to_export="test"):
    VBP = VanillaBackprop(pretrained_model)
    vanilla_grads = VBP.generate_gradients(prep_img, target_class)
    save_gradient_images(vanilla_grads, file_name_to_export + '_Vanilla_BP_color')
    grayscale_vanilla_grads = convert_to_grayscale(vanilla_grads)
    save_gradient_images(grayscale_vanilla_grads, file_name_to_export + '_Vanilla_BP_gray')
    print('Vanilla backprop completed')

def show_first_conv_feature(net, image, file_name):
    def hook(module, input, out):
        print(out.size())
        out = out.cpu().detach()
        grid = torchvision.utils.make_grid(out.view(64, 1, out.shape[2], out.shape[3]))
        grid = grid[0]
        plt.imsave("../results/features_{}.png".format(file_name), grid.numpy())

    net.eval()
    net.net.conv1.register_forward_hook(hook)
    with torch.no_grad():
        net(image)