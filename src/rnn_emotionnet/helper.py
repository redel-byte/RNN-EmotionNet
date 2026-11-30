import matplotlib.pyplot as plt
from pathlib import Path


def save_plot(path:Path):
    plt.savefig(path,dpi="figure")
    plt.show()