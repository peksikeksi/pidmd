"""
Plotting utilities for piDMD.

Contains colormap and visualization helper functions.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


def redblue(m=256):
    """
    Create a red-white-blue diverging colormap.
    
    The colormap goes from bright blue through white to bright red,
    useful for visualizing diverging data.
    
    Parameters
    ----------
    m : int, optional
        Number of color levels (default: 256)
    
    Returns
    -------
    cmap : LinearSegmentedColormap
        Matplotlib colormap object
    
    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> data = np.random.randn(10, 10)
    >>> plt.imshow(data, cmap=redblue())
    >>> plt.colorbar()
    >>> plt.show()
    """
    if m % 2 == 0:
        # Even number of colors
        m1 = m // 2
        r = np.arange(m1) / max(m1 - 1, 1)
        g = r.copy()
        r = np.concatenate([r, np.ones(m1)])
        g = np.concatenate([g, np.flip(g)])
        b = np.flip(r)
    else:
        # Odd number of colors
        m1 = m // 2
        r = np.arange(m1) / max(m1, 1)
        g = r.copy()
        r = np.concatenate([r, [1], np.ones(m1)])
        g = np.concatenate([g, [1], np.flip(g)])
        b = np.flip(r)
    
    colors = np.column_stack([r, g, b])
    cmap = LinearSegmentedColormap.from_list('redblue', colors, N=m)
    
    return cmap


def plot_eigenvalues(evals_dict, title='Eigenvalue Spectrum', figsize=(8, 8)):
    """
    Plot eigenvalues on the complex plane.
    
    Parameters
    ----------
    evals_dict : dict
        Dictionary with labels as keys and eigenvalue arrays as values
    title : str, optional
        Plot title
    figsize : tuple, optional
        Figure size (width, height)
    
    Examples
    --------
    >>> evals = {'piDMD': np.array([1+0j, 0.5+0.5j, 0.5-0.5j])}
    >>> plot_eigenvalues(evals)
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Plot unit circle
    theta = np.linspace(0, 2*np.pi, 100)
    ax.plot(np.cos(theta), np.sin(theta), '--', color='gray', 
            linewidth=2, label='Unit circle')
    
    # Plot eigenvalues
    markers = ['x', '^', 'o', 's', 'd', '*']
    colors = ['blue', 'red', 'green', 'purple', 'orange', 'brown']
    
    for idx, (label, evals) in enumerate(evals_dict.items()):
        marker = markers[idx % len(markers)]
        color = colors[idx % len(colors)]
        ax.plot(np.real(evals), np.imag(evals), marker, 
                markersize=10, linewidth=2, color=color, label=label)
    
    ax.grid(True)
    ax.axis('equal')
    ax.set_xlabel('Real', fontsize=15)
    ax.set_ylabel('Imaginary', fontsize=15)
    ax.set_title(title, fontsize=20)
    ax.legend(fontsize=15)
    
    plt.tight_layout()
    return fig, ax


def plot_trajectory_comparison(time, true_data, noisy_data, reconstructions, 
                               labels=None, figsize=(10, 12)):
    """
    Plot trajectory comparisons for time series data.
    
    Parameters
    ----------
    time : ndarray
        Time vector
    true_data : ndarray, shape (n_features, n_time)
        True trajectory data
    noisy_data : ndarray, shape (n_features, n_time)
        Noisy measurements
    reconstructions : dict
        Dictionary with method names as keys and reconstruction arrays as values
    labels : list, optional
        Feature labels
    figsize : tuple, optional
        Figure size
    
    Returns
    -------
    fig, axes : matplotlib figure and axes
    """
    n_features = true_data.shape[0]
    
    fig, axes = plt.subplots(n_features + 1, 1, figsize=figsize)
    
    if labels is None:
        labels = [f'Feature {i+1}' for i in range(n_features)]
    
    # Plot noisy measurements
    for i in range(n_features):
        axes[0].plot(time, noisy_data[i], linewidth=2, 
                    color='lightgray', alpha=0.7)
    axes[0].set_ylabel('Measurements', fontsize=15)
    axes[0].grid(True)
    axes[0].set_xticklabels([])
    
    # Plot each feature
    colors = plt.cm.tab10(np.linspace(0, 1, len(reconstructions)))
    
    for idx, i in enumerate(range(n_features)):
        axes[idx + 1].plot(time, true_data[i], 'k-', linewidth=3, 
                          label='Truth', alpha=0.7)
        
        for (method, recon), color in zip(reconstructions.items(), colors):
            axes[idx + 1].plot(time, recon[i], '--', linewidth=2, 
                             label=method, color=color)
        
        axes[idx + 1].set_ylabel(labels[i], fontsize=15)
        axes[idx + 1].grid(True)
        
        if idx < n_features - 1:
            axes[idx + 1].set_xticklabels([])
        else:
            axes[idx + 1].set_xlabel('Time', fontsize=15)
    
    axes[-1].legend(fontsize=12)
    plt.tight_layout()
    
    return fig, axes

