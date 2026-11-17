"""
Visualization tools for images.
"""

import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
from cmcrameri import cm
import numpy as np
from scipy.ndimage import binary_dilation

def _expand_pixels_scipy(img_mask, size=5):
    """
    Internal helper: Enhances 1x1 pixels into a square of a chosen size (default 5x5) 
    for better visibility in plots.
    """
    kernel = np.ones((size, size), dtype=bool)
    expanded_img = binary_dilation(img_mask, structure=kernel)
    return expanded_img.astype(int)

def display_rgb(data, balance=True, percentile=99.5, gamma=1 / 2.2):
    """
    Scales linear sensor values to [0, 1] for display only (the data are not modified).

    Values are stretched to a high percentile of the pixels with signal (> 0; cells outside
    the camera view are 0), then a display gamma is applied (linear values look dark
    otherwise). NaN (saturated) is shown white.

    Args:
        data (numpy.ndarray): (H, W) or (H, W, C) linear values.
        balance (bool): Stretch each channel to its own percentile (a display white balance:
                        raw Bayer values are green-dominated in VIS). If False, one common
                        percentile keeps the relative channel levels.
        percentile (float): Percentile mapped to 1.
        gamma (float): Display gamma exponent.

    Returns:
        numpy.ndarray: Array of the same shape in [0, 1].
    """
    data = np.asarray(data, dtype=float)
    channels = data[..., np.newaxis] if data.ndim == 2 else data

    def top(values):
        values = values[np.isfinite(values) & (values > 0)]
        return np.percentile(values, percentile) if values.size else 1.0

    v_common = top(channels)
    out = np.empty_like(channels)
    for c in range(channels.shape[-1]):
        v_max = top(channels[..., c]) if balance else v_common
        scaled = np.nan_to_num(channels[..., c], nan=v_max) / v_max
        out[..., c] = np.clip(scaled, 0, 1) ** gamma
    return out[..., 0] if data.ndim == 2 else out


def plot_photo_rgb(photo, title="RGB Visualization", figsize=(20, 10), show_dem=False, list_gcp=None,
                   save_path=None, balance=True):
    """
    Display the Photo object using the (H, W, C) format.

    The first three channels are shown as (red, green, blue). `balance` stretches each
    channel separately (see `display_rgb`).
    """
    if photo.data.shape[-1] < 3:
        print("Error: Minimum 3 channels required for RGB plotting.")
        return

    # Extract the first 3 channels and normalize for display
    rgb_data = display_rgb(photo.data[:, :, :3], balance=balance)

    plt.figure(figsize=figsize)
    plt.imshow(rgb_data)
    
    needs_legend = False

    # Display the DEM overlay
    if show_dem and hasattr(photo, 'dem_on_img'):
        exp = _expand_pixels_scipy(photo.dem_on_img)
        exp = np.ma.masked_where(exp == 0, exp)
        plt.imshow(exp, interpolation='none', cmap='cool')
        
        # Create a proxy artist for the legend (a cyan dot)
        plt.plot([], [], 'o', color='cyan', markersize=5, label="Projected DEM points")
        needs_legend = True

    # Display Ground Control Points (GCPs)
    if list_gcp is not None:
        mark = ['s', 'o']
        clr = ['k', 'w']
        size = [1.8 * int(2 * figsize[1] / 3), 1.5 * int(2 * figsize[1] / 3)]
        edge = ['r', 'k']
        
        for i, (gcp, label_gcp) in enumerate(list_gcp):
            # Ensure we don't out-of-bounds the styling lists
            idx = min(i, len(mark) - 1) 
            plt.plot(gcp[:, 0], gcp[:, 1], mark[idx], markersize=size[idx], 
                     label=label_gcp, color=clr[idx], markeredgecolor=edge[idx])
        needs_legend = True

    # Global Legend Formatting
    if needs_legend:
        plt.legend(loc='upper right', fontsize=18, markerscale=1.2, framealpha=0.9)

    # Use the provided title alongside the timestamp
    full_title = f"{title} ({photo.timestamp or 'Unknown Date'})"
    plt.title(full_title, fontsize=22)
    plt.axis('off')
    
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
        
    plt.show()

def plot_photo_channels(photo, figsize=(15, 5)):
    """
    Display each channel of the Photo individually in grayscale.
    """
    n_channels = photo.data.shape[-1]
    fig, axes = plt.subplots(1, n_channels, figsize=figsize, squeeze=False)
    
    names = photo.channel_names
    for i in range(n_channels):
        wl_str = ""
        if photo.spectral_channels:
            wl = photo.spectral_channels.get(names[i])
            if wl: 
                wl_str = f"\n({wl} µm)"

        axes[0, i].imshow(display_rgb(photo.data[:, :, i]), cmap='gray', vmin=0, vmax=1)
        axes[0, i].set_title(f"Channel: {names[i]}{wl_str}")
        axes[0, i].axis('off')

    plt.tight_layout()
    plt.show()

def save_photo_rgb(photo, filename, show_dem=False, balance=True):
    """
    Save the image into an RGB format (JPEG, PNG, etc.).
    If show_dem is True, the DEM overlay is merged with the image using red pixels.
    """
    if photo.data.shape[-1] < 3:
        print("Error: Minimum 3 channels required to save as RGB.")
        return

    # Normalize between 0 and 1
    rgb_data = display_rgb(photo.data[:, :, :3], balance=balance)

    # Merge the DEM mask if requested
    if show_dem and hasattr(photo, 'dem_on_img'):
        exp = _expand_pixels_scipy(photo.dem_on_img)
        mask = exp > 0
        
        final_img = rgb_data.copy()
        final_img[mask] = [1.0, 0.0, 0.0]  # Red dots for DEM
    else:
        final_img = rgb_data

    # Save to disk
    plt.imsave(filename, final_img)
    print(f"Image saved successfully to: {filename}")


def plot_stack(stack, figsize=(5, 5/3), cmap=cm.batlow):
    """
    Visualize all projected bands in a ProjectedStack.
    """
    n_bands = len(stack.channels)
    if n_bands == 0:
        print("Stack is empty. Nothing to plot.")
        return

    # Calculate grid layout
    cols = min(n_bands, 3)
    rows = (n_bands // cols) + (1 if n_bands % cols > 0 else 0)

    fig, axes = plt.subplots(rows, cols, figsize=(rows * figsize[0], cols * figsize[1]), squeeze=False)
    
    ts_display = getattr(stack, 'timestamp', 'N/A')

    for i in range(rows * cols):
        ax = axes[i // cols, i % cols]
        
        if i < n_bands:
            # Display band
            im = ax.imshow(stack.data[:, :, i], cmap=cmap)
            
            # Formatting title
            name = stack.channel_names[i]
            wl = stack.wavelengths[i]
            title = f"Band: {name}"
            if wl: 
                title += f" ({wl} µm)"
            ax.set_title(title)

            # Create a divider for the current axes
            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size="5%", pad=0.1)
            plt.colorbar(im, cax=cax)
        else:
            # Hide unused subplots
            ax.axis('off')
        
        # Turn off main axis lines for a cleaner map look
        ax.set_xticks([])
        ax.set_yticks([])

    #plt.suptitle(f"Projected Stack Visualization ({ts_display})", fontsize=12, y=1.02)
    plt.tight_layout()
    plt.show()


def plot_stack_rgb(stack, r_idx=2, g_idx=1, b_idx=0, figsize=(30, 20), save_path=None, balance=True):
    """
    Combines three channels of a ProjectedStack into an RGB composite and displays it.

    Channels are sorted by wavelength: (2, 1, 0) is the VIS true-colour composite, (5, 4, 3)
    the NIR composite. `balance` stretches each channel separately (see `display_rgb`).
    """
    try:
        rgb = display_rgb(stack.get_rgb(r_idx, g_idx, b_idx), balance=balance)
    except ValueError as e:
        print(e)
        return

    title = f"RGB Composite (Bands: {r_idx}, {g_idx}, {b_idx})"
    if stack.timestamp:
        title += f" - {stack.timestamp}"
        
    plt.figure(figsize=figsize)
    plt.title(title)
    plt.imshow(rgb)
    plt.axis('off')

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()