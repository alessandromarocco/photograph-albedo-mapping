"""
Spatial projection module for Photograph Albedo Mapping (PAM).

This module contains the Projector class, which handles the bidirectional 
mapping between 3D real-world coordinates (DEM) and 2D image coordinates (Photo),
relying on the Camera's transformation matrices.
"""
# Third-party library imports
import numpy as np

# Local application imports
from pam.core.raster import ProjectedChannel


class Projector:
    """
    Projects a DEM onto a photo taken by a specific camera, and projects 
    the photo back onto the DEM grid.
    """
    
    def __init__(self, cam, img, dem):
        """
        Initializes the Projector with the required core objects.
        
        Args:
            cam (Camera): The camera object with computed transformation matrices.
            img (Photo): The image/photo object to project.
            dem (DEM): The digital elevation model object.
        """
        self.cam = cam
        self.img = img
        self.dem = dem
        
        # Initialize mapping attributes
        self.valid_x = None
        self.valid_y = None
        self.valid_mask = None 

    def dem_projection(self):
        """
        Project the DEM onto the image coordinates and save it to the Photo object.
        
        This is the preliminary step needed to project the image onto the DEM, 
        as it generates the valid_x, valid_y, and valid_mask variables. 
        (Adapted from J. G. Corripio (2004) Snow surface albedo estimation using 
        terrestrial photography, International Journal of Remote Sensing, 25:24, 
        5705-5729, DOI: 10.1080/01431160410001709002)
        """
        # Dimensions of the DEM and the image
        rows, cols = self.dem.rows, self.dem.cols
        imrows, imcols = self.img.data.shape[:2]
        
        # Translation and transformation matrix
        if self.cam.Ttrans is None:
            self.cam.compute_projmatrices(self.dem)
        
        # Constant values computing and scaling
        mid1, mid2 = imcols / 2.0, imrows / 2.0 # Midpoint of the photo
        resolution = imcols / self.cam.w / 100
        scale = 100 * (self.cam.w / 2.0) * resolution
        w_f = (self.cam.w / 2.0) / self.cam.focal

        # Coordinates grid 
        y_coords = np.arange(rows * self.dem.dl, 0, -self.dem.dl)
        x_coords = np.arange(0, cols * self.dem.dl, self.dem.dl)
        
        layerx = x_coords[None, :] + self.cam.Ttrans[0, 3]
        layery = y_coords[:, None] + self.cam.Ttrans[1, 3]
        layerz = self.dem.data + self.cam.Ttrans[2, 3]

        # Set visibility to zero if points are beside or behind the camera
        vectorview = self.cam.tgtcoords - self.cam.coords
        visproj = layerx * vectorview[0] + layery * vectorview[1] + layerz * vectorview[2]

        if self.cam.vis is not None:
            self.cam.vis.data[visproj < 0] = 0
        else:
            raise ValueError("Camera viewshed (vis) is not computed or assigned.")

        # Correction for Earth curvature
        # R_earth = 6371000m
        drop = (layerx**2 + layery**2) / 12742000 # 2 * R
        layerz -= drop

        # Projection 3D -> Image 
        imgx = self.cam.Tview[0, 0] * layerx + self.cam.Tview[0, 1] * layery + self.cam.Tview[0, 2] * layerz + self.cam.Tview[0, 3]
        imgy = self.cam.Tview[1, 0] * layerx + self.cam.Tview[1, 1] * layery + self.cam.Tview[1, 2] * layerz + self.cam.Tview[1, 3]
        imgz = self.cam.Tview[2, 0] * layerx + self.cam.Tview[2, 1] * layery + self.cam.Tview[2, 2] * layerz + self.cam.Tview[2, 3]

        # Perspective scaling
        imgw = w_f * imgz
        
        with np.errstate(divide='ignore', invalid='ignore'):
            proj_x = (imgx / imgw) * scale + mid1
            proj_y = (imgy / imgw) * scale + mid2

        # Visibility masking from the viewshed
        proj_x[self.cam.vis.data == 0] = -1
        proj_y[self.cam.vis.data == 0] = -1

        # Validity masking creation (within image bounds and valid numbers)
        valid_mask = (proj_x >= 0) & (proj_x < imcols) & \
                     (proj_y >= 0) & (proj_y < imrows) & \
                     (~np.isnan(proj_x)) & (~np.isnan(proj_y))
        
        valid_x = proj_x[valid_mask].astype(np.int32)
        valid_y = proj_y[valid_mask].astype(np.int32)

        # DEM on image construction 
        dem_on_img = np.zeros((imrows, imcols), dtype=np.uint8)
        dem_on_img[-valid_y, valid_x] = 1

        self.valid_x = valid_x
        self.valid_y = valid_y
        self.valid_mask = valid_mask 

        self.img.set_dem(dem_on_img)

    def project_points(self, points, ids=None):
        """
        Project a list of points in real-world coordinates onto the image plane,
        rather than projecting the whole DEM (see `project_points`).

        Args:
            points (np.ndarray): An Nx3 array of 3D coordinates.
            ids (np.ndarray, optional): Unused, kept for compatibility.

        Returns:
            np.ndarray: An Nx2 array of (u, v) image coordinates.
        """
        if self.cam.Ttrans is None:
            self.cam.compute_projmatrices(self.dem)
        return project_points(self.cam, self.dem, points, self.img.data.shape[:2])

    def img_projection(self):
        """
        Projects all image channels back onto the DEM grid.
        
        Returns:
            list[ProjectedChannel]: A list of ProjectedChannel objects representing 
                                    the spatial bands on the DEM.
        """
        if self.valid_mask is None:
            self.dem_projection()

        rows, cols = self.dem.rows, self.dem.cols
        n_bands = self.img.data.shape[-1]
        projected_list = []

        for i in range(n_bands):
            # Create the 2D projected grid for this band
            band_on_dem = np.zeros((rows, cols), dtype=float)
            
            # Map pixels
            band_on_dem[self.valid_mask] = self.img.data[-self.valid_y, self.valid_x, i]
            
            # Extract metadata from Photo object
            name = self.img.channel_names[i]
            wl = self.img.spectral_channels.get(name) if self.img.spectral_channels else None
            
            # Wrap into ProjectedChannel
            proj_ch = ProjectedChannel(
                data=band_on_dem,
                raster_metadata=self.dem,
                wavelength=wl,
                channel_name=name,
                timestamp=self.img.timestamp
            )
            projected_list.append(proj_ch)

        return projected_list

def project_points(cam, dem, points, image_shape):
    """
    Projects points in real-world coordinates onto the image plane (report §4.2).

    Same perspective projection and Earth-curvature correction as
    `Projector.dem_projection`. Only the image size is needed, not the image itself.

    Args:
        cam (Camera): Camera with its transformation matrices computed on `dem`.
        dem (DEM): DEM whose south-west corner is the origin of the camera matrices.
        points (np.ndarray): An Nx3 array of (x, y, z) coordinates (DEM CRS, meters).
        image_shape (tuple): Image size (rows, cols) in pixels.

    Returns:
        np.ndarray: An Nx2 array of (u, v) pixel coordinates: column from the left,
                    row from the top (as pointed on the image).
    """
    points = np.atleast_2d(points)

    tx = points[:, 0] - dem.xmin + cam.Ttrans[0, 3]
    ty = points[:, 1] - dem.ymin + cam.Ttrans[1, 3]
    tz = points[:, 2] + cam.Ttrans[2, 3]

    # Correction for Earth curvature: drop d^2 / (2 R), R = 6371 km
    tz = tz - (tx**2 + ty**2) / 12742000

    imgx = cam.Tview[0, 0] * tx + cam.Tview[0, 1] * ty + cam.Tview[0, 2] * tz + cam.Tview[0, 3]
    imgy = cam.Tview[1, 0] * tx + cam.Tview[1, 1] * ty + cam.Tview[1, 2] * tz + cam.Tview[1, 3]
    imgz = cam.Tview[2, 0] * tx + cam.Tview[2, 1] * ty + cam.Tview[2, 2] * tz + cam.Tview[2, 3]

    imrows, imcols = image_shape
    mid1, mid2 = imcols / 2.0, imrows / 2.0
    resolution = imcols / cam.w / 100
    scale = 100 * (cam.w / 2.0) * resolution
    w_f = (cam.w / 2.0) / cam.focal

    imgw = w_f * imgz
    with np.errstate(divide='ignore', invalid='ignore'):
        u = (imgx / imgw) * scale + mid1
        v = (imgy / imgw) * scale + mid2

    # Image rows are counted from the top
    return np.column_stack((u, imrows - v))
