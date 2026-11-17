"""
Core camera data structure for Photograph Albedo Mapping (PAM).

This module contains the Camera class, which manages intrinsic and extrinsic 
camera parameters, and computes the spatial transformation matrices required 
to project 3D terrain coordinates into the 2D image plane.
"""

# Third-party library imports
import numpy as np


class Camera:
    """
    Represents a terrestrial camera system.
    
    Handles the calculation of viewing geometries and stores the 
    transformation matrices used to map the DEM to the camera's image plane.
    """

    def __init__(self, config, dem=None):
        """
        Initialize the Camera object from a configuration file.
        
        Args:
            config (CameraConfig): Configuration object containing camera parameters.
            dem (DEM, optional): Digital Elevation Model object. If provided, 
                                 projection matrices are computed immediately.
        """
        # Extrinsic parameters (Position and Target)
        self.coords = np.array(config.obscoords, dtype=np.double)
        self.tgtcoords = np.array(config.tgtcoords, dtype=np.double)
        self.roll = config.roll
        
        # Intrinsic parameters (Sensor)
        self.focal = config.focallength
        self.h = config.fheight
        self.w = config.fwidth

        # Viewshed mask (Initialized as None, can be generated externally)
        self.vis = None

        # Transformation Matrices
        self.Ttrans = None
        self.Tview = None
        
        if dem is not None and self.focal is not None and self.tgtcoords is not None:
            self.compute_projmatrices(dem)

    def compute_projmatrices(self, dem):
        """
        Compute the translation and transformation matrices.
        
        These matrices are used to project a DEM with world coordinates into an 
        image in the camera coordinates, accounting for the camera's roll.
        (Adapted from J. G. Corripio, 2004).
        
        Args:
            dem (DEM): The digital elevation model to project onto.
        """
        if dem is None:
            return

        # 1. Camera position relative to the origin of the DEM (South-East corner)
        vectorC = np.copy(self.coords)
        vectorC[0] -= dem.xmin
        vectorC[1] -= dem.ymin

        # 2. Viewing vector direction (Normalized)
        vectorView = self.tgtcoords - self.coords
        vectorN = vectorView / np.linalg.norm(vectorView)

        # 3. Projection of vectorN on the XY plane
        vectorNP = np.copy(vectorN)
        vectorNP[2] = 0

        # Avoid error for a perfectly horizontal vector (where N == NP)
        vectorNcross = np.copy(vectorN)
        if vectorNcross[2] == 0:
            vectorNcross[2] = 1

        # Avoid inversion of projection when looking downwards
        if vectorN[2] > 0:
            vectorU = np.cross(vectorNP, vectorNcross)
        else:
            vectorU = np.cross(vectorNcross, vectorNP)

        if np.linalg.norm(vectorU) != 0:
            vectorU = vectorU / np.linalg.norm(vectorU)

        # 4. Correction for the roll of the camera
        # Same floating-point expression as the legacy code (np.radians rounds differently
        # in the last bit, which changes the path of the GCP pose optimizer)
        rolladd = np.tan(-self.roll * np.pi / 180)
        vectorU[2] += rolladd
        
        if np.linalg.norm(vectorU) != 0:
            vectorU = vectorU / np.linalg.norm(vectorU)

        # 5. Vector V is the cross product of U x N
        vectorV = np.cross(vectorU, vectorN)

        # 6. Translation matrix to camera origin of coordinates
        self.Ttrans = np.array([
            [1, 0, 0, -vectorC[0]],
            [0, 1, 0, -vectorC[1]],
            [0, 0, 1, -vectorC[2]],
            [0, 0, 0, 1]
        ], dtype=np.double)

        # 7. Transformation matrix into camera coordinate system
        self.Tview = np.zeros((4, 4), dtype=np.double)
        self.Tview[0, 0:3] = vectorU
        self.Tview[1, 0:3] = vectorV
        self.Tview[2, 0:3] = vectorN
        self.Tview[3, 0:4] = [0, 0, 1 / self.focal, 1]
        self.Tview[0:3, 3] = [0, 0, 0]

    def set_vsh(self, vis):
        """
        Assigns the computed viewshed raster to the camera.
        
        Args:
            vis (Raster): The viewshed mask.
        """
        self.vis = vis

    def get_vsh(self):
        """
        Retrieves the assigned viewshed raster.
        
        Returns:
            Raster: The current viewshed mask.
        """
        return self.vis