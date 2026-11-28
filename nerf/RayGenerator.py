import numpy as np

class RayGenerator():
    """A class for generating rays from pixel coordinates and camera-to-world matrices."""

    def __init__(self, camera_angle, img_batch):
        self.camera_angle = camera_angle
        self.img_batch = img_batch

    def get_image_dimensions(self):
        return self.img_batch[0][0].shape[:2]

    def calc_focal_length(self):
        _, width = self.get_image_dimensions()
        return width / (2 * np.tan(self.camera_angle / 2))

    def p2c(self, pixel_coordinates):
        """Convert pixel coordinates to camera coordinates."""
        height, width = self.get_image_dimensions()
        cx, cy = width / 2, height / 2
        f = self.calc_focal_length()

        u, v = pixel_coordinates
        x = (u - cx) / f
        y = (cy - v) / f
        return np.array([x, y, -1.0], dtype=np.float32)

    def c2w(self, direction_camera, c2wMat):
        """Convert camera coordinates to world coordinates."""
        rotation = c2wMat[:3, :3]
        origin_world = c2wMat[:3, 3]
        direction_world = rotation @ direction_camera
        return origin_world, direction_world

    def generate_ray(self, pixel_coordinates, c2wMat):
        """Generate a ray from pixel coordinates and camera-to-world matrix."""
        direction_camera = self.p2c(pixel_coordinates)
        origin_world, direction_world = self.c2w(direction_camera, c2wMat)
        return origin_world, direction_world