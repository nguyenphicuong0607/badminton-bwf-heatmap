from .config import CourtLineConfig
from .detector import (
    MatrixCourtLineDetector,
    continue_train_court_model,
    detect_near_court_lines,
    train_court_model,
)
from .features import (
    FEATURE_VERSION,
    compute_court_interior_mask,
    estimate_dominant_floor_color,
    extract_feature_matrix,
)
from .handoff import CourtHandoffPackage, export_court_handoff, load_court_handoff
from .hough_matrix import (
    compute_homography_svd,
    extract_near_court_geometry,
    intersect_lines,
    matrix_hough_accumulator,
    project_point_homography,
)
from .io_utils import (
    build_2pass_clean_background,
    build_temporal_median_background,
    list_dataset_images,
    load_image,
    save_image,
)
from .manual_calibration import (
    build_calibration_from_4points,
    interactive_manual_4point_calibration,
)
from .mlp_matrix import MatrixMLP
from .models import CourtCorners, CourtDetectionResult, DetectedLine, TrainingReport
from .topdown import (
    BWFHalfCourtSpec,
    CourtKeypoint,
    FastMatrixWarpCache,
    TopDownReconstruction,
    reconstruct_standard_half_court,
    render_camera_reprojection,
    render_topdown_blueprint,
    render_topdown_comparison,
    render_topdown_warped_overlay,
    warp_image_topdown_matrix,
)
from .validator import GeometryValidationReport, validate_bwf_geometry

__all__ = [
    "BWFHalfCourtSpec",
    "CourtCorners",
    "CourtDetectionResult",
    "CourtHandoffPackage",
    "CourtLineConfig",
    "DetectedLine",
    "FEATURE_VERSION",
    "FastMatrixWarpCache",
    "GeometryValidationReport",
    "MatrixCourtLineDetector",
    "MatrixMLP",
    "TopDownReconstruction",
    "TrainingReport",
    "build_2pass_clean_background",
    "build_calibration_from_4points",
    "build_temporal_median_background",
    "compute_court_interior_mask",
    "compute_homography_svd",
    "continue_train_court_model",
    "detect_near_court_lines",
    "estimate_dominant_floor_color",
    "export_court_handoff",
    "extract_feature_matrix",
    "extract_near_court_geometry",
    "interactive_manual_4point_calibration",
    "intersect_lines",
    "list_dataset_images",
    "load_court_handoff",
    "load_image",
    "matrix_hough_accumulator",
    "project_point_homography",
    "reconstruct_standard_half_court",
    "render_camera_reprojection",
    "render_topdown_blueprint",
    "render_topdown_comparison",
    "render_topdown_warped_overlay",
    "save_image",
    "train_court_model",
    "validate_bwf_geometry",
    "warp_image_topdown_matrix",
]

__version__ = "1.0.0"
