# # Partial Dataset
# from huggingface_hub import snapshot_download
#
# snapshot_download(
#     repo_id="Hilti-Research/hilti-trimble-slam-challenge-2026",
#     repo_type="dataset",
#     local_dir="insta360 data",
#     allow_patterns="floorplans/dxf_format/*",
# )


# floorplans/dxf_format
# Full Dataset
# from huggingface_hub import snapshot_download
#
# snapshot_download(
#     repo_id="Hilti-Research/hilti-trimble-slam-challenge-2026",
#     repo_type="dataset",
#     local_dir="./insta360 data",
# )

from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="Hilti-Research/hilti-trimble-slam-challenge-2026",
    repo_type="dataset", local_dir="insta360 data",
    allow_patterns=["groundtruth/floor_1_2025-05-05_run_1.txt", "README.md"],
)

