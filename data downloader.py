# Partial Dataset
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="Hilti-Research/hilti-trimble-slam-challenge-2026",
    repo_type="dataset",
    local_dir="./hilti-slam-2026",
    allow_patterns="floorplans/dxf_format/*",
)


# floorplans/dxf_format
# Full Dataset
# from huggingface_hub import snapshot_download
#
# snapshot_download(
#     repo_id="Hilti-Research/hilti-trimble-slam-challenge-2026",
#     repo_type="dataset",
#     local_dir="./hilti-slam-2026",
# )