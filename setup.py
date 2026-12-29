from glob import glob
import os
from setuptools import setup

package_name = "hospital_ward_monitor"

data_files = [
    ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
    (f"share/{package_name}", ["package.xml"]),
    (f"share/{package_name}/launch", glob("launch/*.launch.py")),
    (f"share/{package_name}/config", glob("config/*.yaml")),
    (f"share/{package_name}/config/hospital", glob("config/hospital/*.yaml")),
    (f"share/{package_name}/config/hospital/patient_overrides", glob("config/hospital/patient_overrides/*.yaml")),
]

onnx_models = [p for p in glob("models/hospital/*.onnx") if os.path.isfile(p)]
if onnx_models:
    data_files.append((f"share/{package_name}/models/hospital", onnx_models))

setup(
    name=package_name,
    version="0.2.0",
    packages=["src", "scripts", "scripts.hospital"],
    data_files=data_files,
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Hospital Perception Team",
    maintainer_email="dev@example.com",
    description="Hospital ward perception ROS 2 Jazzy node (Doorway Passage + Bed Occupancy)",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "ward_perception_node = scripts.hospital.ros2_ward_node:main",
        ],
    },
)
