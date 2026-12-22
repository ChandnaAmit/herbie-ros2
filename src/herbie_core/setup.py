from setuptools import setup

package_name = "herbie_core"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Amit Chandna",
    description="Herbie's algorithms in plain Python, no ROS.",
    license="AGPL-3.0-only",
)
