from setuptools import setup

package_name = "herbie_nodes"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/config", ["config/steering.yaml", "config/bytetrack.yaml", "config/realsense.yaml",
                                            "config/joystick.yaml"]),
        ("share/" + package_name + "/launch", ["launch/m1_video.launch.py", "launch/m2_video.launch.py",
                                            "launch/m3.launch.py", "launch/m4_bench.launch.py",
                                            "launch/herbie_field.launch.py"]),
        ("share/" + package_name + "/urdf", ["urdf/herbie.urdf"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Amit Chandna",
    description="Herbie's ROS 2 nodes.",
    license="AGPL-3.0-only",
    entry_points={
        "console_scripts": [
            "video_player = herbie_nodes.video_player:main",
            "lockstep_stub = herbie_nodes.lockstep_stub:main",
            "path_planner = herbie_nodes.path_planner:main",
            "drive_controller = herbie_nodes.drive_controller:main",
            "hud_recorder = herbie_nodes.hud_recorder:main",
            "arduino_bridge = herbie_nodes.arduino_bridge:main",
            "object_detector = herbie_nodes.object_detector:main",
            "hazard_monitor = herbie_nodes.hazard_monitor:main",
            "bag_lockstep = herbie_nodes.bag_lockstep:main",
            "headlight_monitor = herbie_nodes.headlight_monitor:main",
            "steer_cal = herbie_nodes.steer_cal:main",
            "run_report = herbie_nodes.run_report:main",
            "record_compressor = herbie_nodes.record_compressor:main",
            "hud_from_bag = herbie_nodes.hud_from_bag:main",
        ],
    },
)
