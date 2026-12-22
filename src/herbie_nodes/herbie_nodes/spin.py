"""One main loop for Herbie's nodes.

rclpy's own SIGINT handler shuts the context down from another thread,
which races with the node's shutdown and raises "rcl_shutdown already
called". Here SIGINT and SIGTERM only set a flag: the loop exits, the node's
destroy_node() runs with ROS still up, then rclpy shuts down once.

A node can also end its own run by setting exit_requested to True.
"""
import signal

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.signals import SignalHandlerOptions


def run(node_class, args=None):
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    stop = []
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    node = node_class()
    try:
        while rclpy.ok() and not stop and not getattr(node, "exit_requested", False):
            rclpy.spin_once(node, timeout_sec=0.1)
    except ExternalShutdownException:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
